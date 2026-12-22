//! Builds a StableHLO program as text, with reverse-mode differentiation.
//!
//! StableHLO has no gradients, so [`Graph::grad`] adds the backward pass as
//! ordinary operations. The operation set is what a transformer training step
//! needs, nothing more.

use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    Bf16,
    I32,
    Bool,
}

impl DType {
    fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::Bf16 => "bf16",
            DType::I32 => "i32",
            DType::Bool => "i1",
        }
    }
}

/// A value in a [`Graph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V(usize);

#[derive(Clone, Debug)]
enum Op {
    Input,
    Splat(f64),
    Iota(usize),
    Unary(&'static str),
    Binary(&'static str),
    Compare(&'static str),
    Select,
    Convert,
    Reshape,
    Transpose(Vec<usize>),
    /// `broadcast_in_dim`: input dimension `i` becomes output dimension `dims[i]`.
    Broadcast(Vec<usize>),
    Reverse(usize),
    /// `add` or `maximum` over the listed dimensions, which disappear.
    Reduce(&'static str, Vec<usize>),
    /// Matrix product over the last two dimensions; the others are batch.
    Matmul,
    /// Rows of a table `[v, d]` picked by `[n]` indices.
    Take,
    /// Zeros `[v, d]` with `[n, d]` rows added at `[n]` indices.
    ScatterAdd,
    /// The argument, as a constant for differentiation.
    Detach,
}

#[derive(Clone, Debug)]
struct Node {
    op: Op,
    args: Vec<V>,
    shape: Vec<usize>,
    dtype: DType,
}

#[derive(Default)]
pub struct Graph {
    nodes: Vec<Node>,
}

fn list(values: &[usize]) -> String {
    values
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn array(values: &[usize]) -> String {
    if values.is_empty() {
        "array<i64>".into()
    } else {
        format!("array<i64: {}>", list(values))
    }
}

fn tensor(shape: &[usize], dtype: DType) -> String {
    let dims: String = shape.iter().map(|d| format!("{d}x")).collect();
    format!("tensor<{dims}{}>", dtype.name())
}

impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    fn push(&mut self, op: Op, args: &[V], shape: Vec<usize>, dtype: DType) -> V {
        self.nodes.push(Node {
            op,
            args: args.to_vec(),
            shape,
            dtype,
        });
        V(self.nodes.len() - 1)
    }

    pub fn shape(&self, v: V) -> &[usize] {
        &self.nodes[v.0].shape
    }

    pub fn dtype(&self, v: V) -> DType {
        self.nodes[v.0].dtype
    }

    /// The next argument of `main`.
    pub fn input(&mut self, dtype: DType, shape: &[usize]) -> V {
        self.push(Op::Input, &[], shape.to_vec(), dtype)
    }

    /// A constant filled with one value.
    pub fn splat(&mut self, value: f64, dtype: DType, shape: &[usize]) -> V {
        self.push(Op::Splat(value), &[], shape.to_vec(), dtype)
    }

    /// 0, 1, 2, ... along `dim`.
    pub fn iota(&mut self, dim: usize, dtype: DType, shape: &[usize]) -> V {
        self.push(Op::Iota(dim), &[], shape.to_vec(), dtype)
    }

    fn unary(&mut self, name: &'static str, a: V) -> V {
        let node = &self.nodes[a.0];
        let (shape, dtype) = (node.shape.clone(), node.dtype);
        self.push(Op::Unary(name), &[a], shape, dtype)
    }
    pub fn neg(&mut self, a: V) -> V {
        self.unary("negate", a)
    }
    pub fn exp(&mut self, a: V) -> V {
        self.unary("exponential", a)
    }
    pub fn log(&mut self, a: V) -> V {
        self.unary("log", a)
    }
    pub fn sqrt(&mut self, a: V) -> V {
        self.unary("sqrt", a)
    }
    pub fn rsqrt(&mut self, a: V) -> V {
        self.unary("rsqrt", a)
    }
    pub fn logistic(&mut self, a: V) -> V {
        self.unary("logistic", a)
    }
    /// Not differentiable here.
    pub fn cos(&mut self, a: V) -> V {
        self.unary("cosine", a)
    }
    /// Not differentiable here.
    pub fn sin(&mut self, a: V) -> V {
        self.unary("sine", a)
    }

    /// Both operands in their common shape, by the NumPy broadcasting rules.
    fn unify(&mut self, a: V, b: V) -> (V, V) {
        if self.shape(a) == self.shape(b) {
            return (a, b);
        }
        let (sa, sb) = (self.shape(a).to_vec(), self.shape(b).to_vec());
        let rank = sa.len().max(sb.len());
        let at = |s: &[usize], i: usize| {
            if i + s.len() >= rank {
                s[i + s.len() - rank]
            } else {
                1
            }
        };
        let shape: Vec<usize> = (0..rank).map(|i| at(&sa, i).max(at(&sb, i))).collect();
        (self.broadcast(a, &shape), self.broadcast(b, &shape))
    }

    fn binary(&mut self, name: &'static str, a: V, b: V) -> V {
        let (a, b) = self.unify(a, b);
        assert_eq!(self.dtype(a), self.dtype(b), "{name}: element types differ");
        let (shape, dtype) = (self.shape(a).to_vec(), self.dtype(a));
        self.push(Op::Binary(name), &[a, b], shape, dtype)
    }
    pub fn add(&mut self, a: V, b: V) -> V {
        self.binary("add", a, b)
    }
    pub fn sub(&mut self, a: V, b: V) -> V {
        self.binary("subtract", a, b)
    }
    pub fn mul(&mut self, a: V, b: V) -> V {
        self.binary("multiply", a, b)
    }
    pub fn div(&mut self, a: V, b: V) -> V {
        self.binary("divide", a, b)
    }
    /// Not differentiable here.
    pub fn minimum(&mut self, a: V, b: V) -> V {
        self.binary("minimum", a, b)
    }

    /// `a * k`.
    pub fn scale(&mut self, a: V, k: f64) -> V {
        let k = self.splat(k, self.dtype(a), &[]);
        self.mul(a, k)
    }

    /// `direction` is `EQ`, `NE`, `GT`, `GE`, `LT` or `LE`.
    pub fn compare(&mut self, direction: &'static str, a: V, b: V) -> V {
        let (a, b) = self.unify(a, b);
        let shape = self.shape(a).to_vec();
        self.push(Op::Compare(direction), &[a, b], shape, DType::Bool)
    }

    pub fn select(&mut self, condition: V, a: V, b: V) -> V {
        let (a, b) = self.unify(a, b);
        let (condition, a) = self.unify(condition, a);
        let (shape, dtype) = (self.shape(a).to_vec(), self.dtype(a));
        self.push(Op::Select, &[condition, a, b], shape, dtype)
    }

    pub fn convert(&mut self, a: V, dtype: DType) -> V {
        if self.dtype(a) == dtype {
            return a;
        }
        let shape = self.shape(a).to_vec();
        self.push(Op::Convert, &[a], shape, dtype)
    }

    pub fn reshape(&mut self, a: V, shape: &[usize]) -> V {
        if self.shape(a) == shape {
            return a;
        }
        assert_eq!(
            self.shape(a).iter().product::<usize>(),
            shape.iter().product::<usize>(),
            "reshape changes the size"
        );
        let dtype = self.dtype(a);
        self.push(Op::Reshape, &[a], shape.to_vec(), dtype)
    }

    pub fn transpose(&mut self, a: V, permutation: &[usize]) -> V {
        let shape = permutation.iter().map(|&p| self.shape(a)[p]).collect();
        let dtype = self.dtype(a);
        self.push(Op::Transpose(permutation.to_vec()), &[a], shape, dtype)
    }

    /// Swaps the last two dimensions.
    pub fn swap(&mut self, a: V) -> V {
        let rank = self.shape(a).len();
        let mut permutation: Vec<usize> = (0..rank).collect();
        permutation.swap(rank - 2, rank - 1);
        self.transpose(a, &permutation)
    }

    /// Broadcasts to `shape`, dimensions aligned at the right.
    pub fn broadcast(&mut self, a: V, shape: &[usize]) -> V {
        if self.shape(a) == shape {
            return a;
        }
        let lead = shape.len() - self.shape(a).len();
        let dims: Vec<usize> = (lead..shape.len()).collect();
        for (&from, &to) in self.shape(a).iter().zip(&shape[lead..]) {
            assert!(
                from == to || from == 1,
                "cannot broadcast {:?} to {shape:?}",
                self.shape(a)
            );
        }
        let dtype = self.dtype(a);
        self.push(Op::Broadcast(dims), &[a], shape.to_vec(), dtype)
    }

    pub fn reverse(&mut self, a: V, dim: usize) -> V {
        let (shape, dtype) = (self.shape(a).to_vec(), self.dtype(a));
        self.push(Op::Reverse(dim), &[a], shape, dtype)
    }

    fn reduce(&mut self, name: &'static str, a: V, dims: &[usize]) -> V {
        let shape = (0..self.shape(a).len())
            .filter(|d| !dims.contains(d))
            .map(|d| self.shape(a)[d])
            .collect();
        let dtype = self.dtype(a);
        self.push(Op::Reduce(name, dims.to_vec()), &[a], shape, dtype)
    }
    /// Sum over `dims`, which disappear from the shape.
    pub fn sum(&mut self, a: V, dims: &[usize]) -> V {
        self.reduce("add", a, dims)
    }
    /// Sum over every dimension.
    pub fn total(&mut self, a: V) -> V {
        let dims: Vec<usize> = (0..self.shape(a).len()).collect();
        self.sum(a, &dims)
    }
    /// Sum over the last dimension, which stays with size 1.
    pub fn sum_last(&mut self, a: V) -> V {
        let mut shape = self.shape(a).to_vec();
        let last = shape.len() - 1;
        shape[last] = 1;
        let reduced = self.sum(a, &[last]);
        self.reshape(reduced, &shape)
    }
    /// Maximum over the last dimension, which stays with size 1. A constant
    /// for differentiation: use it only where the result does not depend on it
    /// (the shift of a softmax).
    pub fn max_last(&mut self, a: V) -> V {
        let mut shape = self.shape(a).to_vec();
        let last = shape.len() - 1;
        shape[last] = 1;
        let reduced = self.reduce("maximum", a, &[last]);
        let reduced = self.reshape(reduced, &shape);
        self.detach(reduced)
    }

    /// Matrix product over the last two dimensions; leading dimensions are
    /// batch dimensions and must be equal.
    pub fn matmul(&mut self, a: V, b: V) -> V {
        let (sa, sb) = (self.shape(a).to_vec(), self.shape(b).to_vec());
        let rank = sa.len();
        assert!(
            rank >= 2 && sb.len() == rank && sa[..rank - 2] == sb[..rank - 2],
            "matmul {sa:?} x {sb:?}"
        );
        assert_eq!(sa[rank - 1], sb[rank - 2], "matmul {sa:?} x {sb:?}");
        assert_eq!(self.dtype(a), self.dtype(b), "matmul: element types differ");
        let mut shape = sa.clone();
        shape[rank - 1] = sb[rank - 1];
        let dtype = self.dtype(a);
        self.push(Op::Matmul, &[a, b], shape, dtype)
    }

    /// Rows of `table` (`[v, d]`) at `indices` (`[n]`, `I32`).
    pub fn take(&mut self, table: V, indices: V) -> V {
        let shape = vec![self.shape(indices)[0], self.shape(table)[1]];
        let dtype = self.dtype(table);
        self.push(Op::Take, &[table, indices], shape, dtype)
    }

    pub fn detach(&mut self, a: V) -> V {
        let (shape, dtype) = (self.shape(a).to_vec(), self.dtype(a));
        self.push(Op::Detach, &[a], shape, dtype)
    }

    /// Gradients of the scalar `loss` with respect to each of `wrt`.
    pub fn grad(&mut self, loss: V, wrt: &[V]) -> Vec<V> {
        assert!(self.shape(loss).is_empty(), "the loss must be a scalar");
        // Values that depend on a `wrt` value; only they pass gradients on.
        let mut active = vec![false; loss.0 + 1];
        for w in wrt.iter().filter(|w| w.0 <= loss.0) {
            active[w.0] = true;
        }
        for i in 0..=loss.0 {
            let node = &self.nodes[i];
            active[i] |= !matches!(node.op, Op::Detach) && node.args.iter().any(|a| active[a.0]);
        }
        let mut adjoint: Vec<Option<V>> = vec![None; loss.0 + 1];
        adjoint[loss.0] = Some(self.splat(1.0, self.dtype(loss), &[]));
        for i in (0..=loss.0).rev() {
            let Some(g) = adjoint[i].filter(|_| active[i]) else {
                continue;
            };
            let Node {
                op,
                args,
                shape,
                dtype,
            } = self.nodes[i].clone();
            let out = V(i);
            let input_shape = |graph: &Self, k: usize| graph.shape(args[k]).to_vec();
            let pushed: Vec<(V, V)> = match op {
                Op::Input | Op::Splat(_) | Op::Iota(_) | Op::Compare(_) | Op::Detach => vec![],
                Op::Unary(name) => {
                    let x = args[0];
                    let value = match name {
                        "negate" => self.neg(g),
                        "exponential" => self.mul(g, out),
                        "log" => self.div(g, x),
                        "sqrt" => {
                            let half = self.scale(g, 0.5);
                            self.div(half, out)
                        }
                        "rsqrt" => {
                            // d x^(-1/2) = -1/2 * out / x
                            let scaled = self.scale(g, -0.5);
                            let scaled = self.mul(scaled, out);
                            self.div(scaled, x)
                        }
                        "logistic" => {
                            let one = self.splat(1.0, dtype, &[]);
                            let rest = self.sub(one, out);
                            let slope = self.mul(out, rest);
                            self.mul(g, slope)
                        }
                        other => panic!("no gradient for {other}"),
                    };
                    vec![(x, value)]
                }
                Op::Binary(name) => {
                    let (a, b) = (args[0], args[1]);
                    match name {
                        "add" => vec![(a, g), (b, g)],
                        "subtract" => vec![(a, g), (b, self.neg(g))],
                        "multiply" => vec![(a, self.mul(g, b)), (b, self.mul(g, a))],
                        "divide" => {
                            let da = self.div(g, b);
                            let db = self.mul(da, out);
                            vec![(a, da), (b, self.neg(db))]
                        }
                        other => panic!("no gradient for {other}"),
                    }
                }
                Op::Select => {
                    let zero = self.splat(0.0, dtype, &shape);
                    vec![
                        (args[1], self.select(args[0], g, zero)),
                        (args[2], self.select(args[0], zero, g)),
                    ]
                }
                Op::Convert => vec![(args[0], self.convert(g, self.dtype(args[0])))],
                Op::Reshape => vec![(args[0], self.reshape(g, &input_shape(self, 0)))],
                Op::Transpose(permutation) => {
                    let mut inverse = vec![0; permutation.len()];
                    for (i, &p) in permutation.iter().enumerate() {
                        inverse[p] = i;
                    }
                    vec![(args[0], self.transpose(g, &inverse))]
                }
                Op::Broadcast(dims) => {
                    // Sum what was repeated: new dimensions and stretched ones.
                    let from = input_shape(self, 0);
                    let repeated: Vec<usize> = (0..shape.len())
                        .filter(|d| {
                            dims.iter()
                                .position(|x| x == d)
                                .is_none_or(|i| from[i] != shape[*d])
                        })
                        .collect();
                    let summed = self.sum(g, &repeated);
                    vec![(args[0], self.reshape(summed, &from))]
                }
                Op::Reverse(dim) => vec![(args[0], self.reverse(g, dim))],
                Op::Reduce(name, dims) => {
                    assert_eq!(name, "add", "no gradient for a {name} reduction");
                    let from = input_shape(self, 0);
                    let kept: Vec<usize> = (0..from.len()).filter(|d| !dims.contains(d)).collect();
                    vec![(args[0], self.push(Op::Broadcast(kept), &[g], from, dtype))]
                }
                Op::Matmul => {
                    let (a, b) = (args[0], args[1]);
                    let (at, bt) = (self.swap(a), self.swap(b));
                    vec![(a, self.matmul(g, bt)), (b, self.matmul(at, g))]
                }
                Op::Take => {
                    let table = input_shape(self, 0);
                    vec![(
                        args[0],
                        self.push(Op::ScatterAdd, &[args[1], g], table, dtype),
                    )]
                }
                Op::ScatterAdd => vec![(args[1], self.take(g, args[0]))],
            };
            for (input, value) in pushed {
                if input.0 <= loss.0 && active[input.0] {
                    adjoint[input.0] = Some(match adjoint[input.0] {
                        Some(sum) => self.add(sum, value),
                        None => value,
                    });
                }
            }
        }
        wrt.iter()
            .map(|w| {
                adjoint.get(w.0).copied().flatten().unwrap_or_else(|| {
                    let (shape, dtype) = (self.shape(*w).to_vec(), self.dtype(*w));
                    self.splat(0.0, dtype, &shape)
                })
            })
            .collect()
    }

    /// The module text: `main` takes every input in creation order and
    /// returns `outputs`.
    pub fn emit(&self, outputs: &[V]) -> String {
        let mut live = vec![false; self.nodes.len()];
        for v in outputs {
            live[v.0] = true;
        }
        for i in (0..self.nodes.len()).rev() {
            if live[i] {
                for a in &self.nodes[i].args {
                    live[a.0] = true;
                }
            }
        }
        // A detached value is its argument.
        let name = |mut v: V| {
            while matches!(self.nodes[v.0].op, Op::Detach) {
                v = self.nodes[v.0].args[0];
            }
            format!("%v{}", v.0)
        };
        let ty = |v: V| tensor(&self.nodes[v.0].shape, self.nodes[v.0].dtype);
        let inputs: Vec<String> = (0..self.nodes.len())
            .filter(|&i| matches!(self.nodes[i].op, Op::Input))
            .map(|i| format!("%v{i}: {}", ty(V(i))))
            .collect();
        let results: Vec<String> = outputs.iter().map(|&v| ty(v)).collect();
        let mut text = format!(
            "func.func @main({}) -> ({}) {{\n",
            inputs.join(", "),
            results.join(", ")
        );
        for (i, node) in self.nodes.iter().enumerate().filter(|(i, _)| live[*i]) {
            let (out, out_ty) = (format!("%v{i}"), ty(V(i)));
            let args: Vec<String> = node.args.iter().map(|&a| name(a)).collect();
            let arg_tys: Vec<String> = node.args.iter().map(|&a| ty(a)).collect();
            // `%out = "stablehlo.<op>"(args) {attributes} : (types) -> type`
            let mut plain = |op: &str, attributes: &str| {
                writeln!(
                    text,
                    "  {out} = \"stablehlo.{op}\"({}) {attributes}: ({}) -> {out_ty}",
                    args.join(", "),
                    arg_tys.join(", ")
                )
            };
            let scalar = tensor(&[], node.dtype);
            match &node.op {
                Op::Input | Op::Detach => Ok(()),
                Op::Splat(value) => {
                    let literal = match node.dtype {
                        DType::F32 | DType::Bf16 => format!("{value:.9e}"),
                        DType::I32 => format!("{}", *value as i64),
                        DType::Bool => format!("{}", *value != 0.0),
                    };
                    plain("constant", &format!("{{value = dense<{literal}> : {out_ty}}} "))
                }
                Op::Iota(dim) => plain("iota", &format!("{{iota_dimension = {dim} : i64}} ")),
                Op::Unary(op) | Op::Binary(op) => plain(op, ""),
                Op::Compare(direction) => plain(
                    "compare",
                    &format!("{{comparison_direction = #stablehlo<comparison_direction {direction}>}} "),
                ),
                Op::Select => plain("select", ""),
                Op::Convert => plain("convert", ""),
                Op::Reshape => plain("reshape", ""),
                Op::Transpose(permutation) => plain("transpose", &format!("{{permutation = {}}} ", array(permutation))),
                Op::Broadcast(dims) => {
                    plain("broadcast_in_dim", &format!("{{broadcast_dimensions = {}}} ", array(dims)))
                }
                Op::Reverse(dim) => plain("reverse", &format!("{{dimensions = {}}} ", array(&[*dim]))),
                Op::Reduce(op, dims) => {
                    let start = match (*op, node.dtype) {
                        ("add", _) => "0.0",
                        (_, DType::F32) => "0xFF800000",
                        (_, DType::Bf16) => "0xFF80",
                        other => panic!("no reduction start for {other:?}"),
                    };
                    writeln!(
                        text,
                        "  {out}_start = \"stablehlo.constant\"() {{value = dense<{start}> : {scalar}}} : () -> {scalar}\n  \
                         {out} = \"stablehlo.reduce\"({}, {out}_start) ({{\n    ^bb0(%x: {scalar}, %y: {scalar}):\n      \
                         %z = \"stablehlo.{op}\"(%x, %y) : ({scalar}, {scalar}) -> {scalar}\n      \
                         \"stablehlo.return\"(%z) : ({scalar}) -> ()\n  }}) {{dimensions = {}}} : ({}, {scalar}) -> {out_ty}",
                        args[0],
                        array(dims),
                        arg_tys[0]
                    )
                }
                Op::Matmul => {
                    let rank = node.shape.len();
                    let batch = list(&(0..rank - 2).collect::<Vec<_>>());
                    plain(
                        "dot_general",
                        &format!(
                            "{{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [{batch}], \
                             rhs_batching_dimensions = [{batch}], lhs_contracting_dimensions = [{}], \
                             rhs_contracting_dimensions = [{}]>}} ",
                            rank - 1,
                            rank - 2
                        ),
                    )
                }
                Op::Take | Op::ScatterAdd => {
                    // Both address whole rows by a column of row numbers.
                    let indices = node.args[if matches!(node.op, Op::Take) { 1 } else { 0 }];
                    let n = self.nodes[indices.0].shape[0];
                    let column = tensor(&[n, 1], DType::I32);
                    writeln!(
                        text,
                        "  {out}_rows = \"stablehlo.reshape\"({}) : ({}) -> {column}",
                        name(indices),
                        ty(indices)
                    )
                    .unwrap();
                    if matches!(node.op, Op::Take) {
                        writeln!(
                            text,
                            "  {out} = \"stablehlo.gather\"({}, {out}_rows) {{dimension_numbers = #stablehlo.gather<\
                             offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, \
                             indices_are_sorted = false, slice_sizes = {}}} : ({}, {column}) -> {out_ty}",
                            args[0],
                            array(&[1, node.shape[1]]),
                            arg_tys[0]
                        )
                    } else {
                        writeln!(
                            text,
                            "  {out}_zero = \"stablehlo.constant\"() {{value = dense<0.0> : {out_ty}}} : () -> {out_ty}\n  \
                             {out} = \"stablehlo.scatter\"({out}_zero, {out}_rows, {}) ({{\n    ^bb0(%x: {scalar}, %y: {scalar}):\n      \
                             %z = \"stablehlo.add\"(%x, %y) : ({scalar}, {scalar}) -> {scalar}\n      \
                             \"stablehlo.return\"(%z) : ({scalar}) -> ()\n  }}) {{indices_are_sorted = false, unique_indices = false, \
                             scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], \
                             scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}} : ({out_ty}, {column}, {}) -> {out_ty}",
                            args[1],
                            arg_tys[1]
                        )
                    }
                }
            }
            .unwrap();
        }
        let returned: Vec<String> = outputs.iter().map(|&v| name(v)).collect();
        writeln!(
            text,
            "  \"func.return\"({}) : ({}) -> ()\n}}",
            returned.join(", "),
            results.join(", ")
        )
        .unwrap();
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xla::pjrt::Client;

    /// Runs with `PJRT_PLUGIN=/path/to/pjrt_c_api_cpu_plugin.so`.
    pub(crate) fn client() -> Option<Client> {
        let Ok(plugin) = std::env::var("PJRT_PLUGIN") else {
            eprintln!("PJRT_PLUGIN is not set: test skipped");
            return None;
        };
        Some(Client::load(&plugin).unwrap())
    }

    /// One function through every differentiable operation; its gradients
    /// must match central differences of the compiled function itself.
    #[test]
    fn gradients_match_finite_differences() {
        let Some(client) = client() else { return };
        let mut g = Graph::new();
        let a = g.input(DType::F32, &[2, 3, 4]);
        let b = g.input(DType::F32, &[2, 4, 3]);
        let table = g.input(DType::F32, &[5, 3]);
        let rows = g.input(DType::I32, &[4]);

        let product = g.matmul(a, b); // [2, 3, 3]
        let picked = g.take(table, rows); // [4, 3], row 1 twice
        let picked = g.swap(picked); // [3, 4]
        let mixed = g.mul(a, picked); // broadcast over the batch
        let reversed = g.reverse(mixed, 2);
        let gate = g.logistic(reversed);
        let shift = g.max_last(product);
        let centered = g.sub(product, shift);
        let weights = g.exp(centered);
        let norm = g.sum_last(weights);
        let softmax = g.div(weights, norm);
        let squares = g.mul(gate, gate);
        let mean = g.sum(squares, &[2]); // [2, 3]
        let eps = g.splat(0.5, DType::F32, &[]);
        let shifted = g.add(mean, eps);
        let inverse = g.rsqrt(shifted);
        let root = g.sqrt(shifted);
        let logs = g.log(shifted);
        let terms = g.add(inverse, root);
        let terms = g.sub(terms, logs); // [2, 3]
        let terms = g.reshape(terms, &[2, 3, 1]);
        // Compiled as a side output only: finite differences of a function
        // rounded to BF16 are noise of about one BF16 step over the step size.
        let narrow = g.convert(softmax, DType::Bf16);
        let wide = g.convert(narrow, DType::F32);
        let zero = g.splat(0.0, DType::F32, &[]);
        let positive = g.compare("GT", a, zero);
        let chosen = g.select(positive, a, gate); // [2, 3, 4]
        let chosen = g.sum(chosen, &[2]);
        let chosen = g.reshape(chosen, &[2, 3, 1]);
        let all = g.mul(softmax, terms);
        let all = g.sub(all, chosen);
        let all = g.neg(all);
        let loss = g.total(all);
        let grads = g.grad(loss, &[a, b, table]);

        let run = client
            .compile(&g.emit(&[loss, grads[0], grads[1], grads[2], wide]))
            .unwrap();
        let mut seed = 1u32;
        let mut values = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
                })
                .collect()
        };
        let mut data = [values(24), values(24), values(15)];
        let dims: [&[usize]; 3] = [&[2, 3, 4], &[2, 4, 3], &[5, 3]];
        let rows = client.buffer(&[1i32, 4, 1, 0], &[4], 0).unwrap();
        let outputs_of = |data: &[Vec<f32>; 3]| {
            let buffers: Vec<_> = data
                .iter()
                .zip(dims)
                .map(|(d, s)| client.buffer(d, s, 0).unwrap())
                .collect();
            run.run(&[&buffers[0], &buffers[1], &buffers[2], &rows])
                .unwrap()
        };
        let outputs = outputs_of(&data);
        for which in 0..3 {
            let analytic = outputs[which + 1].to_vec::<f32>().unwrap();
            for index in (0..analytic.len()).step_by(3) {
                let original = data[which][index];
                let mut at = |value: f32| {
                    data[which][index] = value;
                    outputs_of(&data)[0].to_vec::<f32>().unwrap()[0]
                };
                let numeric = (at(original + 1e-2) - at(original - 1e-2)) / 2e-2;
                data[which][index] = original;
                assert!(
                    (numeric - analytic[index]).abs() < 0.05 + 0.05 * numeric.abs(),
                    "input {which} element {index}: finite difference {numeric}, gradient {}",
                    analytic[index]
                );
            }
        }
    }
}
