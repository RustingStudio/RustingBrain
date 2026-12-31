"""Train the dense or fixed-depth Spark fixture exported by the frameworks Rust binary."""

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("backend", choices=["torch", "tf"])
parser.add_argument("fixture", type=Path)
options = parser.add_mutually_exclusive_group()
options.add_argument(
    "--max-autotune", action="store_true", help="PyTorch Inductor with max-autotune"
)
options.add_argument("--compile", action="store_true", help="torch.compile or TF XLA")
args = parser.parse_args()
pytorch = args.backend == "torch"
if args.max_autotune and not pytorch:
    parser.error("--max-autotune requires torch")
if pytorch:
    import torch
    import torch.nn.functional as F

    assert torch.cuda.is_available()
    print(torch.__version__, torch.cuda.get_device_name())

    def tensor(x):
        return torch.as_tensor(x, device="cuda")

    def parameter(x):
        return torch.nn.Parameter(tensor(x))

    def transpose(x, *dims):
        return x.permute(*dims)

    def cat(xs, axis=-1):
        return torch.cat(xs, dim=axis)

    def repeat(x, n):
        return x.repeat_interleave(n, dim=0)

    def linear(x, w):
        return F.linear(x.bfloat16(), w.bfloat16()).float()

    def solve(a, b):
        return torch.linalg.solve_triangular(a, b, upper=False)

    def pad(x):
        return F.pad(x, (0, 0, 3, 0))

    def gather(w, ids):
        return w[ids]

    def attend(q, k, v):
        return F.scaled_dot_product_attention(
            q[None].bfloat16(), k[None].bfloat16(), v[None].bfloat16(), is_causal=True
        )[0].float()

    floor_gate = lambda x: torch.clamp_min(x, 1e-6)
    exp, sigmoid, sign, sqrt = torch.exp, torch.sigmoid, torch.sign, torch.sqrt
    silu, softplus = F.silu, F.softplus
    reshape, mean, total, cumsum = torch.reshape, torch.mean, torch.sum, torch.cumsum
    sync = torch.cuda.synchronize
else:
    import tensorflow as tf

    assert tf.config.list_physical_devices("GPU")
    print(tf.__version__, tf.config.list_physical_devices("GPU"))
    tensor, parameter = tf.constant, tf.Variable

    def transpose(x, *dims):
        return tf.transpose(x, dims)

    def cat(xs, axis=-1):
        return tf.concat(xs, axis)

    def repeat(x, n):
        return tf.repeat(x, n, axis=0)

    def linear(x, w):
        return tf.cast(
            tf.matmul(
                tf.cast(x, tf.bfloat16), tf.cast(w, tf.bfloat16), transpose_b=True
            ),
            tf.float32,
        )

    solve = tf.linalg.triangular_solve

    def pad(x):
        return tf.pad(x, [[3, 0], [0, 0]])

    gather = tf.gather

    def attend(q, k, v):
        scores = tf.matmul(
            tf.cast(q, tf.bfloat16), tf.cast(k, tf.bfloat16), transpose_b=True
        )
        a = tf.nn.softmax(
            tf.cast(scores, tf.float32) * (int(q.shape[-1]) ** -0.5) + mask
        )
        return tf.cast(tf.cast(a, tf.bfloat16) @ tf.cast(v, tf.bfloat16), tf.float32)

    floor_gate = lambda x: tf.maximum(x, 1e-6)
    exp, sigmoid, sign, sqrt = tf.exp, tf.sigmoid, tf.sign, tf.sqrt
    silu, softplus = tf.nn.silu, tf.nn.softplus
    reshape, mean, total, cumsum = tf.reshape, tf.reduce_mean, tf.reduce_sum, tf.cumsum

    def sync():
        tf.test.experimental.sync_devices()


cfg = json.loads((args.fixture / "config.json").read_text())
D = cfg["d_model"]
N = 512
hybrid = cfg.get("looping") is not None
if hybrid:
    H = cfg["gated_delta"]["n_heads"]
    K = cfg["gated_delta"]["key_dim"]
    V = cfg["gated_delta"]["value_dim"]
    R = cfg["mla"]["rope_dim"]
else:
    R = 64
C = 64
weights = []
with (args.fixture / "weights.bin").open("rb") as f:
    while header := f.read(8):
        r, c = struct.unpack("<II", header)
        weights.append(parameter(np.fromfile(f, "<f4", r * c).reshape(r, c)))
params = sum(int(np.prod(w.shape)) for w in weights)
assert (
    params
    == {256: 10009592, 512: 50021280, 768: 97536768, 1024: 199423328, 1280: 496790600}[
        D
    ]
)
print("params", params, flush=True)
embedding = weights[0]
layers = []
offset = 1
for kind in cfg["mixers"]:
    count = {"GatedDelta": 12, "Mla": 7, "Attention": 4}[kind] + 5
    if len(layers) in cfg["moe_layers"]:
        count += 27  # three routers and nine experts replace one dense SwiGLU
    layers.append(weights[offset : offset + count])
    offset += count
final_norm = weights[offset]
if cfg["mtp"]:
    mtp = weights[offset + 1 : offset + 16]
    offset += 15
fusion = {}
if hybrid:
    routers = weights[offset + 1 : -12]
    fusion = dict(
        zip(
            cfg["ngram_memory"]["fuse_before"],
            [weights[-12:-6], weights[-6:]],
            strict=True,
        )
    )
    assert len(weights) == offset + 1 + 1 + len(cfg["mor"]["shares"]) + 12
else:
    assert len(weights) == offset + 1
ids = tensor(((np.arange(N) * 7919 + 17) % cfg["vocab_size"]).astype(np.int64))
mem = parameter(
    ((np.arange(N * 128) * 37 % 101 - 50) / 500).astype("f").reshape(N, 128)
)
rotations = {}
for width in {64, R}:
    theta = np.arange(N)[:, None] / cfg["rope_base"] ** (
        np.arange(width // 2) / (width // 2)
    )
    rotations[width] = (
        tensor(np.cos(theta).astype("f")),
        tensor(np.sin(theta).astype("f")),
    )
mask = tensor(np.triu(np.full((N, N), -1e9, "f"), 1))
eye = tensor(np.eye(C, dtype="f"))
lower = tensor(np.tril(np.ones((C, C), "f")))
strict = lower - eye


def rms(x, w):
    return x * (1 / sqrt(mean(x * x, -1, True) + 1e-6)) * w


def heads(x, n):
    return transpose(reshape(x, (N, n, -1)), 1, 0, 2)


def merge(x):
    return reshape(transpose(x, 1, 0, 2), (N, -1))


def rope(x):
    width = int(x.shape[-1])
    cos, sin = rotations[width]
    a, b = x[..., : width // 2], x[..., width // 2 :]
    return cat([a * cos - b * sin, b * cos + a * sin])


def attention(x, w):
    q, k, v, o = w
    n = cfg["n_heads"]
    kv = cfg["n_kv_heads"]
    q = rope(heads(linear(x, q), n))
    k = repeat(rope(heads(linear(x, k), kv)), n // kv)
    v = repeat(heads(linear(x, v), kv), n // kv)
    return linear(merge(attend(q, k, v)), o)


def mla(x, w):
    q, down, kr, norm, ku, vu, o = w
    latent = rms(linear(x, down), norm)
    q = heads(linear(x, q), H)
    q = cat([q[..., :R], rope(q[..., R:])])
    k = cat([heads(linear(latent, ku), H), repeat(rope(heads(linear(x, kr), 1)), H)])
    return linear(merge(attend(q, k, heads(linear(latent, vu), H))), o)


def delta(x, w):
    q, k, v, a, bias, scale, b, taps, down, up, norm, o = w
    raw = pad(cat([linear(x, q), linear(x, k), linear(x, v)]))
    y = silu(sum(raw[3 - i : 3 - i + N] * taps[:, i] for i in range(4)))

    def chunks(t):
        return reshape(heads(t, H), (H, N // C, C, -1))

    def unit(t):
        return t / sqrt(total(t * t, -1, True) + 1e-12)

    q = unit(chunks(y[:, : H * K]))
    k = unit(chunks(y[:, H * K : 2 * H * K]))
    v = chunks(y[:, 2 * H * K :])
    beta = chunks(sigmoid(linear(x, b)))
    log_decay = cumsum(chunks(-exp(scale) * softplus(linear(x, a) + bias)), 2)
    decay = exp(log_decay)
    relative = exp((log_decay - transpose(log_decay, 0, 1, 3, 2)) * lower) * lower
    # Solve all independent 64-token chunks together. Only the incoming
    # recurrent state depends on the preceding chunk.
    kt = transpose(k, 0, 1, 3, 2)
    system = eye + strict * relative * ((k * beta) @ kt)
    uv = solve(system, cat([beta * v, beta * decay * k]))
    scores = relative * (q @ kt)
    qd = q * decay
    end = decay[:, :, -1:, :]
    writes = transpose(k * (end / decay), 0, 1, 3, 2)
    state = None
    outputs = []
    for i in range(N // C):
        u = uv[:, i, :, :V]
        if state is not None:
            u = u - uv[:, i, :, V:] @ state
        z = scores[:, i] @ u
        if state is not None:
            z = z + qd[:, i] @ state
        outputs.append(z)
        if i + 1 < N // C:
            update = writes[:, i] @ u
            state = update if state is None else end[:, i] * state + update
    y = merge(rms(cat(outputs, 1), norm))
    return linear(y * sigmoid(linear(linear(x, down), up)), o)


def dense(x, w):
    return linear(silu(linear(x, w[0])) * linear(x, w[1]), w[2])


def experts(x, w, depth):
    logits = linear(x, w[depth])
    if pytorch:
        scores, indices = logits.topk(2)
        probs = scores.softmax(-1)
    else:
        scores, indices = tf.math.top_k(logits, 2)
        probs = tf.nn.softmax(scores)
    y = dense(x, w[-3:])
    for e in range(8):
        if pytorch:
            rows, slots = torch.where(indices == e)
            scale = probs[rows, slots]
        else:
            loc = tf.where(indices == e)
            rows = loc[:, 0]
            scale = tf.gather_nd(probs, loc)
        value = dense(gather(x, rows), w[3 + 3 * e : 6 + 3 * e]) * scale[:, None]
        if pytorch:
            y = y.index_add(0, rows, value)
        else:
            y = tf.tensor_scatter_nd_add(y, rows[:, None], value)
    return y


def block(x, i, depth=0):
    if i in fusion:
        k, kb, v, vb, qn, kn = fusion[i]
        key = linear(mem, k) + kb
        score = total(rms(x, qn) * rms(key, kn), -1, True) * (D**-0.5)
        gate = sigmoid(sign(score) * sqrt(floor_gate(abs(score))))
        x = x + gate * (linear(mem, v) + vb)
    w = layers[i] if i >= 0 else mtp[3:]
    kind = cfg["mixers"][i] if i >= 0 else "Mla"
    mixer = {"GatedDelta": delta, "Mla": mla, "Attention": attention}[kind]
    split = -31 if i in cfg["moe_layers"] else -4
    x = x + mixer(rms(x, w[0]), w[1:split])
    y = rms(x, w[split])
    ff = w[split + 1 :]
    return x + (experts(y, ff, depth) if split == -31 else dense(y, ff))


def ce(x, horizon):
    logits = linear(rms(x, final_norm), embedding)[:-horizon]
    if pytorch:
        return F.cross_entropy(logits, ids[horizon:])
    return tf.reduce_mean(
        tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=ids[horizon:], logits=logits
        )
    )


def loss():
    x = gather(embedding, ids)
    if not hybrid:
        for i in range(len(layers)):
            x = block(x, i)
        return ce(x, 1)
    start = cfg["looping"]["start"]
    end = start + cfg["looping"]["len"]
    for i in range(start):
        x = block(x, i)
    for depth in range(cfg["looping"]["count"]):
        y = x
        for i in range(start, end):
            y = block(y, i, depth)
        if depth == 0 and D != 256:
            x = y
        else:
            x = x + cfg["mor"]["alpha"] * sigmoid(linear(x, routers[depth])) * y
    for i in range(end, len(layers)):
        x = block(x, i)
    result = ce(x, 1)
    if cfg["mtp"]:
        for h in (1, 2):
            shifted = cat([ids[h:], ids[:h] * 0], 0)
            joined = cat([rms(x, mtp[0]), rms(gather(embedding, shifted), mtp[1])])
            x = block(linear(joined, mtp[2]), -1)
            result = result + 0.15 * ce(x, h + 1)
    return result


if pytorch:
    opt = torch.optim.SGD(weights, lr=0.0001, foreach=True)
    objective = loss
    if args.compile or args.max_autotune:
        objective = torch.compile(
            loss, mode="max-autotune" if args.max_autotune else "default"
        )

    def step():
        opt.zero_grad(set_to_none=True)
        if hybrid:
            mem.grad = None
        value = objective()
        value.backward()
        opt.step()
        outputs = (value.detach(), mem.grad[0, 0]) if hybrid else (value.detach(),)
        # Keep independent samples when CUDA graph replay reuses output storage.
        return tuple(v.clone() for v in outputs)
else:

    @tf.function(jit_compile=args.compile, autograph=False)
    def step():
        with tf.GradientTape() as tape:
            value = loss()
        grads = tape.gradient(value, weights + [mem] if hybrid else weights)
        for w, g in zip(weights, grads):
            if g is not None:
                w.assign_sub(0.0001 * g)
        return (value, grads[-1][0, 0]) if hybrid else (value,)


for trial in range(6):
    start_time = time.perf_counter()
    results = [step() for _ in range(5)]
    sync()
    elapsed = time.perf_counter() - start_time
    losses = [float(row[0]) for row in results]
    assert np.isfinite([float(v) for row in results for v in row]).all()
    print(f"trial={trial} positions/s={2560 / elapsed:.2f} losses={losses}", flush=True)
