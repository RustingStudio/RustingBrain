//! XLA backend: programs are built as StableHLO text ([`hlo`]) and run through
//! a PJRT device plugin ([`pjrt`]), which is how a TPU is reached. The same
//! code runs on the CPU plugin, where the tests check it against the host math.

pub mod hlo;
pub mod lm;
pub mod pjrt;
#[allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code, clippy::all)]
#[rustfmt::skip]
mod pjrt_sys;
