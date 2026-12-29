#[cfg(feature = "cuda")]
fn main() {
    rusting_brain::gpu_transformer::verify_fp8_products().unwrap();
}
#[cfg(not(feature = "cuda"))]
fn main() {
    panic!("CUDA required");
}
