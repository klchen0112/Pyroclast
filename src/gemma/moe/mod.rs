// Gemma 4 26B-A4B: 128 experts in every layer, of which a token takes 8. It runs on the engine of NemoChonk and Qwen4 (src/engine.rs); the
// experts on the processor are the files of src/qwen4 for any format, compiled once more with the sizes in sizes.rs.
#![allow(dead_code)]
#[path = "../../qwen4/any.rs"] pub mod any;
#[path = "../../qwen4/avx2.rs"] mod avx2;
#[path = "../../qwen4/avx512.rs"] mod avx512;
#[path = "../../qwen4/experts.rs"] pub mod experts;
#[path = "../../qwen4/kq.rs"] pub mod kq;
#[path = "../../qwen4/maths.rs"] pub mod maths;
pub mod model;
pub mod sizes;
// formats that no file of this model has
use crate::qwen4::{iq, nv};
pub(crate) use super::eyes;
pub mod engine {
    include!("../../engine.rs");
    include!("graph.rs");
}
