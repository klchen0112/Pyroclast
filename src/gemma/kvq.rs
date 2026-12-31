// How much room keys and values take in the layers that see the whole chat (--kv). The other layers keep 1024 tokens or so and stay f16.
// The codes are those of Muse (kernels/kvq.h, src/muse/kvq.rs), but a head has 512 numbers here, turned by a Hadamard matrix of that size: queries,
// divided by 512, keys and values before they are rounded, and once more what comes out of the sum over the values.
use crate::run::Kv;
/// Bytes of the keys, and of the values, of one position in one layer.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Form { pub k: usize, pub v: usize }
/// Bits of an element of the keys, and of the values.
pub fn bits(kv: Kv) -> (usize, usize) { match kv { Kv::Int8 => (8, 8), Kv::K6v4 => (6, 4), Kv::Q4 | Kv::Nvfp4 => (4, 4), Kv::F16 => (16, 16) } }
impl Form {
    /// `n`: numbers in the keys of one position, and in the values. 32 of them share a scale of 2 bytes.
    pub fn of(kv: Kv, n: usize) -> Result<Form, String> {
        let size = |b: usize| n * b / 8 + n / 32 * 2;
        match (kv, bits(kv)) {
            (Kv::F16, _) => Ok(Form { k: n * 2, v: n * 2 }),
            (Kv::Nvfp4, _) => Err("--kv nvfp4 is for Qwen4; Gemma has int8, k6v4 and q4_0".into()),
            (_, (k, v)) => Ok(Form { k: size(k), v: size(v) }),
        }
    }
    pub fn both(&self) -> usize { self.k + self.v }
}
/// Which of the kernels for the layers far go with it: their names' last part.
pub const NAMES: [&str; 4] = ["", "_i8", "_k6", "_q4"];
pub fn which(kv: Kv) -> usize { match kv { Kv::F16 | Kv::Nvfp4 => 0, Kv::Int8 => 1, Kv::K6v4 => 2, Kv::Q4 => 3 } }

#[test] fn sizes() {
    let both = |kv| Form::of(kv, 2048).unwrap().both();
    assert_eq!((both(Kv::F16), both(Kv::Int8), both(Kv::K6v4), both(Kv::Q4)), (8192, 4352, 2816, 2304));
    assert!(Form::of(Kv::Nvfp4, 2048).is_err());
}
