// The weights of Gemma 4 31B, all in VRAM. Every matrix may have another format: they lie as in src/muse/mixed.rs, and the kernels are those of
// kernels/mix.h. The output matrix is the table of words too and is there once.
use super::super::{far, turns, FAR, NEAR, VOCAB, WINDOW};
use crate::gguf::{Gguf, Value};
use crate::hip::Ptr;
use crate::muse::mixed;
use crate::muse::model::{run_jobs, Loader, Mat};

pub const H: usize = 5376;
pub const LAYERS: usize = 60;
pub const HEADS: usize = 32;
/// Heads of keys and values in the layers near, and far.
pub const KV: [usize; 2] = [16, 4];
pub const MIDDLE: usize = 21504;
/// Numbers in the queries, and in the keys or the values, of a layer.
pub const fn sizes(far: bool) -> (usize, usize) { if far { (HEADS * FAR, KV[1] * FAR) } else { (HEADS * NEAR, KV[0] * NEAR) } }
pub const fn qkv(far: bool) -> usize { let (q, k) = sizes(far); q + 2 * k }

pub struct Block { pub norm: Ptr, pub q_norm: Ptr, pub k_norm: Ptr, pub post: Ptr, pub ffn_norm: Ptr, pub ffn_post: Ptr, pub qkv: [Mat; 3], pub out: Mat, pub pair: [Mat; 2], pub down: Mat, /// what the stream is multiplied by at the layer's end
    pub scale: f32 }
pub struct Model { pub blocks: Vec<Block>, pub norm: Ptr, pub head: Mat, pub turns: Vec<f64>, pub ctx: usize, pub vram: usize, /// VRAM in one piece with the first weights, and its size: a picture is read there
    pub desk: (Ptr, usize) }
unsafe impl Send for Model {}

/// The matrices of a layer: name, inputs, rows. The layers far have none for the values: that of the keys serves for both.
fn matrices(i: usize) -> [(String, usize, usize); 7] {
    let (q, k) = sizes(far(i));
    [("attn_q", H, q), ("attn_k", H, k), ("attn_v", H, k), ("attn_output", q, H), ("ffn_gate", H, MIDDLE), ("ffn_up", H, MIDDLE), ("ffn_down", MIDDLE, H)].map(|(n, k, r)| (format!("blk.{i}.{n}.weight"), k, r))
}
/// Whether the values come from the matrix of the keys.
fn shared(g: &Gguf, name: &str) -> bool { name.ends_with("attn_v.weight") && !g.tensors.contains_key(name) }
impl Model {
    /// Whether this is Gemma 4 31B, by the numbers in the header.
    pub fn known(g: &Gguf) -> bool { g.int("gemma4.embedding_length") == Some(H as i64) && g.int("gemma4.block_count") == Some(LAYERS as i64) }
    /// Whether the file can run: from the header alone.
    pub fn fits(g: &Gguf) -> Result<(), String> {
        for (k, want) in [("block_count", LAYERS), ("embedding_length", H), ("feed_forward_length", MIDDLE), ("attention.head_count", HEADS), ("attention.key_length", FAR), ("attention.value_length", FAR), ("attention.key_length_swa", NEAR), ("attention.value_length_swa", NEAR), ("attention.sliding_window", WINDOW)] {
            let found = g.int(&format!("gemma4.{k}"));
            if found != Some(want as i64) { return Err(format!("this Gemma has {k} = {found:?}; the 31B has {want}")); }
        }
        let list = |k: &str| match g.meta.get(&format!("gemma4.attention.{k}")) { Some(Value::Ints(v)) => v.clone(), _ => vec![] };
        if list("sliding_window_pattern").iter().map(|&x| x == 0).ne((0..LAYERS).map(far)) || list("head_count_kv").iter().map(|&x| x as usize).ne((0..LAYERS).map(|i| KV[far(i) as usize])) { return Err("the order of this model's layers is not supported".into()); }
        if ["attention.shared_kv_layers", "embedding_length_per_layer_input", "expert_count"].iter().any(|k| g.int(&format!("gemma4.{k}")).unwrap_or(0) != 0) { return Err("this is another kind of Gemma 4 than the 31B".into()); }
        if !matches!(g.meta.get("gemma4.final_logit_softcapping"), Some(Value::Float(x)) if *x == 30.0) { return Err("this model bends its scores in an unknown way".into()); }
        if g.tensors.contains_key("output.weight") { return Err("this model has an output matrix of its own, which is not supported".into()); }
        for (name, k, rows) in (0..LAYERS).flat_map(matrices).filter(|m| !shared(g, &m.0)).chain([("token_embd.weight".to_string(), H, VOCAB)]) {
            let t = g.tensor(&name)?;
            if !mixed::ALL.contains(&t.ty) { return Err(format!("{name}: numbers of type {} are not supported here", t.ty)); }
            if t.dims[0] != k || t.count() != k * rows { return Err(format!("{name}: expected {k} x {rows}, found {:?}", t.dims)); }
        }
        turns(g, "gemma4").map(|_| ())
    }
    pub fn load(g: &Gguf, threads: usize) -> Result<Model, String> {
        Model::fits(g)?;
        let mut l = Loader::new(g);
        let room = super::super::eyes::Eyes::most(crate::picture::GEMMA_TOKENS.load(std::sync::atomic::Ordering::Relaxed));
        let desk = (l.lend(room)?, room);
        let mut blocks = vec![];
        for i in 0..LAYERS {
            let n = |x: &str| format!("blk.{i}.{x}.weight");
            let mut mats = vec![];
            for (name, k, rows) in matrices(i) { mats.push(if shared(g, &name) { mats[1] } else { l.mix(&[(name, rows)], k)? }); }
            let d = if far(i) { FAR } else { NEAR };
            blocks.push(Block {
                norm: l.floats(&n("attn_norm"), H)?, q_norm: l.floats(&n("attn_q_norm"), d)?, k_norm: l.floats(&n("attn_k_norm"), d)?,
                post: l.floats(&n("post_attention_norm"), H)?, ffn_norm: l.floats(&n("ffn_norm"), H)?, ffn_post: l.floats(&n("post_ffw_norm"), H)?,
                qkv: [mats[0], mats[1], mats[2]], out: mats[3], pair: [mats[4], mats[5]], down: mats[6],
                scale: if g.tensors.contains_key(&n("layer_output_scale")) { g.floats(&n("layer_output_scale"))?[0] } else { 1.0 },
            });
        }
        let (norm, head) = (l.floats("output_norm.weight", H)?, l.mix(&[("token_embd.weight".to_string(), VOCAB)], H)?);
        run_jobs(g, std::mem::take(&mut l.jobs), threads)?;
        Ok(Model { blocks, norm, head, turns: turns(g, "gemma4")?, ctx: g.int("gemma4.context_length").unwrap_or(VOCAB as i64) as usize, vram: l.vram, desk })
    }
}
