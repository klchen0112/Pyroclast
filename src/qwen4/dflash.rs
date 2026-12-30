// Qwen4 35B-A3B DFlash2 speculative decoding: loads checkpoints from Hugging Face safetensors
// or GGUF, manages sliding-window KV ring slots, and runs the 5-layer block drafter with
// bilinear path selection on top of kernels/qwen4_dflash.cpp (reusing Qwen4's embed and head).
use crate::gguf::{self, bf16_to_f32, f16_to_f32, f32_to_f16, open_raw, pread, Aligned, Gguf, Value, BF16, F16, F32, Q4_0, Q8_0};
use crate::hip::{self, Event, Kernel, Module, Ptr, Stream};
use crate::json::J;
use crate::mem::{self, Vram};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering::*};
use std::sync::Mutex;
use std::time::Instant;

pub const H: usize = 2048;
pub const WIDE: usize = 4 * H;
pub const MID: usize = 6144;
pub const HEADS: usize = 16;
pub const KV_HEADS: usize = 2;
pub const HD: usize = 128;
pub const LAYERS: usize = 5;
pub const WINDOW: usize = 2048;
pub const RING: usize = WINDOW + 32; // multiple of 16; speculative writes leave WINDOW intact
pub const TAPS: [usize; LAYERS] = [20, 24, 28, 32, 36]; // post-amix block indices (target_layer_ids + 1)
pub const TARGET_LAYER_IDS: [usize; LAYERS] = [19, 23, 27, 31, 35];
pub const MAX_DRAFTS: usize = 5;
pub const TAP_STRIDE: usize = WIDE * 4; // 32768 == SHOWN in qwen4/graph.rs; holds 5 * H * 2 f16 taps
pub const RANK: usize = 256;
pub const TOP_K: usize = 16;
pub const VOCAB: usize = 248320;
pub const LOGITS: usize = 262144;
pub const CONVS: usize = H / 16;
pub const QKV: usize = (HEADS + 2 * KV_HEADS) * HD;
pub const KV_DIM: usize = 2 * KV_HEADS * HD;
pub const SEGS: usize = (VOCAB + 8191) / 8192;
pub const DF_SPLIT: usize = 16;
pub const DEFAULT_DRAFT_VOCAB: usize = 65536;

pub fn draft_vocab() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let raw = std::env::var("PYROCLAST_DFLASH_VOCAB").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(DEFAULT_DRAFT_VOCAB);
        raw.clamp(32768, VOCAB) & !3
    })
}

fn use_q4_weights() -> bool {
    !matches!(std::env::var("PYROCLAST_DFLASH_Q8").ok().as_deref(), Some("1" | "on" | "true"))
}
pub const SLOT_KV_BYTES: usize = LAYERS * 2 * RING * KV_HEADS * HD * 2;
pub const PROMPT_TAP_BYTES: usize = WINDOW * LAYERS * H * 2;
const STAGE: usize = 8 << 20;
const ROPE_THETA_DEFAULT: f64 = 10_000_000.0;

pub fn prompt_tap_bytes() -> usize { PROMPT_TAP_BYTES }

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub sliding_window: usize,
    pub block_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub use_gemma_norm: bool,
    pub rope_is_neox_style: bool,
    pub is_causal: bool,
    pub target_layer_ids: [usize; LAYERS],
    pub mask_token_id: u32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

impl Config {
    pub fn synthetic(is_causal: bool) -> Config {
        Config {
            hidden_size: H,
            intermediate_size: MID,
            num_hidden_layers: LAYERS,
            num_attention_heads: HEADS,
            num_key_value_heads: KV_HEADS,
            head_dim: HD,
            vocab_size: VOCAB,
            sliding_window: WINDOW,
            block_size: 8,
            rms_norm_eps: 1e-6,
            rope_theta: ROPE_THETA_DEFAULT,
            use_gemma_norm: false,
            rope_is_neox_style: true,
            is_causal,
            target_layer_ids: TARGET_LAYER_IDS,
            mask_token_id: 248077,
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: RANK,
            selector_top_k: TOP_K,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let eq = |name: &str, got: usize, want: usize| {
            if got == want { Ok(()) } else { Err(format!("dflash2 config {name} = {got}, expected {want}")) }
        };
        eq("hidden_size", self.hidden_size, H)?;
        eq("intermediate_size", self.intermediate_size, MID)?;
        eq("num_hidden_layers", self.num_hidden_layers, LAYERS)?;
        eq("num_attention_heads", self.num_attention_heads, HEADS)?;
        eq("num_key_value_heads", self.num_key_value_heads, KV_HEADS)?;
        eq("head_dim", self.head_dim, HD)?;
        eq("vocab_size", self.vocab_size, VOCAB)?;
        eq("sliding_window", self.sliding_window, WINDOW)?;
        eq("conv_kernel_size", self.conv_kernel_size, 2)?;
        eq("conv_group_size", self.conv_group_size, 16)?;
        eq("selector_rank", self.selector_rank, RANK)?;
        eq("selector_top_k", self.selector_top_k, TOP_K)?;
        if self.block_size < 2 { return Err(format!("dflash2 block_size = {}, expected >= 2", self.block_size)); }
        if self.use_gemma_norm { return Err("dflash2 use_gemma_norm = true is not supported".into()); }
        if !self.rope_is_neox_style { return Err("dflash2 rope_is_neox_style = false is not supported".into()); }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(format!("dflash2 rms_norm_eps = {} is invalid", self.rms_norm_eps));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(format!("dflash2 rope_theta = {} is invalid", self.rope_theta));
        }
        if self.target_layer_ids != TARGET_LAYER_IDS {
            return Err(format!("dflash2 target_layer_ids = {:?}, expected {:?}", self.target_layer_ids, TARGET_LAYER_IDS));
        }
        if self.mask_token_id as usize >= VOCAB {
            return Err(format!("dflash2 mask_token_id = {} is outside vocab {VOCAB}", self.mask_token_id));
        }
        Ok(())
    }

    fn from_json(text: &str) -> Result<Config, String> {
        let j = J::parse(text)?;
        let archs = j.get("architectures").map(J::arr).unwrap_or(&[]);
        if !archs.iter().any(|a| a.str() == Some("DFlash2DraftModel")) {
            return Err("dflash2 config.json: architectures does not contain DFlash2DraftModel".into());
        }
        let u = |o: &J, k: &str| o.get(k).and_then(J::num).map(|v| v as usize).ok_or_else(|| format!("dflash2 config.json: missing {k}"));
        let df = j.get("dflash_config").ok_or("dflash2 config.json: missing dflash_config")?;
        if df.get("mtp_prefix").is_some_and(|v| *v == J::Bool(true)) || df.get("mtp").is_some_and(|v| *v == J::Bool(true)) || df.get("use_hc").is_some_and(|v| *v == J::Bool(true)) {
            return Err("config.json describes a DMTP (HC/MTP-prefix) checkpoint, not DFlash2".into());
        }
        let tids_v: Vec<usize> = df.get("target_layer_ids").map(J::arr).unwrap_or(&[]).iter().filter_map(|x| x.num().map(|v| v as usize)).collect();
        let target_layer_ids: [usize; LAYERS] = tids_v.try_into().map_err(|v: Vec<usize>| format!("dflash2 config.json: expected {LAYERS} target_layer_ids, found {v:?}"))?;
        let is_causal = j.get("is_causal").map(|v| *v == J::Bool(true)).unwrap_or(true);
        let use_gemma_norm = j.get("use_gemma_norm").map(|v| *v == J::Bool(true)).unwrap_or(false);
        let rope_is_neox_style = j.get("rope_is_neox_style").map(|v| *v == J::Bool(true)).unwrap_or(true);
        let cfg = Config {
            hidden_size: u(&j, "hidden_size")?,
            intermediate_size: u(&j, "intermediate_size")?,
            num_hidden_layers: u(&j, "num_hidden_layers")?,
            num_attention_heads: u(&j, "num_attention_heads")?,
            num_key_value_heads: u(&j, "num_key_value_heads")?,
            head_dim: u(&j, "head_dim")?,
            vocab_size: u(&j, "vocab_size")?,
            sliding_window: u(&j, "sliding_window")?,
            block_size: j.get("block_size").and_then(J::num).map(|v| v as usize).unwrap_or(8),
            rms_norm_eps: j.get("rms_norm_eps").and_then(J::num).unwrap_or(1e-6) as f32,
            rope_theta: j.get("rope_theta").and_then(J::num).unwrap_or(ROPE_THETA_DEFAULT),
            use_gemma_norm,
            rope_is_neox_style,
            is_causal,
            target_layer_ids,
            mask_token_id: u(df, "mask_token_id")? as u32,
            conv_kernel_size: u(df, "conv_kernel_size")?,
            conv_group_size: u(df, "conv_group_size")?,
            selector_rank: u(df, "selector_rank")?,
            selector_top_k: u(df, "selector_top_k")?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn from_gguf(g: &Gguf) -> Result<Config, String> {
        match g.meta.get("general.architecture") {
            Some(Value::Str(s)) if s == b"dflash" => {}
            a => return Err(format!("not a DFlash GGUF file: {a:?}")),
        }
        let req = |k: &str| g.int(&format!("dflash.{k}")).map(|v| v as usize).ok_or_else(|| format!("dflash GGUF: missing dflash.{k}"));
        let tids: Vec<usize> = match g.meta.get("dflash.target_layers") {
            Some(Value::Ints(v)) => v.iter().map(|&x| x as usize).collect(),
            _ => return Err("dflash GGUF: missing dflash.target_layers".into()),
        };
        let target_layer_ids: [usize; LAYERS] = tids.try_into().map_err(|v: Vec<usize>| format!("dflash GGUF: expected {LAYERS} target_layers, found {v:?}"))?;
        let target_layer_ids = if target_layer_ids == TAPS { TARGET_LAYER_IDS } else { target_layer_ids };
        let eps = match g.meta.get("dflash.attention.layer_norm_rms_epsilon") {
            Some(Value::Float(f)) => *f as f32,
            _ => 1e-6,
        };
        let rope_theta = match g.meta.get("dflash.rope.freq_base") {
            Some(Value::Float(f)) => *f,
            _ => ROPE_THETA_DEFAULT,
        };
        let is_causal = g.int("dflash.is_causal").map(|v| v != 0).unwrap_or(true);
        let mask_token_id = g.int("tokenizer.ggml.mask_token_id").filter(|&m| m >= 0).ok_or("dflash GGUF: missing tokenizer.ggml.mask_token_id")? as u32;
        let cfg = Config {
            hidden_size: req("embedding_length")?,
            intermediate_size: req("feed_forward_length")?,
            num_hidden_layers: req("block_count")?,
            num_attention_heads: req("attention.head_count")?,
            num_key_value_heads: req("attention.head_count_kv")?,
            head_dim: req("attention.key_length")?,
            vocab_size: VOCAB,
            sliding_window: req("attention.sliding_window")?,
            block_size: req("block_size")?,
            rms_norm_eps: eps,
            rope_theta,
            use_gemma_norm: false,
            rope_is_neox_style: true,
            is_causal,
            target_layer_ids,
            mask_token_id,
            conv_kernel_size: req("conv_kernel_size")?,
            conv_group_size: req("conv_group_size")?,
            selector_rank: req("selector_rank")?,
            selector_top_k: req("selector_top_k")?,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

// ---------------------------------------------------------------- internal weight source seam
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dtype { Bf16, F16, F32, Q4_0, Q8_0 }

impl Dtype {
    fn from_safetensors(s: &str) -> Result<Dtype, String> {
        match s {
            "BF16" => Ok(Dtype::Bf16),
            "F16" => Ok(Dtype::F16),
            "F32" => Ok(Dtype::F32),
            other => Err(format!("dflash2 safetensors: unsupported dtype {other}")),
        }
    }
    fn from_gguf(ty: u32) -> Result<Dtype, String> {
        match ty {
            BF16 => Ok(Dtype::Bf16),
            F16 => Ok(Dtype::F16),
            F32 => Ok(Dtype::F32),
            Q4_0 => Ok(Dtype::Q4_0),
            Q8_0 => Ok(Dtype::Q8_0),
            other => Err(format!("dflash2 GGUF: unsupported tensor type {other}")),
        }
    }
    fn bytes_of(self, n: usize) -> usize {
        match self {
            Dtype::Bf16 | Dtype::F16 => n * 2,
            Dtype::F32 => n * 4,
            Dtype::Q4_0 => n / 32 * 18,
            Dtype::Q8_0 => n / 32 * 34,
        }
    }
}

#[derive(Clone, Debug)]
struct Info { dtype: Dtype, dims: Vec<usize> }
impl Info { fn count(&self) -> usize { self.dims.iter().product() } }

trait WeightSource: Sync {
    fn info(&self, name: &str) -> Result<Info, String>;
    fn read_bytes(&self, name: &str, elem_off: usize, elem_count: usize, buf: &mut Aligned) -> Result<Vec<u8>, String>;
    fn read_f32(&self, name: &str, elem_off: usize, elem_count: usize, buf: &mut Aligned) -> Result<Vec<f32>, String> {
        let info = self.info(name)?;
        let raw = self.read_bytes(name, elem_off, elem_count, buf)?;
        Ok(decode_to_f32(info.dtype, &raw, elem_count))
    }
}

fn decode_to_f32(dtype: Dtype, raw: &[u8], count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    match dtype {
        Dtype::Bf16 => { for c in raw.chunks_exact(2) { out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))); } }
        Dtype::F16 => { for c in raw.chunks_exact(2) { out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]]))); } }
        Dtype::F32 => { for c in raw.chunks_exact(4) { out.push(f32::from_le_bytes(c.try_into().unwrap())); } }
        Dtype::Q4_0 => {
            for b in raw.chunks_exact(18) {
                let s = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                for i in 0..32 { out.push(((b[2 + i % 16] >> (i / 16 * 4) & 15) as i32 - 8) as f32 * s); }
            }
        }
        Dtype::Q8_0 => {
            for b in raw.chunks_exact(34) {
                let s = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                for i in 0..32 { out.push(b[2 + i] as i8 as f32 * s); }
            }
        }
    }
    out
}

struct StTensor { dtype: Dtype, dims: Vec<usize>, off: u64, len: usize }

struct SafetensorsSource { file: File, tensors: HashMap<String, StTensor> }
impl SafetensorsSource {
    fn open(path: &Path) -> Result<SafetensorsSource, String> {
        let f = open_raw(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let size = f.metadata().map_err(|e| e.to_string())?.len();
        let mut buf = Aligned::new();
        buf.reserve(4096);
        let n = pread(&f, &mut buf.slice()[..4096], 0).map_err(|e| format!("{}: {e}", path.display()))?;
        if n < 8 { return Err(format!("{}: truncated safetensors header", path.display())); }
        let hdr_len = u64::from_le_bytes(buf.slice()[..8].try_into().unwrap()) as usize;
        if hdr_len > 64 << 20 || 8u64 + hdr_len as u64 > size {
            return Err(format!("{}: invalid safetensors header length {hdr_len}", path.display()));
        }
        let need = (8 + hdr_len).next_multiple_of(4096);
        buf.reserve(need);
        let mut got = 0;
        while got < 8 + hdr_len {
            let r = pread(&f, &mut buf.slice()[got..need], got as u64).map_err(|e| format!("{}: {e}", path.display()))?;
            if r == 0 { return Err(format!("{}: truncated safetensors header", path.display())); }
            got += r;
        }
        let text = std::str::from_utf8(&buf.slice()[8..8 + hdr_len]).map_err(|e| format!("{}: bad utf-8 header: {e}", path.display()))?;
        let j = J::parse(text)?;
        let J::Obj(entries) = j else { return Err("safetensors header is not a JSON object".into()) };
        let base = 8u64 + hdr_len as u64;
        let mut tensors = HashMap::new();
        for (name, val) in entries {
            if name == "__metadata__" { continue; }
            let dt = Dtype::from_safetensors(val.get("dtype").and_then(J::str).ok_or_else(|| format!("safetensors {name}: missing dtype"))?)?;
            let dims: Vec<usize> = val.get("shape").map(J::arr).unwrap_or(&[]).iter().filter_map(|x| x.num().map(|v| v as usize)).collect();
            let offs = val.get("data_offsets").map(J::arr).unwrap_or(&[]);
            if offs.len() != 2 { return Err(format!("safetensors {name}: bad data_offsets")); }
            let (s0, s1) = (offs[0].num().unwrap() as u64, offs[1].num().unwrap() as u64);
            let len = (s1 - s0) as usize;
            let count: usize = dims.iter().product();
            if len != dt.bytes_of(count) || base + s1 > size {
                return Err(format!("safetensors {name}: size mismatch ({len} bytes, expected {}, end {}, file {size})", dt.bytes_of(count), base + s1));
            }
            tensors.insert(name, StTensor { dtype: dt, dims, off: base + s0, len });
        }
        Ok(SafetensorsSource { file: f, tensors })
    }
}

impl WeightSource for SafetensorsSource {
    fn info(&self, name: &str) -> Result<Info, String> {
        let t = self.tensors.get(name).ok_or_else(|| format!("dflash2 safetensors: missing tensor {name}"))?;
        Ok(Info { dtype: t.dtype, dims: t.dims.clone() })
    }
    fn read_bytes(&self, name: &str, elem_off: usize, elem_count: usize, buf: &mut Aligned) -> Result<Vec<u8>, String> {
        let t = self.tensors.get(name).ok_or_else(|| format!("dflash2 safetensors: missing tensor {name}"))?;
        let byte_off = t.dtype.bytes_of(elem_off);
        let byte_len = t.dtype.bytes_of(elem_count);
        if byte_off + byte_len > t.len { return Err(format!("dflash2 safetensors: out-of-bounds read on {name}")); }
        let abs = t.off + byte_off as u64;
        let aligned = abs & !4095;
        let skip = (abs - aligned) as usize;
        let want = (skip + byte_len).next_multiple_of(4096);
        buf.reserve(want);
        let mut got = 0;
        while got < skip + byte_len {
            let r = pread(&self.file, &mut buf.slice()[got..want], aligned + got as u64).map_err(|e| format!("reading {name}: {e}"))?;
            if r == 0 { return Err(format!("reading {name}: unexpected EOF")); }
            got += r;
        }
        Ok(buf.slice()[skip..skip + byte_len].to_vec())
    }
}

fn gguf_name(name: &str) -> String {
    match name {
        "fc.weight" => "fc.weight".into(),
        "hidden_norm.weight" => "enc.output_norm.weight".into(),
        "norm.weight" => "output_norm.weight".into(),
        "candidate_selector.hidden_projection.weight" => "selector_hidden.weight".into(),
        "candidate_selector.predecessor_codebook" => "selector_predecessor.weight".into(),
        "candidate_selector.successor_codebook" => "selector_successor.weight".into(),
        _ => {
            if let Some(rest) = name.strip_prefix("layers.") {
                if let Some((i, tail)) = rest.split_once('.') {
                    let mapped = match tail {
                        "input_layernorm.weight" => "attn_norm.weight",
                        "post_attention_layernorm.weight" => "ffn_norm.weight",
                        "attention_conv.base_kernel" => "attn_conv_base",
                        "attention_conv.kernel_projection.weight" => "attn_conv_proj.weight",
                        "mlp_conv.base_kernel" => "ffn_conv_base",
                        "mlp_conv.kernel_projection.weight" => "ffn_conv_proj.weight",
                        "self_attn.q_proj.weight" => "attn_q.weight",
                        "self_attn.k_proj.weight" => "attn_k.weight",
                        "self_attn.v_proj.weight" => "attn_v.weight",
                        "self_attn.o_proj.weight" => "attn_output.weight",
                        "self_attn.q_norm.weight" => "attn_q_norm.weight",
                        "self_attn.k_norm.weight" => "attn_k_norm.weight",
                        "mlp.gate_proj.weight" => "ffn_gate.weight",
                        "mlp.up_proj.weight" => "ffn_up.weight",
                        "mlp.down_proj.weight" => "ffn_down.weight",
                        _ => tail,
                    };
                    return format!("blk.{i}.{mapped}");
                }
            }
            name.to_string()
        }
    }
}

struct GgufSource { g: Gguf }
impl WeightSource for GgufSource {
    fn info(&self, name: &str) -> Result<Info, String> {
        let t = self.g.tensor(&gguf_name(name))?;
        let mut dims = t.dims.clone();
        dims.reverse();
        Ok(Info { dtype: Dtype::from_gguf(t.ty)?, dims })
    }
    fn read_bytes(&self, name: &str, elem_off: usize, elem_count: usize, buf: &mut Aligned) -> Result<Vec<u8>, String> {
        let t = self.g.tensor(&gguf_name(name))?;
        Ok(self.g.read(t, elem_off, elem_count, buf)?.to_vec())
    }
}

struct MemSource { map: HashMap<String, (Dtype, Vec<usize>, Vec<u8>)> }
impl WeightSource for MemSource {
    fn info(&self, name: &str) -> Result<Info, String> {
        let (dt, dims, _) = self.map.get(name).ok_or_else(|| format!("missing synthetic tensor {name}"))?;
        Ok(Info { dtype: *dt, dims: dims.clone() })
    }
    fn read_bytes(&self, name: &str, elem_off: usize, elem_count: usize, _: &mut Aligned) -> Result<Vec<u8>, String> {
        let (dt, _, data) = self.map.get(name).ok_or_else(|| format!("missing synthetic tensor {name}"))?;
        let (a, b) = (dt.bytes_of(elem_off), dt.bytes_of(elem_count));
        Ok(data[a..a + b].to_vec())
    }
}

// ---------------------------------------------------------------- public Source
#[derive(Clone, Debug)]
enum SourceKind { Safetensors(PathBuf), Gguf(PathBuf) }

#[derive(Clone, Debug)]
pub struct Source { kind: SourceKind, pub cfg: Config, sel_bf16: bool }

impl Source {
    pub fn is_dflash(path: &Path) -> bool { Self::open(path).is_ok() }

    pub fn open(path: &Path) -> Result<Source, String> {
        if path.is_dir() {
            let cfg_p = path.join("config.json");
            let wt_p = path.join("model.safetensors");
            if cfg_p.is_file() && wt_p.is_file() {
                let text = std::fs::read_to_string(&cfg_p).map_err(|e| format!("{}: {e}", cfg_p.display()))?;
                let cfg = Config::from_json(&text)?;
                let st = SafetensorsSource::open(&wt_p)?;
                let sel_bf16 = st.info("candidate_selector.predecessor_codebook")?.dtype == Dtype::Bf16;
                return Ok(Source { kind: SourceKind::Safetensors(wt_p), cfg, sel_bf16 });
            }
            let mut ggufs: Vec<PathBuf> = std::fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))?
                .filter_map(|e| e.ok()).map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "gguf") && p.file_name().is_some_and(|n| gguf::is_draft(&n.to_string_lossy())))
                .collect();
            ggufs.sort();
            let first = ggufs.first().ok_or_else(|| format!("{}: no DFlash2 model.safetensors or dflash*.gguf found", path.display()))?;
            return Self::open(first);
        }
        if path.file_name().is_some_and(|n| n == "model.safetensors") {
            let dir = path.parent().unwrap_or(Path::new("."));
            return Self::open(dir);
        }
        let g = Gguf::open_draft(path)?;
        let cfg = Config::from_gguf(&g)?;
        let gs = GgufSource { g };
        let dt = gs.info("candidate_selector.predecessor_codebook")?.dtype;
        let sel_bf16 = match dt { Dtype::Bf16 => true, Dtype::Q4_0 => false, other => return Err(format!("dflash2 selector codebook dtype {other:?} is not supported")) };
        Ok(Source { kind: SourceKind::Gguf(path.to_path_buf()), cfg, sel_bf16 })
    }

    /// Auto-discovery restricted strictly to `dir` (never scans sibling model folders).
    pub fn find_near(dir: &Path) -> Option<Source> {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            let n = p.file_name()?.to_string_lossy().to_lowercase();
            let candidate = (p.is_file() && n.ends_with(".gguf") && (n.starts_with("dflash") || n.ends_with("-dflash.gguf")))
                || (p.is_dir() && n.contains("dflash"));
            if candidate {
                if let Ok(src) = Self::open(&p) { return Some(src); }
            }
        }
        None
    }

    pub fn display(&self) -> String {
        match &self.kind { SourceKind::Safetensors(p) | SourceKind::Gguf(p) => p.display().to_string() }
    }

    pub fn estimated_bytes(&self) -> (usize, usize) {
        let q8 = |n: usize, k: usize| n * k / 32 * 34;
        let q4 = |n: usize, k: usize| n * k / 32 * 18;
        let big = if use_q4_weights() { q4 } else { q8 };
        let per_layer = q8(QKV, H) + big(H, H) + 2 * q8(4 * CONVS, H) + big(2 * MID, H) + big(H, MID);
        let dense = q8(H, LAYERS * H) + LAYERS * per_layer + q8(RANK, H);
        let floats = (2 * H + LAYERS * (2 * H + 8 * H + 2 * HD)) * 4 + (HD / 2) * 8;
        let vram = dense + floats + (4 << 20);
        let cb_each = if self.sel_bf16 { VOCAB * RANK * 2 } else { VOCAB * RANK / 32 * 18 };
        (vram, (2 * cb_each).next_multiple_of(4096))
    }

    /// Loads weights into VRAM and page-locked host RAM using `s` (opens zero extra HIP streams).
    pub fn load(&self, threads: usize, s: Stream) -> Result<Weights, String> {
        let ws: Box<dyn WeightSource> = match &self.kind {
            SourceKind::Safetensors(p) => Box::new(SafetensorsSource::open(p)?),
            SourceKind::Gguf(p) => Box::new(GgufSource { g: Gguf::open_draft(p)? }),
        };
        load_from_source(ws.as_ref(), self.cfg.clone(), threads, s)
    }
}

// ---------------------------------------------------------------- quantized matrices & weights
#[derive(Clone, Copy)]
pub struct MatQ8 { pub w: Ptr, pub s: Ptr, pub n: usize, pub k: usize, pub q4: bool }

pub struct LayerWeights {
    pub in_norm: Ptr,
    pub post_norm: Ptr,
    pub attn_conv_base: Ptr,
    pub attn_conv_proj: MatQ8,
    pub mlp_conv_base: Ptr,
    pub mlp_conv_proj: MatQ8,
    pub qkv: MatQ8,
    pub kv: MatQ8, // zero-copy tail of qkv starting at row HEADS * HD (2048)
    pub q_norm: Ptr,
    pub k_norm: Ptr,
    pub o: MatQ8,
    pub gate_up: MatQ8,
    pub down: MatQ8,
}

pub struct Weights {
    pub cfg: Config,
    pub fc: MatQ8,
    pub hidden_norm: Ptr,
    pub norm: Ptr,
    pub layers: Vec<LayerWeights>,
    pub sel_proj: MatQ8,
    pub prev_cb: Ptr,
    pub next_cb: Ptr,
    pub sel_bf16: bool,
    pub inv_freq: Ptr,
    pub vram: usize,
    pub host: usize,
}
unsafe impl Send for Weights {}
unsafe impl Sync for Weights {}

struct QuantMat { w: Vec<u8>, s: Vec<u16>, n: usize, k: usize, q4: bool }

fn quantize_rows(src: &dyn WeightSource, parts: &[(&str, usize)], k: usize, q4: bool, buf: &mut Aligned) -> Result<QuantMat, String> {
    let n: usize = parts.iter().map(|p| p.1).sum();
    if k % 32 != 0 { return Err(format!("dflash2 quantize: K={k} is not a multiple of 32")); }
    let nb = k / 32;
    let row_bytes = if q4 { k / 2 } else { k };
    let mut w = vec![0u8; n * row_bytes];
    let mut s = vec![0u16; n * nb];
    let mut r0 = 0usize;
    for &(name, rows) in parts {
        let info = src.info(name)?;
        if info.count() != rows * k {
            return Err(format!("dflash2 tensor {name}: expected {rows}x{k} ({}), got {:?}", rows * k, info.dims));
        }
        let vals = src.read_f32(name, 0, rows * k, buf)?;
        for r in 0..rows {
            let row = &vals[r * k..(r + 1) * k];
            for b in 0..nb {
                let blk = &row[b * 32..(b + 1) * 32];
                let mut mx = 0.0f32;
                for &x in blk { mx = mx.max(x.abs()); }
                if q4 {
                    let sf = f32_to_f16(mx / 7.0);
                    let sc = f16_to_f32(sf);
                    let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                    s[(r0 + r) * nb + b] = sf;
                    let dst = &mut w[(r0 + r) * row_bytes + b * 16..][..16];
                    for i in 0..16 {
                        let q0 = if sc > 0.0 { ((blk[2 * i] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8 } else { 8 };
                        let q1 = if sc > 0.0 { ((blk[2 * i + 1] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8 } else { 8 };
                        dst[i] = q0 | (q1 << 4);
                    }
                } else {
                    let sf = f32_to_f16(mx / 127.0);
                    let sc = f16_to_f32(sf);
                    let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                    s[(r0 + r) * nb + b] = sf;
                    let dst = &mut w[(r0 + r) * k + b * 32..][..32];
                    for i in 0..32 { dst[i] = (if sc > 0.0 { (blk[i] * inv).round().clamp(-127.0, 127.0) as i8 } else { 0 }) as u8; }
                }
            }
        }
        r0 += rows;
    }
    Ok(QuantMat { w, s, n, k, q4 })
}

fn upload_bytes(s: &Stream, stage: *mut u8, dst: Ptr, src: &[u8]) {
    for (i, chunk) in src.chunks(STAGE).enumerate() {
        unsafe { std::ptr::copy_nonoverlapping(chunk.as_ptr(), stage, chunk.len()); }
        s.copy_h2d(dst + (i * STAGE) as Ptr, stage, chunk.len());
        s.sync();
    }
}

fn upload_q8(v: &mut Vram, s: &Stream, stage: *mut u8, q: &QuantMat) -> MatQ8 {
    let wb = q.w.len();
    let sb = (q.n * q.k / 32) * 2;
    let wp = v.get(wb);
    let sp = v.get(sb);
    let sbytes = unsafe { std::slice::from_raw_parts(q.s.as_ptr() as *const u8, sb) };
    upload_bytes(s, stage, wp, &q.w);
    upload_bytes(s, stage, sp, sbytes);
    MatQ8 { w: wp, s: sp, n: q.n, k: q.k, q4: q.q4 }
}

fn upload_f32(v: &mut Vram, s: &Stream, stage: *mut u8, vals: &[f32]) -> Ptr {
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    let p = v.get(bytes.len());
    upload_bytes(s, stage, p, bytes);
    p
}

fn load_from_source(src: &dyn WeightSource, cfg: Config, threads: usize, s: Stream) -> Result<Weights, String> {
    cfg.validate()?;
    let q4_big = use_q4_weights();
    let mut specs: Vec<(usize, Vec<(String, usize)>, usize, bool)> = Vec::new();
    let mut id = 0usize;
    let mut add = |parts: Vec<(String, usize)>, k: usize, q4: bool| { let cur = id; specs.push((cur, parts, k, q4)); id += 1; cur };
    let fc_id = add(vec![("fc.weight".into(), H)], LAYERS * H, false);
    let mut layer_ids = Vec::with_capacity(LAYERS);
    for i in 0..LAYERS {
        let p = |tail: &str| format!("layers.{i}.{tail}");
        layer_ids.push((
            add(vec![(p("attention_conv.kernel_projection.weight"), 4 * CONVS)], H, false),
            add(vec![(p("self_attn.q_proj.weight"), HEADS * HD), (p("self_attn.k_proj.weight"), KV_HEADS * HD), (p("self_attn.v_proj.weight"), KV_HEADS * HD)], H, false),
            add(vec![(p("self_attn.o_proj.weight"), H)], HEADS * HD, q4_big),
            add(vec![(p("mlp_conv.kernel_projection.weight"), 4 * CONVS)], H, false),
            add(vec![(p("mlp.gate_proj.weight"), MID), (p("mlp.up_proj.weight"), MID)], H, q4_big),
            add(vec![(p("mlp.down_proj.weight"), H)], MID, q4_big),
        ));
    }
    let sel_id = add(vec![("candidate_selector.hidden_projection.weight".into(), RANK)], H, false);

    let quants: Mutex<Vec<Option<QuantMat>>> = Mutex::new((0..id).map(|_| None).collect());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let err: Mutex<Option<String>> = Mutex::new(None);
    let nt = threads.clamp(1, 8).min(specs.len());
    std::thread::scope(|sc| {
        for _ in 0..nt {
            sc.spawn(|| {
                let mut buf = Aligned::new();
                while let Some(&(qid, ref parts, k, q4)) = specs.get(next.fetch_add(1, Relaxed)) {
                    if err.lock().unwrap().is_some() { break; }
                    let refs: Vec<(&str, usize)> = parts.iter().map(|(n, r)| (n.as_str(), *r)).collect();
                    match quantize_rows(src, &refs, k, q4, &mut buf) {
                        Ok(q) => quants.lock().unwrap()[qid] = Some(q),
                        Err(e) => { *err.lock().unwrap() = Some(e); break; }
                    }
                }
            });
        }
    });
    if let Some(e) = err.into_inner().unwrap() { return Err(e); }
    let mut quants = quants.into_inner().unwrap();
    let take = |qs: &mut [Option<QuantMat>], i: usize| qs[i].take().unwrap();

    // Sequential upload on caller's stream `s` (zero extra HIP streams).
    let mut v = Vram::new();
    let stage = hip::host_alloc(STAGE, false);
    let mut buf = Aligned::new();
    let mut load_vec = |v: &mut Vram, name: &str, expect: usize| -> Result<Ptr, String> {
        let info = src.info(name)?;
        if info.count() != expect { return Err(format!("dflash2 tensor {name}: expected {expect}, got {:?}", info.dims)); }
        let vals = src.read_f32(name, 0, expect, &mut buf)?;
        Ok(upload_f32(v, &s, stage, &vals))
    };

    let fc = upload_q8(&mut v, &s, stage, &take(&mut quants, fc_id));
    let hidden_norm = load_vec(&mut v, "hidden_norm.weight", H)?;
    let norm = load_vec(&mut v, "norm.weight", H)?;
    let mut layers = Vec::with_capacity(LAYERS);
    for (i, (ac, qkv_i, o_i, mc, gu_i, d_i)) in layer_ids.into_iter().enumerate() {
        let p = |tail: &str| format!("layers.{i}.{tail}");
        let qkv = upload_q8(&mut v, &s, stage, &take(&mut quants, qkv_i));
        let kv = MatQ8 {
            w: qkv.w + (HEADS * HD * H) as Ptr,
            s: qkv.s + (HEADS * HD * (H / 32) * 2) as Ptr,
            n: KV_DIM,
            k: H,
            q4: false,
        };
        layers.push(LayerWeights {
            in_norm: load_vec(&mut v, &p("input_layernorm.weight"), H)?,
            post_norm: load_vec(&mut v, &p("post_attention_layernorm.weight"), H)?,
            attn_conv_base: load_vec(&mut v, &p("attention_conv.base_kernel"), 4 * H)?,
            attn_conv_proj: upload_q8(&mut v, &s, stage, &take(&mut quants, ac)),
            mlp_conv_base: load_vec(&mut v, &p("mlp_conv.base_kernel"), 4 * H)?,
            mlp_conv_proj: upload_q8(&mut v, &s, stage, &take(&mut quants, mc)),
            qkv,
            kv,
            q_norm: load_vec(&mut v, &p("self_attn.q_norm.weight"), HD)?,
            k_norm: load_vec(&mut v, &p("self_attn.k_norm.weight"), HD)?,
            o: upload_q8(&mut v, &s, stage, &take(&mut quants, o_i)),
            gate_up: upload_q8(&mut v, &s, stage, &take(&mut quants, gu_i)),
            down: upload_q8(&mut v, &s, stage, &take(&mut quants, d_i)),
        });
    }
    let sel_proj = upload_q8(&mut v, &s, stage, &take(&mut quants, sel_id));
    let inv_vals: Vec<f64> = (0..HD / 2).map(|i| cfg.rope_theta.powf(-((2 * i) as f64) / HD as f64)).collect();
    let inv_freq = v.get(inv_vals.len() * 8);
    upload_bytes(&s, stage, inv_freq, unsafe { std::slice::from_raw_parts(inv_vals.as_ptr() as *const u8, inv_vals.len() * 8) });
    hip::host_free(stage);

    // Selector codebooks stay in page-locked host RAM (read directly by df_select_*).
    let pred_info = src.info("candidate_selector.predecessor_codebook")?;
    let next_info = src.info("candidate_selector.successor_codebook")?;
    let sel_bf16 = match pred_info.dtype {
        Dtype::Bf16 => true,
        Dtype::Q4_0 => false,
        other => return Err(format!("dflash2 selector codebook dtype {other:?} is not supported")),
    };
    if pred_info.dtype != next_info.dtype || pred_info.count() != VOCAB * RANK || next_info.count() != VOCAB * RANK {
        return Err(format!("dflash2 selector codebooks mismatch: {:?} and {:?}", pred_info, next_info));
    }
    let each = if sel_bf16 { VOCAB * RANK * 2 } else { VOCAB * RANK / 32 * 18 };
    let host = (2 * each).next_multiple_of(4096);
    let (hp, hd) = mem::gpu_host(host)?;
    for (ci, name) in ["candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"].iter().enumerate() {
        let base = unsafe { hp.add(ci * each) };
        const CHUNK_ROWS: usize = 8192;
        for r0 in (0..VOCAB).step_by(CHUNK_ROWS) {
            let rows = CHUNK_ROWS.min(VOCAB - r0);
            let raw = src.read_bytes(name, r0 * RANK, rows * RANK, &mut buf)?;
            if sel_bf16 {
                unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), base.add(r0 * RANK * 2), raw.len()); }
            } else {
                for (bi, blk) in raw.chunks_exact(18).enumerate() {
                    let gblk = r0 * (RANK / 32) + bi;
                    unsafe {
                        std::ptr::copy_nonoverlapping(blk.as_ptr().add(2), base.add(gblk * 16), 16);
                        std::ptr::copy_nonoverlapping(blk.as_ptr(), base.add(VOCAB * 128 + gblk * 2), 2);
                    }
                }
            }
        }
    }
    Ok(Weights { cfg, fc, hidden_norm, norm, layers, sel_proj, prev_cb: hd, next_cb: hd + each as Ptr, sel_bf16, inv_freq, vram: v.total, host })
}

// ---------------------------------------------------------------- per-chat KV ring slot
#[derive(Clone, Copy, Default)]
pub struct Slot {
    pub kv: [(Ptr, Ptr); LAYERS],
    pub seen_lo: usize,
    pub next_pos: usize,
}

impl Slot {
    pub fn new(v: &mut Vram) -> Slot {
        let one = RING * KV_HEADS * HD * 2;
        let kv = std::array::from_fn(|_| (v.get(one), v.get(one)));
        Slot { kv, seen_lo: 0, next_pos: 0 }
    }
    pub fn ready(&self, tokens_len: usize, pending: usize) -> bool {
        tokens_len > 0 && self.next_pos + pending == tokens_len
    }
    pub fn reset(&mut self) { self.seen_lo = 0; self.next_pos = 0; }
    pub fn rewind(&mut self, pos: usize) {
        if pos == 0 || pos <= self.seen_lo {
            self.reset();
        } else if pos < self.next_pos {
            self.next_pos = pos;
        }
    }
    pub fn record_ingested(&mut self, from_pos: usize, count: usize) {
        if count == 0 { return; }
        if from_pos != self.next_pos { self.seen_lo = from_pos; }
        self.next_pos = from_pos + count;
        self.seen_lo = self.seen_lo.max(self.next_pos.saturating_sub(WINDOW));
    }
    pub fn window_lo(&self, query_pos: usize) -> usize {
        self.seen_lo.max(query_pos.saturating_sub(WINDOW - 1))
    }
}

// ---------------------------------------------------------------- GPU buffers & kernels
#[derive(Clone, Copy, Default)]
pub struct Buffers {
    ctx_f16: Ptr,
    kv_f16: Ptr,
    ctx_f32: Ptr,
    kv_f32: Ptr,
    emb_st: Ptr,
    h: Ptr,
    xn: Ptr,
    xc: Ptr,
    dyn_: Ptr,
    qkv: Ptr,
    q_blk: Ptr,
    k_blk: Ptr,
    v_blk: Ptr,
    part: Ptr,
    dots: Ptr,
    att: Ptr,
    o: Ptr,
    gu: Ptr,
    mid: Ptr,
    gate: Ptr,
    logits: Ptr,
    seg: Ptr,
    cand: Ptr,
    unary: Ptr,
    ids_dev: Ptr,
    dummy_past: Ptr,
    in_ids: usize,
    host_ids: usize,
    host_probs: usize,
    flag: usize,
}

impl Buffers {
    pub fn alloc_vram(v: &mut Vram) -> Buffers {
        Buffers {
            ctx_f16: v.get(WINDOW * H * 2),
            kv_f16: v.get(WINDOW * KV_DIM * 2),
            ctx_f32: v.get(6 * H * 4),
            kv_f32: v.get(6 * KV_DIM * 4),
            emb_st: v.get(6 * WIDE * 4),
            h: v.get(6 * H * 4),
            xn: v.get(6 * H * 4),
            xc: v.get(6 * H * 4),
            dyn_: v.get(6 * 4 * CONVS * 4),
            qkv: v.get(6 * QKV * 4),
            q_blk: v.get(6 * HEADS * HD * 4),
            k_blk: v.get(6 * KV_HEADS * HD * 4),
            v_blk: v.get(6 * KV_HEADS * HD * 4),
            part: v.get(6 * HEADS * DF_SPLIT * HD * 4),
            dots: v.get(6 * HEADS * DF_SPLIT * 2 * 4),
            att: v.get(6 * H * 4),
            o: v.get(6 * H * 4),
            gu: v.get(6 * 2 * MID * 4),
            mid: v.get(6 * MID * 4),
            gate: v.get(MAX_DRAFTS * RANK * 4),
            logits: v.get(MAX_DRAFTS * LOGITS * 4),
            seg: v.get(MAX_DRAFTS * SEGS * TOP_K * 8),
            cand: v.get(MAX_DRAFTS * TOP_K * 4),
            unary: v.get(MAX_DRAFTS * TOP_K * 4),
            ids_dev: v.get(64),
            dummy_past: v.get(256),
            ..Buffers::default()
        }
    }

    pub fn init_host(&mut self, s: &Stream) -> Result<(), String> {
        let none = vec![f32::NEG_INFINITY; MAX_DRAFTS * LOGITS];
        s.copy_h2d(self.logits, none.as_ptr() as _, none.len() * 4);
        s.sync();
        self.in_ids = hip::try_host_alloc(256, true)? as usize;
        self.host_ids = hip::try_host_alloc(256, true)? as usize;
        self.host_probs = hip::try_host_alloc(256, true)? as usize;
        self.flag = hip::try_host_alloc(4096, true)? as usize;
        Ok(())
    }
}

#[repr(C)] #[derive(Clone, Copy)] struct TapF32Args { xa: Ptr, dst: Ptr, slot: i32, tap_row: i32, stride_f16: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct TapF16Args { xa: Ptr, dst: Ptr, slot: i32, first_off: i32, dst_base: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct DfMulArgs { w: Ptr, s: Ptr, x: Ptr, y: Ptr, in_stride: i32, out_stride: i32, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct DfGemmArgs { w: Ptr, s: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, n: i32, stride: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct DfNormArgs { x: Ptr, w: Ptr, y: Ptr, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct DfEmbedArgs { st: Ptr, h: Ptr, w: Ptr, xn: Ptr, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct DfConvArgs { x: Ptr, dyn_: Ptr, base: Ptr, o: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct DfTurnArgs { y: Ptr, dyn_: Ptr, base: Ptr, h: Ptr, wx: Ptr, xn: Ptr, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct DfSwigluArgs { gu: Ptr, mid: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct DfPrepCtxArgs { kv: Ptr, wk: Ptr, inv: Ptr, k_ring: Ptr, v_ring: Ptr, pos: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct DfPrepBlkArgs { qkv: Ptr, wq: Ptr, wk: Ptr, inv: Ptr, q_blk: Ptr, k_blk: Ptr, v_blk: Ptr, pos: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct DfAttnArgs { q_blk: Ptr, k_ring: Ptr, v_ring: Ptr, k_blk: Ptr, v_blk: Ptr, part: Ptr, dots: Ptr, att: Ptr, pos: i32, seen_lo: i32, b: i32, causal: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct DfPickArgs { logits: Ptr, seg: Ptr, cand: Ptr, unary: Ptr, gate: Ptr, prev_cb: Ptr, next_cb: Ptr, host_ids: Ptr, host_probs: Ptr, flag: Ptr, anchor: u32, seq: u32, most: i32, vocab: i32 }

#[derive(Clone, Copy)]
struct Kernels {
    tap_f32: Kernel,
    tap_f16: Kernel,
    mul_2048: [Kernel; 6],
    mul_6144: [Kernel; 6],
    mul_10240: [Kernel; 6],
    mul_10240_f16: [Kernel; 6],
    mul_q4_2048: [Kernel; 6],
    mul_q4_6144: [Kernel; 6],
    gemm_q8: Kernel,
    norm_f32: Kernel,
    norm_f16: Kernel,
    from_embed: Kernel,
    conv: Kernel,
    turn: Kernel,
    swiglu: Kernel,
    prep_ctx_f32: Kernel,
    prep_ctx_f16: Kernel,
    prep_blk: Kernel,
    attn: Kernel,
    join: Kernel,
    top: Kernel,
    pick: Kernel,
    select_bf16: Kernel,
    select_q4: Kernel,
}

impl Kernels {
    fn new(m: &Module) -> Kernels {
        let per = |p: &str| std::array::from_fn(|i| m.get(&format!("{p}{}", i + 1)));
        Kernels {
            tap_f32: m.get("df_tap_f32"),
            tap_f16: m.get("df_tap_f16"),
            mul_2048: per("df_mul_2048_t"),
            mul_6144: per("df_mul_6144_t"),
            mul_10240: per("df_mul_10240_t"),
            mul_10240_f16: per("df_mul_10240_f16_t"),
            mul_q4_2048: per("df_mul_q4_2048_t"),
            mul_q4_6144: per("df_mul_q4_6144_t"),
            gemm_q8: m.get("df_gemm_q8"),
            norm_f32: m.get("df_norm_f32"),
            norm_f16: m.get("df_norm_f16"),
            from_embed: m.get("df_from_embed"),
            conv: m.get("df_conv"),
            turn: m.get("df_turn"),
            swiglu: m.get("df_swiglu"),
            prep_ctx_f32: m.get("df_prep_ctx_f32"),
            prep_ctx_f16: m.get("df_prep_ctx_f16"),
            prep_blk: m.get("df_prep_blk"),
            attn: m.get("df_attn"),
            join: m.get("df_join"),
            top: m.get("df_top"),
            pick: m.get("df_pick"),
            select_bf16: m.get("df_select_bf16"),
            select_q4: m.get("df_select_q4"),
        }
    }
}

pub struct Runner {
    _module: Module,
    k: Kernels,
    pub buf: Buffers,
}

impl Runner {
    pub fn new(mut buf: Buffers, s: &Stream) -> Result<Runner, String> {
        buf.init_host(s)?;
        let module = Module::load(hip::gpu().qwen4d())?;
        let k = Kernels::new(&module);
        Ok(Runner { _module: module, k, buf })
    }

    pub fn tap_decode(&self, s: &Stream, xa: Ptr, dtaps: Ptr, slot: usize, tap_row: usize, n: usize) {
        s.launch(self.k.tap_f32, (n as u32, 1), 256, &TapF32Args { xa, dst: dtaps, slot: slot as i32, tap_row: tap_row as i32, stride_f16: (TAP_STRIDE / 2) as i32 });
    }

    pub fn tap_prefill(&self, s: &Stream, xa: Ptr, dst: Ptr, slot: usize, first_off: usize, dst_base: usize, n: usize) {
        s.launch(self.k.tap_f16, (n as u32, 1), 256, &TapF16Args { xa, dst, slot: slot as i32, first_off: first_off as i32, dst_base: dst_base as i32 });
    }

    fn mul_q8(&self, s: &Stream, mat: MatQ8, x: Ptr, y: Ptr, t: usize, in_stride: usize, out_stride: usize, f16_in: bool) {
        let (kern, th) = match (mat.q4, mat.k, f16_in) {
            (true, 2048, false) => (self.k.mul_q4_2048[t - 1], 64),
            (true, 6144, false) => (self.k.mul_q4_6144[t - 1], 192),
            (false, 2048, false) => (self.k.mul_2048[t - 1], 64),
            (false, 6144, false) => (self.k.mul_6144[t - 1], 192),
            (false, 10240, false) => (self.k.mul_10240[t - 1], 320),
            (false, 10240, true) => (self.k.mul_10240_f16[t - 1], 320),
            (q, k, f) => panic!("df_mul: unexpected q4={q}, K={k}, f16={f}"),
        };
        s.launch(kern, (mat.n.div_ceil(4) as u32, 1), th, &DfMulArgs { w: mat.w, s: mat.s, x, y, in_stride: in_stride as i32, out_stride: out_stride as i32, n: mat.n as i32 });
    }

    fn gemm_q8(&self, s: &Stream, mat: MatQ8, x: Ptr, y: Ptr, t: usize, stride: usize) {
        let (g, rows) = hip::tiles(t, mat.n);
        s.launch(self.k.gemm_q8, g, 128, &DfGemmArgs { w: mat.w, s: mat.s, x, y, t: t as i32, k: mat.k as i32, n: mat.n as i32, stride: stride as i32, rows: rows as i32 });
    }

    pub fn remember_prefill(&self, s: &Stream, w: &Weights, slot: &mut Slot, prompt_taps: Ptr, start_pos: usize, count: usize) {
        if count == 0 { return; }
        assert!(count <= WINDOW, "remember_prefill count {count} > WINDOW {WINDOW}");
        let b = &self.buf;
        self.gemm_q8(s, w.fc, prompt_taps, b.ctx_f16, count, H);
        s.launch(self.k.norm_f16, (count as u32, 1), 256, &DfNormArgs { x: b.ctx_f16, w: w.hidden_norm, y: b.ctx_f16, eps: w.cfg.rms_norm_eps });
        for (li, lw) in w.layers.iter().enumerate() {
            self.gemm_q8(s, lw.kv, b.ctx_f16, b.kv_f16, count, KV_DIM);
            s.launch(self.k.prep_ctx_f16, (KV_HEADS as u32, count as u32), 128, &DfPrepCtxArgs {
                kv: b.kv_f16, wk: lw.k_norm, inv: w.inv_freq, k_ring: slot.kv[li].0, v_ring: slot.kv[li].1, pos: start_pos as i32, eps: w.cfg.rms_norm_eps,
            });
        }
        slot.record_ingested(start_pos, count);
    }

    pub fn catch_up(&self, s: &Stream, w: &Weights, slot: &mut Slot, taps_ptr: Ptr, n: usize) {
        let mut done = 0usize;
        let b = &self.buf;
        while done < n {
            let c = (n - done).min(6);
            let src = taps_ptr + (done * TAP_STRIDE) as Ptr;
            self.mul_q8(s, w.fc, src, b.ctx_f32, c, TAP_STRIDE / 2, H, true);
            s.launch(self.k.norm_f32, (c as u32, 1), 256, &DfNormArgs { x: b.ctx_f32, w: w.hidden_norm, y: b.ctx_f32, eps: w.cfg.rms_norm_eps });
            for (li, lw) in w.layers.iter().enumerate() {
                self.mul_q8(s, lw.kv, b.ctx_f32, b.kv_f32, c, H, KV_DIM, false);
                s.launch(self.k.prep_ctx_f32, (KV_HEADS as u32, c as u32), 128, &DfPrepCtxArgs {
                    kv: b.kv_f32, wk: lw.k_norm, inv: w.inv_freq, k_ring: slot.kv[li].0, v_ring: slot.kv[li].1, pos: slot.next_pos as i32, eps: w.cfg.rms_norm_eps,
                });
            }
            slot.record_ingested(slot.next_pos, c);
            done += c;
        }
    }

    pub fn forward_block(&self, s: &Stream, w: &Weights, slot: &Slot, b: usize, pos: usize, seen_lo: usize) {
        let buf = &self.buf;
        let eps = w.cfg.rms_norm_eps;
        s.launch(self.k.from_embed, (b as u32, 1), 256, &DfEmbedArgs { st: buf.emb_st, h: buf.h, w: w.layers[0].in_norm, xn: buf.xn, eps });
        for (li, lw) in w.layers.iter().enumerate() {
            self.mul_q8(s, lw.attn_conv_proj, buf.xn, buf.dyn_, b, H, 4 * CONVS, false);
            s.launch(self.k.conv, (b as u32, 1), 256, &DfConvArgs { x: buf.xn, dyn_: buf.dyn_, base: lw.attn_conv_base, o: buf.xc });
            self.mul_q8(s, lw.qkv, buf.xc, buf.qkv, b, H, QKV, false);
            s.launch(self.k.prep_blk, ((HEADS + KV_HEADS) as u32, b as u32), 128, &DfPrepBlkArgs {
                qkv: buf.qkv, wq: lw.q_norm, wk: lw.k_norm, inv: w.inv_freq, q_blk: buf.q_blk, k_blk: buf.k_blk, v_blk: buf.v_blk, pos: pos as i32, eps,
            });
            let aa = DfAttnArgs {
                q_blk: buf.q_blk, k_ring: slot.kv[li].0, v_ring: slot.kv[li].1, k_blk: buf.k_blk, v_blk: buf.v_blk,
                part: buf.part, dots: buf.dots, att: buf.att, pos: pos as i32, seen_lo: seen_lo as i32, b: b as i32, causal: w.cfg.is_causal as i32,
            };
            s.launch(self.k.attn, ((KV_HEADS * DF_SPLIT) as u32, b as u32), 256, &aa);
            s.launch(self.k.join, (HEADS as u32, b as u32), 128, &aa);
            self.mul_q8(s, lw.o, buf.att, buf.o, b, H, H, false);
            s.launch(self.k.turn, (b as u32, 1), 256, &DfTurnArgs { y: buf.o, dyn_: buf.dyn_, base: lw.attn_conv_base, h: buf.h, wx: lw.post_norm, xn: buf.xn, eps });

            self.mul_q8(s, lw.mlp_conv_proj, buf.xn, buf.dyn_, b, H, 4 * CONVS, false);
            s.launch(self.k.conv, (b as u32, 1), 256, &DfConvArgs { x: buf.xn, dyn_: buf.dyn_, base: lw.mlp_conv_base, o: buf.xc });
            self.mul_q8(s, lw.gate_up, buf.xc, buf.gu, b, H, 2 * MID, false);
            s.launch(self.k.swiglu, (b as u32, 1), 256, &DfSwigluArgs { gu: buf.gu, mid: buf.mid });
            self.mul_q8(s, lw.down, buf.mid, buf.o, b, MID, H, false);
            let next_norm = if li + 1 < LAYERS { w.layers[li + 1].in_norm } else { w.norm };
            s.launch(self.k.turn, (b as u32, 1), 256, &DfTurnArgs { y: buf.o, dyn_: buf.dyn_, base: lw.mlp_conv_base, h: buf.h, wx: next_norm, xn: buf.xn, eps });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &self,
        s: &Stream,
        w: &Weights,
        slot: &mut Slot,
        taps_ptr: Ptr,
        pending: usize,
        anchor: u32,
        most: usize,
        vocab: usize,
        seq: u32,
        flush: impl FnOnce(),
        embed: impl FnOnce(Ptr, Ptr, Ptr, usize),
        head: impl FnOnce(Ptr, Ptr, usize),
    ) -> Vec<(u32, f32)> {
        if pending > 0 { self.catch_up(s, w, slot, taps_ptr, pending); }
        let most = most.clamp(1, MAX_DRAFTS);
        let vocab = vocab.clamp(1, VOCAB);
        let segs = vocab.div_ceil(8192);
        let b = 1 + most;
        let buf = &self.buf;
        let (pos, seen_lo) = (slot.next_pos, slot.seen_lo);
        unsafe {
            let inp = buf.in_ids as *mut u32;
            *inp = anchor;
            for i in 1..b { *inp.add(i) = w.cfg.mask_token_id; }
        }
        s.copy_h2d(buf.ids_dev, buf.in_ids as *const u8, b * 4);
        embed(buf.ids_dev, buf.emb_st, buf.dummy_past, b);
        self.forward_block(s, w, slot, b, pos, seen_lo);

        let pred_xn = buf.xn + (H * 4) as Ptr;
        self.mul_q8(s, w.sel_proj, pred_xn, buf.gate, most, H, RANK, false);
        head(pred_xn, buf.logits, most);

        let pa = DfPickArgs {
            logits: buf.logits, seg: buf.seg, cand: buf.cand, unary: buf.unary,
            gate: buf.gate, prev_cb: w.prev_cb, next_cb: w.next_cb,
            host_ids: buf.host_ids as Ptr, host_probs: buf.host_probs as Ptr, flag: buf.flag as Ptr,
            anchor, seq, most: most as i32, vocab: vocab as i32,
        };
        s.launch(self.k.top, (segs as u32, most as u32), 256, &pa);
        s.launch(self.k.pick, (most as u32, 1), 256, &pa);
        s.launch(if w.sel_bf16 { self.k.select_bf16 } else { self.k.select_q4 }, (1, 1), 256, &pa);
        flush();
        let flag = unsafe { &*(buf.flag as *const AtomicU32) };
        while flag.load(Acquire) != seq { std::hint::spin_loop(); }
        let mut out = Vec::with_capacity(most);
        unsafe {
            let ids = buf.host_ids as *const u32;
            let probs = buf.host_probs as *const f32;
            for i in 0..most { out.push((*ids.add(1 + i), *probs.add(i))); }
        }
        out
    }
}

// ---------------------------------------------------------------- CPU f64 reference (tests)
fn ref_rmsnorm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let k = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(&a, &b)| a * k * b).collect()
}

fn ref_matvec(w: &[f64], n: usize, k: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0f64; n];
    for r in 0..n {
        let row = &w[r * k..(r + 1) * k];
        let mut s = 0.0f64;
        for c in 0..k { s += row[c] * x[c]; }
        y[r] = s;
    }
    y
}

fn ref_rope_neox(v: &[f64], pos: usize, inv: &[f64]) -> Vec<f64> {
    let mut o = vec![0.0f64; HD];
    for d in 0..HD / 2 {
        let a = pos as f64 * inv[d];
        let (sn, cs) = a.sin_cos();
        o[d] = v[d] * cs - v[d + HD / 2] * sn;
        o[d + HD / 2] = v[d + HD / 2] * cs + v[d] * sn;
    }
    o
}

fn ref_conv_in(x: &[Vec<f64>], dyn_: &[Vec<f64>], base: &[f64]) -> Vec<Vec<f64>> {
    let b = x.len();
    (0..b).map(|t| {
        (0..H).map(|c| {
            let g = c / 16;
            let mut v = (base[c] + dyn_[t][g]) * x[t][c];
            if t > 0 { v += (base[H + c] + dyn_[t][CONVS + g]) * x[t - 1][c]; }
            v
        }).collect()
    }).collect()
}

fn ref_conv_out(y: &[Vec<f64>], dyn_: &[Vec<f64>], base: &[f64], h: &mut [Vec<f64>]) {
    for t in 0..y.len() {
        for c in 0..H {
            let g = c / 16;
            let mut v = (base[2 * H + c] + dyn_[t][2 * CONVS + g]) * y[t][c];
            if t > 0 { v += (base[3 * H + c] + dyn_[t][3 * CONVS + g]) * y[t - 1][c]; }
            h[t][c] += v;
        }
    }
}

fn ref_select(
    logits: &[Vec<f32>],
    gates: &[Vec<f64>],
    prev_cb: &[Vec<f64>],
    next_cb: &[Vec<f64>],
    anchor: u32,
) -> Vec<(u32, f32)> {
    let mut prev = anchor as usize;
    let mut out = Vec::with_capacity(logits.len());
    for (i, row) in logits.iter().enumerate() {
        let mut idx: Vec<usize> = (0..VOCAB).collect();
        idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        idx.truncate(TOP_K);
        let vp: Vec<f64> = (0..RANK).map(|d| prev_cb[prev][d] * gates[i][d]).collect();
        let scores: Vec<f64> = idx.iter().map(|&tok| {
            let dot: f64 = (0..RANK).map(|d| next_cb[tok][d] * vp[d]).sum();
            row[tok] as f64 + dot
        }).collect();
        let mut bj = 0;
        for j in 1..TOP_K { if scores[j] > scores[bj] { bj = j; } }
        let z: f64 = scores.iter().map(|&s| (s - scores[bj]).exp()).sum();
        let tok = idx[bj] as u32;
        out.push((tok, (1.0 / z) as f32));
        prev = tok as usize;
    }
    out
}

struct RefLayer {
    in_norm: Vec<f64>,
    post_norm: Vec<f64>,
    ac_base: Vec<f64>,
    ac_proj: Vec<f64>,
    mc_base: Vec<f64>,
    mc_proj: Vec<f64>,
    qkv: Vec<f64>,
    q_norm: Vec<f64>,
    k_norm: Vec<f64>,
    o: Vec<f64>,
    gu: Vec<f64>,
    down: Vec<f64>,
}

struct RefModel {
    cfg: Config,
    fc: Vec<f64>,
    hidden_norm: Vec<f64>,
    norm: Vec<f64>,
    layers: Vec<RefLayer>,
    sel_proj: Vec<f64>,
    inv: Vec<f64>,
    kv_ring: Vec<Vec<Vec<f64>>>,
    v_ring: Vec<Vec<Vec<f64>>>,
    seen_lo: usize,
    next_pos: usize,
}

impl RefModel {
    fn from_source(src: &dyn WeightSource, cfg: Config, dequant_q8: bool, q4_big: bool) -> Result<RefModel, String> {
        let mut buf = Aligned::new();
        let qf = |name: &str, n: usize, k: usize, q4: bool, buf: &mut Aligned| -> Result<Vec<f64>, String> {
            if dequant_q8 {
                let q = quantize_rows(src, &[(name, n)], k, q4, buf)?;
                let nb = k / 32;
                let mut v = vec![0.0f64; n * k];
                for r in 0..n {
                    for b in 0..nb {
                        let sc = f16_to_f32(q.s[r * nb + b]) as f64;
                        if q4 {
                            let rb = k / 2;
                            for i in 0..16 {
                                let byte = q.w[r * rb + b * 16 + i];
                                v[r * k + b * 32 + 2 * i] = ((byte & 15) as i32 - 8) as f64 * sc;
                                v[r * k + b * 32 + 2 * i + 1] = ((byte >> 4) as i32 - 8) as f64 * sc;
                            }
                        } else {
                            for i in 0..32 { v[r * k + b * 32 + i] = (q.w[r * k + b * 32 + i] as i8) as f64 * sc; }
                        }
                    }
                }
                Ok(v)
            } else {
                Ok(src.read_f32(name, 0, n * k, buf)?.into_iter().map(|x| x as f64).collect())
            }
        };
        let fv = |name: &str, n: usize, buf: &mut Aligned| -> Result<Vec<f64>, String> {
            Ok(src.read_f32(name, 0, n, buf)?.into_iter().map(|x| x as f64).collect())
        };
        let fc = qf("fc.weight", H, LAYERS * H, false, &mut buf)?;
        let hidden_norm = fv("hidden_norm.weight", H, &mut buf)?;
        let norm = fv("norm.weight", H, &mut buf)?;
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = |t: &str| format!("layers.{i}.{t}");
            let q = qf(&p("self_attn.q_proj.weight"), HEADS * HD, H, false, &mut buf)?;
            let k = qf(&p("self_attn.k_proj.weight"), KV_HEADS * HD, H, false, &mut buf)?;
            let v = qf(&p("self_attn.v_proj.weight"), KV_HEADS * HD, H, false, &mut buf)?;
            let mut qkv = q;
            qkv.extend(k);
            qkv.extend(v);
            let g = qf(&p("mlp.gate_proj.weight"), MID, H, q4_big, &mut buf)?;
            let u = qf(&p("mlp.up_proj.weight"), MID, H, q4_big, &mut buf)?;
            let mut gu = g;
            gu.extend(u);
            layers.push(RefLayer {
                in_norm: fv(&p("input_layernorm.weight"), H, &mut buf)?,
                post_norm: fv(&p("post_attention_layernorm.weight"), H, &mut buf)?,
                ac_base: fv(&p("attention_conv.base_kernel"), 4 * H, &mut buf)?,
                ac_proj: qf(&p("attention_conv.kernel_projection.weight"), 4 * CONVS, H, false, &mut buf)?,
                mc_base: fv(&p("mlp_conv.base_kernel"), 4 * H, &mut buf)?,
                mc_proj: qf(&p("mlp_conv.kernel_projection.weight"), 4 * CONVS, H, false, &mut buf)?,
                qkv,
                q_norm: fv(&p("self_attn.q_norm.weight"), HD, &mut buf)?,
                k_norm: fv(&p("self_attn.k_norm.weight"), HD, &mut buf)?,
                o: qf(&p("self_attn.o_proj.weight"), H, H, q4_big, &mut buf)?,
                gu,
                down: qf(&p("mlp.down_proj.weight"), H, MID, q4_big, &mut buf)?,
            });
        }
        let sel_proj = qf("candidate_selector.hidden_projection.weight", RANK, H, false, &mut buf)?;
        let inv = (0..HD / 2).map(|i| cfg.rope_theta.powf(-((2 * i) as f64) / HD as f64)).collect();
        let kv_ring = (0..LAYERS).map(|_| vec![vec![0.0f64; KV_HEADS * HD]; RING]).collect();
        let v_ring = (0..LAYERS).map(|_| vec![vec![0.0f64; KV_HEADS * HD]; RING]).collect();
        Ok(RefModel { cfg, fc, hidden_norm, norm, layers, sel_proj, inv, kv_ring, v_ring, seen_lo: 0, next_pos: 0 })
    }

    fn ingest(&mut self, taps_f16: &[Vec<u16>], start_pos: usize, round_kv_f16: bool) {
        let eps = self.cfg.rms_norm_eps as f64;
        let round = |v: f64| if round_kv_f16 { f16_to_f32(f32_to_f16(v as f32)) as f64 } else { v };
        for (t, row) in taps_f16.iter().enumerate() {
            let x: Vec<f64> = row.iter().map(|&h| f16_to_f32(h) as f64).collect();
            let c = ref_rmsnorm(&ref_matvec(&self.fc, H, LAYERS * H, &x), &self.hidden_norm, eps);
            let pos = start_pos + t;
            let slot = pos % RING;
            for (li, lw) in self.layers.iter().enumerate() {
                let kv = ref_matvec(&lw.qkv[HEADS * HD * H..], KV_DIM, H, &c);
                for kh in 0..KV_HEADS {
                    let kn = ref_rmsnorm(&kv[kh * HD..(kh + 1) * HD], &lw.k_norm, eps);
                    let kr = ref_rope_neox(&kn, pos, &self.inv);
                    for d in 0..HD {
                        self.kv_ring[li][slot][kh * HD + d] = round(kr[d]);
                        self.v_ring[li][slot][kh * HD + d] = round(kv[(KV_HEADS + kh) * HD + d]);
                    }
                }
            }
        }
        if !taps_f16.is_empty() {
            if start_pos != self.next_pos { self.seen_lo = start_pos; }
            self.next_pos = start_pos + taps_f16.len();
            self.seen_lo = self.seen_lo.max(self.next_pos.saturating_sub(WINDOW));
        }
    }

    fn forward(&self, emb: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let b = emb.len();
        let eps = self.cfg.rms_norm_eps as f64;
        let pos = self.next_pos;
        let lo = self.seen_lo.max(pos.saturating_sub(WINDOW - 1));
        let nctx = pos.saturating_sub(lo);
        let mut h = emb.to_vec();
        let mut xn: Vec<Vec<f64>> = h.iter().map(|r| ref_rmsnorm(r, &self.layers[0].in_norm, eps)).collect();
        for (li, lw) in self.layers.iter().enumerate() {
            let dyn_: Vec<Vec<f64>> = xn.iter().map(|r| ref_matvec(&lw.ac_proj, 4 * CONVS, H, r)).collect();
            let xc = ref_conv_in(&xn, &dyn_, &lw.ac_base);
            let mut qs = vec![vec![0.0f64; HEADS * HD]; b];
            let mut ks = vec![vec![0.0f64; KV_HEADS * HD]; b];
            let mut vs = vec![vec![0.0f64; KV_HEADS * HD]; b];
            for t in 0..b {
                let qkv = ref_matvec(&lw.qkv, QKV, H, &xc[t]);
                for qh in 0..HEADS {
                    let qn = ref_rmsnorm(&qkv[qh * HD..(qh + 1) * HD], &lw.q_norm, eps);
                    qs[t][qh * HD..(qh + 1) * HD].copy_from_slice(&ref_rope_neox(&qn, pos + t, &self.inv));
                }
                for kh in 0..KV_HEADS {
                    let base = (HEADS + kh) * HD;
                    let kn = ref_rmsnorm(&qkv[base..base + HD], &lw.k_norm, eps);
                    ks[t][kh * HD..(kh + 1) * HD].copy_from_slice(&ref_rope_neox(&kn, pos + t, &self.inv));
                    vs[t][kh * HD..(kh + 1) * HD].copy_from_slice(&qkv[(HEADS + KV_HEADS + kh) * HD..(HEADS + KV_HEADS + kh + 1) * HD]);
                }
            }
            let scale = (HD as f64).sqrt().recip();
            let mut att = vec![vec![0.0f64; H]; b];
            for t in 0..b {
                let nkeys = nctx + if self.cfg.is_causal { t + 1 } else { b };
                for qh in 0..HEADS {
                    let kh = qh / (HEADS / KV_HEADS);
                    let q = &qs[t][qh * HD..(qh + 1) * HD];
                    let mut scores = Vec::with_capacity(nkeys);
                    let mut mx = f64::NEG_INFINITY;
                    for k in 0..nkeys {
                        let kv = if k < nctx { &self.kv_ring[li][(lo + k) % RING][kh * HD..(kh + 1) * HD] } else { &ks[k - nctx][kh * HD..(kh + 1) * HD] };
                        let s: f64 = q.iter().zip(kv).map(|(&a, &b)| a * b).sum::<f64>() * scale;
                        mx = mx.max(s);
                        scores.push(s);
                    }
                    let mut z = 0.0f64;
                    for s in &mut scores { *s = (*s - mx).exp(); z += *s; }
                    for d in 0..HD {
                        let mut acc = 0.0f64;
                        for k in 0..nkeys {
                            let vv = if k < nctx { self.v_ring[li][(lo + k) % RING][kh * HD + d] } else { vs[k - nctx][kh * HD + d] };
                            acc += scores[k] * vv;
                        }
                        att[t][qh * HD + d] = acc / z;
                    }
                }
            }
            let y: Vec<Vec<f64>> = att.iter().map(|r| ref_matvec(&lw.o, H, H, r)).collect();
            ref_conv_out(&y, &dyn_, &lw.ac_base, &mut h);
            xn = h.iter().map(|r| ref_rmsnorm(r, &lw.post_norm, eps)).collect();

            let mdyn: Vec<Vec<f64>> = xn.iter().map(|r| ref_matvec(&lw.mc_proj, 4 * CONVS, H, r)).collect();
            let mxc = ref_conv_in(&xn, &mdyn, &lw.mc_base);
            let my: Vec<Vec<f64>> = mxc.iter().map(|r| {
                let gu = ref_matvec(&lw.gu, 2 * MID, H, r);
                let mid: Vec<f64> = (0..MID).map(|c| { let g = gu[c]; (g / (1.0 + (-g).exp())) * gu[MID + c] }).collect();
                ref_matvec(&lw.down, H, MID, &mid)
            }).collect();
            ref_conv_out(&my, &mdyn, &lw.mc_base, &mut h);
            let nw = if li + 1 < LAYERS { &self.layers[li + 1].in_norm } else { &self.norm };
            xn = h.iter().map(|r| ref_rmsnorm(r, nw, eps)).collect();
        }
        let gates = xn[1..].iter().map(|r| ref_matvec(&self.sel_proj, RANK, H, r)).collect();
        (xn, gates)
    }
}

// ---------------------------------------------------------------- synthetic generator & standalone GPU test
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn f32(&mut self, amp: f32) -> f32 {
        (((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * amp
    }
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 2);
    for &x in v { b.extend_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes()); }
    b
}

fn q4_0_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() / 32 * 18);
    for blk in v.chunks_exact(32) {
        let mut mx = 0.0f32;
        for &x in blk { mx = mx.max(x.abs()); }
        let sf = f32_to_f16(mx / 7.0);
        let sc = f16_to_f32(sf);
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        b.extend_from_slice(&sf.to_le_bytes());
        let mut q = [0u8; 32];
        for i in 0..32 { q[i] = if sc > 0.0 { ((blk[i] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8 } else { 8 }; }
        for i in 0..16 { b.push((q[i] & 15) | ((q[i + 16] & 15) << 4)); }
    }
    b
}

fn make_synthetic(is_causal: bool, sel_bf16: bool, seed: u64) -> (MemSource, Config, Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut rng = Rng(seed);
    let mut map = HashMap::new();
    let mut add_bf16 = |name: &str, dims: Vec<usize>, amp: f32, bias: f32| {
        let n: usize = dims.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| bias + rng.f32(amp)).collect();
        map.insert(name.to_string(), (Dtype::Bf16, dims, bf16_bytes(&vals)));
    };
    add_bf16("fc.weight", vec![H, LAYERS * H], 0.02, 0.0);
    add_bf16("hidden_norm.weight", vec![H], 0.1, 1.0);
    add_bf16("norm.weight", vec![H], 0.1, 1.0);
    for i in 0..LAYERS {
        let p = |t: &str| format!("layers.{i}.{t}");
        add_bf16(&p("input_layernorm.weight"), vec![H], 0.1, 1.0);
        add_bf16(&p("post_attention_layernorm.weight"), vec![H], 0.1, 1.0);
        add_bf16(&p("attention_conv.base_kernel"), vec![2, 2, H], 0.1, 0.25);
        add_bf16(&p("attention_conv.kernel_projection.weight"), vec![4 * CONVS, H], 0.02, 0.0);
        add_bf16(&p("mlp_conv.base_kernel"), vec![2, 2, H], 0.1, 0.25);
        add_bf16(&p("mlp_conv.kernel_projection.weight"), vec![4 * CONVS, H], 0.02, 0.0);
        add_bf16(&p("self_attn.q_proj.weight"), vec![HEADS * HD, H], 0.03, 0.0);
        add_bf16(&p("self_attn.k_proj.weight"), vec![KV_HEADS * HD, H], 0.03, 0.0);
        add_bf16(&p("self_attn.v_proj.weight"), vec![KV_HEADS * HD, H], 0.03, 0.0);
        add_bf16(&p("self_attn.o_proj.weight"), vec![H, HEADS * HD], 0.03, 0.0);
        add_bf16(&p("self_attn.q_norm.weight"), vec![HD], 0.1, 1.0);
        add_bf16(&p("self_attn.k_norm.weight"), vec![HD], 0.1, 1.0);
        add_bf16(&p("mlp.gate_proj.weight"), vec![MID, H], 0.03, 0.0);
        add_bf16(&p("mlp.up_proj.weight"), vec![MID, H], 0.03, 0.0);
        add_bf16(&p("mlp.down_proj.weight"), vec![H, MID], 0.03, 0.0);
    }
    add_bf16("candidate_selector.hidden_projection.weight", vec![RANK, H], 0.03, 0.0);
    let make_cb = |amp: f32, salt: u64| -> (Dtype, Vec<u8>, Vec<Vec<f64>>) {
        let mut raw = vec![0.0f32; VOCAB * RANK];
        for r in 0..VOCAB {
            let base = ((r as u64).wrapping_mul(6364136223846793005).wrapping_add(salt) >> 40) as f32 / (1u64 << 24) as f32;
            for d in 0..RANK { raw[r * RANK + d] = (base + d as f32 * 0.071).sin() * amp; }
        }
        if sel_bf16 {
            let bytes = bf16_bytes(&raw);
            let f64s = (0..VOCAB).map(|r| (0..RANK).map(|d| bf16_to_f32(u16::from_le_bytes([bytes[(r * RANK + d) * 2], bytes[(r * RANK + d) * 2 + 1]])) as f64).collect()).collect();
            (Dtype::Bf16, bytes, f64s)
        } else {
            let bytes = q4_0_bytes(&raw);
            let mut f64s = Vec::with_capacity(VOCAB);
            for r in 0..VOCAB {
                let decoded = decode_to_f32(Dtype::Q4_0, &bytes[r * (RANK / 32 * 18)..(r + 1) * (RANK / 32 * 18)], RANK);
                f64s.push(decoded.into_iter().map(|x| x as f64).collect());
            }
            (Dtype::Q4_0, bytes, f64s)
        }
    };
    let (dt, pb, pf) = make_cb(0.2, 17);
    let (_, nb, nf) = make_cb(0.2, 91);
    map.insert("candidate_selector.predecessor_codebook".into(), (dt, vec![VOCAB, RANK], pb));
    map.insert("candidate_selector.successor_codebook".into(), (dt, vec![VOCAB, RANK], nb));
    (MemSource { map }, Config::synthetic(is_causal), pf, nf)
}

fn max_rel(a: &[f32], b: &[f64]) -> (f64, f64, f64) {
    let mut abs = 0.0f64;
    let mut rmax = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        abs = abs.max((x as f64 - y).abs());
        rmax = rmax.max(y.abs());
    }
    (abs, rmax, abs / rmax.max(1.0))
}

fn check_case(label: &str, src: &dyn WeightSource, cfg: Config, prev_cb: &[Vec<f64>], next_cb: &[Vec<f64>], s: &Stream, runner: &Runner, seq: &mut u32, timing: bool) -> Result<(), String> {
    let w = load_from_source(src, cfg.clone(), 4, *s)?;
    let mut rm = RefModel::from_source(src, cfg.clone(), true, use_q4_weights())?;
    let mut v = Vram::new();
    let mut slot0 = Slot::new(&mut v);
    let mut slot1 = Slot::new(&mut v);
    let mut slot_f32 = Slot::new(&mut v);
    let ev = Event::new();

    let mut rng = Rng(0xD1A5_2026);
    let make_emb = |rng: &mut Rng, b: usize| -> Vec<Vec<f64>> {
        (0..b).map(|_| (0..H).map(|_| rng.f32(0.5) as f64).collect()).collect()
    };

    let most = MAX_DRAFTS;
    let b = 1 + most;
    let dtaps = v.get(6 * TAP_STRIDE);

    // Stage A: pure f32 isolation check (no f16 GEMM; RefModel rounds KV ring entries to f16 to match GPU storage).
    let pending_a = 3usize;
    let tap_row_a = 1usize;
    let xa_f32_dev = v.get(pending_a * H * 4);
    let mut pend_rows_a = vec![vec![0u16; LAYERS * H]; pending_a];
    for slot in 0..LAYERS {
        let vals: Vec<f32> = (0..pending_a * H).map(|_| rng.f32(0.5)).collect();
        for t in 0..pending_a {
            for c in 0..H { pend_rows_a[t][slot * H + c] = f32_to_f16(vals[t * H + c]); }
        }
        s.copy_h2d(xa_f32_dev, vals.as_ptr() as *const u8, vals.len() * 4);
        runner.tap_decode(s, xa_f32_dev, dtaps, slot, tap_row_a, pending_a);
    }
    let emb = make_emb(&mut rng, b);
    let mut emb_st = vec![0.0f32; b * WIDE];
    for t in 0..b {
        for c in 0..H { emb_st[t * WIDE + c] = emb[t][c] as f32; }
    }
    runner.catch_up(s, &w, &mut slot_f32, dtaps + (tap_row_a * TAP_STRIDE) as Ptr, pending_a);
    s.copy_h2d(runner.buf.emb_st, emb_st.as_ptr() as *const u8, emb_st.len() * 4);
    runner.forward_block(s, &w, &slot_f32, b, slot_f32.next_pos, slot_f32.seen_lo);
    let mut xn_f32_gpu = vec![0.0f32; b * H];
    s.copy_d2h(xn_f32_gpu.as_mut_ptr() as *mut u8, runner.buf.xn, xn_f32_gpu.len() * 4);
    s.sync();
    rm.ingest(&pend_rows_a, 0, true);
    let (xn_f32_ref, _) = rm.forward(&emb);
    let flat_xn_f32_ref: Vec<f64> = xn_f32_ref.iter().flat_map(|r| r.iter().copied()).collect();
    let (f32_abs, f32_rmax, f32_rel) = max_rel(&xn_f32_gpu, &flat_xn_f32_ref);

    // Stage B: full prefill (f16 GEMM) + ring wrap 2070..2086 + two-Slot isolation + rewind + catch_up + draft + selector.
    let prompt_n = 16usize;
    let prompt_dev = v.get(prompt_n * LAYERS * H * 2);
    let xa_f16_dev = v.get(prompt_n * H * 2);
    let mut prompt_taps = vec![vec![0u16; LAYERS * H]; prompt_n];
    for slot in 0..LAYERS {
        let vals: Vec<u16> = (0..prompt_n * H).map(|_| f32_to_f16(rng.f32(0.5))).collect();
        for t in 0..prompt_n { prompt_taps[t][slot * H..(slot + 1) * H].copy_from_slice(&vals[t * H..(t + 1) * H]); }
        s.copy_h2d(xa_f16_dev, vals.as_ptr() as *const u8, vals.len() * 2);
        runner.tap_prefill(s, xa_f16_dev, prompt_dev, slot, 0, 0, prompt_n);
    }
    runner.remember_prefill(s, &w, &mut slot0, prompt_dev, 2070, prompt_n);
    rm.ingest(&prompt_taps, 2070, true);
    s.sync();

    let other_vals: Vec<u16> = (0..8 * LAYERS * H).map(|_| f32_to_f16(rng.f32(0.5))).collect();
    s.copy_h2d(prompt_dev, other_vals.as_ptr() as *const u8, other_vals.len() * 2);
    s.sync();
    runner.remember_prefill(s, &w, &mut slot1, prompt_dev, 50, 8);
    s.sync();

    let mut rslot = slot0;
    rslot.rewind(2080);
    if rslot.next_pos != 2080 || !rslot.ready(2080, 0) { ev.free(); return Err(format!("{label}: rewind to 2080 failed")); }
    rslot.rewind(rslot.seen_lo);
    if rslot.ready(rslot.seen_lo, 0) { ev.free(); return Err(format!("{label}: rewind to seen_lo stayed ready")); }

    let pending = 3usize;
    let tap_row = 1usize;
    let mut pend_rows = vec![vec![0u16; LAYERS * H]; pending];
    for slot in 0..LAYERS {
        let vals: Vec<f32> = (0..pending * H).map(|_| rng.f32(0.5)).collect();
        for t in 0..pending {
            for c in 0..H { pend_rows[t][slot * H + c] = f32_to_f16(vals[t * H + c]); }
        }
        s.copy_h2d(xa_f32_dev, vals.as_ptr() as *const u8, vals.len() * 4);
        runner.tap_decode(s, xa_f32_dev, dtaps, slot, tap_row, pending);
    }
    s.sync();

    let mut logits_host = vec![f32::NEG_INFINITY; most * LOGITS];
    let mut logits_ref = vec![vec![0.0f32; VOCAB]; most];
    for i in 0..most {
        for tok in 0..VOCAB {
            let val = if tok % 500 == (i * 37 + 11) % 500 { rng.f32(6.0) } else { rng.f32(1.0) - 4.0 };
            logits_host[i * LOGITS + tok] = val;
            logits_ref[i][tok] = val;
        }
    }
    let anchor = 42u32;
    *seq = seq.wrapping_add(1).max(1);
    let got = runner.draft(
        s, &w, &mut slot0, dtaps + (tap_row * TAP_STRIDE) as Ptr, pending, anchor, most, VOCAB, *seq,
        || s.hand_over(ev),
        |_ids, emb_dst, _dp, _n| { s.copy_h2d(emb_dst, emb_st.as_ptr() as *const u8, emb_st.len() * 4); },
        |_xn, ldst, _m| { s.copy_h2d(ldst, logits_host.as_ptr() as *const u8, logits_host.len() * 4); },
    );
    s.sync();
    rm.ingest(&pend_rows, 2070 + prompt_n, true);
    let (xn_ref, gate_ref) = rm.forward(&emb);

    let mut xn_gpu = vec![0.0f32; b * H];
    let mut gate_gpu = vec![0.0f32; most * RANK];
    s.copy_d2h(xn_gpu.as_mut_ptr() as *mut u8, runner.buf.xn, xn_gpu.len() * 4);
    s.copy_d2h(gate_gpu.as_mut_ptr() as *mut u8, runner.buf.gate, gate_gpu.len() * 4);
    s.sync();

    let flat_xn_ref: Vec<f64> = xn_ref.iter().flat_map(|r| r.iter().copied()).collect();
    let flat_gate_ref: Vec<f64> = gate_ref.iter().flat_map(|r| r.iter().copied()).collect();
    let (xn_abs, xn_rmax, xn_rel) = max_rel(&xn_gpu, &flat_xn_ref);
    let (gate_abs, gate_rmax, gate_rel) = max_rel(&gate_gpu, &flat_gate_ref);
    let want_sel = ref_select(&logits_ref, &gate_ref, prev_cb, next_cb, anchor);
    let mut prob_err = 0.0f64;
    let mut tok_mismatch = None;
    for i in 0..most {
        if got[i].0 != want_sel[i].0 && tok_mismatch.is_none() { tok_mismatch = Some(i); }
        prob_err = prob_err.max((got[i].1 - want_sel[i].1).abs() as f64);
    }

    let mut timing_str = String::new();
    if timing {
        let iters = 20;
        let t0 = Instant::now();
        for _ in 0..iters { runner.catch_up(s, &w, &mut slot1, dtaps + (tap_row * TAP_STRIDE) as Ptr, 3); }
        s.sync();
        let cu_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters { runner.forward_block(s, &w, &slot0, b, slot0.next_pos, slot0.seen_lo); }
        s.sync();
        let fw_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let t2 = Instant::now();
        for _ in 0..iters {
            *seq = seq.wrapping_add(1).max(1);
            let pa = DfPickArgs {
                logits: runner.buf.logits, seg: runner.buf.seg, cand: runner.buf.cand, unary: runner.buf.unary,
                gate: runner.buf.gate, prev_cb: w.prev_cb, next_cb: w.next_cb,
                host_ids: runner.buf.host_ids as Ptr, host_probs: runner.buf.host_probs as Ptr, flag: runner.buf.flag as Ptr,
                anchor, seq: *seq, most: most as i32, vocab: VOCAB as i32,
            };
            s.launch(runner.k.top, (SEGS as u32, most as u32), 256, &pa);
            s.launch(runner.k.pick, (most as u32, 1), 256, &pa);
            s.launch(if w.sel_bf16 { runner.k.select_bf16 } else { runner.k.select_q4 }, (1, 1), 256, &pa);
        }
        s.sync();
        let sel_ms = t2.elapsed().as_secs_f64() * 1e3 / iters as f64;
        timing_str = format!(", catch_up(3)={cu_ms:.2} ms, forward(B={b})={fw_ms:.2} ms, select={sel_ms:.2} ms");
    }
    ev.free();

    let diag = format!(
        "f32_xn={f32_abs:.2e}/{f32_rmax:.2} (rel={f32_rel:.2e}), xn={xn_abs:.2e}/{xn_rmax:.2} (rel={xn_rel:.2e}), gate={gate_abs:.2e}/{gate_rmax:.2} (rel={gate_rel:.2e}), prob={prob_err:.2e}{timing_str}"
    );
    if let Some(i) = tok_mismatch {
        return Err(format!("{label}: selector token[{i}] mismatch: gpu {:?} vs ref {:?} ({diag})", got, want_sel));
    }
    if f32_rel >= 5e-3 || xn_rel >= 5e-3 || gate_rel >= 5e-3 || prob_err >= 1e-3 {
        return Err(format!("{label}: FAIL ({diag})"));
    }
    println!("dflash-test ({label}): PASS ({diag})");
    Ok(())
}

fn load_cb_f64(src: &dyn WeightSource, name: &str) -> Result<Vec<Vec<f64>>, String> {
    let mut buf = Aligned::new();
    let info = src.info(name)?;
    let mut out = Vec::with_capacity(VOCAB);
    const CHUNK: usize = 8192;
    for r0 in (0..VOCAB).step_by(CHUNK) {
        let rows = CHUNK.min(VOCAB - r0);
        let raw = src.read_bytes(name, r0 * RANK, rows * RANK, &mut buf)?;
        let vals = decode_to_f32(info.dtype, &raw, rows * RANK);
        for r in 0..rows { out.push(vals[r * RANK..(r + 1) * RANK].iter().map(|&x| x as f64).collect()); }
    }
    Ok(out)
}

pub fn test(path: Option<&Path>) -> Result<(), String> {
    let s = Stream::new();
    let mut v = Vram::new();
    let buf = Buffers::alloc_vram(&mut v);
    let runner = Runner::new(buf, &s)?;
    let mut seq = 0u32;
    if let Some(p) = path {
        let src = Source::open(p)?;
        println!("dflash-test: checkpoint {} (causal={}, sel_bf16={}, q4_big={})", src.display(), src.cfg.is_causal, src.sel_bf16, use_q4_weights());
        let ws: Box<dyn WeightSource> = match &src.kind {
            SourceKind::Safetensors(fp) => Box::new(SafetensorsSource::open(fp)?),
            SourceKind::Gguf(fp) => Box::new(GgufSource { g: Gguf::open_draft(fp)? }),
        };
        let prev_cb = load_cb_f64(ws.as_ref(), "candidate_selector.predecessor_codebook")?;
        let next_cb = load_cb_f64(ws.as_ref(), "candidate_selector.successor_codebook")?;
        check_case("real checkpoint", ws.as_ref(), src.cfg.clone(), &prev_cb, &next_cb, &s, &runner, &mut seq, true)?;
        return Ok(());
    }
    for (label, causal, bf16, seed) in [
        ("causal bf16", true, true, 1),
        ("non-causal q4", false, false, 2),
    ] {
        let (ms, cfg, prev_cb, next_cb) = make_synthetic(causal, bf16, seed);
        check_case(label, &ms, cfg, &prev_cb, &next_cb, &s, &runner, &mut seq, false)?;
    }
    Ok(())
}

// ---------------------------------------------------------------- unit tests
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn temp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!("pyroclast-dflash-{}-{}-{}", std::process::id(), tag, NEXT.fetch_add(1, Relaxed)));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn config_validation_rules() {
        let ok = Config::synthetic(true);
        assert!(ok.validate().is_ok());
        assert!(Config::synthetic(false).validate().is_ok());
        let mut bad = ok.clone();
        bad.target_layer_ids = [1, 2, 3, 4, 5];
        assert!(bad.validate().is_err());
        let mut bad = ok.clone();
        bad.use_gemma_norm = true;
        assert!(bad.validate().is_err());
        let mut bad = ok.clone();
        bad.rope_is_neox_style = false;
        assert!(bad.validate().is_err());
        let mut bad = ok.clone();
        bad.mask_token_id = VOCAB as u32;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn q4_packing_roundtrip() {
        let mut map = HashMap::new();
        let vals: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in &vals { bytes.extend_from_slice(&v.to_le_bytes()); }
        map.insert("t".into(), (Dtype::F32, vec![2, 32], bytes));
        let src = MemSource { map };
        let mut buf = Aligned::new();
        let q = quantize_rows(&src, &[("t", 2)], 32, true, &mut buf).unwrap();
        assert_eq!(q.w.len(), 32);
        assert_eq!(q.s.len(), 2);
        for r in 0..2 {
            let sc = f16_to_f32(q.s[r]);
            for i in 0..16 {
                let b = q.w[r * 16 + i];
                let d0 = ((b & 15) as i32 - 8) as f32 * sc;
                let d1 = ((b >> 4) as i32 - 8) as f32 * sc;
                assert!((d0 - vals[r * 32 + 2 * i]).abs() <= sc * 0.55);
                assert!((d1 - vals[r * 32 + 2 * i + 1]).abs() <= sc * 0.55);
            }
        }
    }

    #[test]
    fn slot_lifecycle_and_wrap() {
        let mut s = Slot::default();
        assert!(!s.ready(10, 0));
        s.record_ingested(0, 100);
        assert!(s.ready(100, 0));
        assert!(s.ready(103, 3));
        assert!(!s.ready(104, 3));
        assert_eq!(s.window_lo(100), 0);
        s.record_ingested(2070, 16);
        assert_eq!((s.seen_lo, s.next_pos), (2070, 2086));
        assert_eq!(s.window_lo(2086), 2070);
        s.rewind(2080);
        assert_eq!((s.seen_lo, s.next_pos), (2070, 2080));
        assert!(s.ready(2080, 0));
        s.rewind(2070);
        assert_eq!((s.seen_lo, s.next_pos), (0, 0));
        assert!(!s.ready(2070, 0));
        s.record_ingested(0, 2000);
        s.record_ingested(2000, 200);
        assert_eq!((s.seen_lo, s.next_pos), (152, 2200));
        assert_eq!(s.window_lo(2200), 2200 - (WINDOW - 1));
    }

    #[test]
    fn safetensors_and_json_parsing() {
        let d = temp_dir("st");
        let cfg = r#"{
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 2048, "intermediate_size": 6144,
            "num_hidden_layers": 5, "num_attention_heads": 16,
            "num_key_value_heads": 2, "head_dim": 128, "vocab_size": 248320,
            "sliding_window": 2048, "block_size": 8, "rms_norm_eps": 1e-6,
            "rope_theta": 10000000, "is_causal": true,
            "dflash_config": {
                "target_layer_ids": [19, 23, 27, 31, 35],
                "mask_token_id": 248077, "conv_kernel_size": 2,
                "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16
            }
        }"#;
        std::fs::write(d.join("config.json"), cfg).unwrap();
        let hdr = r#"{"candidate_selector.predecessor_codebook":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
        let mut wt = Vec::new();
        wt.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        wt.extend_from_slice(hdr.as_bytes());
        wt.extend_from_slice(&[0u8; 8]);
        std::fs::write(d.join("model.safetensors"), wt).unwrap();

        let src = Source::open(&d).unwrap();
        assert!(src.sel_bf16 && src.cfg.is_causal);
        assert!(Source::is_dflash(&d));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn gguf_source_mapping_and_open() {
        let d = temp_dir("gguf");
        let p = d.join("dflash-qwen4.gguf");
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&15u64.to_le_bytes());
        let put_str = |b: &mut Vec<u8>, s: &str| { b.extend_from_slice(&(s.len() as u64).to_le_bytes()); b.extend_from_slice(s.as_bytes()); };
        let put_kv_str = |b: &mut Vec<u8>, k: &str, v: &str| { put_str(b, k); b.extend_from_slice(&8u32.to_le_bytes()); put_str(b, v); };
        let put_kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| { put_str(b, k); b.extend_from_slice(&4u32.to_le_bytes()); b.extend_from_slice(&v.to_le_bytes()); };
        put_kv_str(&mut b, "general.architecture", "dflash");
        put_kv_u32(&mut b, "dflash.embedding_length", H as u32);
        put_kv_u32(&mut b, "dflash.feed_forward_length", MID as u32);
        put_kv_u32(&mut b, "dflash.block_count", LAYERS as u32);
        put_kv_u32(&mut b, "dflash.attention.head_count", HEADS as u32);
        put_kv_u32(&mut b, "dflash.attention.head_count_kv", KV_HEADS as u32);
        put_kv_u32(&mut b, "dflash.attention.key_length", HD as u32);
        put_kv_u32(&mut b, "dflash.attention.sliding_window", WINDOW as u32);
        put_kv_u32(&mut b, "dflash.block_size", 8);
        put_kv_u32(&mut b, "dflash.conv_kernel_size", 2);
        put_kv_u32(&mut b, "dflash.conv_group_size", 16);
        put_kv_u32(&mut b, "dflash.selector_rank", RANK as u32);
        put_kv_u32(&mut b, "dflash.selector_top_k", TOP_K as u32);
        put_str(&mut b, "dflash.target_layers");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&(LAYERS as u64).to_le_bytes());
        for t in TARGET_LAYER_IDS { b.extend_from_slice(&(t as u32).to_le_bytes()); }
        put_kv_u32(&mut b, "tokenizer.ggml.mask_token_id", 248077);
        put_str(&mut b, "selector_predecessor.weight");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&32u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&Q4_0.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        let base = b.len().next_multiple_of(32);
        b.resize(base + 18, 0);
        std::fs::write(&p, b).unwrap();

        let src = Source::open(&p).unwrap();
        assert!(!src.sel_bf16);
        assert_eq!(gguf_name("layers.3.self_attn.q_proj.weight"), "blk.3.attn_q.weight");
        assert_eq!(gguf_name("candidate_selector.hidden_projection.weight"), "selector_hidden.weight");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn selector_chain_greedy_order() {
        let mut logits = vec![vec![-100.0f32; VOCAB]; 2];
        logits[0][5] = 1.0;
        logits[0][7] = 0.5;
        logits[1][9] = 1.0;
        logits[1][11] = 0.9;
        let mut prev_cb = vec![vec![0.0f64; RANK]; VOCAB];
        let mut next_cb = vec![vec![0.0f64; RANK]; VOCAB];
        prev_cb[1][0] = 1.0;
        next_cb[7][0] = 2.0;
        prev_cb[7][0] = 1.0;
        next_cb[11][0] = 1.0;
        let gates = vec![vec![1.0f64; RANK]; 2];
        let out = ref_select(&logits, &gates, &prev_cb, &next_cb, 1);
        assert_eq!(out[0].0, 7);
        assert_eq!(out[1].0, 11);
        assert!((out[0].1 - (1.0 / (1.0 + (-1.5f64).exp())) as f32).abs() < 1e-5);
    }
}
