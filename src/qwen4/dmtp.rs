// Qwen4 35B-A3B DMTP speculative decoding (Piggy12/Qwen4-35B-A3B-dmtp):
// Two-stage drafter combining 1 step of native MTP (T1 + h_MTP) with a 5-layer bidirectional
// 4-stream Hyper-Connection draft backbone (layers 0..3 sliding window 2048, layer 4 dynamic
// paged full-attention KV) and bilinear candidate selector over kernels/qwen4_dmtp.cpp.
use crate::gguf::{bf16_to_f32, f16_to_f32, f32_to_f16, open_raw, pread, Aligned};
use crate::hip::{self, Kernel, Module, Ptr, Stream};
use crate::json::J;
use crate::mem::{self, Vram};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering::*};
use std::sync::Mutex;
use std::time::Instant;

pub const H: usize = 2048;
pub const STREAMS: usize = 4;
pub const WIDE: usize = STREAMS * H; // 8192
pub const LOW: usize = 256;
pub const MID: usize = 512;
pub const HEADS: usize = 16;
pub const KV_HEADS: usize = 2;
pub const HD: usize = 256;
pub const ROPE_DIM: usize = 64;
pub const LAYERS: usize = 5;
pub const SWA_LAYERS: usize = 4;
pub const WINDOW: usize = 2048;
pub const RING: usize = WINDOW + 32; // 2080, multiple of 16
pub const PAGE: usize = 4096;
pub const MAX_PAGES: usize = 256; // up to 1M tokens of layer-4 full-attention KV
pub const PAGE_BYTES: usize = PAGE * KV_HEADS * HD * 2; // 4 MiB per K page, 4 MiB per V page
pub const BLOCK: usize = 8;
pub const MAX_TAIL: usize = 4; // VT = 6 -> [input, T1, T2, T3, T4, T5]
pub const MAX_DRAFTS: usize = 1 + MAX_TAIL; // 5
pub const TAPS: [usize; 4] = [1, 11, 21, 31]; // post-amix block indices for target layers [0, 10, 20, 30]; slot 4 = post-head_mix (layer 39)
pub const TARGET_LAYER_IDS: [usize; LAYERS] = [0, 10, 20, 30, 39];
pub const TAP_STRIDE: usize = WIDE * 4; // 32768 bytes == SHOWN in qwen4/graph.rs
pub const RANK: usize = 256;
pub const TOP_K: usize = 16;
pub const VOCAB: usize = 248320;
pub const LOGITS: usize = 262144;
pub const CONVS: usize = H / 16; // 128
pub const QKV_GATE: usize = (HEADS + 2 * KV_HEADS + HEADS) * HD; // 9216
pub const KV_DIM: usize = 2 * KV_HEADS * HD; // 1024
pub const SEGS: usize = (VOCAB + 8191) / 8192; // 31
pub const DM_SPLIT: usize = 16;
pub const SUB: usize = 2048;
pub const CLIP_MLP: f32 = 1000.0;
const STAGE: usize = 8 << 20;
const ROPE_THETA_DEFAULT: f64 = 10_000_000.0;

pub fn mix_row(s: usize, h: usize) -> usize { (h >> 4) * 64 + s * 16 + (h & 15) }
pub fn prompt_tap_bytes(chunk: usize) -> usize { chunk * LAYERS * H * 2 }

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub swa_window_size: usize,
    pub block_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub is_causal: bool,
    pub target_layer_ids: [usize; LAYERS],
    pub mask_token_id: u32,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub mtp_rank: usize,
    pub mtp_eps: f32,
    pub clip_mlp_output: f32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

impl Config {
    pub fn synthetic() -> Config {
        Config {
            hidden_size: H,
            intermediate_size: MID,
            num_hidden_layers: LAYERS,
            num_attention_heads: HEADS,
            num_key_value_heads: KV_HEADS,
            head_dim: HD,
            vocab_size: VOCAB,
            swa_window_size: WINDOW,
            block_size: BLOCK,
            rms_norm_eps: 1e-6,
            rope_theta: ROPE_THETA_DEFAULT,
            partial_rotary_factor: 0.25,
            is_causal: false,
            target_layer_ids: TARGET_LAYER_IDS,
            mask_token_id: 248280,
            hc_count: STREAMS,
            hc_lowrank: LOW,
            mtp_rank: RANK,
            mtp_eps: 1e-6,
            clip_mlp_output: CLIP_MLP,
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: RANK,
            selector_top_k: TOP_K,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let eq = |name: &str, got: usize, want: usize| {
            if got == want { Ok(()) } else { Err(format!("dmtp config {name} = {got}, expected {want}")) }
        };
        eq("hidden_size", self.hidden_size, H)?;
        eq("intermediate_size", self.intermediate_size, MID)?;
        eq("num_hidden_layers", self.num_hidden_layers, LAYERS)?;
        eq("num_attention_heads", self.num_attention_heads, HEADS)?;
        eq("num_key_value_heads", self.num_key_value_heads, KV_HEADS)?;
        eq("head_dim", self.head_dim, HD)?;
        eq("vocab_size", self.vocab_size, VOCAB)?;
        eq("swa_window_size", self.swa_window_size, WINDOW)?;
        eq("block_size", self.block_size, BLOCK)?;
        eq("hc_count", self.hc_count, STREAMS)?;
        eq("hc_lowrank", self.hc_lowrank, LOW)?;
        eq("mtp_t1_residual_rank", self.mtp_rank, RANK)?;
        eq("conv_kernel_size", self.conv_kernel_size, 2)?;
        eq("conv_group_size", self.conv_group_size, 16)?;
        eq("selector_rank", self.selector_rank, RANK)?;
        eq("selector_top_k", self.selector_top_k, TOP_K)?;
        if self.is_causal { return Err("dmtp requires is_causal = false".into()); }
        if (self.partial_rotary_factor - 0.25).abs() > 1e-6 {
            return Err(format!("dmtp partial_rotary_factor = {}, expected 0.25", self.partial_rotary_factor));
        }
        if self.target_layer_ids != TARGET_LAYER_IDS {
            return Err(format!("dmtp target_layer_ids = {:?}, expected {:?}", self.target_layer_ids, TARGET_LAYER_IDS));
        }
        if self.mask_token_id as usize >= VOCAB {
            return Err(format!("dmtp mask_token_id = {} is outside vocab {VOCAB}", self.mask_token_id));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 || !self.mtp_eps.is_finite() || self.mtp_eps <= 0.0 {
            return Err("dmtp rms_norm_eps / mtp_eps must be positive and finite".into());
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err("dmtp rope_theta must be positive and finite".into());
        }
        if !self.clip_mlp_output.is_finite() || self.clip_mlp_output < 0.0 {
            return Err("dmtp clip_mlp_output must be non-negative and finite".into());
        }
        Ok(())
    }

    fn from_json(text: &str) -> Result<Config, String> {
        let j = J::parse(text)?;
        let archs = j.get("architectures").map(J::arr).unwrap_or(&[]);
        if !archs.iter().any(|a| matches!(a.str(), Some("DFlash2DraftModel" | "Qwen4DMTPT1DraftModel"))) {
            return Err("dmtp config.json: architectures does not contain DFlash2DraftModel or Qwen4DMTPT1DraftModel".into());
        }
        let df = j.get("dflash_config").ok_or("dmtp config.json: missing dflash_config")?;
        let flag = |o: &J, k: &str| o.get(k).is_some_and(|v| *v == J::Bool(true));
        if !flag(df, "mtp_prefix") && !flag(df, "mtp") {
            return Err("dmtp config.json: not a DMTP checkpoint (missing mtp_prefix/mtp)".into());
        }
        if !flag(df, "use_hc") { return Err("dmtp config.json: use_hc must be true".into()); }
        if !flag(df, "hc_per_branch_norm") { return Err("dmtp config.json: hc_per_branch_norm must be true".into()); }
        if !flag(df, "use_final_hc_mixer") { return Err("dmtp config.json: use_final_hc_mixer must be true".into()); }
        if flag(df, "has_final_layernorm") { return Err("dmtp config.json: has_final_layernorm must be false".into()); }
        if !flag(df, "use_attn_output_gate") { return Err("dmtp config.json: use_attn_output_gate must be true".into()); }
        if !flag(df, "conv_base_kernel_identity_folded") { return Err("dmtp config.json: conv_base_kernel_identity_folded must be true".into()); }
        if flag(df, "mtp_t1_residual_norm_zero_centered_gamma") {
            return Err("dmtp config.json: mtp_t1_residual_norm_zero_centered_gamma must be false".into());
        }
        if df.get("feature_source").and_then(J::str) != Some("post_next_hc_mix") {
            return Err("dmtp config.json: feature_source must be post_next_hc_mix".into());
        }
        let zcg = df.get("zero_centered_gamma").ok_or("dmtp config.json: missing zero_centered_gamma")?;
        for k in ["block_norms", "hidden_norm", "hc_norm"] {
            if !flag(zcg, k) { return Err(format!("dmtp config.json: zero_centered_gamma.{k} must be true")); }
        }
        let ltypes: Vec<&str> = j.get("layer_types").map(J::arr).unwrap_or(&[]).iter().filter_map(J::str).collect();
        let want_ltypes = ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"];
        if ltypes.as_slice() != want_ltypes {
            return Err(format!("dmtp config.json: layer_types = {ltypes:?}, expected {want_ltypes:?}"));
        }
        let u = |o: &J, k: &str| o.get(k).and_then(J::num).map(|v| v as usize).ok_or_else(|| format!("dmtp config.json: missing {k}"));
        let tids_v: Vec<usize> = df.get("target_layer_ids").map(J::arr).unwrap_or(&[]).iter().filter_map(|x| x.num().map(|v| v as usize)).collect();
        let target_layer_ids: [usize; LAYERS] = tids_v.try_into().map_err(|v: Vec<usize>| format!("dmtp config.json: expected {LAYERS} target_layer_ids, found {v:?}"))?;
        let cfg = Config {
            hidden_size: u(&j, "hidden_size")?,
            intermediate_size: u(&j, "intermediate_size")?,
            num_hidden_layers: u(&j, "num_hidden_layers")?,
            num_attention_heads: u(&j, "num_attention_heads")?,
            num_key_value_heads: u(&j, "num_key_value_heads")?,
            head_dim: u(&j, "head_dim")?,
            vocab_size: u(&j, "vocab_size")?,
            swa_window_size: df.get("swa_window_size").and_then(J::num).map(|v| v as usize).unwrap_or(WINDOW),
            block_size: df.get("block_size").or_else(|| j.get("block_size")).and_then(J::num).map(|v| v as usize).unwrap_or(BLOCK),
            rms_norm_eps: j.get("rms_norm_eps").and_then(J::num).unwrap_or(1e-6) as f32,
            rope_theta: j.get("rope_theta").and_then(J::num).unwrap_or(ROPE_THETA_DEFAULT),
            partial_rotary_factor: j.get("partial_rotary_factor").or_else(|| df.get("partial_rotary_factor")).and_then(J::num).unwrap_or(0.25),
            is_causal: flag(&j, "is_causal") || flag(df, "is_causal"),
            target_layer_ids,
            mask_token_id: u(df, "mask_token_id")? as u32,
            hc_count: u(df, "hc_count")?,
            hc_lowrank: u(df, "hc_lowrank")?,
            mtp_rank: df.get("mtp_t1_residual_rank").or_else(|| df.get("mtp_prefix_rank")).and_then(J::num).map(|v| v as usize).unwrap_or(RANK),
            mtp_eps: df.get("mtp_t1_residual_eps").and_then(J::num).unwrap_or(1e-6) as f32,
            clip_mlp_output: df.get("clip_mlp_output").and_then(J::num).unwrap_or(0.0) as f32,
            conv_kernel_size: u(df, "conv_kernel_size")?,
            conv_group_size: u(df, "conv_group_size")?,
            selector_rank: u(df, "selector_rank")?,
            selector_top_k: u(df, "selector_top_k")?,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

// ---------------------------------------------------------------- weight source (safetensors + synthetic)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dtype { Bf16, F16, F32 }

impl Dtype {
    fn from_safetensors(s: &str) -> Result<Dtype, String> {
        match s {
            "BF16" => Ok(Dtype::Bf16),
            "F16" => Ok(Dtype::F16),
            "F32" => Ok(Dtype::F32),
            other => Err(format!("dmtp safetensors: unsupported dtype {other}")),
        }
    }
    fn bytes_of(self, n: usize) -> usize {
        match self { Dtype::Bf16 | Dtype::F16 => n * 2, Dtype::F32 => n * 4 }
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
        let mut out = Vec::with_capacity(elem_count);
        match info.dtype {
            Dtype::Bf16 => for c in raw.chunks_exact(2) { out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))); },
            Dtype::F16 => for c in raw.chunks_exact(2) { out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]]))); },
            Dtype::F32 => for c in raw.chunks_exact(4) { out.push(f32::from_le_bytes(c.try_into().unwrap())); },
        }
        Ok(out)
    }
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
        let t = self.tensors.get(name).ok_or_else(|| format!("dmtp safetensors: missing tensor {name}"))?;
        Ok(Info { dtype: t.dtype, dims: t.dims.clone() })
    }
    fn read_bytes(&self, name: &str, elem_off: usize, elem_count: usize, buf: &mut Aligned) -> Result<Vec<u8>, String> {
        let t = self.tensors.get(name).ok_or_else(|| format!("dmtp safetensors: missing tensor {name}"))?;
        let byte_off = t.dtype.bytes_of(elem_off);
        let byte_len = t.dtype.bytes_of(elem_count);
        if byte_off + byte_len > t.len { return Err(format!("dmtp safetensors: out-of-bounds read on {name}")); }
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
pub struct Source { path: PathBuf, pub cfg: Config }

impl Source {
    /// Fast header-only check (no GPU touch, no weight load).
    pub fn is_dmtp(path: &Path) -> bool {
        let cfg_p = if path.is_dir() {
            path.join("config.json")
        } else if path.file_name().is_some_and(|n| n == "model.safetensors") {
            path.parent().unwrap_or(Path::new(".")).join("config.json")
        } else {
            return false;
        };
        let Ok(text) = std::fs::read_to_string(&cfg_p) else { return false };
        let Ok(j) = J::parse(&text) else { return false };
        let Some(df) = j.get("dflash_config") else { return false };
        let flag = |k: &str| df.get(k).is_some_and(|v| *v == J::Bool(true));
        flag("mtp_prefix") || flag("mtp") || flag("use_hc")
    }

    pub fn open(path: &Path) -> Result<Source, String> {
        let dir = if path.is_dir() {
            path
        } else if path.file_name().is_some_and(|n| n == "model.safetensors") {
            path.parent().unwrap_or(Path::new("."))
        } else {
            return Err(format!("{}: expected DMTP directory with config.json and model.safetensors", path.display()));
        };
        let cfg_p = dir.join("config.json");
        let wt_p = dir.join("model.safetensors");
        if !cfg_p.is_file() || !wt_p.is_file() {
            return Err(format!("{}: missing config.json or model.safetensors", dir.display()));
        }
        let text = std::fs::read_to_string(&cfg_p).map_err(|e| format!("{}: {e}", cfg_p.display()))?;
        let cfg = Config::from_json(&text)?;
        let st = SafetensorsSource::open(&wt_p)?;
        if st.info("candidate_selector.predecessor_codebook")?.dtype != Dtype::Bf16 {
            return Err("dmtp selector codebook must be BF16".into());
        }
        Ok(Source { path: wt_p, cfg })
    }

    pub fn display(&self) -> String { self.path.display().to_string() }

    pub fn estimated_bytes(&self) -> (usize, usize) {
        let bf16 = |n: usize, k: usize| n * k * 2;
        let hc = bf16(LOW, WIDE) + bf16(WIDE, LOW);
        let per_layer = 2 * hc + bf16(QKV_GATE, H) + bf16(H, H) + 2 * bf16(4 * CONVS, H) + bf16(2 * MID, H) + bf16(H, MID);
        let dense = bf16(H, LAYERS * H) + bf16(RANK, H) + bf16(H, RANK) + hc + LAYERS * per_layer + bf16(RANK, H);
        let floats = (2 * H + WIDE + LAYERS * (2 * WIDE + 8 * WIDE + 8 * H + 2 * HD)) * 4 + (ROPE_DIM / 2) * 8;
        let vram = dense + floats + (24 << 20);
        let host = (2 * VOCAB * RANK * 2).next_multiple_of(4096);
        (vram, host)
    }

    /// Loads weights into VRAM and page-locked host RAM using `s` (opens zero extra HIP streams).
    pub fn load(&self, threads: usize, s: Stream) -> Result<Weights, String> {
        let st = SafetensorsSource::open(&self.path)?;
        load_from_source(&st, self.cfg.clone(), threads, s)
    }
}

// ---------------------------------------------------------------- weights
#[derive(Clone, Copy)]
pub struct MatBf16 { pub w: Ptr, pub n: usize, pub k: usize }

#[derive(Clone, Copy)]
pub struct HcWeights { pub norm: Ptr, pub down: MatBf16, pub up: MatBf16, pub inject: Ptr }

pub struct LayerWeights {
    pub attn_hc: HcWeights,
    pub attn_conv_base: Ptr,
    pub attn_conv_proj: MatBf16,
    pub qkv_gate: MatBf16,
    pub kv: MatBf16, // zero-copy slice of qkv_gate starting at row HEADS * HD (4096)
    pub q_norm: Ptr,
    pub k_norm: Ptr,
    pub o: MatBf16,
    pub mlp_hc: HcWeights,
    pub mlp_conv_base: Ptr,
    pub mlp_conv_proj: MatBf16,
    pub gate_up: MatBf16,
    pub down: MatBf16,
}

pub struct Weights {
    pub cfg: Config,
    pub fc: MatBf16,
    pub hidden_norm: Ptr,
    pub mtp_norm: Ptr,
    pub mtp_down: MatBf16,
    pub mtp_proj: MatBf16,
    pub layers: Vec<LayerWeights>,
    pub head_hc: HcWeights,
    pub sel_proj: MatBf16,
    pub prev_cb: Ptr,
    pub next_cb: Ptr,
    pub inv_freq: Ptr,
    pub vram: usize,
    pub host: usize,
}
unsafe impl Send for Weights {}
unsafe impl Sync for Weights {}

struct Bf16Mat { bytes: Vec<u8>, n: usize, k: usize }

fn f32_to_bf16_rne(x: f32) -> u16 {
    let u = x.to_bits();
    (u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1) >> 16) as u16
}

fn load_bf16_rows(src: &dyn WeightSource, parts: &[(&str, usize)], k: usize, reorder_mix: bool, buf: &mut Aligned) -> Result<Bf16Mat, String> {
    let n: usize = parts.iter().map(|p| p.1).sum();
    if k % 32 != 0 { return Err(format!("dmtp bf16: K={k} is not a multiple of 32")); }
    let row_bytes = k * 2;
    let mut out = vec![0u8; n * row_bytes];
    let mut r0 = 0usize;
    for &(name, rows) in parts {
        let info = src.info(name)?;
        if info.count() != rows * k {
            return Err(format!("dmtp tensor {name}: expected {rows}x{k} ({}), got {:?}", rows * k, info.dims));
        }
        let raw = if info.dtype == Dtype::Bf16 {
            src.read_bytes(name, 0, rows * k, buf)?
        } else {
            let vals = src.read_f32(name, 0, rows * k, buf)?;
            let mut b = Vec::with_capacity(rows * row_bytes);
            for v in vals { b.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes()); }
            b
        };
        if reorder_mix {
            for r in 0..rows {
                let dst_r = mix_row(r / H, r % H);
                out[dst_r * row_bytes..(dst_r + 1) * row_bytes].copy_from_slice(&raw[r * row_bytes..(r + 1) * row_bytes]);
            }
        } else {
            out[r0 * row_bytes..(r0 + rows) * row_bytes].copy_from_slice(&raw);
        }
        r0 += rows;
    }
    Ok(Bf16Mat { bytes: out, n, k })
}

fn upload_bytes(s: &Stream, stage: *mut u8, dst: Ptr, src: &[u8]) {
    for (i, chunk) in src.chunks(STAGE).enumerate() {
        unsafe { std::ptr::copy_nonoverlapping(chunk.as_ptr(), stage, chunk.len()); }
        s.copy_h2d(dst + (i * STAGE) as Ptr, stage, chunk.len());
        s.sync();
    }
}

fn upload_bf16(v: &mut Vram, s: &Stream, stage: *mut u8, m: &Bf16Mat) -> MatBf16 {
    let wp = v.get(m.bytes.len());
    upload_bytes(s, stage, wp, &m.bytes);
    MatBf16 { w: wp, n: m.n, k: m.k }
}

fn upload_f32(v: &mut Vram, s: &Stream, stage: *mut u8, vals: &[f32]) -> Ptr {
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    let p = v.get(bytes.len());
    upload_bytes(s, stage, p, bytes);
    p
}

fn load_from_source(src: &dyn WeightSource, cfg: Config, threads: usize, s: Stream) -> Result<Weights, String> {
    cfg.validate()?;
    let mut specs: Vec<(usize, Vec<(String, usize)>, usize, bool)> = Vec::new();
    let mut id = 0usize;
    let mut add = |parts: Vec<(String, usize)>, k: usize, mix: bool| { let cur = id; specs.push((cur, parts, k, mix)); id += 1; cur };
    let fc_id = add(vec![("fc.weight".into(), H)], LAYERS * H, false);
    let mtp_d_id = add(vec![("mtp_prefix_conditioner.down_proj.weight".into(), RANK)], H, false);
    let mtp_p_id = add(vec![("mtp_prefix_conditioner.proj.weight".into(), H)], RANK, false);
    let mut layer_ids = Vec::with_capacity(LAYERS);
    for i in 0..LAYERS {
        let p = |tail: &str| format!("layers.{i}.{tail}");
        layer_ids.push((
            add(vec![(p("attn_hc.input_mix_weight_down.weight"), LOW)], WIDE, false),
            add(vec![(p("attn_hc.input_mix_weight_up.weight"), WIDE)], LOW, true),
            add(vec![(p("attention_conv.kernel_projection.weight"), 4 * CONVS)], H, false),
            add(vec![
                (p("self_attn.q_proj.weight"), HEADS * HD),
                (p("self_attn.k_proj.weight"), KV_HEADS * HD),
                (p("self_attn.v_proj.weight"), KV_HEADS * HD),
                (p("self_attn.output_gate_proj.weight"), HEADS * HD),
            ], H, false),
            add(vec![(p("self_attn.o_proj.weight"), H)], HEADS * HD, false),
            add(vec![(p("mlp_hc.input_mix_weight_down.weight"), LOW)], WIDE, false),
            add(vec![(p("mlp_hc.input_mix_weight_up.weight"), WIDE)], LOW, true),
            add(vec![(p("mlp_conv.kernel_projection.weight"), 4 * CONVS)], H, false),
            add(vec![(p("mlp.gate_proj.weight"), MID), (p("mlp.up_proj.weight"), MID)], H, false),
            add(vec![(p("mlp.down_proj.weight"), H)], MID, false),
        ));
    }
    let hhc_d_id = add(vec![("hc_mixer.input_mix_weight_down.weight".into(), LOW)], WIDE, false);
    let hhc_u_id = add(vec![("hc_mixer.input_mix_weight_up.weight".into(), WIDE)], LOW, true);
    let sel_id = add(vec![("candidate_selector.hidden_projection.weight".into(), RANK)], H, false);

    let mats: Mutex<Vec<Option<Bf16Mat>>> = Mutex::new((0..id).map(|_| None).collect());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let err: Mutex<Option<String>> = Mutex::new(None);
    let nt = threads.clamp(1, 8).min(specs.len());
    std::thread::scope(|sc| {
        for _ in 0..nt {
            sc.spawn(|| {
                let mut buf = Aligned::new();
                while let Some(&(qid, ref parts, k, mix)) = specs.get(next.fetch_add(1, Relaxed)) {
                    if err.lock().unwrap().is_some() { break; }
                    let refs: Vec<(&str, usize)> = parts.iter().map(|(n, r)| (n.as_str(), *r)).collect();
                    match load_bf16_rows(src, &refs, k, mix, &mut buf) {
                        Ok(q) => mats.lock().unwrap()[qid] = Some(q),
                        Err(e) => { *err.lock().unwrap() = Some(e); break; }
                    }
                }
            });
        }
    });
    if let Some(e) = err.into_inner().unwrap() { return Err(e); }
    let mut mats = mats.into_inner().unwrap();
    let take = |qs: &mut [Option<Bf16Mat>], i: usize| qs[i].take().unwrap();

    let mut v = Vram::new();
    let stage = hip::host_alloc(STAGE, false);
    let mut buf = Aligned::new();
    let mut load_vec = |v: &mut Vram, name: &str, expect: usize, zero_centered: bool| -> Result<Ptr, String> {
        let info = src.info(name)?;
        if info.count() != expect { return Err(format!("dmtp tensor {name}: expected {expect}, got {:?}", info.dims)); }
        let mut vals = src.read_f32(name, 0, expect, &mut buf)?;
        if zero_centered { for x in &mut vals { *x += 1.0; } }
        Ok(upload_f32(v, &s, stage, &vals))
    };

    let fc = upload_bf16(&mut v, &s, stage, &take(&mut mats, fc_id));
    let hidden_norm = load_vec(&mut v, "hidden_norm.weight", H, true)?;
    let mtp_norm = load_vec(&mut v, "mtp_prefix_conditioner.norm.weight", H, false)?;
    let mtp_down = upload_bf16(&mut v, &s, stage, &take(&mut mats, mtp_d_id));
    let mtp_proj = upload_bf16(&mut v, &s, stage, &take(&mut mats, mtp_p_id));
    let mut layers = Vec::with_capacity(LAYERS);
    for (i, (ahd, ahu, ac, qkvg_i, o_i, mhd, mhu, mc, gu_i, d_i)) in layer_ids.into_iter().enumerate() {
        let p = |tail: &str| format!("layers.{i}.{tail}");
        let qkv_gate = upload_bf16(&mut v, &s, stage, &take(&mut mats, qkvg_i));
        let kv = MatBf16 {
            w: qkv_gate.w + (HEADS * HD * H * 2) as Ptr,
            n: KV_DIM,
            k: H,
        };
        let attn_hc = HcWeights {
            norm: load_vec(&mut v, &p("attn_hc.hc_norm.weight"), WIDE, true)?,
            down: upload_bf16(&mut v, &s, stage, &take(&mut mats, ahd)),
            up: upload_bf16(&mut v, &s, stage, &take(&mut mats, ahu)),
            inject: load_vec(&mut v, &p("attn_hc.block_inject_weight.weight"), STREAMS * WIDE, false)?,
        };
        let mlp_hc = HcWeights {
            norm: load_vec(&mut v, &p("mlp_hc.hc_norm.weight"), WIDE, true)?,
            down: upload_bf16(&mut v, &s, stage, &take(&mut mats, mhd)),
            up: upload_bf16(&mut v, &s, stage, &take(&mut mats, mhu)),
            inject: load_vec(&mut v, &p("mlp_hc.block_inject_weight.weight"), STREAMS * WIDE, false)?,
        };
        layers.push(LayerWeights {
            attn_hc,
            attn_conv_base: load_vec(&mut v, &p("attention_conv.base_kernel"), 4 * H, false)?,
            attn_conv_proj: upload_bf16(&mut v, &s, stage, &take(&mut mats, ac)),
            qkv_gate,
            kv,
            q_norm: load_vec(&mut v, &p("self_attn.q_norm.weight"), HD, true)?,
            k_norm: load_vec(&mut v, &p("self_attn.k_norm.weight"), HD, true)?,
            o: upload_bf16(&mut v, &s, stage, &take(&mut mats, o_i)),
            mlp_hc,
            mlp_conv_base: load_vec(&mut v, &p("mlp_conv.base_kernel"), 4 * H, false)?,
            mlp_conv_proj: upload_bf16(&mut v, &s, stage, &take(&mut mats, mc)),
            gate_up: upload_bf16(&mut v, &s, stage, &take(&mut mats, gu_i)),
            down: upload_bf16(&mut v, &s, stage, &take(&mut mats, d_i)),
        });
    }
    let head_hc = HcWeights {
        norm: load_vec(&mut v, "hc_mixer.hc_norm.weight", WIDE, true)?,
        down: upload_bf16(&mut v, &s, stage, &take(&mut mats, hhc_d_id)),
        up: upload_bf16(&mut v, &s, stage, &take(&mut mats, hhc_u_id)),
        inject: 0,
    };
    let sel_proj = upload_bf16(&mut v, &s, stage, &take(&mut mats, sel_id));
    let inv_vals: Vec<f64> = (0..ROPE_DIM / 2).map(|i| cfg.rope_theta.powf(-((2 * i) as f64) / ROPE_DIM as f64)).collect();
    let inv_freq = v.get(inv_vals.len() * 8);
    upload_bytes(&s, stage, inv_freq, unsafe { std::slice::from_raw_parts(inv_vals.as_ptr() as *const u8, inv_vals.len() * 8) });
    hip::host_free(stage);

    let pred_info = src.info("candidate_selector.predecessor_codebook")?;
    let next_info = src.info("candidate_selector.successor_codebook")?;
    if pred_info.dtype != Dtype::Bf16 || next_info.dtype != Dtype::Bf16 || pred_info.count() != VOCAB * RANK || next_info.count() != VOCAB * RANK {
        return Err(format!("dmtp selector codebooks mismatch: {:?} and {:?}", pred_info, next_info));
    }
    let each = VOCAB * RANK * 2;
    let host = (2 * each).next_multiple_of(4096);
    let (hp, hd) = mem::gpu_host(host)?;
    for (ci, name) in ["candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"].iter().enumerate() {
        let base = unsafe { hp.add(ci * each) };
        const CHUNK_ROWS: usize = 8192;
        for r0 in (0..VOCAB).step_by(CHUNK_ROWS) {
            let rows = CHUNK_ROWS.min(VOCAB - r0);
            let raw = src.read_bytes(name, r0 * RANK, rows * RANK, &mut buf)?;
            unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), base.add(r0 * RANK * 2), raw.len()); }
        }
    }
    Ok(Weights {
        cfg, fc, hidden_norm, mtp_norm, mtp_down, mtp_proj, layers, head_hc,
        sel_proj, prev_cb: hd, next_cb: hd + each as Ptr, inv_freq, vram: v.total, host,
    })
}

// ---------------------------------------------------------------- dynamic paged layer-4 full-attention KV
enum PageMem { Vram(Ptr), Host(*mut u8, Ptr) }
impl PageMem {
    fn dev(&self) -> Ptr { match *self { PageMem::Vram(p) | PageMem::Host(_, p) => p } }
    fn free(self) {
        match self {
            PageMem::Vram(p) => hip::free(p),
            PageMem::Host(h, _) => hip::host_free(h),
        }
    }
}

#[derive(Default)]
pub struct FullKv {
    k_pages: Vec<PageMem>,
    v_pages: Vec<PageMem>,
    k_ptrs: Vec<Ptr>,
    v_ptrs: Vec<Ptr>,
    pub k_tbl: Ptr,
    pub v_tbl: Ptr,
}

impl FullKv {
    fn new(v: &mut Vram) -> FullKv {
        FullKv {
            k_pages: vec![], v_pages: vec![], k_ptrs: vec![], v_ptrs: vec![],
            k_tbl: v.get(MAX_PAGES * 8), v_tbl: v.get(MAX_PAGES * 8),
        }
    }
    pub fn pages(&self) -> usize { self.k_pages.len() }
    fn alloc_page() -> Result<PageMem, String> {
        match hip::try_malloc(PAGE_BYTES) {
            Ok(p) => Ok(PageMem::Vram(p)),
            Err(_) => {
                let (h, d) = mem::gpu_host(PAGE_BYTES)?;
                Ok(PageMem::Host(h, d))
            }
        }
    }
    pub fn ensure(&mut self, s: &Stream, need_tokens: usize) -> Result<(), String> {
        let need = need_tokens.div_ceil(PAGE).max(1);
        if need > MAX_PAGES { return Err(format!("dmtp layer-4 KV exceeds MAX_PAGES ({MAX_PAGES})")); }
        let old = self.k_pages.len();
        if old >= need { return Ok(()); }
        while self.k_pages.len() < need {
            let kp = Self::alloc_page()?;
            let vp = Self::alloc_page()?;
            self.k_ptrs.push(kp.dev());
            self.v_ptrs.push(vp.dev());
            self.k_pages.push(kp);
            self.v_pages.push(vp);
        }
        s.copy_h2d(self.k_tbl + (old * 8) as Ptr, self.k_ptrs[old..].as_ptr() as *const u8, (need - old) * 8);
        s.copy_h2d(self.v_tbl + (old * 8) as Ptr, self.v_ptrs[old..].as_ptr() as *const u8, (need - old) * 8);
        s.sync();
        Ok(())
    }
    pub fn shrink(&mut self, keep_pages: usize) {
        let keep = keep_pages.max(1);
        while self.k_pages.len() > keep {
            self.k_pages.pop().unwrap().free();
            self.v_pages.pop().unwrap().free();
            self.k_ptrs.pop();
            self.v_ptrs.pop();
        }
    }
}

impl Drop for FullKv {
    fn drop(&mut self) {
        for p in self.k_pages.drain(..) { p.free(); }
        for p in self.v_pages.drain(..) { p.free(); }
    }
}

#[derive(Default)]
pub struct Slot {
    pub swa: [(Ptr, Ptr); SWA_LAYERS],
    pub full: FullKv,
    pub seen_lo: usize,
    pub next_pos: usize,
}

impl Slot {
    pub fn from_ptrs(swa: [(Ptr, Ptr); SWA_LAYERS], k_tbl: Ptr, v_tbl: Ptr) -> Slot {
        Slot { swa, full: FullKv { k_pages: vec![], v_pages: vec![], k_ptrs: vec![], v_ptrs: vec![], k_tbl, v_tbl }, seen_lo: 0, next_pos: 0 }
    }
    pub fn alloc_ptrs(v: &mut Vram) -> ([(Ptr, Ptr); SWA_LAYERS], Ptr, Ptr) {
        let one = RING * KV_HEADS * HD * 2;
        (std::array::from_fn(|_| (v.get(one), v.get(one))), v.get(MAX_PAGES * 8), v.get(MAX_PAGES * 8))
    }
    pub fn new(v: &mut Vram) -> Slot {
        let (swa, k_tbl, v_tbl) = Self::alloc_ptrs(v);
        Self::from_ptrs(swa, k_tbl, v_tbl)
    }
    pub fn ready(&self, tokens_len: usize, pending: usize) -> bool {
        tokens_len > 0 && self.next_pos + pending == tokens_len
    }
    pub fn reset(&mut self) {
        self.seen_lo = 0;
        self.next_pos = 0;
        self.full.shrink(1);
    }
    pub fn rewind(&mut self, pos: usize) {
        if pos == 0 || pos < self.next_pos {
            if pos == 0 {
                self.reset();
            } else {
                self.next_pos = pos;
                self.seen_lo = self.seen_lo.min(pos);
                self.full.shrink(pos.div_ceil(PAGE) + 1);
            }
        }
    }
    pub fn record_ingested(&mut self, from_pos: usize, count: usize) {
        if count == 0 { return; }
        if from_pos != self.next_pos { self.seen_lo = from_pos; }
        self.next_pos = from_pos + count;
        self.seen_lo = self.seen_lo.max(self.next_pos.saturating_sub(WINDOW));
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
    xn: Ptr,
    lo: Ptr,
    inj: Ptr,
    mixed: Ptr,
    conv_dyn: Ptr,
    conv_in: Ptr,
    qkv_gate: Ptr,
    q_blk: Ptr,
    k_blk: Ptr,
    v_blk: Ptr,
    part: Ptr,
    dots: Ptr,
    att: Ptr,
    sub_out: Ptr,
    gu: Ptr,
    mid: Ptr,
    cond_norm: Ptr,
    cond_r: Ptr,
    cond_delta: Ptr,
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
            ctx_f16: v.get(SUB * H * 2),
            kv_f16: v.get(SUB * KV_DIM * 2),
            ctx_f32: v.get(6 * H * 4),
            kv_f32: v.get(6 * KV_DIM * 4),
            emb_st: v.get(BLOCK * WIDE * 4),
            xn: v.get(BLOCK * WIDE * 4),
            lo: v.get(BLOCK * LOW * 4),
            inj: v.get(BLOCK * STREAMS * 4),
            mixed: v.get(BLOCK * H * 4),
            conv_dyn: v.get(BLOCK * 4 * CONVS * 4),
            conv_in: v.get(BLOCK * H * 4),
            qkv_gate: v.get(BLOCK * QKV_GATE * 4),
            q_blk: v.get(BLOCK * HEADS * HD * 4),
            k_blk: v.get(BLOCK * KV_HEADS * HD * 4),
            v_blk: v.get(BLOCK * KV_HEADS * HD * 4),
            part: v.get(BLOCK * HEADS * DM_SPLIT * HD * 4),
            dots: v.get(BLOCK * HEADS * DM_SPLIT * 2 * 4),
            att: v.get(BLOCK * HEADS * HD * 4),
            sub_out: v.get(BLOCK * H * 4),
            gu: v.get(BLOCK * 2 * MID * 4),
            mid: v.get(BLOCK * MID * 4),
            cond_norm: v.get(H * 4),
            cond_r: v.get(RANK * 4),
            cond_delta: v.get(H * 4),
            gate: v.get(MAX_TAIL * RANK * 4),
            logits: v.get(MAX_TAIL * LOGITS * 4),
            seg: v.get(MAX_TAIL * SEGS * TOP_K * 8),
            cand: v.get(MAX_TAIL * TOP_K * 4),
            unary: v.get(MAX_TAIL * TOP_K * 4),
            ids_dev: v.get(64),
            dummy_past: v.get(256),
            ..Buffers::default()
        }
    }

    pub fn init_host(&mut self, s: &Stream) -> Result<(), String> {
        let none = vec![f32::NEG_INFINITY; MAX_TAIL * LOGITS];
        s.copy_h2d(self.logits, none.as_ptr() as _, none.len() * 4);
        s.sync();
        self.in_ids = hip::try_host_alloc(256, true)? as usize;
        self.host_ids = hip::try_host_alloc(256, true)? as usize;
        self.host_probs = hip::try_host_alloc(256, true)? as usize;
        self.flag = hip::try_host_alloc(4096, true)? as usize;
        Ok(())
    }
}

#[repr(C)] #[derive(Clone, Copy)] struct DmTapF32Args { xa: Ptr, dst: Ptr, slot: i32, tap_row: i32, stride_f16: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct DmTapF16Args { xa: Ptr, dst: Ptr, slot: i32, first_off: i32, dst_base: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct DmMulArgs { w: Ptr, x: Ptr, y: Ptr, in_stride: i32, out_stride: i32, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct DmGemmArgs { w: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, n: i32, stride: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct DmNormArgs { x: Ptr, w: Ptr, y: Ptr, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct DmAddT1Args { st: Ptr, delta: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct DmHcEnterArgs { st: Ptr, u: Ptr, inj: Ptr, norm: Ptr, winj: Ptr, xn: Ptr, inj2: Ptr, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct DmLowArgs { w: Ptr, x: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct DmMixArgs { w: Ptr, lo: Ptr, xn: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct DmConvArgs { x: Ptr, dyn_: Ptr, base: Ptr, o: Ptr, clip: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct DmSwigluArgs { gu: Ptr, mid: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct DmPrepCtxArgs { kv: Ptr, wk: Ptr, inv: Ptr, k_ring: Ptr, v_ring: Ptr, k_pages: Ptr, v_pages: Ptr, pos: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct DmPrepBlkArgs { qkv_gate: Ptr, wq: Ptr, wk: Ptr, inv: Ptr, q_blk: Ptr, k_blk: Ptr, v_blk: Ptr, pos: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct DmAttnArgs { q_blk: Ptr, k_ring: Ptr, v_ring: Ptr, k_pages: Ptr, v_pages: Ptr, k_blk: Ptr, v_blk: Ptr, qkv_gate: Ptr, part: Ptr, dots: Ptr, att: Ptr, ctx_len: i32, b: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct DmPickArgs { logits: Ptr, seg: Ptr, cand: Ptr, unary: Ptr, gate: Ptr, prev_cb: Ptr, next_cb: Ptr, host_ids: Ptr, host_probs: Ptr, flag: Ptr, anchor: u32, seq: u32, most: i32, pad: i32 }

#[derive(Clone, Copy)]
struct Kernels {
    tap_f32: Kernel,
    tap_f16: Kernel,
    mul_256_t1: Kernel,
    mul_512_t4: Kernel,
    mul_2048: [Kernel; 6],
    mul_4096_t4: Kernel,
    mul_10240_f16: [Kernel; 6],
    gemm_bf16: Kernel,
    norm_f32: Kernel,
    norm_f16: Kernel,
    add_t1_res: Kernel,
    hc_enter: Kernel,
    hc_low_t4: Kernel,
    hc_mix_t4: Kernel,
    conv_in: Kernel,
    conv_out: Kernel,
    swiglu: Kernel,
    prep_ctx_swa_f32: Kernel,
    prep_ctx_swa_f16: Kernel,
    prep_ctx_full_f32: Kernel,
    prep_ctx_full_f16: Kernel,
    prep_blk: Kernel,
    attn_swa: Kernel,
    attn_full: Kernel,
    attn_merge_gate: Kernel,
    top: Kernel,
    pick: Kernel,
    select_bf16: Kernel,
}

impl Kernels {
    fn new(m: &Module) -> Kernels {
        let per = |p: &str| std::array::from_fn(|i| m.get(&format!("{p}{}", i + 1)));
        Kernels {
            tap_f32: m.get("dm_tap_f32"),
            tap_f16: m.get("dm_tap_f16"),
            mul_256_t1: m.get("dm_mul_256_t1"),
            mul_512_t4: m.get("dm_mul_512_t4"),
            mul_2048: per("dm_mul_2048_t"),
            mul_4096_t4: m.get("dm_mul_4096_t4"),
            mul_10240_f16: per("dm_mul_10240_f16_t"),
            gemm_bf16: m.get("dm_gemm_bf16"),
            norm_f32: m.get("dm_norm_f32"),
            norm_f16: m.get("dm_norm_f16"),
            add_t1_res: m.get("dm_add_t1_res"),
            hc_enter: m.get("dm_hc_enter"),
            hc_low_t4: m.get("dm_hc_low_t4"),
            hc_mix_t4: m.get("dm_hc_mix_t4"),
            conv_in: m.get("dm_conv_in"),
            conv_out: m.get("dm_conv_out"),
            swiglu: m.get("dm_swiglu"),
            prep_ctx_swa_f32: m.get("dm_prep_ctx_swa_f32"),
            prep_ctx_swa_f16: m.get("dm_prep_ctx_swa_f16"),
            prep_ctx_full_f32: m.get("dm_prep_ctx_full_f32"),
            prep_ctx_full_f16: m.get("dm_prep_ctx_full_f16"),
            prep_blk: m.get("dm_prep_blk"),
            attn_swa: m.get("dm_attn_split_swa"),
            attn_full: m.get("dm_attn_split_full"),
            attn_merge_gate: m.get("dm_attn_merge_gate"),
            top: m.get("dm_top"),
            pick: m.get("dm_pick"),
            select_bf16: m.get("dm_select_bf16"),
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
        let module = Module::load(hip::gpu().qwen4m())?;
        let k = Kernels::new(&module);
        Ok(Runner { _module: module, k, buf })
    }

    pub fn tap_decode(&self, s: &Stream, xa: Ptr, dtaps: Ptr, slot: usize, tap_row: usize, n: usize) {
        s.launch(self.k.tap_f32, (n as u32, 1), 256, &DmTapF32Args { xa, dst: dtaps, slot: slot as i32, tap_row: tap_row as i32, stride_f16: (TAP_STRIDE / 2) as i32 });
    }

    pub fn tap_prefill(&self, s: &Stream, xa: Ptr, dst: Ptr, slot: usize, first_off: usize, dst_base: usize, n: usize) {
        s.launch(self.k.tap_f16, (n as u32, 1), 256, &DmTapF16Args { xa, dst, slot: slot as i32, first_off: first_off as i32, dst_base: dst_base as i32 });
    }

    fn mul_q8(&self, s: &Stream, mat: MatBf16, x: Ptr, y: Ptr, t: usize, in_stride: usize, out_stride: usize, f16_in: bool) {
        let (kern, th, gy) = match (mat.k, t, f16_in) {
            (256, 1, false) => (self.k.mul_256_t1, 32, 1),
            (512, BLOCK, false) => (self.k.mul_512_t4, 32, 2),
            (2048, BLOCK, false) => (self.k.mul_2048[3], 64, 2),
            (4096, BLOCK, false) => (self.k.mul_4096_t4, 128, 2),
            (2048, 1..=6, false) => (self.k.mul_2048[t - 1], 64, 1),
            (10240, 1..=6, true) => (self.k.mul_10240_f16[t - 1], 320, 1),
            (k, t, f) => panic!("dm_mul_bf16: unexpected K={k}, T={t}, f16={f}"),
        };
        s.launch(kern, (mat.n.div_ceil(4) as u32, gy), th, &DmMulArgs { w: mat.w, x, y, in_stride: in_stride as i32, out_stride: out_stride as i32, n: mat.n as i32 });
    }

    fn gemm_q8(&self, s: &Stream, mat: MatBf16, x: Ptr, y: Ptr, t: usize, stride: usize) {
        let (g, rows) = hip::tiles(t, mat.n);
        s.launch(self.k.gemm_bf16, g, 128, &DmGemmArgs { w: mat.w, x, y, t: t as i32, k: mat.k as i32, n: mat.n as i32, stride: stride as i32, rows: rows as i32 });
    }

    fn hc_mix(&self, s: &Stream, hc: HcWeights, xn: Ptr, y: Ptr) {
        let b = &self.buf;
        s.launch(self.k.hc_low_t4, ((LOW / 2) as u32, 2), 256, &DmLowArgs { w: hc.down.w, x: xn, y: b.lo });
        s.launch(self.k.hc_mix_t4, (H as u32, 2), 32, &DmMixArgs { w: hc.up.w, lo: b.lo, xn, y });
    }

    /// Materializes prompt context tokens into DMTP KV:
    /// - Layer 4 (full attention) gets ALL `count` tokens via dynamic pages.
    /// - Layers 0..3 (SWA) get the last `WINDOW` tokens.
    pub fn remember_prefill(&self, s: &Stream, w: &Weights, slot: &mut Slot, prompt_taps: Ptr, start_pos: usize, count: usize) -> Result<(), String> {
        if count == 0 { return Ok(()); }
        slot.full.ensure(s, start_pos + count)?;
        let b = &self.buf;
        let swa_start = count.saturating_sub(WINDOW);
        let mut off = 0usize;
        while off < count {
            let n = SUB.min(count - off);
            let src = prompt_taps + (off * LAYERS * H * 2) as Ptr;
            self.gemm_q8(s, w.fc, src, b.ctx_f16, n, H);
            s.launch(self.k.norm_f16, (n as u32, 1), 256, &DmNormArgs { x: b.ctx_f16, w: w.hidden_norm, y: b.ctx_f16, eps: w.cfg.rms_norm_eps });
            for (li, lw) in w.layers.iter().enumerate() {
                if li < SWA_LAYERS {
                    if off + n <= swa_start { continue; }
                    let s_from = swa_start.saturating_sub(off);
                    let s_n = n - s_from;
                    let x = b.ctx_f16 + (s_from * H * 2) as Ptr;
                    self.gemm_q8(s, lw.kv, x, b.kv_f16, s_n, KV_DIM);
                    s.launch(self.k.prep_ctx_swa_f16, (KV_HEADS as u32, s_n as u32), 256, &DmPrepCtxArgs {
                        kv: b.kv_f16, wk: lw.k_norm, inv: w.inv_freq,
                        k_ring: slot.swa[li].0, v_ring: slot.swa[li].1, k_pages: 0, v_pages: 0,
                        pos: (start_pos + off + s_from) as i32, eps: w.cfg.rms_norm_eps,
                    });
                } else {
                    self.gemm_q8(s, lw.kv, b.ctx_f16, b.kv_f16, n, KV_DIM);
                    s.launch(self.k.prep_ctx_full_f16, (KV_HEADS as u32, n as u32), 256, &DmPrepCtxArgs {
                        kv: b.kv_f16, wk: lw.k_norm, inv: w.inv_freq,
                        k_ring: 0, v_ring: 0, k_pages: slot.full.k_tbl, v_pages: slot.full.v_tbl,
                        pos: (start_pos + off) as i32, eps: w.cfg.rms_norm_eps,
                    });
                }
            }
            off += n;
        }
        slot.record_ingested(start_pos, count);
        Ok(())
    }

    pub fn catch_up(&self, s: &Stream, w: &Weights, slot: &mut Slot, taps_ptr: Ptr, n: usize) -> Result<(), String> {
        if n == 0 { return Ok(()); }
        slot.full.ensure(s, slot.next_pos + n)?;
        let mut done = 0usize;
        let b = &self.buf;
        while done < n {
            let c = (n - done).min(6);
            let src = taps_ptr + (done * TAP_STRIDE) as Ptr;
            self.mul_q8(s, w.fc, src, b.ctx_f32, c, TAP_STRIDE / 2, H, true);
            s.launch(self.k.norm_f32, (c as u32, 1), 256, &DmNormArgs { x: b.ctx_f32, w: w.hidden_norm, y: b.ctx_f32, eps: w.cfg.rms_norm_eps });
            for (li, lw) in w.layers.iter().enumerate() {
                self.mul_q8(s, lw.kv, b.ctx_f32, b.kv_f32, c, H, KV_DIM, false);
                if li < SWA_LAYERS {
                    s.launch(self.k.prep_ctx_swa_f32, (KV_HEADS as u32, c as u32), 256, &DmPrepCtxArgs {
                        kv: b.kv_f32, wk: lw.k_norm, inv: w.inv_freq,
                        k_ring: slot.swa[li].0, v_ring: slot.swa[li].1, k_pages: 0, v_pages: 0,
                        pos: slot.next_pos as i32, eps: w.cfg.rms_norm_eps,
                    });
                } else {
                    s.launch(self.k.prep_ctx_full_f32, (KV_HEADS as u32, c as u32), 256, &DmPrepCtxArgs {
                        kv: b.kv_f32, wk: lw.k_norm, inv: w.inv_freq,
                        k_ring: 0, v_ring: 0, k_pages: slot.full.k_tbl, v_pages: slot.full.v_tbl,
                        pos: slot.next_pos as i32, eps: w.cfg.rms_norm_eps,
                    });
                }
            }
            slot.record_ingested(slot.next_pos, c);
            done += c;
        }
        Ok(())
    }

    /// Runs the 5-layer bidirectional 4-stream HC draft forward on `buf.emb_st` (B = 8 tokens at `ctx_len`).
    /// Adds `W_proj * W_down * RMSNorm(h_mtp)` to all 4 streams of slot 1 before layer 0.
    /// Result lands in `buf.mixed` (`[8, H]`).
    pub fn forward_block(&self, s: &Stream, w: &Weights, slot: &Slot, h_mtp: Ptr, ctx_len: usize) {
        let buf = &self.buf;
        let eps = w.cfg.rms_norm_eps;
        s.launch(self.k.norm_f32, (1, 1), 256, &DmNormArgs { x: h_mtp, w: w.mtp_norm, y: buf.cond_norm, eps: w.cfg.mtp_eps });
        self.mul_q8(s, w.mtp_down, buf.cond_norm, buf.cond_r, 1, H, RANK, false);
        self.mul_q8(s, w.mtp_proj, buf.cond_r, buf.cond_delta, 1, RANK, H, false);
        s.launch(self.k.add_t1_res, (1, 1), 256, &DmAddT1Args { st: buf.emb_st, delta: buf.cond_delta });

        s.launch(self.k.hc_enter, (BLOCK as u32, 1), 256, &DmHcEnterArgs {
            st: buf.emb_st, u: 0, inj: 0, norm: w.layers[0].attn_hc.norm, winj: w.layers[0].attn_hc.inject,
            xn: buf.xn, inj2: buf.inj, eps,
        });
        for (li, lw) in w.layers.iter().enumerate() {
            self.hc_mix(s, lw.attn_hc, buf.xn, buf.mixed);
            self.mul_q8(s, lw.attn_conv_proj, buf.mixed, buf.conv_dyn, BLOCK, H, 4 * CONVS, false);
            s.launch(self.k.conv_in, (BLOCK as u32, 1), 256, &DmConvArgs { x: buf.mixed, dyn_: buf.conv_dyn, base: lw.attn_conv_base, o: buf.conv_in, clip: 0.0 });
            self.mul_q8(s, lw.qkv_gate, buf.conv_in, buf.qkv_gate, BLOCK, H, QKV_GATE, false);
            s.launch(self.k.prep_blk, ((HEADS + KV_HEADS) as u32, BLOCK as u32), 256, &DmPrepBlkArgs {
                qkv_gate: buf.qkv_gate, wq: lw.q_norm, wk: lw.k_norm, inv: w.inv_freq,
                q_blk: buf.q_blk, k_blk: buf.k_blk, v_blk: buf.v_blk, pos: ctx_len as i32, eps,
            });
            let (k_ring, v_ring, k_pages, v_pages, attn_k) = if li < SWA_LAYERS {
                (slot.swa[li].0, slot.swa[li].1, 0, 0, self.k.attn_swa)
            } else {
                (0, 0, slot.full.k_tbl, slot.full.v_tbl, self.k.attn_full)
            };
            let aa = DmAttnArgs {
                q_blk: buf.q_blk, k_ring, v_ring, k_pages, v_pages, k_blk: buf.k_blk, v_blk: buf.v_blk,
                qkv_gate: buf.qkv_gate, part: buf.part, dots: buf.dots, att: buf.att,
                ctx_len: ctx_len as i32, b: BLOCK as i32,
            };
            s.launch(attn_k, ((HEADS * DM_SPLIT) as u32, (BLOCK / 4) as u32), 32, &aa);
            s.launch(self.k.attn_merge_gate, (HEADS as u32, BLOCK as u32), 256, &aa);
            self.mul_q8(s, lw.o, buf.att, buf.sub_out, BLOCK, HEADS * HD, H, false);
            s.launch(self.k.conv_out, (BLOCK as u32, 1), 256, &DmConvArgs { x: buf.sub_out, dyn_: buf.conv_dyn, base: lw.attn_conv_base, o: buf.conv_in, clip: 0.0 });
            s.launch(self.k.hc_enter, (BLOCK as u32, 1), 256, &DmHcEnterArgs {
                st: buf.emb_st, u: buf.conv_in, inj: buf.inj, norm: lw.mlp_hc.norm, winj: lw.mlp_hc.inject,
                xn: buf.xn, inj2: buf.inj, eps,
            });

            self.hc_mix(s, lw.mlp_hc, buf.xn, buf.mixed);
            self.mul_q8(s, lw.mlp_conv_proj, buf.mixed, buf.conv_dyn, BLOCK, H, 4 * CONVS, false);
            s.launch(self.k.conv_in, (BLOCK as u32, 1), 256, &DmConvArgs { x: buf.mixed, dyn_: buf.conv_dyn, base: lw.mlp_conv_base, o: buf.conv_in, clip: 0.0 });
            self.mul_q8(s, lw.gate_up, buf.conv_in, buf.gu, BLOCK, H, 2 * MID, false);
            s.launch(self.k.swiglu, (BLOCK as u32, 1), 256, &DmSwigluArgs { gu: buf.gu, mid: buf.mid });
            self.mul_q8(s, lw.down, buf.mid, buf.sub_out, BLOCK, MID, H, false);
            s.launch(self.k.conv_out, (BLOCK as u32, 1), 256, &DmConvArgs { x: buf.sub_out, dyn_: buf.conv_dyn, base: lw.mlp_conv_base, o: buf.conv_in, clip: w.cfg.clip_mlp_output });
            let (next_norm, next_winj) = if li + 1 < LAYERS {
                (w.layers[li + 1].attn_hc.norm, w.layers[li + 1].attn_hc.inject)
            } else {
                (w.head_hc.norm, 0)
            };
            s.launch(self.k.hc_enter, (BLOCK as u32, 1), 256, &DmHcEnterArgs {
                st: buf.emb_st, u: buf.conv_in, inj: buf.inj, norm: next_norm, winj: next_winj,
                xn: buf.xn, inj2: if next_winj != 0 { buf.inj } else { 0 }, eps,
            });
        }
        self.hc_mix(s, w.head_hc, buf.xn, buf.mixed);
    }

    fn copy_f32(&self, s: &Stream, ptr: Ptr, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n];
        s.copy_d2h(out.as_mut_ptr() as *mut u8, ptr, n * 4);
        s.sync();
        out
    }

    fn debug_forward_block(
        &self,
        s: &Stream,
        w: &Weights,
        slot: &Slot,
        h_mtp: Ptr,
        ctx_len: usize,
        mut on_tensor: impl FnMut(&str, Vec<f32>),
    ) {
        let buf = &self.buf;
        let eps = w.cfg.rms_norm_eps;
        s.launch(self.k.norm_f32, (1, 1), 256, &DmNormArgs { x: h_mtp, w: w.mtp_norm, y: buf.cond_norm, eps: w.cfg.mtp_eps });
        self.mul_q8(s, w.mtp_down, buf.cond_norm, buf.cond_r, 1, H, RANK, false);
        self.mul_q8(s, w.mtp_proj, buf.cond_r, buf.cond_delta, 1, RANK, H, false);
        s.launch(self.k.add_t1_res, (1, 1), 256, &DmAddT1Args { st: buf.emb_st, delta: buf.cond_delta });
        on_tensor("cond_delta", self.copy_f32(s, buf.cond_delta, H));
        on_tensor("emb_st_slot1", self.copy_f32(s, buf.emb_st + (WIDE * 4) as Ptr, WIDE));

        s.launch(self.k.hc_enter, (BLOCK as u32, 1), 256, &DmHcEnterArgs {
            st: buf.emb_st, u: 0, inj: 0, norm: w.layers[0].attn_hc.norm, winj: w.layers[0].attn_hc.inject,
            xn: buf.xn, inj2: buf.inj, eps,
        });
        for (li, lw) in w.layers.iter().enumerate() {
            on_tensor(&format!("l{li}.attn.xn"), self.copy_f32(s, buf.xn, BLOCK * WIDE));
            on_tensor(&format!("l{li}.attn.inj"), self.copy_f32(s, buf.inj, BLOCK * STREAMS));
            self.hc_mix(s, lw.attn_hc, buf.xn, buf.mixed);
            on_tensor(&format!("l{li}.attn.mixed"), self.copy_f32(s, buf.mixed, BLOCK * H));
            self.mul_q8(s, lw.attn_conv_proj, buf.mixed, buf.conv_dyn, BLOCK, H, 4 * CONVS, false);
            on_tensor(&format!("l{li}.attn.conv_dyn"), self.copy_f32(s, buf.conv_dyn, BLOCK * 4 * CONVS));
            s.launch(self.k.conv_in, (BLOCK as u32, 1), 256, &DmConvArgs { x: buf.mixed, dyn_: buf.conv_dyn, base: lw.attn_conv_base, o: buf.conv_in, clip: 0.0 });
            on_tensor(&format!("l{li}.attn.conv_in"), self.copy_f32(s, buf.conv_in, BLOCK * H));
            self.mul_q8(s, lw.qkv_gate, buf.conv_in, buf.qkv_gate, BLOCK, H, QKV_GATE, false);
            on_tensor(&format!("l{li}.attn.qkv_gate"), self.copy_f32(s, buf.qkv_gate, BLOCK * QKV_GATE));
            s.launch(self.k.prep_blk, ((HEADS + KV_HEADS) as u32, BLOCK as u32), 256, &DmPrepBlkArgs {
                qkv_gate: buf.qkv_gate, wq: lw.q_norm, wk: lw.k_norm, inv: w.inv_freq,
                q_blk: buf.q_blk, k_blk: buf.k_blk, v_blk: buf.v_blk, pos: ctx_len as i32, eps,
            });
            on_tensor(&format!("l{li}.attn.q_blk"), self.copy_f32(s, buf.q_blk, BLOCK * HEADS * HD));
            on_tensor(&format!("l{li}.attn.k_blk"), self.copy_f32(s, buf.k_blk, BLOCK * KV_HEADS * HD));
            let (k_ring, v_ring, k_pages, v_pages, attn_k) = if li < SWA_LAYERS {
                (slot.swa[li].0, slot.swa[li].1, 0, 0, self.k.attn_swa)
            } else {
                (0, 0, slot.full.k_tbl, slot.full.v_tbl, self.k.attn_full)
            };
            let aa = DmAttnArgs {
                q_blk: buf.q_blk, k_ring, v_ring, k_pages, v_pages, k_blk: buf.k_blk, v_blk: buf.v_blk,
                qkv_gate: buf.qkv_gate, part: buf.part, dots: buf.dots, att: buf.att,
                ctx_len: ctx_len as i32, b: BLOCK as i32,
            };
            s.launch(attn_k, ((HEADS * DM_SPLIT) as u32, (BLOCK / 4) as u32), 32, &aa);
            s.launch(self.k.attn_merge_gate, (HEADS as u32, BLOCK as u32), 256, &aa);
            on_tensor(&format!("l{li}.attn.att"), self.copy_f32(s, buf.att, BLOCK * HEADS * HD));
            self.mul_q8(s, lw.o, buf.att, buf.sub_out, BLOCK, HEADS * HD, H, false);
            on_tensor(&format!("l{li}.attn.o"), self.copy_f32(s, buf.sub_out, BLOCK * H));
            s.launch(self.k.conv_out, (BLOCK as u32, 1), 256, &DmConvArgs { x: buf.sub_out, dyn_: buf.conv_dyn, base: lw.attn_conv_base, o: buf.conv_in, clip: 0.0 });
            on_tensor(&format!("l{li}.attn.conv_out"), self.copy_f32(s, buf.conv_in, BLOCK * H));
            s.launch(self.k.hc_enter, (BLOCK as u32, 1), 256, &DmHcEnterArgs {
                st: buf.emb_st, u: buf.conv_in, inj: buf.inj, norm: lw.mlp_hc.norm, winj: lw.mlp_hc.inject,
                xn: buf.xn, inj2: buf.inj, eps,
            });
            on_tensor(&format!("l{li}.post_attn.st"), self.copy_f32(s, buf.emb_st, BLOCK * WIDE));
            on_tensor(&format!("l{li}.mlp.xn"), self.copy_f32(s, buf.xn, BLOCK * WIDE));
            on_tensor(&format!("l{li}.mlp.inj"), self.copy_f32(s, buf.inj, BLOCK * STREAMS));

            self.hc_mix(s, lw.mlp_hc, buf.xn, buf.mixed);
            on_tensor(&format!("l{li}.mlp.mixed"), self.copy_f32(s, buf.mixed, BLOCK * H));
            self.mul_q8(s, lw.mlp_conv_proj, buf.mixed, buf.conv_dyn, BLOCK, H, 4 * CONVS, false);
            s.launch(self.k.conv_in, (BLOCK as u32, 1), 256, &DmConvArgs { x: buf.mixed, dyn_: buf.conv_dyn, base: lw.mlp_conv_base, o: buf.conv_in, clip: 0.0 });
            self.mul_q8(s, lw.gate_up, buf.conv_in, buf.gu, BLOCK, H, 2 * MID, false);
            on_tensor(&format!("l{li}.mlp.gu"), self.copy_f32(s, buf.gu, BLOCK * 2 * MID));
            s.launch(self.k.swiglu, (BLOCK as u32, 1), 256, &DmSwigluArgs { gu: buf.gu, mid: buf.mid });
            on_tensor(&format!("l{li}.mlp.mid"), self.copy_f32(s, buf.mid, BLOCK * MID));
            self.mul_q8(s, lw.down, buf.mid, buf.sub_out, BLOCK, MID, H, false);
            on_tensor(&format!("l{li}.mlp.down"), self.copy_f32(s, buf.sub_out, BLOCK * H));
            s.launch(self.k.conv_out, (BLOCK as u32, 1), 256, &DmConvArgs { x: buf.sub_out, dyn_: buf.conv_dyn, base: lw.mlp_conv_base, o: buf.conv_in, clip: w.cfg.clip_mlp_output });
            on_tensor(&format!("l{li}.mlp.conv_out"), self.copy_f32(s, buf.conv_in, BLOCK * H));
            let (next_norm, next_winj) = if li + 1 < LAYERS {
                (w.layers[li + 1].attn_hc.norm, w.layers[li + 1].attn_hc.inject)
            } else {
                (w.head_hc.norm, 0)
            };
            s.launch(self.k.hc_enter, (BLOCK as u32, 1), 256, &DmHcEnterArgs {
                st: buf.emb_st, u: buf.conv_in, inj: buf.inj, norm: next_norm, winj: next_winj,
                xn: buf.xn, inj2: if next_winj != 0 { buf.inj } else { 0 }, eps,
            });
            on_tensor(&format!("l{li}.post_mlp.st"), self.copy_f32(s, buf.emb_st, BLOCK * WIDE));
        }
        self.hc_mix(s, w.head_hc, buf.xn, buf.mixed);
        on_tensor("final.mixed", self.copy_f32(s, buf.mixed, BLOCK * H));
    }

    fn profile_block(&self, s: &Stream, w: &Weights, slot: &Slot, h_mtp: Ptr, ctx_len: usize, emb_st_h: &[f32]) -> String {
        let buf = &self.buf;
        let eps = w.cfg.rms_norm_eps;
        let lw0 = &w.layers[0];
        let lw4 = &w.layers[4];
        let reset = || s.copy_h2d(buf.emb_st, emb_st_h.as_ptr() as *const u8, emb_st_h.len() * 4);
        for _ in 0..5 {
            reset();
            self.forward_block(s, w, slot, h_mtp, ctx_len);
        }
        s.sync();
        const N: usize = 20;
        let time_ms = |f: &mut dyn FnMut()| -> f64 {
            f();
            s.sync();
            let t0 = Instant::now();
            for _ in 0..N { f(); }
            s.sync();
            t0.elapsed().as_secs_f64() * 1e3 / N as f64
        };
        let fw_ms = time_ms(&mut || { reset(); self.forward_block(s, w, slot, h_mtp, ctx_len); });
        let hc_ms = time_ms(&mut || {
            s.launch(self.k.hc_enter, (BLOCK as u32, 1), 256, &DmHcEnterArgs {
                st: buf.emb_st, u: 0, inj: 0, norm: lw0.attn_hc.norm, winj: lw0.attn_hc.inject, xn: buf.xn, inj2: buf.inj, eps,
            });
            self.hc_mix(s, lw0.attn_hc, buf.xn, buf.mixed);
            s.launch(self.k.hc_enter, (BLOCK as u32, 1), 256, &DmHcEnterArgs {
                st: buf.emb_st, u: 0, inj: 0, norm: lw0.mlp_hc.norm, winj: lw0.mlp_hc.inject, xn: buf.xn, inj2: buf.inj, eps,
            });
            self.hc_mix(s, lw0.mlp_hc, buf.xn, buf.mixed);
        });
        let conv_ms = time_ms(&mut || {
            self.mul_q8(s, lw0.attn_conv_proj, buf.mixed, buf.conv_dyn, BLOCK, H, 4 * CONVS, false);
            s.launch(self.k.conv_in, (BLOCK as u32, 1), 256, &DmConvArgs { x: buf.mixed, dyn_: buf.conv_dyn, base: lw0.attn_conv_base, o: buf.conv_in, clip: 0.0 });
            s.launch(self.k.conv_out, (BLOCK as u32, 1), 256, &DmConvArgs { x: buf.sub_out, dyn_: buf.conv_dyn, base: lw0.attn_conv_base, o: buf.conv_in, clip: 0.0 });
            self.mul_q8(s, lw0.mlp_conv_proj, buf.mixed, buf.conv_dyn, BLOCK, H, 4 * CONVS, false);
            s.launch(self.k.conv_in, (BLOCK as u32, 1), 256, &DmConvArgs { x: buf.mixed, dyn_: buf.conv_dyn, base: lw0.mlp_conv_base, o: buf.conv_in, clip: 0.0 });
            s.launch(self.k.conv_out, (BLOCK as u32, 1), 256, &DmConvArgs { x: buf.sub_out, dyn_: buf.conv_dyn, base: lw0.mlp_conv_base, o: buf.conv_in, clip: w.cfg.clip_mlp_output });
        });
        let qkv_ms = time_ms(&mut || {
            self.mul_q8(s, lw0.qkv_gate, buf.conv_in, buf.qkv_gate, BLOCK, H, QKV_GATE, false);
            s.launch(self.k.prep_blk, ((HEADS + KV_HEADS) as u32, BLOCK as u32), 256, &DmPrepBlkArgs {
                qkv_gate: buf.qkv_gate, wq: lw0.q_norm, wk: lw0.k_norm, inv: w.inv_freq,
                q_blk: buf.q_blk, k_blk: buf.k_blk, v_blk: buf.v_blk, pos: ctx_len as i32, eps,
            });
        });
        let aa0 = DmAttnArgs {
            q_blk: buf.q_blk, k_ring: slot.swa[0].0, v_ring: slot.swa[0].1, k_pages: 0, v_pages: 0,
            k_blk: buf.k_blk, v_blk: buf.v_blk, qkv_gate: buf.qkv_gate, part: buf.part, dots: buf.dots, att: buf.att,
            ctx_len: ctx_len as i32, b: BLOCK as i32,
        };
        let swa_ms = time_ms(&mut || {
            s.launch(self.k.attn_swa, ((HEADS * DM_SPLIT) as u32, (BLOCK / 4) as u32), 32, &aa0);
            s.launch(self.k.attn_merge_gate, (HEADS as u32, BLOCK as u32), 256, &aa0);
        });
        let aa4 = DmAttnArgs {
            q_blk: buf.q_blk, k_ring: 0, v_ring: 0, k_pages: slot.full.k_tbl, v_pages: slot.full.v_tbl,
            k_blk: buf.k_blk, v_blk: buf.v_blk, qkv_gate: buf.qkv_gate, part: buf.part, dots: buf.dots, att: buf.att,
            ctx_len: ctx_len as i32, b: BLOCK as i32,
        };
        let _ = lw4;
        let full_ms = time_ms(&mut || {
            s.launch(self.k.attn_full, ((HEADS * DM_SPLIT) as u32, (BLOCK / 4) as u32), 32, &aa4);
            s.launch(self.k.attn_merge_gate, (HEADS as u32, BLOCK as u32), 256, &aa4);
        });
        let o_ms = time_ms(&mut || {
            self.mul_q8(s, lw0.o, buf.att, buf.sub_out, BLOCK, HEADS * HD, H, false);
        });
        let mlp_ms = time_ms(&mut || {
            self.mul_q8(s, lw0.gate_up, buf.conv_in, buf.gu, BLOCK, H, 2 * MID, false);
            s.launch(self.k.swiglu, (BLOCK as u32, 1), 256, &DmSwigluArgs { gu: buf.gu, mid: buf.mid });
            self.mul_q8(s, lw0.down, buf.mid, buf.sub_out, BLOCK, MID, H, false);
        });
        format!("warm_fw={fw_ms:.2} ms (per-layer: hc={hc_ms:.3} conv={conv_ms:.3} qkv={qkv_ms:.3} swa={swa_ms:.3} full={full_ms:.3} o={o_ms:.3} mlp={mlp_ms:.3} ms)")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_tail(
        &self,
        s: &Stream,
        w: &Weights,
        slot: &Slot,
        h_mtp: Ptr,
        anchor: u32,
        t1: u32,
        most_tail: usize,
        seq: u32,
        flush: impl FnOnce(),
        embed: impl FnOnce(Ptr, Ptr, Ptr, usize),
        head: impl FnOnce(Ptr, Ptr, usize),
    ) -> Vec<(u32, f32)> {
        let most = most_tail.clamp(1, MAX_TAIL);
        let buf = &self.buf;
        let ctx_len = slot.next_pos;
        unsafe {
            let inp = buf.in_ids as *mut u32;
            *inp = anchor;
            *inp.add(1) = t1;
            for i in 2..BLOCK { *inp.add(i) = w.cfg.mask_token_id; }
        }
        s.copy_h2d(buf.ids_dev, buf.in_ids as *const u8, BLOCK * 4);
        embed(buf.ids_dev, buf.emb_st, buf.dummy_past, BLOCK);
        self.forward_block(s, w, slot, h_mtp, ctx_len);

        // Slot 1 (T1) predicts T2, slot 2 predicts T3, ..., slot `most` predicts T_{most+1}.
        let pred_h = buf.mixed + (H * 4) as Ptr;
        self.mul_q8(s, w.sel_proj, pred_h, buf.gate, most, H, RANK, false);
        head(pred_h, buf.logits, most);

        let pa = DmPickArgs {
            logits: buf.logits, seg: buf.seg, cand: buf.cand, unary: buf.unary,
            gate: buf.gate, prev_cb: w.prev_cb, next_cb: w.next_cb,
            host_ids: buf.host_ids as Ptr, host_probs: buf.host_probs as Ptr, flag: buf.flag as Ptr,
            anchor: t1, seq, most: most as i32, pad: 0,
        };
        s.launch(self.k.top, (SEGS as u32, most as u32), 256, &pa);
        s.launch(self.k.pick, (most as u32, 1), 256, &pa);
        s.launch(self.k.select_bf16, (1, 1), 256, &pa);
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

fn ref_silu(v: f64) -> f64 { v / (1.0 + (-v).exp()) }
fn ref_sigmoid(v: f64) -> f64 { 1.0 / (1.0 + (-v).exp()) }

fn ref_rope_partial(v: &[f64], pos: usize, inv: &[f64]) -> Vec<f64> {
    let mut o = v.to_vec();
    for d in 0..ROPE_DIM / 2 {
        let a = pos as f64 * inv[d];
        let (sn, cs) = a.sin_cos();
        o[d] = v[d] * cs - v[d + ROPE_DIM / 2] * sn;
        o[d + ROPE_DIM / 2] = v[d + ROPE_DIM / 2] * cs + v[d] * sn;
    }
    o
}

fn ref_conv_in(x: &[Vec<f64>], dyn_: &[Vec<f64>], base: &[f64]) -> Vec<Vec<f64>> {
    (0..x.len()).map(|t| (0..H).map(|c| {
        let g = c / 16;
        let mut v = (base[c] + dyn_[t][g]) * x[t][c];
        if t > 0 { v += (base[H + c] + dyn_[t][CONVS + g]) * x[t - 1][c]; }
        v
    }).collect()).collect()
}

fn ref_conv_out(y: &[Vec<f64>], dyn_: &[Vec<f64>], base: &[f64], clip: f64) -> Vec<Vec<f64>> {
    (0..y.len()).map(|t| (0..H).map(|c| {
        let g = c / 16;
        let mut v = (base[2 * H + c] + dyn_[t][2 * CONVS + g]) * y[t][c];
        if t > 0 { v += (base[3 * H + c] + dyn_[t][3 * CONVS + g]) * y[t - 1][c]; }
        if clip > 0.0 { v = v.clamp(-clip, clip); }
        v
    }).collect()).collect()
}

fn ref_selector_chain(
    anchor: u32,
    cand_ids: &[Vec<u32>],
    unary_logits: &[Vec<f64>],
    sel_h: &[Vec<f64>],
    pred_cb: &[Vec<f64>],
    next_cb: &[Vec<f64>],
) -> Vec<(u32, f64)> {
    let mut prev = anchor;
    let mut out = Vec::with_capacity(cand_ids.len());
    for i in 0..cand_ids.len() {
        let p_row = &pred_cb[prev as usize];
        let g = &sel_h[i];
        let vp: Vec<f64> = (0..RANK).map(|r| p_row[r] * g[r]).collect();
        let mut sc = vec![0.0f64; TOP_K];
        for j in 0..TOP_K {
            let n_row = &next_cb[cand_ids[i][j] as usize];
            let dot: f64 = (0..RANK).map(|r| n_row[r] * vp[r]).sum();
            sc[j] = unary_logits[i][j] + dot;
        }
        let mut bj = 0usize;
        for j in 1..TOP_K { if sc[j] > sc[bj] { bj = j; } }
        let mx = sc[bj];
        let z: f64 = sc.iter().map(|v| (v - mx).exp()).sum();
        let tok = cand_ids[i][bj];
        out.push((tok, 1.0 / z));
        prev = tok;
    }
    out
}

fn rel_diff(got: &[f32], want: &[f64]) -> (f64, f64, f64) {
    let mut max_abs = 0.0f64;
    let mut max_ref = 1e-12f64;
    for (&g, &w) in got.iter().zip(want) {
        max_abs = max_abs.max((g as f64 - w).abs());
        max_ref = max_ref.max(w.abs());
    }
    (max_abs, max_ref, max_abs / max_ref)
}

fn f32_to_bf16_bits(x: f32) -> u16 { (x.to_bits() >> 16) as u16 }

fn build_synthetic_source(scale: f32, mlp_spike: bool) -> (Config, MemSource) {
    let cfg = Config::synthetic();
    let mut seed = 0xD17F_2026_1227_0001u64;
    let next_f = |seed: &mut u64| {
        *seed ^= *seed << 13; *seed ^= *seed >> 7; *seed ^= *seed << 17;
        ((*seed >> 40) as f32 / 16777216.0) * 2.0 - 1.0
    };
    let mut map = HashMap::new();
    let add_bf16 = |map: &mut HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>, name: &str, dims: Vec<usize>, f: &mut dyn FnMut(usize) -> f32| {
        let n: usize = dims.iter().product();
        let mut bytes = Vec::with_capacity(n * 2);
        for i in 0..n { bytes.extend_from_slice(&f32_to_bf16_bits(f(i)).to_le_bytes()); }
        map.insert(name.to_string(), (Dtype::Bf16, dims, bytes));
    };
    let add_mat = |map: &mut HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>, seed: &mut u64, name: &str, rows: usize, cols: usize, mult: f32| {
        let s = mult / (cols as f32).sqrt();
        add_bf16(map, name, vec![rows, cols], &mut |_| next_f(seed) * s);
    };
    let add_norm = |map: &mut HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>, seed: &mut u64, name: &str, n: usize, zero_centered: bool| {
        let base = if zero_centered { 0.0 } else { 1.0 };
        add_bf16(map, name, vec![n], &mut |_| base + next_f(seed) * 0.1);
    };
    let add_hc = |map: &mut HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>, seed: &mut u64, prefix: &str, with_inject: bool| {
        add_norm(map, seed, &format!("{prefix}.hc_norm.weight"), WIDE, true);
        add_mat(map, seed, &format!("{prefix}.input_mix_weight_down.weight"), LOW, WIDE, scale);
        add_mat(map, seed, &format!("{prefix}.input_mix_weight_up.weight"), WIDE, LOW, scale);
        if with_inject { add_mat(map, seed, &format!("{prefix}.block_inject_weight.weight"), STREAMS, WIDE, scale); }
    };

    add_mat(&mut map, &mut seed, "fc.weight", H, LAYERS * H, scale);
    add_norm(&mut map, &mut seed, "hidden_norm.weight", H, true);
    add_norm(&mut map, &mut seed, "mtp_prefix_conditioner.norm.weight", H, false);
    add_mat(&mut map, &mut seed, "mtp_prefix_conditioner.down_proj.weight", RANK, H, scale);
    add_mat(&mut map, &mut seed, "mtp_prefix_conditioner.proj.weight", H, RANK, scale);

    for l in 0..LAYERS {
        let p = |t: &str| format!("layers.{l}.{t}");
        add_hc(&mut map, &mut seed, &p("attn_hc"), true);
        add_bf16(&mut map, &p("attention_conv.base_kernel"), vec![2, 2, H], &mut |i| {
            let tap = (i / H) % 2;
            (if tap == 0 { 1.0 } else { 0.0 }) + next_f(&mut seed) * 0.05
        });
        add_mat(&mut map, &mut seed, &p("attention_conv.kernel_projection.weight"), 4 * CONVS, H, 0.25);
        add_mat(&mut map, &mut seed, &p("self_attn.q_proj.weight"), HEADS * HD, H, scale);
        add_mat(&mut map, &mut seed, &p("self_attn.k_proj.weight"), KV_HEADS * HD, H, scale);
        add_mat(&mut map, &mut seed, &p("self_attn.v_proj.weight"), KV_HEADS * HD, H, scale);
        add_mat(&mut map, &mut seed, &p("self_attn.output_gate_proj.weight"), HEADS * HD, H, scale);
        add_mat(&mut map, &mut seed, &p("self_attn.o_proj.weight"), H, HEADS * HD, scale);
        add_norm(&mut map, &mut seed, &p("self_attn.q_norm.weight"), HD, true);
        add_norm(&mut map, &mut seed, &p("self_attn.k_norm.weight"), HD, true);

        add_hc(&mut map, &mut seed, &p("mlp_hc"), true);
        add_bf16(&mut map, &p("mlp_conv.base_kernel"), vec![2, 2, H], &mut |i| {
            let tap = (i / H) % 2;
            (if tap == 0 { 1.0 } else { 0.0 }) + next_f(&mut seed) * 0.05
        });
        add_mat(&mut map, &mut seed, &p("mlp_conv.kernel_projection.weight"), 4 * CONVS, H, 0.25);
        let mlp_mult = if mlp_spike && l == 0 { 180.0 } else { scale };
        add_mat(&mut map, &mut seed, &p("mlp.gate_proj.weight"), MID, H, scale);
        add_mat(&mut map, &mut seed, &p("mlp.up_proj.weight"), MID, H, scale);
        add_mat(&mut map, &mut seed, &p("mlp.down_proj.weight"), H, MID, mlp_mult);
    }
    add_hc(&mut map, &mut seed, "hc_mixer", false);
    add_mat(&mut map, &mut seed, "candidate_selector.hidden_projection.weight", RANK, H, scale);
    for name in ["candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"] {
        let mut bytes = Vec::with_capacity(VOCAB * RANK * 2);
        for r in 0..VOCAB {
            for _c in 0..RANK {
                let v = if r < 64 { next_f(&mut seed) * 0.1 } else { 0.0 };
                bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        map.insert(name.to_string(), (Dtype::Bf16, vec![VOCAB, RANK], bytes));
    }
    (cfg, MemSource { map })
}

struct RefHc { norm: Vec<f64>, down: Vec<f64>, up: Vec<f64>, inject: Vec<f64> }
struct RefLayer {
    attn_hc: RefHc, attn_cb: Vec<f64>, attn_cp: Vec<f64>,
    q: Vec<f64>, k: Vec<f64>, v: Vec<f64>, gate: Vec<f64>, o: Vec<f64>, qn: Vec<f64>, kn: Vec<f64>,
    mlp_hc: RefHc, mlp_cb: Vec<f64>, mlp_cp: Vec<f64>,
    gu: Vec<f64>, down: Vec<f64>,
}
struct RefModel {
    cfg: Config, fc: Vec<f64>, hidden_norm: Vec<f64>,
    mtp_norm: Vec<f64>, mtp_down: Vec<f64>, mtp_proj: Vec<f64>,
    layers: Vec<RefLayer>, head_hc: RefHc, sel_proj: Vec<f64>,
    inv_freq: Vec<f64>,
}

impl RefModel {
    fn from_source(src: &dyn WeightSource, cfg: &Config) -> Result<RefModel, String> {
        let mut buf = Aligned::new();
        let read = |buf: &mut Aligned, name: &str, zero_centered: bool| -> Result<Vec<f64>, String> {
            let n = src.info(name)?.count();
            Ok(src.read_f32(name, 0, n, buf)?.into_iter().map(|v| v as f64 + if zero_centered { 1.0 } else { 0.0 }).collect())
        };
        let read_hc = |buf: &mut Aligned, p: &str, inj: bool| -> Result<RefHc, String> {
            Ok(RefHc {
                norm: read(buf, &format!("{p}.hc_norm.weight"), true)?,
                down: read(buf, &format!("{p}.input_mix_weight_down.weight"), false)?,
                up: read(buf, &format!("{p}.input_mix_weight_up.weight"), false)?,
                inject: if inj { read(buf, &format!("{p}.block_inject_weight.weight"), false)? } else { vec![] },
            })
        };
        let mut layers = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            let p = |t: &str| format!("layers.{l}.{t}");
            let mut gu = read(&mut buf, &p("mlp.gate_proj.weight"), false)?;
            gu.extend(read(&mut buf, &p("mlp.up_proj.weight"), false)?);
            layers.push(RefLayer {
                attn_hc: read_hc(&mut buf, &p("attn_hc"), true)?,
                attn_cb: read(&mut buf, &p("attention_conv.base_kernel"), false)?,
                attn_cp: read(&mut buf, &p("attention_conv.kernel_projection.weight"), false)?,
                q: read(&mut buf, &p("self_attn.q_proj.weight"), false)?,
                k: read(&mut buf, &p("self_attn.k_proj.weight"), false)?,
                v: read(&mut buf, &p("self_attn.v_proj.weight"), false)?,
                gate: read(&mut buf, &p("self_attn.output_gate_proj.weight"), false)?,
                o: read(&mut buf, &p("self_attn.o_proj.weight"), false)?,
                qn: read(&mut buf, &p("self_attn.q_norm.weight"), true)?,
                kn: read(&mut buf, &p("self_attn.k_norm.weight"), true)?,
                mlp_hc: read_hc(&mut buf, &p("mlp_hc"), true)?,
                mlp_cb: read(&mut buf, &p("mlp_conv.base_kernel"), false)?,
                mlp_cp: read(&mut buf, &p("mlp_conv.kernel_projection.weight"), false)?,
                gu,
                down: read(&mut buf, &p("mlp.down_proj.weight"), false)?,
            });
        }
        let inv_freq = (0..ROPE_DIM / 2).map(|i| cfg.rope_theta.powf(-((2 * i) as f64) / ROPE_DIM as f64)).collect();
        Ok(RefModel {
            cfg: cfg.clone(),
            fc: read(&mut buf, "fc.weight", false)?,
            hidden_norm: read(&mut buf, "hidden_norm.weight", true)?,
            mtp_norm: read(&mut buf, "mtp_prefix_conditioner.norm.weight", false)?,
            mtp_down: read(&mut buf, "mtp_prefix_conditioner.down_proj.weight", false)?,
            mtp_proj: read(&mut buf, "mtp_prefix_conditioner.proj.weight", false)?,
            layers,
            head_hc: read_hc(&mut buf, "hc_mixer", false)?,
            sel_proj: read(&mut buf, "candidate_selector.hidden_projection.weight", false)?,
            inv_freq,
        })
    }

    fn hc_norm_and_inj(&self, st: &[f64], hc: &RefHc) -> (Vec<f64>, Vec<f64>) {
        let eps = self.cfg.rms_norm_eps as f64;
        let mut xn = Vec::with_capacity(WIDE);
        for s in 0..STREAMS {
            xn.extend(ref_rmsnorm(&st[s * H..(s + 1) * H], &hc.norm[s * H..(s + 1) * H], eps));
        }
        let inj = if hc.inject.is_empty() {
            vec![]
        } else {
            ref_matvec(&hc.inject, STREAMS, WIDE, &xn).into_iter().map(|v| 2.0 * ref_sigmoid(v * 0.25)).collect()
        };
        (xn, inj)
    }

    fn hc_mix(&self, xn: &[f64], hc: &RefHc) -> Vec<f64> {
        let lo: Vec<f64> = ref_matvec(&hc.down, LOW, WIDE, xn).into_iter().map(|v| ref_silu(v * 0.25)).collect();
        let g: Vec<f64> = ref_matvec(&hc.up, WIDE, LOW, &lo).into_iter().map(ref_sigmoid).collect();
        let mut out = vec![0.0f64; H];
        for h in 0..H {
            let mut sum = 0.0f64;
            for s in 0..STREAMS { sum += g[s * H + h] * xn[s * H + h]; }
            out[h] = sum * 0.25;
        }
        out
    }

    fn hc_combine(&self, st: &mut [f64], u: &[f64], inj: &[f64]) {
        for s in 0..STREAMS {
            for h in 0..H { st[s * H + h] += u[h] * inj[s]; }
        }
    }

    fn ctx_kv(&self, taps: &[Vec<f64>], start_pos: usize, round_f16: bool, prefill_f16: usize) -> Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        let eps = self.cfg.rms_norm_eps as f64;
        let r_f16 = |x: f64| -> f64 { f16_to_f32(f32_to_f16(x as f32)) as f64 };
        let r_bf16 = |x: f64| -> f64 { bf16_to_f32(f32_to_bf16_rne(x as f32)) as f64 };
        let fused: Vec<Vec<f64>> = taps.iter().enumerate().map(|(ti, t)| {
            if ti < prefill_f16 {
                let tb: Vec<f64> = t.iter().map(|&v| r_bf16(v)).collect();
                let p: Vec<f64> = ref_matvec(&self.fc, H, LAYERS * H, &tb).into_iter().map(r_f16).collect();
                ref_rmsnorm(&p, &self.hidden_norm, eps).into_iter().map(|v| r_bf16(r_f16(v))).collect()
            } else {
                let p = ref_matvec(&self.fc, H, LAYERS * H, t);
                ref_rmsnorm(&p, &self.hidden_norm, eps)
            }
        }).collect();
        self.layers.iter().map(|l| {
            let mut ks = Vec::with_capacity(taps.len());
            let mut vs = Vec::with_capacity(taps.len());
            for (ti, x) in fused.iter().enumerate() {
                let is_pf = ti < prefill_f16;
                let mut krow = vec![0.0f64; KV_HEADS * HD];
                for kh in 0..KV_HEADS {
                    let mut kr = ref_matvec(&l.k[kh * HD * H..(kh + 1) * HD * H], HD, H, x);
                    if is_pf { for v in &mut kr { *v = r_f16(*v); } }
                    let kn = ref_rmsnorm(&kr, &l.kn, eps);
                    let ro = ref_rope_partial(&kn, start_pos + ti, &self.inv_freq);
                    for d in 0..HD { krow[kh * HD + d] = if round_f16 { r_f16(ro[d]) } else { ro[d] }; }
                }
                let vrow: Vec<f64> = ref_matvec(&l.v, KV_HEADS * HD, H, x).into_iter()
                    .map(|v| if round_f16 { r_f16(v) } else { v }).collect();
                ks.push(krow); vs.push(vrow);
            }
            (ks, vs)
        }).collect()
    }

    fn forward_block_trace(
        &self,
        embeds: &[Vec<f64>],
        h_mtp: &[f64],
        ctx_kv: &[(Vec<Vec<f64>>, Vec<Vec<f64>>)],
        ctx_len: usize,
        mut trace: impl FnMut(&str, &[f64]),
    ) -> Vec<Vec<f64>> {
        let eps = self.cfg.rms_norm_eps as f64;
        let b = embeds.len();
        let flat = |vv: &[Vec<f64>]| -> Vec<f64> { vv.iter().flatten().copied().collect() };
        let mut st: Vec<Vec<f64>> = embeds.iter().map(|e| (0..STREAMS).flat_map(|_| e.iter().copied()).collect()).collect();
        let cn = ref_rmsnorm(h_mtp, &self.mtp_norm, self.cfg.mtp_eps as f64);
        let cr = ref_matvec(&self.mtp_down, RANK, H, &cn);
        let delta = ref_matvec(&self.mtp_proj, H, RANK, &cr);
        for s in 0..STREAMS {
            for h in 0..H { st[1][s * H + h] += delta[h]; }
        }
        trace("cond_delta", &delta);
        trace("emb_st_slot1", &st[1]);
        let scale = 1.0 / (HD as f64).sqrt();
        for (li, l) in self.layers.iter().enumerate() {
            let (mut xns, mut injs, mut mixed) = (vec![], vec![], vec![]);
            for t in 0..b {
                let (xn, inj) = self.hc_norm_and_inj(&st[t], &l.attn_hc);
                mixed.push(self.hc_mix(&xn, &l.attn_hc));
                xns.push(xn); injs.push(inj);
            }
            trace(&format!("l{li}.attn.xn"), &flat(&xns));
            trace(&format!("l{li}.attn.inj"), &flat(&injs));
            trace(&format!("l{li}.attn.mixed"), &flat(&mixed));
            let dyns: Vec<Vec<f64>> = mixed.iter().map(|x| ref_matvec(&l.attn_cp, 4 * CONVS, H, x)).collect();
            trace(&format!("l{li}.attn.conv_dyn"), &flat(&dyns));
            let cin = ref_conv_in(&mixed, &dyns, &l.attn_cb);
            trace(&format!("l{li}.attn.conv_in"), &flat(&cin));
            let (mut qs, mut kb, mut vb, mut gates, mut qkvg) = (vec![], vec![], vec![], vec![], vec![]);
            for t in 0..b {
                let mut qrow = vec![0.0f64; HEADS * HD];
                let mut qraw = vec![0.0f64; HEADS * HD];
                for qh in 0..HEADS {
                    let qr = ref_matvec(&l.q[qh * HD * H..(qh + 1) * HD * H], HD, H, &cin[t]);
                    qraw[qh * HD..(qh + 1) * HD].copy_from_slice(&qr);
                    let qn = ref_rmsnorm(&qr, &l.qn, eps);
                    qrow[qh * HD..(qh + 1) * HD].copy_from_slice(&ref_rope_partial(&qn, ctx_len + t, &self.inv_freq));
                }
                let mut krow = vec![0.0f64; KV_HEADS * HD];
                let mut kraw = vec![0.0f64; KV_HEADS * HD];
                for kh in 0..KV_HEADS {
                    let kr = ref_matvec(&l.k[kh * HD * H..(kh + 1) * HD * H], HD, H, &cin[t]);
                    kraw[kh * HD..(kh + 1) * HD].copy_from_slice(&kr);
                    let kn = ref_rmsnorm(&kr, &l.kn, eps);
                    krow[kh * HD..(kh + 1) * HD].copy_from_slice(&ref_rope_partial(&kn, ctx_len + t, &self.inv_freq));
                }
                let vr = ref_matvec(&l.v, KV_HEADS * HD, H, &cin[t]);
                let gr = ref_matvec(&l.gate, HEADS * HD, H, &cin[t]);
                let mut row_all = Vec::with_capacity(QKV_GATE);
                row_all.extend_from_slice(&qraw);
                row_all.extend_from_slice(&kraw);
                row_all.extend_from_slice(&vr);
                row_all.extend_from_slice(&gr);
                qkvg.push(row_all);
                qs.push(qrow); kb.push(krow);
                vb.push(vr);
                gates.push(gr);
            }
            trace(&format!("l{li}.attn.qkv_gate"), &flat(&qkvg));
            trace(&format!("l{li}.attn.q_blk"), &flat(&qs));
            trace(&format!("l{li}.attn.k_blk"), &flat(&kb));
            let ctx_start = if li < SWA_LAYERS { ctx_len.saturating_sub(WINDOW) } else { 0 };
            let (ck, cv) = &ctx_kv[li];
            let mut att_all = Vec::with_capacity(b);
            let mut attn_o = Vec::with_capacity(b);
            for t in 0..b {
                let mut out = vec![0.0f64; HEADS * HD];
                for qh in 0..HEADS {
                    let kh = qh / 8;
                    let qv = &qs[t][qh * HD..(qh + 1) * HD];
                    let mut sc = Vec::with_capacity((ctx_len - ctx_start) + b);
                    for p in ctx_start..ctx_len {
                        let k = &ck[p][kh * HD..(kh + 1) * HD];
                        sc.push((0..HD).map(|d| qv[d] * k[d]).sum::<f64>() * scale);
                    }
                    for j in 0..b {
                        let k = &kb[j][kh * HD..(kh + 1) * HD];
                        sc.push((0..HD).map(|d| qv[d] * k[d]).sum::<f64>() * scale);
                    }
                    let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let wts: Vec<f64> = sc.iter().map(|v| (v - mx).exp()).collect();
                    let den: f64 = wts.iter().sum();
                    for d in 0..HD {
                        let mut acc = 0.0f64;
                        let mut idx = 0usize;
                        for p in ctx_start..ctx_len { acc += wts[idx] * cv[p][kh * HD + d]; idx += 1; }
                        for j in 0..b { acc += wts[idx] * vb[j][kh * HD + d]; idx += 1; }
                        out[qh * HD + d] = (acc / den) * ref_sigmoid(gates[t][qh * HD + d]);
                    }
                }
                attn_o.push(ref_matvec(&l.o, H, HEADS * HD, &out));
                att_all.push(out);
            }
            trace(&format!("l{li}.attn.att"), &flat(&att_all));
            trace(&format!("l{li}.attn.o"), &flat(&attn_o));
            let cout = ref_conv_out(&attn_o, &dyns, &l.attn_cb, 0.0);
            trace(&format!("l{li}.attn.conv_out"), &flat(&cout));
            for t in 0..b { self.hc_combine(&mut st[t], &cout[t], &injs[t]); }
            trace(&format!("l{li}.post_attn.st"), &flat(&st));

            let (mut xns, mut injs, mut mixed) = (vec![], vec![], vec![]);
            for t in 0..b {
                let (xn, inj) = self.hc_norm_and_inj(&st[t], &l.mlp_hc);
                mixed.push(self.hc_mix(&xn, &l.mlp_hc));
                xns.push(xn); injs.push(inj);
            }
            trace(&format!("l{li}.mlp.xn"), &flat(&xns));
            trace(&format!("l{li}.mlp.inj"), &flat(&injs));
            trace(&format!("l{li}.mlp.mixed"), &flat(&mixed));
            let dyns: Vec<Vec<f64>> = mixed.iter().map(|x| ref_matvec(&l.mlp_cp, 4 * CONVS, H, x)).collect();
            let cin = ref_conv_in(&mixed, &dyns, &l.mlp_cb);
            let (mut gus, mut mids, mut mout) = (vec![], vec![], Vec::with_capacity(b));
            for t in 0..b {
                let gu = ref_matvec(&l.gu, 2 * MID, H, &cin[t]);
                let mid: Vec<f64> = (0..MID).map(|i| ref_silu(gu[i]) * gu[MID + i]).collect();
                mout.push(ref_matvec(&l.down, H, MID, &mid));
                gus.push(gu); mids.push(mid);
            }
            trace(&format!("l{li}.mlp.gu"), &flat(&gus));
            trace(&format!("l{li}.mlp.mid"), &flat(&mids));
            trace(&format!("l{li}.mlp.down"), &flat(&mout));
            let cout = ref_conv_out(&mout, &dyns, &l.mlp_cb, self.cfg.clip_mlp_output as f64);
            trace(&format!("l{li}.mlp.conv_out"), &flat(&cout));
            for t in 0..b { self.hc_combine(&mut st[t], &cout[t], &injs[t]); }
            trace(&format!("l{li}.post_mlp.st"), &flat(&st));
        }
        let out: Vec<Vec<f64>> = (0..b).map(|t| {
            let (xn, _) = self.hc_norm_and_inj(&st[t], &self.head_hc);
            self.hc_mix(&xn, &self.head_hc)
        }).collect();
        trace("final.mixed", &flat(&out));
        out
    }

    fn forward_block(
        &self,
        embeds: &[Vec<f64>],
        h_mtp: &[f64],
        ctx_kv: &[(Vec<Vec<f64>>, Vec<Vec<f64>>)],
        ctx_len: usize,
    ) -> Vec<Vec<f64>> {
        self.forward_block_trace(embeds, h_mtp, ctx_kv, ctx_len, |_, _| {})
    }
}

fn check_case(
    name: &str,
    src: &dyn WeightSource,
    cfg: &Config,
    runner: &Runner,
    s: &Stream,
    seq: &mut u32,
    start_pos: usize,
    prefill_len: usize,
    catch_up_n: usize,
    real_check_norms: bool,
) -> Result<(), String> {
    let t_load = Instant::now();
    let w = load_from_source(src, cfg.clone(), 8, *s)?;
    let rref = RefModel::from_source(src, cfg)?;
    if real_check_norms {
        let mut buf = Aligned::new();
        let mut mean_of = |n: &str| -> Result<f32, String> {
            let c = src.info(n)?.count();
            let v = src.read_f32(n, 0, c, &mut buf)?;
            Ok(v.iter().sum::<f32>() / v.len() as f32)
        };
        println!(
            "  norm means (raw): hidden_norm={:.4} (zcg=true)  mtp_cond.norm={:.4} (zcg=false)  l0.attn_hc={:.4} (zcg=true)  l0.q_norm={:.4} (zcg=true)",
            mean_of("hidden_norm.weight")?,
            mean_of("mtp_prefix_conditioner.norm.weight")?,
            mean_of("layers.0.attn_hc.hc_norm.weight")?,
            mean_of("layers.0.self_attn.q_norm.weight")?,
        );
    }
    println!("  [{name}] loaded in {:.1} ms (vram={:.1} MiB, host={:.1} MiB)", t_load.elapsed().as_secs_f64() * 1e3, w.vram as f64 / 1048576.0, w.host as f64 / 1048576.0);

    let mut v = Vram::new();
    let mut slot = Slot::new(&mut v);
    let mut seed = 0x51A7_9921_CAFE_BABEu64 ^ (start_pos as u64);
    let mut rnd = || {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        ((seed >> 40) as f32 / 16777216.0) * 2.0 - 1.0
    };
    let total_ctx = prefill_len + catch_up_n;
    let taps_all: Vec<Vec<f64>> = (0..total_ctx).map(|_| (0..LAYERS * H).map(|_| f16_to_f32(f32_to_f16(rnd() * 0.5)) as f64).collect()).collect();
    let embeds: Vec<Vec<f64>> = (0..BLOCK).map(|_| (0..H).map(|_| (rnd() * 0.5) as f64).collect()).collect();
    let h_mtp: Vec<f64> = (0..H).map(|_| (rnd() * 0.8) as f64).collect();
    let h_mtp_f32: Vec<f32> = h_mtp.iter().map(|&v| v as f32).collect();
    let h_mtp_dev = hip::malloc(H * 4);
    s.copy_h2d(h_mtp_dev, h_mtp_f32.as_ptr() as *const u8, H * 4);

    // Stage A: pure f32 catch_up starting at start_pos (e.g. 4093 spanning page 0 -> 1)
    if prefill_len == 0 {
        slot.full.ensure(s, start_pos + catch_up_n)?;
        let z = vec![0u8; PAGE_BYTES];
        s.copy_h2d(slot.full.k_ptrs[0], z.as_ptr(), PAGE_BYTES);
        s.copy_h2d(slot.full.v_ptrs[0], z.as_ptr(), PAGE_BYTES);
        let swa_bytes = RING * KV_HEADS * HD * 2;
        for li in 0..SWA_LAYERS { s.zero(slot.swa[li].0, swa_bytes); s.zero(slot.swa[li].1, swa_bytes); }
        slot.next_pos = start_pos;
        slot.seen_lo = start_pos;
        let mut padded = vec![0u16; catch_up_n * (TAP_STRIDE / 2)];
        for (i, t) in taps_all.iter().enumerate() {
            for c in 0..LAYERS * H { padded[i * (TAP_STRIDE / 2) + c] = f32_to_f16(t[c] as f32); }
        }
        let taps_dev = hip::malloc(padded.len() * 2);
        s.copy_h2d(taps_dev, padded.as_ptr() as *const u8, padded.len() * 2);
        let t0 = Instant::now();
        runner.catch_up(s, &w, &mut slot, taps_dev, catch_up_n)?;
        s.sync();
        let cu_ms = t0.elapsed().as_secs_f64() * 1e3;
        hip::free(taps_dev);

        let mut emb_st_h = vec![0f32; BLOCK * WIDE];
        for t in 0..BLOCK {
            for st_i in 0..STREAMS {
                for c in 0..H { emb_st_h[t * WIDE + st_i * H + c] = embeds[t][c] as f32; }
            }
        }
        s.copy_h2d(runner.buf.emb_st, emb_st_h.as_ptr() as *const u8, emb_st_h.len() * 4);
        let t1 = Instant::now();
        runner.forward_block(s, &w, &slot, h_mtp_dev, slot.next_pos);
        s.sync();
        let fw_ms = t1.elapsed().as_secs_f64() * 1e3;

        let mut got = vec![0f32; BLOCK * H];
        s.copy_d2h(got.as_mut_ptr() as *mut u8, runner.buf.mixed, got.len() * 4);
        s.sync();

        let pad_kv = |ref_kv: Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)>| -> Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
            ref_kv.into_iter().map(|(k, v)| {
                let mut pk = vec![vec![0.0f64; KV_HEADS * HD]; start_pos];
                let mut pv = vec![vec![0.0f64; KV_HEADS * HD]; start_pos];
                pk.extend(k); pv.extend(v); (pk, pv)
            }).collect()
        };
        let full_ref = pad_kv(rref.ctx_kv(&taps_all, start_pos, true, 0));
        let want: Vec<f64> = rref.forward_block(&embeds, &h_mtp, &full_ref, start_pos + catch_up_n).into_iter().flatten().collect();
        let (ma, mr, rel) = rel_diff(&got, &want);

        println!("  [{name}] Stage A (pos={start_pos}+{catch_up_n}, pages={}): rel={rel:.3e} (max_abs={ma:.3e} max_ref={mr:.3e})  catch_up={cu_ms:.2} ms  cold_fw={fw_ms:.2} ms", slot.full.pages());
        if rel > 2e-3 {
            println!("  [{name}] Stage A diagnostic trace (comparing GPU vs BF16 ref):");
            let ctx_got = runner.copy_f32(s, runner.buf.ctx_f32, catch_up_n * H);
            let eps = rref.cfg.rms_norm_eps as f64;
            let ctx_want: Vec<f64> = taps_all.iter().flat_map(|t| ref_rmsnorm(&ref_matvec(&rref.fc, H, LAYERS * H, t), &rref.hidden_norm, eps)).collect();
            let (_, _, cr) = rel_diff(&ctx_got, &ctx_want);
            println!("    catch_up.ctx_f32: rel={cr:.3e}");
            let read_kv_f16 = |ptr: Ptr, n: usize| -> Vec<f32> {
                let mut raw = vec![0u16; n];
                s.copy_d2h(raw.as_mut_ptr() as *mut u8, ptr, n * 2);
                s.sync();
                raw.into_iter().map(f16_to_f32).collect()
            };
            let mut l0k_got = Vec::with_capacity(catch_up_n * KV_HEADS * HD);
            let mut l0v_got = Vec::with_capacity(catch_up_n * KV_HEADS * HD);
            let mut l4k_got = Vec::with_capacity(catch_up_n * KV_HEADS * HD);
            let mut l4v_got = Vec::with_capacity(catch_up_n * KV_HEADS * HD);
            for i in 0..catch_up_n {
                let p = start_pos + i;
                let s_off = ((p % RING) * KV_HEADS * HD * 2) as Ptr;
                l0k_got.extend(read_kv_f16(slot.swa[0].0 + s_off, KV_HEADS * HD));
                l0v_got.extend(read_kv_f16(slot.swa[0].1 + s_off, KV_HEADS * HD));
                let pg = p / PAGE;
                let p_off = ((p % PAGE) * KV_HEADS * HD * 2) as Ptr;
                l4k_got.extend(read_kv_f16(slot.full.k_ptrs[pg] + p_off, KV_HEADS * HD));
                l4v_got.extend(read_kv_f16(slot.full.v_ptrs[pg] + p_off, KV_HEADS * HD));
            }
            let flat_kv = |kv: &[(Vec<Vec<f64>>, Vec<Vec<f64>>)], li: usize, is_v: bool| -> Vec<f64> {
                let src_v = if is_v { &kv[li].1 } else { &kv[li].0 };
                src_v[start_pos..start_pos + catch_up_n].iter().flatten().copied().collect()
            };
            for (tag, g, li, is_v) in [
                ("catch_up.l0.k", &l0k_got, 0, false),
                ("catch_up.l0.v", &l0v_got, 0, true),
                ("catch_up.l4.k", &l4k_got, 4, false),
                ("catch_up.l4.v", &l4v_got, 4, true),
            ] {
                let (_, _, rq) = rel_diff(g, &flat_kv(&full_ref, li, is_v));
                println!("    {tag}: rel={rq:.3e}");
            }
            let mut ref_map = HashMap::new();
            rref.forward_block_trace(&embeds, &h_mtp, &full_ref, start_pos + catch_up_n, |k, v| {
                ref_map.insert(k.to_string(), v.to_vec());
            });
            s.copy_h2d(runner.buf.emb_st, emb_st_h.as_ptr() as *const u8, emb_st_h.len() * 4);
            runner.debug_forward_block(s, &w, &slot, h_mtp_dev, slot.next_pos, |k, g| {
                if let Some(wr) = ref_map.get(k) {
                    let (aq, mq, rq) = rel_diff(&g, wr);
                    if rq > 1e-4 || k == "cond_delta" || k.ends_with(".post_mlp.st") || k == "final.mixed" {
                        println!("    {k:22}: rel={rq:.3e} (max_abs={aq:.3e} max_ref={mq:.3e})");
                    }
                }
            });
        }
        let prof = runner.profile_block(s, &w, &slot, h_mtp_dev, slot.next_pos, &emb_st_h);
        println!("  [{name}] {prof}");
        hip::free(h_mtp_dev);
        if rel > 2e-3 { return Err(format!("{name} Stage A rel {rel:.3e} > 2e-3")); }
        return Ok(());
    }

    // Stage B: remember_prefill (spanning 2 pages + SWA wrap) + catch_up + forward_block + selector + rewind/reset
    let mut packed = vec![0u16; prefill_len * LAYERS * H];
    for (ti, t) in taps_all[..prefill_len].iter().enumerate() {
        for c in 0..LAYERS * H { packed[ti * LAYERS * H + c] = f32_to_f16(t[c] as f32); }
    }
    let ptaps_dev = hip::malloc(packed.len() * 2);
    s.copy_h2d(ptaps_dev, packed.as_ptr() as *const u8, packed.len() * 2);
    let t0 = Instant::now();
    runner.remember_prefill(s, &w, &mut slot, ptaps_dev, 0, prefill_len)?;
    s.sync();
    let pf_ms = t0.elapsed().as_secs_f64() * 1e3;
    hip::free(ptaps_dev);

    let mut padded = vec![0u16; catch_up_n * (TAP_STRIDE / 2)];
    for (i, t) in taps_all[prefill_len..].iter().enumerate() {
        for c in 0..LAYERS * H { padded[i * (TAP_STRIDE / 2) + c] = f32_to_f16(t[c] as f32); }
    }
    let taps_dev = hip::malloc(padded.len() * 2);
    s.copy_h2d(taps_dev, padded.as_ptr() as *const u8, padded.len() * 2);
    let t1 = Instant::now();
    runner.catch_up(s, &w, &mut slot, taps_dev, catch_up_n)?;
    s.sync();
    let cu_ms = t1.elapsed().as_secs_f64() * 1e3;
    hip::free(taps_dev);

    let mut emb_st_h = vec![0f32; BLOCK * WIDE];
    for t in 0..BLOCK {
        for st_i in 0..STREAMS {
            for c in 0..H { emb_st_h[t * WIDE + st_i * H + c] = embeds[t][c] as f32; }
        }
    }
    s.copy_h2d(runner.buf.emb_st, emb_st_h.as_ptr() as *const u8, emb_st_h.len() * 4);
    let t2 = Instant::now();
    runner.forward_block(s, &w, &slot, h_mtp_dev, slot.next_pos);
    s.sync();
    let fw_ms = t2.elapsed().as_secs_f64() * 1e3;

    let mut got = vec![0f32; BLOCK * H];
    s.copy_d2h(got.as_mut_ptr() as *mut u8, runner.buf.mixed, got.len() * 4);
    s.sync();

    let ref_kv = rref.ctx_kv(&taps_all, 0, true, prefill_len);
    let _ref_out = rref.forward_block(&embeds, &h_mtp, &ref_kv, total_ctx);
    let want: Vec<f64> = _ref_out.iter().flatten().copied().collect();
    let (ma, mr, rel) = rel_diff(&got, &want);

    // Direct KV cache parity check across SWA tail (total_ctx - 16 .. total_ctx) and FullKv page boundary (4090 .. total_ctx).
    let read_kv_f16 = |ptr: Ptr, n: usize| -> Vec<f32> {
        let mut raw = vec![0u16; n];
        s.copy_d2h(raw.as_mut_ptr() as *mut u8, ptr, n * 2);
        s.sync();
        raw.into_iter().map(f16_to_f32).collect()
    };
    let swa_from = total_ctx.saturating_sub(16);
    let full_from = PAGE.saturating_sub(6).min(total_ctx);
    let (mut l0k_g, mut l0v_g, mut l0k_w, mut l0v_w) = (vec![], vec![], vec![], vec![]);
    for p in swa_from..total_ctx {
        let off = ((p % RING) * KV_HEADS * HD * 2) as Ptr;
        l0k_g.extend(read_kv_f16(slot.swa[0].0 + off, KV_HEADS * HD));
        l0v_g.extend(read_kv_f16(slot.swa[0].1 + off, KV_HEADS * HD));
        l0k_w.extend_from_slice(&ref_kv[0].0[p]);
        l0v_w.extend_from_slice(&ref_kv[0].1[p]);
    }
    let (mut l4k_g, mut l4v_g, mut l4k_w, mut l4v_w) = (vec![], vec![], vec![], vec![]);
    for p in full_from..total_ctx {
        let pg = p / PAGE;
        let off = ((p % PAGE) * KV_HEADS * HD * 2) as Ptr;
        l4k_g.extend(read_kv_f16(slot.full.k_ptrs[pg] + off, KV_HEADS * HD));
        l4v_g.extend(read_kv_f16(slot.full.v_ptrs[pg] + off, KV_HEADS * HD));
        l4k_w.extend_from_slice(&ref_kv[4].0[p]);
        l4v_w.extend_from_slice(&ref_kv[4].1[p]);
    }
    let kv_l0k = rel_diff(&l0k_g, &l0k_w).2;
    let kv_l0v = rel_diff(&l0v_g, &l0v_w).2;
    let kv_l4k = rel_diff(&l4k_g, &l4k_w).2;
    let kv_l4v = rel_diff(&l4v_g, &l4v_w).2;
    let kv_rel = kv_l0k.max(kv_l0v).max(kv_l4k).max(kv_l4v);

    // Selector check using deterministic fake logits over tokens 0..64.
    let anchor = 3u32;
    let t1_tok = 7u32;
    let mut logits_h = vec![f32::NEG_INFINITY; MAX_TAIL * LOGITS];
    let mut cand_ids_ref = vec![];
    let mut unary_ref = vec![];
    for i in 0..MAX_TAIL {
        let mut cids = vec![];
        let mut uls = vec![];
        for j in 0..TOP_K {
            let tok = (i * 11 + j * 2 + 1) % 64;
            let val = 6.0 - j as f32 * 0.25 + (i as f32) * 0.1;
            logits_h[i * LOGITS + tok] = val;
            cids.push(tok as u32);
            uls.push(val as f64);
        }
        cand_ids_ref.push(cids);
        unary_ref.push(uls);
    }
    let mut abuf = Aligned::new();
    let pred_f32 = src.read_f32("candidate_selector.predecessor_codebook", 0, 64 * RANK, &mut abuf)?;
    let next_f32 = src.read_f32("candidate_selector.successor_codebook", 0, 64 * RANK, &mut abuf)?;
    let pred_cb: Vec<Vec<f64>> = pred_f32.chunks(RANK).map(|c| c.iter().map(|&v| v as f64).collect()).collect();
    let next_cb: Vec<Vec<f64>> = next_f32.chunks(RANK).map(|c| c.iter().map(|&v| v as f64).collect()).collect();
    let got_rows: Vec<Vec<f64>> = got.chunks(H).map(|c| c.iter().map(|&v| v as f64).collect()).collect();
    let sel_h_ref: Vec<Vec<f64>> = (1..=MAX_TAIL).map(|i| ref_matvec(&rref.sel_proj, RANK, H, &got_rows[i])).collect();
    let want_sel = ref_selector_chain(t1_tok, &cand_ids_ref, &unary_ref, &sel_h_ref, &pred_cb, &next_cb);

    *seq += 1;
    let cur_seq = *seq;
    let t3 = Instant::now();
    let got_sel = runner.draft_tail(
        s, &w, &slot, h_mtp_dev, anchor, t1_tok, MAX_TAIL, cur_seq,
        || s.sync(),
        |_ids, emb_st, _past, _b| { s.copy_h2d(emb_st, emb_st_h.as_ptr() as *const u8, emb_st_h.len() * 4); },
        |_pred_h, dst, _n| { s.copy_h2d(dst, logits_h.as_ptr() as *const u8, logits_h.len() * 4); },
    );
    let sel_ms = t3.elapsed().as_secs_f64() * 1e3;
    hip::free(h_mtp_dev);

    let mut max_pdiff = 0.0f64;
    let mut sel_err = None;
    for (i, ((gt, gp), (wt, wp))) in got_sel.iter().zip(&want_sel).enumerate() {
        let pd = (*gp as f64 - *wp).abs();
        max_pdiff = max_pdiff.max(pd);
        if gt != wt && pd > 1e-2 && sel_err.is_none() {
            sel_err = Some(format!("{name} selector slot {i}: got tok {gt} (p={gp:.4}), want {wt} (p={wp:.4})"));
        }
    }

    // Dynamic page shrink check:
    let pages_full = slot.full.pages();
    slot.rewind(100);
    let pages_rew = slot.full.pages();
    slot.reset();
    let pages_rst = slot.full.pages();

    println!(
        "  [{name}] Stage B (prefill={prefill_len}+{catch_up_n}, pages={pages_full}->{pages_rew}->{pages_rst}): kv_rel={kv_rel:.3e} (l0={kv_l0k:.2e}/{kv_l0v:.2e} l4={kv_l4k:.2e}/{kv_l4v:.2e}) fw_rel={rel:.3e} (max_abs={ma:.3e} max_ref={mr:.3e}) prob={max_pdiff:.2e}  prefill={pf_ms:.2} ms  catch_up={cu_ms:.2} ms  forward(B=8)={fw_ms:.2} ms  select={sel_ms:.2} ms"
    );
    if kv_rel > 5e-3 { return Err(format!("{name} Stage B kv_rel {kv_rel:.3e} > 5e-3")); }
    if name.starts_with("synth") && rel > 5e-3 { return Err(format!("{name} Stage B fw_rel {rel:.3e} > 5e-3")); }
    if let Some(e) = sel_err { return Err(e); }
    if pages_full < 2 || pages_rew != 2 || pages_rst != 1 {
        return Err(format!("{name} dynamic FullKv page shrink failed: {pages_full} -> {pages_rew} -> {pages_rst}"));
    }
    Ok(())
}

pub fn test(draft_path: Option<&Path>) -> Result<(), String> {
    hip::init(None)?;
    let s = Stream::new();
    let mut v = Vram::new();
    let buf = Buffers::alloc_vram(&mut v);
    let runner = Runner::new(buf, &s)?;
    let mut seq = 0u32;

    if let Some(p) = draft_path {
        let src_info = Source::open(p)?;
        println!("dmtp-test: real checkpoint {}", src_info.display());
        let st = SafetensorsSource::open(&src_info.path)?;
        check_case("real", &st, &src_info.cfg, &runner, &s, &mut seq, 4093, 0, 6, true)?;
        check_case("real", &st, &src_info.cfg, &runner, &s, &mut seq, 0, 4120, 3, false)?;
    } else {
        println!("dmtp-test: synthetic (4096-token page boundary + +/-1000 MLP clip + dynamic shrink)");
        let (cfg, src) = build_synthetic_source(0.5, true);
        check_case("synth-clip", &src, &cfg, &runner, &s, &mut seq, 4093, 0, 6, false)?;
        let (cfg, src) = build_synthetic_source(0.5, false);
        check_case("synth-prefill", &src, &cfg, &runner, &s, &mut seq, 0, 4120, 3, false)?;
    }
    println!("dmtp-test: PASS");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_validation() {
        let cfg = Config::synthetic();
        cfg.validate().unwrap();
        let mut bad = cfg.clone();
        bad.is_causal = true;
        assert!(bad.validate().is_err());
        let mut bad = cfg.clone();
        bad.partial_rotary_factor = 1.0;
        assert!(bad.validate().is_err());
        let mut bad = cfg;
        bad.swa_window_size = 1024;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn mix_row_bijection() {
        let mut seen = vec![false; WIDE];
        for s in 0..STREAMS {
            for h in 0..H {
                let r = mix_row(s, h);
                assert!(r < WIDE && !seen[r]);
                seen[r] = true;
            }
        }
        assert!(seen.iter().all(|&x| x));
    }

    #[test]
    fn partial_rope_invariance_above_64() {
        let inv: Vec<f64> = (0..ROPE_DIM / 2).map(|i| ROPE_THETA_DEFAULT.powf(-((2 * i) as f64) / ROPE_DIM as f64)).collect();
        let x: Vec<f64> = (0..HD).map(|i| (i as f64 * 0.13).sin()).collect();
        let y = ref_rope_partial(&x, 12345, &inv);
        for d in ROPE_DIM..HD { assert_eq!(x[d], y[d]); }
        let e0: f64 = x[..ROPE_DIM].iter().map(|v| v * v).sum();
        let e1: f64 = y[..ROPE_DIM].iter().map(|v| v * v).sum();
        assert!((e0 - e1).abs() < 1e-10);
    }

    #[test]
    fn selector_chain_greedy_order() {
        let anchor = 2u32;
        let cand_ids = vec![(0..TOP_K as u32).collect::<Vec<_>>(); MAX_TAIL];
        let unary_logits = vec![(0..TOP_K).map(|j| if j == 5 { 10.0 } else { -100.0 }).collect::<Vec<_>>(); MAX_TAIL];
        let sel_h = vec![vec![0.0; RANK]; MAX_TAIL];
        let cb = vec![vec![0.0; RANK]; TOP_K];
        let out = ref_selector_chain(anchor, &cand_ids, &unary_logits, &sel_h, &cb, &cb);
        assert_eq!(out.len(), MAX_TAIL);
        for (tok, p) in out {
            assert_eq!(tok, 5);
            assert!((p - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn full_kv_page_indexing() {
        for p in [0usize, 1, 4095, 4096, 4097, 8191, 8192] {
            let pg = p / PAGE;
            let off = p % PAGE;
            assert_eq!(pg * PAGE + off, p);
            assert_eq!(pg, p >> 12);
            assert_eq!(off, p & (PAGE - 1));
        }
    }
}
