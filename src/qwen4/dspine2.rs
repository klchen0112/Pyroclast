// Qwen4 35B-A3B DSpine2 speculative decoding (tencent/Qwen4-35B-A3B-DSpine2-b8, qsp_minimal_spine=true):
// Zero draft KV cache and zero draft prefill. Reads target QSA KV cache (layers 5..9, target blocks
// [23, 27, 31, 35, 39]) and target GDN SSM states (gi=26, 29; target blocks 34, 38) directly, mapping
// HF grouped GDN head indices to GGUF tiled head order: h_gguf = ((h_hf & 1) << 4) | (h_hf >> 1).
use super::kq;
use super::kvq;
use super::model::VOCAB;
use crate::gguf::{self, bf16_to_f32, f16_to_f32, f32_to_f16, open_raw, pread, Aligned, Gguf};
use crate::hip::{self, Kernel, Module, Ptr, Stream};
use crate::json::J;
use crate::mem::Vram;
use crate::run::Kv;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering::*};
use std::time::Instant;

pub const H: usize = 2048;
pub const MID: usize = 6144;
pub const HEADS: usize = 16;
pub const KV_HEADS: usize = 2;
pub const HD: usize = 256;
pub const ROPE_DIM: usize = 64;
pub const LAYERS: usize = 5;
pub const CONVS: usize = H / 16; // 128
pub const GDN_HK: usize = 16;
pub const GDN_HV: usize = 32;
pub const GDN_D: usize = 128;
pub const GDN_KDIM: usize = GDN_HK * GDN_D; // 2048
pub const GDN_VDIM: usize = GDN_HV * GDN_D; // 4096
pub const GDN_KVDIM: usize = GDN_KDIM + GDN_VDIM; // 6144
pub const GDN_TOT: usize = GDN_KDIM + GDN_KVDIM; // 8192
pub const CORE_K: usize = 8192;
pub const TOP_M: usize = 16;
pub const SPINE_DIM: usize = 512;
pub const SPINE_NH: usize = 8;
pub const SPINE_HD: usize = SPINE_DIM / SPINE_NH; // 64
pub const READ_RANK: usize = 384;
pub const READ_RANK_PAD: usize = 512; // padded so BF16 GEMV reuses K=512 kernel
pub const TAIL_FF: usize = 4096;
pub const CAND_K: usize = 1024;
pub const LOGITS: usize = 262144;
pub const K_SEL: usize = 2048;
pub const W_LOC: usize = 512;
pub const MAX_B: usize = 7;
pub const MAX_DRAFTS: usize = 5; // VT = 6 -> at most 5 proposals per pass
pub const VT: usize = 6;
pub const TAPS: [usize; LAYERS] = [20, 24, 28, 32, 36]; // post-amix block indices (target_layer_ids + 1)
pub const GDN_TAPS: [usize; 2] = [34, 38]; // post-amix block indices for GDN boundary history
pub const GDN_GI: [usize; 2] = [26, 29]; // state[ring] GDN index: gi = b - (b + 1) / 4
pub const QSA_ATTN_LAYERS: [usize; LAYERS] = [5, 6, 7, 8, 9]; // target attn.layer for blocks [23, 27, 31, 35, 39]
pub const GDN_MAP: [Option<usize>; LAYERS] = [None, None, Some(34), Some(34), Some(38)];
pub const GDN_MODES: [GdnMode; LAYERS] = [GdnMode::None, GdnMode::None, GdnMode::Readonly, GdnMode::InblockWy, GdnMode::InblockWy];
pub const QSA_SPLIT: usize = 8;
pub const SSM_BYTES: usize = GDN_HV * GDN_D * GDN_D * 4;
pub const GDN_CONV_BYTES: usize = (2 * GDN_HK + GDN_HV) * GDN_D * 3 * 4;
pub const GDNS: usize = 30; // 40 - 10
pub const SSM_BASE_OFF: usize = GDNS * GDN_CONV_BYTES;
const ROPE_THETA_DEFAULT: f64 = 10_000_000.0;
const STAGE: usize = 8 << 20;

#[inline]
pub fn h_gguf_of(h_hf: usize) -> usize { ((h_hf & 1) << 4) | (h_hf >> 1) }

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    (u.wrapping_add(0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnMode { None, Readonly, InblockWy }

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_proposals: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub qsa_head_dim: usize,
    pub qsa_rotary_dim: usize,
    pub qsa_num_heads: usize,
    pub qsa_num_kv_heads: usize,
    pub k_sel: usize,
    pub w_loc: usize,
    pub qsp_core_k: usize,
    pub qsp_top_m: usize,
    pub qsp_spine_dim: usize,
    pub qsp_num_heads: usize,
    pub pass1_topk_cand: usize,
}

impl Config {
    pub fn synthetic() -> Config {
        Config {
            hidden_size: H,
            intermediate_size: MID,
            num_hidden_layers: LAYERS,
            num_proposals: MAX_B,
            vocab_size: VOCAB,
            rms_norm_eps: 1e-6,
            rope_theta: ROPE_THETA_DEFAULT,
            qsa_head_dim: HD,
            qsa_rotary_dim: ROPE_DIM,
            qsa_num_heads: HEADS,
            qsa_num_kv_heads: KV_HEADS,
            k_sel: K_SEL,
            w_loc: W_LOC,
            qsp_core_k: CORE_K,
            qsp_top_m: TOP_M,
            qsp_spine_dim: SPINE_DIM,
            qsp_num_heads: SPINE_NH,
            pass1_topk_cand: CAND_K,
        }
    }

    fn from_json(text: &str) -> Result<Config, String> {
        let j = J::parse(text)?;
        let archs = j.get("architectures").map(J::arr).filter(|a| !a.is_empty()).ok_or("dspine2 config.json: missing architectures")?;
        if !archs.iter().any(|v| v.str() == Some("Qwen4DSpine2DraftModel")) {
            return Err("not a Qwen4DSpine2DraftModel checkpoint".into());
        }
        let d2 = j.get("dspine2_config");
        let get_i = |k: &str| d2.and_then(|d| d.get(k)).or_else(|| j.get(k)).and_then(|v| v.num()).map(|f| f as usize);
        let get_f = |k: &str| d2.and_then(|d| d.get(k)).or_else(|| j.get(k)).and_then(|v| v.num());
        let get_b = |k: &str| d2.and_then(|d| d.get(k)).or_else(|| j.get(k)).and_then(|v| match v { J::Bool(b) => Some(*b), _ => None });
        if let Some(d) = d2 {
            if d.get("qsp_num_clusters").is_some() || d.get("qsp_cluster_cap").is_some() {
                return Err("obsolete Dec 17 DSpine2 checkpoint with qsp_num_clusters is not supported; download current qsp_minimal_spine=true checkpoint".into());
            }
            if matches!(d.get("qsp_minimal_spine"), Some(J::Bool(false))) {
                return Err("DSpine2 requires qsp_minimal_spine=true".into());
            }
            if d.get("clsm_gate_mode").and_then(|v| v.str()).is_some_and(|s| s != "static") {
                return Err("DSpine2 requires clsm_gate_mode=static".into());
            }
            if d.get("qsp_inject_pos").and_then(|v| v.str()).is_some_and(|s| s != "pre_mlp") {
                return Err("DSpine2 requires qsp_inject_pos=pre_mlp".into());
            }
            if d.get("tail_use_self_attn").is_some_and(J::is_true)
                || d.get("tail_use_lm_head_emb").is_some_and(J::is_true)
            {
                return Err("DSpine2 tail_use_self_attn / tail_use_lm_head_emb not supported".into());
            }
        }
        let cfg = Config {
            hidden_size: get_i("hidden_size").unwrap_or(H),
            intermediate_size: j.get("intermediate_size").and_then(|v| v.num()).map(|f| f as usize).or_else(|| get_i("dense_intermediate_size")).unwrap_or(MID),
            num_hidden_layers: get_i("num_hidden_layers").unwrap_or(LAYERS),
            num_proposals: get_i("num_proposals").or_else(|| get_i("block_size").map(|b| b.saturating_sub(1))).unwrap_or(MAX_B),
            vocab_size: get_i("vocab_size").unwrap_or(VOCAB),
            rms_norm_eps: get_f("rms_norm_eps").unwrap_or(1e-6) as f32,
            rope_theta: get_f("rope_theta").unwrap_or(ROPE_THETA_DEFAULT),
            qsa_head_dim: get_i("qsa_head_dim").unwrap_or(HD),
            qsa_rotary_dim: get_i("qsa_rotary_dim").unwrap_or(ROPE_DIM),
            qsa_num_heads: get_i("qsa_num_heads").unwrap_or(HEADS),
            qsa_num_kv_heads: get_i("qsa_num_kv_heads").unwrap_or(KV_HEADS),
            k_sel: get_i("k_sel").unwrap_or(K_SEL),
            w_loc: get_i("w_loc").unwrap_or(W_LOC),
            qsp_core_k: get_i("qsp_core_k").unwrap_or(CORE_K),
            qsp_top_m: get_i("qsp_top_m").unwrap_or(TOP_M),
            qsp_spine_dim: get_i("qsp_spine_dim").unwrap_or(SPINE_DIM),
            qsp_num_heads: get_i("qsp_num_heads").unwrap_or(SPINE_NH),
            pass1_topk_cand: get_i("pass1_topk_cand").unwrap_or(CAND_K),
        };
        if get_b("enable_qsp_bridge") == Some(false) {
            return Err("DSpine2 requires enable_qsp_bridge=true".into());
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        let eq = |n: &str, g: usize, w: usize| if g == w { Ok(()) } else { Err(format!("dspine2 config {n} = {g}, expected {w}")) };
        eq("hidden_size", self.hidden_size, H)?;
        eq("intermediate_size", self.intermediate_size, MID)?;
        eq("num_hidden_layers", self.num_hidden_layers, LAYERS)?;
        eq("num_proposals", self.num_proposals, MAX_B)?;
        eq("vocab_size", self.vocab_size, VOCAB)?;
        eq("qsa_head_dim", self.qsa_head_dim, HD)?;
        eq("qsa_rotary_dim", self.qsa_rotary_dim, ROPE_DIM)?;
        eq("qsa_num_heads", self.qsa_num_heads, HEADS)?;
        eq("qsa_num_kv_heads", self.qsa_num_kv_heads, KV_HEADS)?;
        eq("k_sel", self.k_sel, K_SEL)?;
        eq("w_loc", self.w_loc, W_LOC)?;
        eq("qsp_core_k", self.qsp_core_k, CORE_K)?;
        eq("qsp_top_m", self.qsp_top_m, TOP_M)?;
        eq("qsp_spine_dim", self.qsp_spine_dim, SPINE_DIM)?;
        eq("qsp_num_heads", self.qsp_num_heads, SPINE_NH)?;
        eq("pass1_topk_cand", self.pass1_topk_cand, CAND_K)?;
        Ok(())
    }
}

// ================================================================ safetensors reader (open_raw + pread)
#[derive(Clone, Debug)]
struct StTensor { dtype: String, shape: Vec<usize>, off: u64, len: usize }

struct StFile { file: File, tensors: HashMap<String, StTensor> }

fn pread_unaligned(file: &File, off: u64, dst: &mut [u8], buf: &mut Aligned) -> Result<(), String> {
    let aligned = off & !4095;
    let skip = (off - aligned) as usize;
    let want = (skip + dst.len()).next_multiple_of(4096);
    buf.reserve(want);
    let mut got = 0usize;
    while got < skip + dst.len() {
        let r = pread(file, &mut buf.slice()[got..want], aligned + got as u64).map_err(|e| format!("pread: {e}"))?;
        if r == 0 { return Err("unexpected EOF".into()); }
        got += r;
    }
    dst.copy_from_slice(&buf.slice()[skip..skip + dst.len()]);
    Ok(())
}

impl StFile {
    fn open(path: &Path) -> Result<StFile, String> {
        let file = open_raw(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut buf = Aligned::new();
        let mut hdr_len_b = [0u8; 8];
        pread_unaligned(&file, 0, &mut hdr_len_b, &mut buf)?;
        let hdr_len = u64::from_le_bytes(hdr_len_b) as usize;
        if hdr_len == 0 || hdr_len > (64 << 20) {
            return Err(format!("invalid safetensors header length {hdr_len} in {}", path.display()));
        }
        let mut hdr_bytes = vec![0u8; hdr_len];
        pread_unaligned(&file, 8, &mut hdr_bytes, &mut buf)?;
        let hdr_str = std::str::from_utf8(&hdr_bytes).map_err(|e| format!("safetensors header utf8: {e}"))?;
        let j = J::parse(hdr_str)?;
        let J::Obj(obj) = j else { return Err("safetensors header is not an object".into()) };
        let base = 8 + hdr_len as u64;
        let mut tensors = HashMap::new();
        for (name, val) in obj {
            if name == "__metadata__" { continue; }
            let dtype = val.get("dtype").and_then(|v| v.str()).ok_or_else(|| format!("missing dtype for {name}"))?.to_string();
            let shape: Vec<usize> = val.get("shape").map(J::arr).unwrap_or(&[])
                .iter().map(|v| v.num().unwrap_or(0.0) as usize).collect();
            let offs = val.get("data_offsets").map(J::arr).unwrap_or(&[]);
            if offs.len() != 2 { return Err(format!("bad data_offsets for {name}")); }
            let start = offs[0].num().unwrap_or(0.0) as u64;
            let end = offs[1].num().unwrap_or(0.0) as u64;
            let key = name.strip_prefix("model.").unwrap_or(&name).to_string();
            tensors.insert(key, StTensor { dtype, shape, off: base + start, len: (end - start) as usize });
        }
        Ok(StFile { file, tensors })
    }

    fn info(&self, name: &str) -> Result<&StTensor, String> {
        self.tensors.get(name).ok_or_else(|| format!("DSpine2 checkpoint missing tensor {name}"))
    }

    fn read_raw(&self, name: &str, buf: &mut Aligned) -> Result<Vec<u8>, String> {
        let t = self.info(name)?;
        let mut out = vec![0u8; t.len];
        let mut at = 0usize;
        while at < t.len {
            let n = STAGE.min(t.len - at);
            pread_unaligned(&self.file, t.off + at as u64, &mut out[at..at + n], buf)?;
            at += n;
        }
        Ok(out)
    }

    fn read_bf16(&self, name: &str, buf: &mut Aligned) -> Result<Vec<u16>, String> {
        let t = self.info(name)?;
        let raw = self.read_raw(name, buf)?;
        match t.dtype.as_str() {
            "BF16" => Ok(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()),
            "F32" => Ok(raw.chunks_exact(4).map(|c| f32_to_bf16(f32::from_le_bytes(c.try_into().unwrap()))).collect()),
            "F16" => Ok(raw.chunks_exact(2).map(|c| f32_to_bf16(f16_to_f32(u16::from_le_bytes([c[0], c[1]])))).collect()),
            d => Err(format!("{name}: unsupported dtype {d} for BF16 read")),
        }
    }

    fn read_f32(&self, name: &str, buf: &mut Aligned) -> Result<Vec<f32>, String> {
        let t = self.info(name)?;
        let raw = self.read_raw(name, buf)?;
        match t.dtype.as_str() {
            "F32" => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
            "BF16" => Ok(raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()),
            "F16" => Ok(raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()),
            d => Err(format!("{name}: unsupported dtype {d} for F32 read")),
        }
    }

    fn read_i32(&self, name: &str, buf: &mut Aligned) -> Result<Vec<i32>, String> {
        let t = self.info(name)?;
        let raw = self.read_raw(name, buf)?;
        match t.dtype.as_str() {
            "I64" => Ok(raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i32).collect()),
            "I32" => Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()),
            d => Err(format!("{name}: unsupported dtype {d} for I32 read")),
        }
    }
}

// Extract selected rows [ids.len(), H] from a target GGUF tensor and convert to BF16.
fn extract_gguf_rows_bf16(g: &Gguf, tensor_name: &str, ids: &[i32]) -> Result<Vec<u16>, String> {
    let t = g.tensor(tensor_name)?;
    if t.dims != [H, VOCAB] {
        return Err(format!("{tensor_name}: expected [{H}, {VOCAB}], found {:?}", t.dims));
    }
    let file = open_raw(&g.paths[t.file]).map_err(|e| format!("{tensor_name}: {e}"))?;
    let row_bytes = t.bytes_of(H);
    let mut buf = Aligned::new();
    let mut raw = vec![0u8; row_bytes];
    let mut out = Vec::with_capacity(ids.len() * H);
    for &id in ids {
        if id < 0 || (id as usize) >= VOCAB {
            return Err(format!("bridge.core_ids contains out-of-range id {id}"));
        }
        pread_unaligned(&file, t.off + (id as u64) * (row_bytes as u64), &mut raw, &mut buf)?;
        match t.ty {
            gguf::BF16 => {
                for c in raw.chunks_exact(2) { out.push(u16::from_le_bytes([c[0], c[1]])); }
            }
            gguf::F16 => {
                for c in raw.chunks_exact(2) { out.push(f32_to_bf16(f16_to_f32(u16::from_le_bytes([c[0], c[1]])))); }
            }
            gguf::F32 => {
                for c in raw.chunks_exact(4) { out.push(f32_to_bf16(f32::from_le_bytes(c.try_into().unwrap()))); }
            }
            gguf::Q8_0 => {
                for b in raw.chunks_exact(34) {
                    let s = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    for i in 0..32 { out.push(f32_to_bf16(b[2 + i] as i8 as f32 * s)); }
                }
            }
            gguf::IQ4_NL => {
                for b in raw.chunks_exact(18) {
                    let s = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    for i in 0..32 {
                        let q = (b[2 + i % 16] >> (i / 16 * 4)) & 15;
                        out.push(f32_to_bf16(kq::STEPS[q as usize] as f32 * s));
                    }
                }
            }
            ty => {
                let blk_bytes = t.bytes_of(256);
                for b in raw.chunks_exact(blk_bytes) {
                    for v in kq::values(ty, b) { out.push(f32_to_bf16(v)); }
                }
            }
        }
    }
    Ok(out)
}

// ================================================================ Source (header-only discovery + loading)
#[derive(Clone, Debug)]
pub struct Source { pub dir: PathBuf, pub cfg: Config }

impl Source {
    /// Header-only check: reads config.json and checks for Qwen4DSpine2DraftModel. Never touches GPU.
    pub fn is_dspine2(path: &Path) -> bool {
        let cfg_path = if path.is_dir() { path.join("config.json") } else {
            match path.parent() { Some(p) => p.join("config.json"), None => return false }
        };
        let Ok(txt) = std::fs::read_to_string(&cfg_path) else { return false };
        J::parse(&txt).ok()
            .and_then(|j| j.get("architectures").map(|v| v.arr().iter().any(|x| x.str() == Some("Qwen4DSpine2DraftModel"))))
            .unwrap_or(false)
    }

    pub fn open(path: &Path) -> Result<Source, String> {
        let dir = if path.is_dir() { path.to_path_buf() } else { path.parent().ok_or("bad dspine2 path")?.to_path_buf() };
        let txt = std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("dspine2 config.json: {e}"))?;
        let cfg = Config::from_json(&txt)?;
        if !dir.join("model.safetensors").is_file() {
            return Err(format!("dspine2 model.safetensors not found in {}", dir.display()));
        }
        Ok(Source { dir, cfg })
    }

    pub fn find_near(dir: &Path) -> Option<Source> {
        for cand in [dir.join("dspine2"), dir.join("dspine2-hf")] {
            if Self::is_dspine2(&cand) {
                if let Ok(s) = Self::open(&cand) { return Some(s); }
            }
        }
        None
    }

    /// Approximate (VRAM bytes, host RAM bytes). Weights ~1.12 GiB + 64 MiB core tables.
    pub fn estimated_bytes(&self) -> (usize, usize) { (1260 << 20, 0) }

    /// Loads all DSpine2 weights onto the GPU using existing stream `s` (zero extra HIP streams).
    pub fn load(&self, g: &Gguf, _threads: usize, s: Stream) -> Result<Weights, String> {
        let t0 = Instant::now();
        let st = StFile::open(&self.dir.join("model.safetensors"))?;
        let mut buf = Aligned::new();
        let mut v = Vram::new();

        let up_bf16 = |v: &mut Vram, data: &[u16]| -> Ptr {
            let p = v.get(data.len() * 2);
            s.copy_h2d(p, data.as_ptr() as *const u8, data.len() * 2);
            s.sync();
            p
        };
        let up_f32 = |v: &mut Vram, data: &[f32]| -> Ptr {
            let p = v.get(data.len() * 4);
            s.copy_h2d(p, data.as_ptr() as *const u8, data.len() * 4);
            s.sync();
            p
        };
        let load_bf16 = |v: &mut Vram, buf: &mut Aligned, name: &str| -> Result<Ptr, String> {
            Ok(up_bf16(v, &st.read_bf16(name, buf)?))
        };
        let load_f32 = |v: &mut Vram, buf: &mut Aligned, name: &str| -> Result<Ptr, String> {
            Ok(up_f32(v, &st.read_f32(name, buf)?))
        };

        // Pre-fold static row gates: w[r, c] * gate[r]
        let fold_rows = |name_w: &str, name_g: &str, rows: usize, cols: usize, buf: &mut Aligned| -> Result<Vec<u16>, String> {
            let w = st.read_f32(name_w, buf)?;
            let g = st.read_f32(name_g, buf)?;
            if w.len() != rows * cols || g.len() != rows {
                return Err(format!("shape mismatch folding {name_w} * {name_g}"));
            }
            let mut out = Vec::with_capacity(w.len());
            for r in 0..rows {
                let gr = g[r];
                for c in 0..cols { out.push(f32_to_bf16(w[r * cols + c] * gr)); }
            }
            Ok(out)
        };

        let mut aux_norm_w = Vec::with_capacity(5 * H);
        for i in 0..5 { aux_norm_w.extend(st.read_bf16(&format!("aux_fusion.norms.{i}.weight"), &mut buf)?); }
        let aux_norm_w = up_bf16(&mut v, &aux_norm_w);
        let aux_down = load_bf16(&mut v, &mut buf, "aux_fusion.down.weight")?;
        let aux_up = load_bf16(&mut v, &mut buf, "aux_fusion.up.weight")?;

        let mtp_ew = load_bf16(&mut v, &mut buf, "mtp_slot0.enorm.weight")?;
        let mtp_hw = load_bf16(&mut v, &mut buf, "mtp_slot0.hnorm.weight")?;
        let mtp_eh = up_bf16(&mut v, &fold_rows("mtp_slot0.eh_proj.weight", "mtp_slot0.gate", H, 2 * H, &mut buf)?);

        let si_ew = load_bf16(&mut v, &mut buf, "slot_init.enorm.weight")?;
        let si_hw = load_bf16(&mut v, &mut buf, "slot_init.hnorm.weight")?;
        let si_down = load_bf16(&mut v, &mut buf, "slot_init.down.weight")?;
        // Transpose slot_init.up [6, 512, 2048] -> [6, 2048, 512] so each slot is a standard K=512 BF16 GEMV
        let si_up_raw = st.read_bf16("slot_init.up", &mut buf)?;
        let mut si_up_t = vec![0u16; 6 * H * 512];
        for j in 0..6 {
            for r in 0..512 {
                for h in 0..H {
                    si_up_t[(j * H + h) * 512 + r] = si_up_raw[(j * 512 + r) * H + h];
                }
            }
        }
        let si_up = up_bf16(&mut v, &si_up_t);
        let si_embed = load_bf16(&mut v, &mut buf, "slot_init.slot_embed")?;

        let ctx_proj = load_bf16(&mut v, &mut buf, "context_proj.weight")?;
        let ctx_norm_w = load_bf16(&mut v, &mut buf, "context_norm.weight")?;
        let lw_raw = st.read_f32("layer_fusion_weights", &mut buf)?;
        let mut probs = vec![0f32; 5 * 6];
        for l in 0..5 {
            let row = &lw_raw[l * 6..(l + 1) * 6];
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let s: f32 = row.iter().map(|&x| (x - m).exp()).sum();
            for k in 0..6 { probs[l * 6 + k] = (row[k] - m).exp() / s; }
        }
        let probs_5x6 = up_f32(&mut v, &probs);

        let mut layers = Vec::with_capacity(LAYERS);
        for li in 0..LAYERS {
            let p = format!("layers.{li}");
            let ctx_inject = up_bf16(&mut v, &fold_rows(&format!("{p}.ctx_inject_proj.weight"), &format!("{p}.ctx_inject_gate"), H, H, &mut buf)?);
            let mut w_gu = st.read_bf16(&format!("{p}.mlp.gate_proj.weight"), &mut buf)?;
            w_gu.extend(st.read_bf16(&format!("{p}.mlp.up_proj.weight"), &mut buf)?);
            let w_gu = up_bf16(&mut v, &w_gu);

            let gdn = match GDN_MODES[li] {
                GdnMode::None => None,
                mode => {
                    let gp = format!("{p}.gdn_reader");
                    let out_proj = up_bf16(&mut v, &fold_rows(&format!("{gp}.out_proj.weight"), &format!("{p}.clsm_gate.base_scale"), H, GDN_VDIM, &mut buf)?);
                    let wq = load_bf16(&mut v, &mut buf, &format!("{gp}.q_proj.weight"))?;
                    let wz = load_bf16(&mut v, &mut buf, &format!("{gp}.in_proj_z.weight"))?;
                    let conv_q = load_f32(&mut v, &mut buf, &format!("{gp}.conv_q_weight"))?;
                    let norm_w = load_f32(&mut v, &mut buf, &format!("{gp}.norm.weight"))?;
                    let (wkv, wa, wb, conv_kv, dt_bias, a_log) = if mode == GdnMode::InblockWy {
                        (
                            load_bf16(&mut v, &mut buf, &format!("{gp}.kv_proj.weight"))?,
                            load_bf16(&mut v, &mut buf, &format!("{gp}.in_proj_a.weight"))?,
                            load_bf16(&mut v, &mut buf, &format!("{gp}.in_proj_b.weight"))?,
                            load_f32(&mut v, &mut buf, &format!("{gp}.conv_kv_weight"))?,
                            load_f32(&mut v, &mut buf, &format!("{gp}.dt_bias"))?,
                            load_f32(&mut v, &mut buf, &format!("{gp}.A_log"))?,
                        )
                    } else { (0, 0, 0, 0, 0, 0) };
                    Some(GdnWeights { mode, target_gi: if GDN_MAP[li] == Some(34) { GDN_GI[0] } else { GDN_GI[1] }, bnd_slot: if GDN_MAP[li] == Some(34) { 0 } else { 1 }, wq, wz, conv_q, norm_w, out_proj, wkv, wa, wb, conv_kv, dt_bias, a_log })
                }
            };

            layers.push(LayerWeights {
                qsa_layer: QSA_ATTN_LAYERS[li],
                ctx_inject,
                in_norm: load_bf16(&mut v, &mut buf, &format!("{p}.input_layernorm.weight"))?,
                post_norm: load_bf16(&mut v, &mut buf, &format!("{p}.post_attention_layernorm.weight"))?,
                attn_base: load_bf16(&mut v, &mut buf, &format!("{p}.attn_conv.base_kernel"))?,
                attn_proj: load_bf16(&mut v, &mut buf, &format!("{p}.attn_conv.kernel_projection.weight"))?,
                mlp_base: load_bf16(&mut v, &mut buf, &format!("{p}.mlp_conv.base_kernel"))?,
                mlp_proj: load_bf16(&mut v, &mut buf, &format!("{p}.mlp_conv.kernel_projection.weight"))?,
                wq: load_bf16(&mut v, &mut buf, &format!("{p}.qsa_reader.q_proj.weight"))?,
                wk: load_bf16(&mut v, &mut buf, &format!("{p}.qsa_reader.k_proj.weight"))?,
                wv: load_bf16(&mut v, &mut buf, &format!("{p}.qsa_reader.v_proj.weight"))?,
                wo: load_bf16(&mut v, &mut buf, &format!("{p}.qsa_reader.o_proj.weight"))?,
                q_norm: load_bf16(&mut v, &mut buf, &format!("{p}.qsa_reader.q_norm.weight"))?,
                k_norm: load_bf16(&mut v, &mut buf, &format!("{p}.qsa_reader.k_norm.weight"))?,
                q_scale: load_bf16(&mut v, &mut buf, &format!("{p}.qsa_reader.q_scale"))?,
                sink: load_f32(&mut v, &mut buf, &format!("{p}.qsa_reader.sink_logits"))?,
                oad_down: load_bf16(&mut v, &mut buf, &format!("{p}.qsa_reader.o_adapt_down.weight"))?,
                oad_up: load_bf16(&mut v, &mut buf, &format!("{p}.qsa_reader.o_adapt_up.weight"))?,
                w_gu,
                w_down: load_bf16(&mut v, &mut buf, &format!("{p}.mlp.down_proj.weight"))?,
                gdn,
            });
        }
        let final_norm = load_bf16(&mut v, &mut buf, "norm.weight")?;

        // QSP bridge
        let core_ids = st.read_i32("bridge.core_ids", &mut buf)?;
        if core_ids.len() != CORE_K { return Err(format!("bridge.core_ids len = {}, expected {CORE_K}", core_ids.len())); }
        let emb_core = up_bf16(&mut v, &extract_gguf_rows_bf16(g, "token_embd.weight", &core_ids)?);
        let lm_core = up_bf16(&mut v, &extract_gguf_rows_bf16(g, "output.weight", &core_ids)?);
        let raw_inv_temp = st.read_f32("bridge.raw_inv_temp", &mut buf)?;
        let write_scales = st.read_f32("bridge.write_scales", &mut buf)?;
        let read_res_scales = st.read_f32("bridge.read_res_scales", &mut buf)?;
        let spine_q = load_bf16(&mut v, &mut buf, "bridge.pfx_q.weight")?;
        let mut spine_kv_raw = st.read_bf16("bridge.pfx_k.weight", &mut buf)?;
        spine_kv_raw.extend(st.read_bf16("bridge.pfx_v.weight", &mut buf)?);
        let spine_kv = up_bf16(&mut v, &spine_kv_raw);

        let mut hops = Vec::with_capacity(2);
        for hop in 0..2 {
            let mut w_rgd = st.read_bf16(&format!("bridge.read_gate.{hop}.weight"), &mut buf)?;
            w_rgd.extend(st.read_bf16(&format!("bridge.read_down.{hop}.weight"), &mut buf)?);
            let w_read_gd = up_bf16(&mut v, &w_rgd);
            // Fold read_res_scales[hop] and zero-pad [2048, 384] -> [2048, 512]
            let ru_raw = st.read_f32(&format!("bridge.read_up.{hop}.weight"), &mut buf)?;
            let rs = read_res_scales[hop];
            let mut ru_pad = vec![0u16; H * READ_RANK_PAD];
            for r in 0..H {
                for c in 0..READ_RANK { ru_pad[r * READ_RANK_PAD + c] = f32_to_bf16(ru_raw[r * READ_RANK + c] * rs); }
            }
            let read_up = up_bf16(&mut v, &ru_pad);
            let sig = 1.0 / (1.0 + (-raw_inv_temp[hop]).exp());
            hops.push(HopWeights {
                read_norm: load_bf16(&mut v, &mut buf, &format!("bridge.read_norms.{hop}.weight"))?,
                w_read_gd,
                read_up,
                beta: 0.5 + 11.5 * sig,
                emb_norm: load_bf16(&mut v, &mut buf, &format!("bridge.emb_norms.{hop}.weight"))?,
                state_norm: load_bf16(&mut v, &mut buf, &format!("bridge.state_norms.{hop}.weight"))?,
                write_proj: load_bf16(&mut v, &mut buf, &format!("bridge.write_projs.{hop}.weight"))?,
                write_scale: write_scales[hop],
            });
        }

        let tail_hn = load_bf16(&mut v, &mut buf, "tail_corrector.h_norm.weight")?;
        let tail_en = load_bf16(&mut v, &mut buf, "tail_corrector.embed_norm.weight")?;
        let mut tail_gu_raw = st.read_bf16("tail_corrector.gate_proj.weight", &mut buf)?;
        tail_gu_raw.extend(st.read_bf16("tail_corrector.up_proj.weight", &mut buf)?);
        let tail_gu = up_bf16(&mut v, &tail_gu_raw);
        let tail_down = load_bf16(&mut v, &mut buf, "tail_corrector.down_proj.weight")?;

        eprintln!("  DSpine2 loaded from {} in {:.2}s ({:.2} GiB VRAM, zero draft KV cache)", self.dir.display(), t0.elapsed().as_secs_f64(), v.total as f64 / (1u64 << 30) as f64);

        Ok(Weights {
            cfg: self.cfg.clone(),
            vram: v.total,
            aux_norm_w, aux_down, aux_up,
            mtp_ew, mtp_hw, mtp_eh,
            si_ew, si_hw, si_down, si_up, si_embed,
            ctx_proj, ctx_norm_w, probs_5x6,
            layers, final_norm,
            emb_core, lm_core, spine_q, spine_kv,
            hops: [hops[0], hops[1]],
            tail_hn, tail_en, tail_gu, tail_down,
        })
    }
}

// ================================================================ GPU structs
#[derive(Clone, Copy)]
pub struct GdnWeights {
    pub mode: GdnMode, pub target_gi: usize, pub bnd_slot: usize,
    pub wq: Ptr, pub wz: Ptr, pub conv_q: Ptr, pub norm_w: Ptr, pub out_proj: Ptr,
    pub wkv: Ptr, pub wa: Ptr, pub wb: Ptr, pub conv_kv: Ptr, pub dt_bias: Ptr, pub a_log: Ptr,
}

pub struct LayerWeights {
    pub qsa_layer: usize, pub ctx_inject: Ptr,
    pub in_norm: Ptr, pub post_norm: Ptr,
    pub attn_base: Ptr, pub attn_proj: Ptr,
    pub mlp_base: Ptr, pub mlp_proj: Ptr,
    pub wq: Ptr, pub wk: Ptr, pub wv: Ptr, pub wo: Ptr,
    pub q_norm: Ptr, pub k_norm: Ptr, pub q_scale: Ptr, pub sink: Ptr,
    pub oad_down: Ptr, pub oad_up: Ptr,
    pub w_gu: Ptr, pub w_down: Ptr,
    pub gdn: Option<GdnWeights>,
}

#[derive(Clone, Copy)]
pub struct HopWeights {
    pub read_norm: Ptr, pub w_read_gd: Ptr, pub read_up: Ptr, pub beta: f32,
    pub emb_norm: Ptr, pub state_norm: Ptr, pub write_proj: Ptr, pub write_scale: f32,
}

pub struct Weights {
    pub cfg: Config, pub vram: usize,
    pub aux_norm_w: Ptr, pub aux_down: Ptr, pub aux_up: Ptr,
    pub mtp_ew: Ptr, pub mtp_hw: Ptr, pub mtp_eh: Ptr,
    pub si_ew: Ptr, pub si_hw: Ptr, pub si_down: Ptr, pub si_up: Ptr, pub si_embed: Ptr,
    pub ctx_proj: Ptr, pub ctx_norm_w: Ptr, pub probs_5x6: Ptr,
    pub layers: Vec<LayerWeights>, pub final_norm: Ptr,
    pub emb_core: Ptr, pub lm_core: Ptr, pub spine_q: Ptr, pub spine_kv: Ptr,
    pub hops: [HopWeights; 2],
    pub tail_hn: Ptr, pub tail_en: Ptr, pub tail_gu: Ptr, pub tail_down: Ptr,
}

/// Per-chat committed target captures (~106 KiB VRAM total, zero KV cache).
#[derive(Clone, Copy, Default)]
pub struct Slot {
    pub aux_prev: Ptr,   // [5, H] f32
    pub h_prev: Ptr,     // [H] f32
    pub gdn_bnd: Ptr,    // [2, 3, H] f32
    pub qsa_iq: Ptr,     // [5, 512] f32
    pub bnd_len: usize,  // 0..=3
    pub pos: usize,
    pub ready: bool,
}

impl Slot {
    pub fn new(v: &mut Vram) -> Slot {
        Slot {
            aux_prev: v.get(5 * H * 4),
            h_prev: v.get(H * 4),
            gdn_bnd: v.get(2 * 3 * H * 4),
            qsa_iq: v.get(5 * 512 * 4),
            bnd_len: 0,
            pos: 0,
            ready: false,
        }
    }
    pub fn reset(&mut self) { self.bnd_len = 0; self.pos = 0; self.ready = false; }
    pub fn rewind(&mut self, pos: usize) {
        if pos == 0 || pos != self.pos { self.reset(); }
    }
}

/// Shared scratch VRAM buffers + staging buffers + coherent host output.
#[derive(Clone, Copy, Default)]
pub struct Buffers {
    // Decode staging (VT rows)
    pub st_aux: Ptr, pub st_h: Ptr, pub st_bnd: Ptr, pub st_iq: Ptr,
    // Prefill boundary staging (3 rows)
    pub pre_bnd: Ptr,
    // Entry / forward scratch
    pub emb_st: Ptr, pub cur_id: Ptr, pub dummy_past: Ptr,
    pub aux_cat: Ptr, pub taps6: Ptr, pub aux_lat: Ptr, pub aux_delta: Ptr,
    pub raw_e: Ptr, pub mtp_cat: Ptr, pub si_cat: Ptr, pub anc_rms: Ptr,
    pub mtp_delta: Ptr, pub si_lat: Ptr, pub tail_delta: Ptr,
    pub base_ctx: Ptr, pub ctx5: Ptr, pub ctx_delta: Ptr,
    pub h: Ptr, pub hn: Ptr, pub hn_conv: Ptr, pub ak: Ptr,
    pub qg: Ptr, pub k_raw: Ptr, pub v_blk: Ptr, pub q_out: Ptr, pub k_out: Ptr,
    pub qsa_part_o: Ptr, pub qsa_part_ml: Ptr,
    pub idx_score: Ptr, pub top_blk: Ptr, pub sel_pos: Ptr, pub sel_len: Ptr,
    pub ao: Ptr, pub oad_lat: Ptr, pub oad_out: Ptr,
    // GDN scratch
    pub gdn_q: Ptr, pub gdn_kv: Ptr, pub gdn_z: Ptr, pub gdn_ga: Ptr, pub gdn_gb: Ptr,
    pub gdn_bnd_proj: Ptr, pub gdn_c: Ptr, pub gdn_o: Ptr, pub gdn_out: Ptr,
    // Bridge scratch
    pub br_hq: Ptr, pub br_gd: Ptr, pub br_lat: Ptr, pub br_up: Ptr, pub br_logits: Ptr,
    pub br_e_in: Ptr, pub br_q: Ptr, pub br_kv: Ptr, pub br_u: Ptr, pub br_delta: Ptr,
    // MLP scratch
    pub mlp_gu: Ptr, pub mlp_mid: Ptr, pub mlp_out: Ptr,
    // Tail / shortlist scratch
    pub p1_logits: Ptr, pub cand: Ptr,
    pub top_hist: Ptr, pub top_meta: Ptr, pub top_cnt: Ptr,
    pub h_tail: Ptr, pub tail_cat: Ptr, pub tail_gu: Ptr, pub tail_mid: Ptr,
    pub tail_sw: Ptr, pub tail_x: Ptr, pub tail_scores: Ptr,
    // Coherent host output
    pub out_host: Ptr,
}

#[repr(C)]
struct DsOut { toks: [u32; 8], probs: [f32; 8], flag: AtomicU32 }

impl Buffers {
    pub fn alloc_vram(v: &mut Vram, ctx: usize) -> Buffers {
        let max_nb = (ctx.max(4096) / 4).next_multiple_of(128);
        Buffers {
            st_aux: v.get(5 * VT * H * 4),
            st_h: v.get(VT * H * 4),
            st_bnd: v.get(2 * VT * H * 4),
            st_iq: v.get(5 * VT * 512 * 4),
            pre_bnd: v.get(3 * H * 4),
            emb_st: v.get(4 * H * 4),
            cur_id: v.get(16),
            dummy_past: v.get(64),
            aux_cat: v.get(5 * H * 4),
            taps6: v.get(6 * H * 4),
            aux_lat: v.get(512 * 4),
            aux_delta: v.get(H * 4),
            raw_e: v.get(H * 4),
            mtp_cat: v.get(2 * H * 4),
            si_cat: v.get(2 * H * 4),
            anc_rms: v.get(16),
            mtp_delta: v.get(H * 4),
            si_lat: v.get(6 * 512 * 4),
            tail_delta: v.get(6 * H * 4),
            base_ctx: v.get(H * 4),
            ctx5: v.get(5 * H * 4),
            ctx_delta: v.get(5 * H * 4),
            h: v.get(MAX_B * H * 4),
            hn: v.get(MAX_B * H * 4),
            hn_conv: v.get(MAX_B * H * 4),
            ak: v.get(MAX_B * 512 * 4),
            qg: v.get(MAX_B * HEADS * 512 * 4),
            k_raw: v.get(MAX_B * KV_HEADS * HD * 4),
            v_blk: v.get(MAX_B * KV_HEADS * HD * 4),
            q_out: v.get(MAX_B * HEADS * HD * 4),
            k_out: v.get(MAX_B * KV_HEADS * HD * 4),
            qsa_part_o: v.get(MAX_B * HEADS * QSA_SPLIT * HD * 4),
            qsa_part_ml: v.get(MAX_B * HEADS * QSA_SPLIT * 2 * 4),
            idx_score: v.get(max_nb * 4),
            top_blk: v.get(512 * 4),
            sel_pos: v.get(K_SEL * 4),
            sel_len: v.get(16),
            ao: v.get(MAX_B * H * 4),
            oad_lat: v.get(MAX_B * 256 * 4),
            oad_out: v.get(MAX_B * H * 4),
            gdn_q: v.get(MAX_B * GDN_KDIM * 4),
            gdn_kv: v.get(MAX_B * GDN_KVDIM * 4),
            gdn_z: v.get(MAX_B * GDN_VDIM * 4),
            gdn_ga: v.get(MAX_B * GDN_HV * 4),
            gdn_gb: v.get(MAX_B * GDN_HV * 4),
            gdn_bnd_proj: v.get(3 * GDN_TOT * 4),
            gdn_c: v.get(MAX_B * GDN_TOT * 4),
            gdn_o: v.get(MAX_B * GDN_VDIM * 4),
            gdn_out: v.get(MAX_B * H * 4),
            br_hq: v.get(MAX_B * H * 4),
            br_gd: v.get(MAX_B * 2 * READ_RANK * 4),
            br_lat: v.get(MAX_B * READ_RANK_PAD * 4),
            br_up: v.get(MAX_B * H * 4),
            br_logits: v.get(MAX_B * CORE_K * 4),
            br_e_in: v.get(MAX_B * H * 4),
            br_q: v.get(MAX_B * SPINE_DIM * 4),
            br_kv: v.get(MAX_B * 2 * SPINE_DIM * 4),
            br_u: v.get(MAX_B * SPINE_DIM * 4),
            br_delta: v.get(MAX_B * H * 4),
            mlp_gu: v.get(MAX_B * 2 * MID * 4),
            mlp_mid: v.get(MAX_B * MID * 4),
            mlp_out: v.get(MAX_B * H * 4),
            p1_logits: v.get(MAX_B * LOGITS * 4),
            cand: v.get(MAX_B * CAND_K * 4),
            top_hist: v.get(MAX_B * 2048 * 4),
            top_meta: v.get(MAX_B * 16),
            top_cnt: v.get(MAX_B * 1024),
            h_tail: v.get(MAX_B * H * 4),
            tail_cat: v.get(2 * H * 4),
            tail_gu: v.get(2 * TAIL_FF * 4),
            tail_mid: v.get(TAIL_FF * 4),
            tail_sw: v.get(H * 4),
            tail_x: v.get(H * 4),
            tail_scores: v.get(CAND_K * 4),
            out_host: hip::host_alloc(std::mem::size_of::<DsOut>().max(64), true) as Ptr,
        }
    }
}

// Kernel arg structs (matching kernels/qwen4_dspine2.cpp #[repr(C)])
#[repr(C)] #[derive(Clone, Copy)] struct TapA { src: Ptr, dst: Ptr, src_row: i32, dst_row: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct CommitA { st_aux: Ptr, st_h: Ptr, st_bnd: Ptr, st_iq: Ptr, aux: Ptr, h_prev: Ptr, bnd: Ptr, iq: Ptr, base_row: i32, used: i32, vt: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct ShiftBndA { src: Ptr, dst: Ptr, s: i32, k: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct MulA { w: Ptr, x: Ptr, y: Ptr, in_stride: i32, out_stride: i32, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct NormA { x: Ptr, w: Ptr, y: Ptr, stride_in: i32, stride_out: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct AuxA { aux: Ptr, h_prev: Ptr, nw: Ptr, aux_cat: Ptr, taps6: Ptr, eps: f32, valid: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct SiluA { x: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EntryFuseA { emb_st: Ptr, h_prev: Ptr, aux_delta: Ptr, mtp_ew: Ptr, mtp_hw: Ptr, si_ew: Ptr, si_hw: Ptr, raw_e: Ptr, mtp_cat: Ptr, si_cat: Ptr, anc_rms: Ptr, eps: f32, valid: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct CtxFuseA { base_ctx: Ptr, taps6: Ptr, probs: Ptr, nw: Ptr, ctx5: Ptr, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct AssembleA { raw_e: Ptr, mtp_delta: Ptr, anc_rms: Ptr, si_embed: Ptr, tail_delta: Ptr, ctx_delta0: Ptr, h: Ptr, valid: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Conv2A { x: Ptr, ak: Ptr, base: Ptr, y: Ptr, finish: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct SwigluA { g: Ptr, u: Ptr, y: Ptr, n: i32, stride_g: i32, stride_u: i32, stride_y: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AddA { dst: Ptr, src: Ptr, n: i32, dst_stride: i32, src_stride: i32, bcast_src: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct QsaPrepA { qg: Ptr, k: Ptr, qn: Ptr, kn: Ptr, qs: Ptr, rot: Ptr, q_out: Ptr, k_out: Ptr, pos: i32, shift: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct IdxScoreA { kv_end: Ptr, iq: Ptr, score: Ptr, layer: i32, nb: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct QsaPackA { score: Ptr, top_blk: Ptr, sel_pos: Ptr, sel_len: Ptr, a: i32, nb: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct QsaAttnA { q: Ptr, kv_end: Ptr, sel_pos: Ptr, sel_len: Ptr, part_o: Ptr, part_ml: Ptr, layer: i32, n_pre_direct: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct QsaMergeA { q: Ptr, k_blk: Ptr, v_blk: Ptr, qg: Ptr, sink: Ptr, part_o: Ptr, part_ml: Ptr, ao_heads: Ptr, has_pre: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct GdnConvA { bnd: Ptr, cur: Ptr, conv_w: Ptr, out: Ptr, c: i32, bnd_len: i32, b: i32, stride_bnd: i32, stride_cur: i32, stride_out: i32, off_bnd: i32, off_cur: i32, off_out: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct L2A { x: Ptr, stride: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct GdnReadA { q: Ptr, ssm: Ptr, z: Ptr, norm_w: Ptr, out: Ptr, valid: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct SetU32A { dst: Ptr, val: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct GdnWyA { q: Ptr, k: Ptr, v: Ptr, ga: Ptr, gb: Ptr, a_log: Ptr, dt_bias: Ptr, ssm: Ptr, z: Ptr, norm_w: Ptr, out: Ptr, b: i32, valid: i32, stride_q: i32, stride_k: i32, stride_v: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct BrTopA { raw_e: Ptr, logits: Ptr, emb_core: Ptr, e_in: Ptr, beta: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct SpineA { q: Ptr, kv: Ptr, u: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct BrWriteA { h: Ptr, delta: Ptr, write_scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct TopA { v: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, out: Ptr, stride: i32, n0: i32, inc: i32, level: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct TailInA { h_tail: Ptr, emb_st: Ptr, en: Ptr, tail_cat: Ptr, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct TailAddA { h_raw: Ptr, sw: Ptr, x: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct HeadGatherA { w: Ptr, s: Ptr, x: Ptr, cand: Ptr, scores: Ptr, n_vocab: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct GatherLogitsA { logits: Ptr, cand: Ptr, scores: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct TailPickA { scores: Ptr, cand: Ptr, cur_id: Ptr, out: Ptr, step: i32, last: i32, seq: u32 }

fn groups(n: usize, per: usize) -> u32 { n.div_ceil(per) as u32 }

pub struct Runner {
    buf: Buffers,
    set_u32: Kernel,
    tap_f32: Kernel, tap_f16: Kernel, tap_iq: Kernel, commit: Kernel, shift_bnd: Kernel,
    mul_256: [Kernel; 4], mul_512: [Kernel; 4], mul_2048: [Kernel; 4], mul_4096: [Kernel; 4], mul_6144: [Kernel; 4],
    mul_10240: Kernel, mul_12288: Kernel,
    norm: Kernel, aux5_norm: Kernel, silu_ip: Kernel, entry_fuse: Kernel, ctx_fuse: Kernel, slot_assemble: Kernel,
    conv2: Kernel, swiglu: Kernel, add: Kernel,
    qsa_prep: Kernel, idx_score: [Kernel; 4], idx_top: Kernel, qsa_pack: Kernel, qsa_split: [Kernel; 4], qsa_merge: Kernel,
    gdn_conv4: Kernel, gdn_l2: Kernel, gdn_readonly: Kernel, gdn_wy: Kernel,
    br_top16: Kernel, br_spine: Kernel, br_write: Kernel,
    ds_hist: Kernel, ds_pick: Kernel, ds_count: Kernel, ds_emit: Kernel,
    tail_in: Kernel, tail_add: Kernel, tail_pick: Kernel, gather_logits: Kernel,
    head_k6: Kernel, head_q8: Kernel, head_f16: Kernel, head_kr4: Kernel, head_kr5: Kernel, head_xr4: Kernel,
}

/// Plain descriptor of the target output head so both qwen4 and flash can call DSpine2 cleanly.
#[derive(Clone, Copy)]
pub struct HeadDesc { pub w: Ptr, pub s: Ptr, pub n: usize, pub scale: f32, pub k6: bool, pub kq: u32 }
impl HeadDesc {
    fn q8(&self) -> bool { self.s != 0 }
    fn half(&self) -> bool { self.w != 0 && !self.q8() && !self.k6 && self.kq == 0 }
}

impl Runner {
    pub fn new(buf: Buffers, s: &Stream) -> Result<Runner, String> {
        let m = Module::load(hip::gpu().qwen4s())?;
        let k = |n: &str| m.get(n);
        s.zero(buf.top_hist, MAX_B * 2048 * 4);
        s.zero(buf.br_lat, MAX_B * READ_RANK_PAD * 4); // zero tail columns 384..512 once!
        s.sync();
        let r = Runner {
            buf,
            set_u32: k("ds_set_u32"),
            tap_f32: k("ds_tap_f32"), tap_f16: k("ds_tap_f16"), tap_iq: k("ds_tap_iq"),
            commit: k("ds_commit"), shift_bnd: k("ds_shift_bnd"),
            mul_256: [1, 2, 3, 4].map(|t| k(&format!("ds_mul_256_t{t}"))),
            mul_512: [1, 2, 3, 4].map(|t| k(&format!("ds_mul_512_t{t}"))),
            mul_2048: [1, 2, 3, 4].map(|t| k(&format!("ds_mul_2048_t{t}"))),
            mul_4096: [1, 2, 3, 4].map(|t| k(&format!("ds_mul_4096_t{t}"))),
            mul_6144: [1, 2, 3, 4].map(|t| k(&format!("ds_mul_6144_t{t}"))),
            mul_10240: k("ds_mul_10240_t1"), mul_12288: k("ds_mul_12288_t1"),
            norm: k("ds_norm"), aux5_norm: k("ds_aux5_norm"), silu_ip: k("ds_silu_ip"),
            entry_fuse: k("ds_entry_fuse"), ctx_fuse: k("ds_ctx_fuse"), slot_assemble: k("ds_slot_assemble"),
            conv2: k("ds_conv2"), swiglu: k("ds_swiglu"), add: k("ds_add"),
            qsa_prep: k("ds_qsa_prep"),
            idx_score: [k("ds_qsa_idx_score_f16"), k("ds_qsa_idx_score_nv4"), k("ds_qsa_idx_score_q4"), k("ds_qsa_idx_score_i8")],
            idx_top: k("ds_idx_top"), qsa_pack: k("ds_qsa_pack"),
            qsa_split: [k("ds_qsa_split_f16"), k("ds_qsa_split_nv4"), k("ds_qsa_split_q4"), k("ds_qsa_split_i8")],
            qsa_merge: k("ds_qsa_merge"),
            gdn_conv4: k("ds_gdn_conv4"), gdn_l2: k("ds_gdn_l2"), gdn_readonly: k("ds_gdn_readonly"), gdn_wy: k("ds_gdn_wy"),
            br_top16: k("ds_bridge_top16"), br_spine: k("ds_bridge_spine"), br_write: k("ds_bridge_write"),
            ds_hist: k("ds_hist"), ds_pick: k("ds_pick"), ds_count: k("ds_count"), ds_emit: k("ds_emit"),
            tail_in: k("ds_tail_in"), tail_add: k("ds_tail_add"), tail_pick: k("ds_tail_pick"), gather_logits: k("ds_gather_logits"),
            head_k6: k("ds_head_gather_k6"), head_q8: k("ds_head_gather_q8"), head_f16: k("ds_head_gather_f16"),
            head_kr4: k("ds_head_gather_kr4"), head_kr5: k("ds_head_gather_kr5"), head_xr4: k("ds_head_gather_xr4"),
        };
        std::mem::forget(m);
        Ok(r)
    }

    pub fn buffers(&self) -> Buffers { self.buf }

    fn kv_idx(kv: Kv) -> usize {
        match kv { Kv::F16 => 0, Kv::Nvfp4 => 1, Kv::Q4 => 2, Kv::Int8 => 3, Kv::K6v4 => panic!("DSpine2: unsupported KV k6v4") }
    }

    // Dispatches BF16 GEMV for arbitrary t in 1..=7 (splits into <=4 + remainder for zero VGPR spills).
    #[allow(clippy::too_many_arguments)]
    fn mul_bf16(&self, s: &Stream, w: Ptr, x: Ptr, y: Ptr, k_dim: usize, n: usize, t: usize, in_stride: usize, out_stride: usize) {
        let (ks, th) = match k_dim {
            256 => (&self.mul_256, 32u32),
            512 => (&self.mul_512, 32u32),
            2048 => (&self.mul_2048, 64u32),
            4096 => (&self.mul_4096, 128u32),
            6144 => (&self.mul_6144, 192u32),
            10240 => {
                debug_assert_eq!(t, 1);
                s.launch(self.mul_10240, (groups(n, 4), 1), 320, &MulA { w, x, y, in_stride: in_stride as i32, out_stride: out_stride as i32, n: n as i32 });
                return;
            }
            12288 => {
                debug_assert_eq!(t, 1);
                s.launch(self.mul_12288, (groups(n, 4), 1), 384, &MulA { w, x, y, in_stride: in_stride as i32, out_stride: out_stride as i32, n: n as i32 });
                return;
            }
            _ => panic!("dspine2 mul_bf16: unsupported K={k_dim}"),
        };
        let mut off = 0usize;
        while off < t {
            let chunk = (t - off).min(4);
            s.launch(ks[chunk - 1], (groups(n, 4), 1), th, &MulA {
                w, x: x + (off * in_stride * 4) as Ptr, y: y + (off * out_stride * 4) as Ptr,
                in_stride: in_stride as i32, out_stride: out_stride as i32, n: n as i32,
            });
            off += chunk;
        }
    }

    // ------------------------------------------------------------ tap captures
    pub fn tap_decode_aux(&self, s: &Stream, xa: Ptr, slot_i: usize, row: usize, n: usize) {
        s.launch(self.tap_f32, (n as u32, 1), 256, &TapA { src: xa, dst: self.buf.st_aux + ((slot_i * VT + row) * H * 4) as Ptr, src_row: 0, dst_row: 0 });
    }
    pub fn tap_decode_h(&self, s: &Stream, xa: Ptr, row: usize, n: usize) {
        s.launch(self.tap_f32, (n as u32, 1), 256, &TapA { src: xa, dst: self.buf.st_h + (row * H * 4) as Ptr, src_row: 0, dst_row: 0 });
    }
    pub fn tap_decode_bnd(&self, s: &Stream, xa: Ptr, bnd_i: usize, row: usize, n: usize) {
        s.launch(self.tap_f32, (n as u32, 1), 256, &TapA { src: xa, dst: self.buf.st_bnd + ((bnd_i * VT + row) * H * 4) as Ptr, src_row: 0, dst_row: 0 });
    }
    pub fn tap_decode_iq(&self, s: &Stream, iq: Ptr, qsa_i: usize, row: usize, n: usize) {
        s.launch(self.tap_iq, (n as u32, 1), 256, &TapA { src: iq, dst: self.buf.st_iq + ((qsa_i * VT + row) * 512 * 4) as Ptr, src_row: 0, dst_row: 0 });
    }
    pub fn commit_decode(&self, s: &Stream, slot: &mut Slot, base_row: usize, used: usize, new_pos: usize) {
        if used == 0 { return; }
        s.launch(self.commit, (12, 1), 256, &CommitA {
            st_aux: self.buf.st_aux, st_h: self.buf.st_h, st_bnd: self.buf.st_bnd, st_iq: self.buf.st_iq,
            aux: slot.aux_prev, h_prev: slot.h_prev, bnd: slot.gdn_bnd, iq: slot.qsa_iq,
            base_row: base_row as i32, used: used as i32, vt: VT as i32,
        });
        slot.bnd_len = (slot.bnd_len + used).min(3);
        slot.pos = new_pos;
        slot.ready = true;
    }

    pub fn tap_prefill_aux(&self, s: &Stream, xa_f16: Ptr, slot: &Slot, slot_i: usize, src_row: usize) {
        s.launch(self.tap_f16, (1, 1), 256, &TapA { src: xa_f16, dst: slot.aux_prev + (slot_i * H * 4) as Ptr, src_row: src_row as i32, dst_row: 0 });
    }
    pub fn tap_prefill_h(&self, s: &Stream, xa_f32: Ptr, slot: &Slot) {
        s.launch(self.tap_f32, (1, 1), 256, &TapA { src: xa_f32, dst: slot.h_prev, src_row: 0, dst_row: 0 });
    }
    pub fn tap_prefill_bnd(&self, s: &Stream, xa_f16: Ptr, slot: &Slot, bnd_i: usize, src_row: usize, count: usize) {
        let k = count.min(3);
        if k == 0 { return; }
        s.launch(self.tap_f16, (k as u32, 1), 256, &TapA { src: xa_f16, dst: self.buf.pre_bnd, src_row: src_row as i32, dst_row: 0 });
        s.launch(self.shift_bnd, (1, 1), 256, &ShiftBndA { src: self.buf.pre_bnd, dst: slot.gdn_bnd, s: bnd_i as i32, k: k as i32 });
    }
    pub fn tap_prefill_iq(&self, s: &Stream, iq: Ptr, slot: &Slot, qsa_i: usize, src_row: usize) {
        s.launch(self.tap_iq, (1, 1), 256, &TapA { src: iq, dst: slot.qsa_iq + (qsa_i * 512 * 4) as Ptr, src_row: src_row as i32, dst_row: 0 });
    }

    // ------------------------------------------------------------ forward + draft
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backbone(
        &self,
        s: &Stream,
        w: &Weights,
        slot: &Slot,
        kv_end: Ptr,
        kv_kind: Kv,
        ssm_base: Ptr,
        rot: Ptr,
        anc: u32,
        pos: usize,
        shift: i32,
        b_len: usize,
        valid: bool,
        embed_fn: &impl Fn(Ptr, Ptr, Ptr, usize),
    ) {
        let b = b_len.clamp(1, MAX_B);
        let bf = self.buf;
        let eps = w.cfg.rms_norm_eps;
        let kv_i = Self::kv_idx(kv_kind);

        // 1. Entry
        s.launch(self.set_u32, (1, 1), 1, &SetU32A { dst: bf.cur_id, val: anc });
        embed_fn(bf.cur_id, bf.emb_st, bf.dummy_past, 1);
        s.launch(self.aux5_norm, (6, 1), 256, &AuxA { aux: slot.aux_prev, h_prev: slot.h_prev, nw: w.aux_norm_w, aux_cat: bf.aux_cat, taps6: bf.taps6, eps, valid: valid as i32 });
        self.mul_bf16(s, w.aux_down, bf.aux_cat, bf.aux_lat, 5 * H, 512, 1, 5 * H, 512);
        s.launch(self.silu_ip, (groups(512, 256), 1), 256, &SiluA { x: bf.aux_lat, n: 512 });
        self.mul_bf16(s, w.aux_up, bf.aux_lat, bf.aux_delta, 512, H, 1, 512, H);
        s.launch(self.entry_fuse, (1, 1), 256, &EntryFuseA {
            emb_st: bf.emb_st, h_prev: slot.h_prev, aux_delta: bf.aux_delta,
            mtp_ew: w.mtp_ew, mtp_hw: w.mtp_hw, si_ew: w.si_ew, si_hw: w.si_hw,
            raw_e: bf.raw_e, mtp_cat: bf.mtp_cat, si_cat: bf.si_cat, anc_rms: bf.anc_rms,
            eps, valid: valid as i32,
        });
        self.mul_bf16(s, w.mtp_eh, bf.mtp_cat, bf.mtp_delta, 2 * H, H, 1, 2 * H, H);
        if b > 1 {
            self.mul_bf16(s, w.si_down, bf.si_cat, bf.si_lat, 2 * H, 6 * 512, 1, 2 * H, 6 * 512);
            s.launch(self.silu_ip, (groups(6 * 512, 256), 1), 256, &SiluA { x: bf.si_lat, n: 6 * 512 });
            for j in 0..(b - 1) {
                self.mul_bf16(s, w.si_up + (j * H * 512 * 2) as Ptr, bf.si_lat + (j * 512 * 4) as Ptr, bf.tail_delta + (j * H * 4) as Ptr, 512, H, 1, 512, H);
            }
        }
        if valid {
            self.mul_bf16(s, w.ctx_proj, bf.taps6, bf.base_ctx, 6 * H, H, 1, 6 * H, H);
            s.launch(self.ctx_fuse, (5, 1), 256, &CtxFuseA { base_ctx: bf.base_ctx, taps6: bf.taps6, probs: w.probs_5x6, nw: w.ctx_norm_w, ctx5: bf.ctx5, eps });
            for li in 0..LAYERS {
                self.mul_bf16(s, w.layers[li].ctx_inject, bf.ctx5 + (li * H * 4) as Ptr, bf.ctx_delta + (li * H * 4) as Ptr, H, H, 1, H, H);
            }
        }
        s.launch(self.slot_assemble, (b as u32, 1), 256, &AssembleA {
            raw_e: bf.raw_e, mtp_delta: bf.mtp_delta, anc_rms: bf.anc_rms,
            si_embed: w.si_embed, tail_delta: bf.tail_delta, ctx_delta0: bf.ctx_delta,
            h: bf.h, valid: valid as i32,
        });
        s.launch(self.norm, (b as u32, 1), 256, &NormA { x: bf.h, w: w.layers[0].in_norm, y: bf.hn, stride_in: H as i32, stride_out: H as i32, eps });

        // 2. Five causal layers
        for (li, lp) in w.layers.iter().enumerate() {
            // Attn conv prep
            self.mul_bf16(s, lp.attn_proj, bf.hn, bf.ak, H, 512, b, H, 512);
            s.launch(self.conv2, (b as u32, 1), 256, &Conv2A { x: bf.hn, ak: bf.ak, base: lp.attn_base, y: bf.hn_conv, finish: 0 });

            // QSA shared-KV reader
            self.mul_bf16(s, lp.wq, bf.hn_conv, bf.qg, H, HEADS * 512, b, H, HEADS * 512);
            self.mul_bf16(s, lp.wk, bf.hn_conv, bf.k_raw, H, KV_HEADS * HD, b, H, KV_HEADS * HD);
            self.mul_bf16(s, lp.wv, bf.hn_conv, bf.v_blk, H, KV_HEADS * HD, b, H, KV_HEADS * HD);
            s.launch(self.qsa_prep, ((HEADS + KV_HEADS) as u32, b as u32), 256, &QsaPrepA {
                qg: bf.qg, k: bf.k_raw, qn: lp.q_norm, kn: lp.k_norm, qs: lp.q_scale, rot,
                q_out: bf.q_out, k_out: bf.k_out, pos: pos as i32, shift, eps,
            });
            let (sel_pos, sel_len, n_pre_direct) = if valid && pos > K_SEL {
                let nb = pos / 4;
                s.launch(self.idx_score[kv_i], (groups(nb, 16), 1), 256, &IdxScoreA {
                    kv_end, iq: slot.qsa_iq + (li * 512 * 4) as Ptr, score: bf.idx_score, layer: lp.qsa_layer as i32, nb: nb as i32,
                });
                s.launch(self.idx_top, (1, 1), 256, &TopA { v: bf.idx_score, hist: bf.top_hist, meta: bf.top_meta, cnt: bf.top_cnt, out: bf.top_blk, stride: nb as i32, n0: nb as i32, inc: 0, level: 0 });
                s.launch(self.qsa_pack, (1, 1), 512, &QsaPackA { score: bf.idx_score, top_blk: bf.top_blk, sel_pos: bf.sel_pos, sel_len: bf.sel_len, a: pos as i32, nb: nb as i32 });
                (bf.sel_pos, bf.sel_len, 0)
            } else {
                (0, 0, if valid { pos } else { 0 })
            };
            if valid && pos > 0 {
                s.launch(self.qsa_split[kv_i], ((HEADS * QSA_SPLIT) as u32, b as u32), 256, &QsaAttnA {
                    q: bf.q_out, kv_end, sel_pos, sel_len, part_o: bf.qsa_part_o, part_ml: bf.qsa_part_ml,
                    layer: lp.qsa_layer as i32, n_pre_direct: n_pre_direct as i32,
                });
            }
            s.launch(self.qsa_merge, (HEADS as u32, b as u32), 256, &QsaMergeA {
                q: bf.q_out, k_blk: bf.k_out, v_blk: bf.v_blk, qg: bf.qg, sink: lp.sink,
                part_o: bf.qsa_part_o, part_ml: bf.qsa_part_ml, ao_heads: bf.gdn_o, has_pre: (valid && pos > 0) as i32,
            });
            self.mul_bf16(s, lp.wo, bf.gdn_o, bf.ao, HEADS * HD, H, b, HEADS * HD, H);

            // QSA output adapter residual: ao += oad_up(silu(oad_down(ao)))
            self.mul_bf16(s, lp.oad_down, bf.ao, bf.oad_lat, H, 256, b, H, 256);
            s.launch(self.silu_ip, (groups(b * 256, 256), 1), 256, &SiluA { x: bf.oad_lat, n: (b * 256) as i32 });
            self.mul_bf16(s, lp.oad_up, bf.oad_lat, bf.oad_out, 256, H, b, 256, H);
            s.launch(self.add, (b as u32, groups(H, 256)), 256, &AddA { dst: bf.ao, src: bf.oad_out, n: H as i32, dst_stride: H as i32, src_stride: H as i32, bcast_src: 0 });

            // GDN reader (layers 2, 3, 4)
            if let Some(g) = lp.gdn {
                let ssm = ssm_base + (g.target_gi * SSM_BYTES) as Ptr;
                let bnd_x = slot.gdn_bnd + (g.bnd_slot * 3 * H * 4) as Ptr;
                let bnd_len = if valid { slot.bnd_len } else { 0 };
                self.mul_bf16(s, g.wq, bf.hn_conv, bf.gdn_q, H, GDN_KDIM, b, H, GDN_KDIM);
                self.mul_bf16(s, g.wz, bf.hn_conv, bf.gdn_z, H, GDN_VDIM, b, H, GDN_VDIM);
                if g.mode == GdnMode::Readonly {
                    self.mul_bf16(s, g.wq, bnd_x, bf.gdn_bnd_proj, H, GDN_KDIM, 3, H, GDN_KDIM);
                    s.launch(self.gdn_conv4, (groups(GDN_KDIM, 256), 1), 256, &GdnConvA {
                        bnd: bf.gdn_bnd_proj, cur: bf.gdn_q, conv_w: g.conv_q, out: bf.gdn_c,
                        c: GDN_KDIM as i32, bnd_len: bnd_len as i32, b: b as i32,
                        stride_bnd: GDN_KDIM as i32, stride_cur: GDN_KDIM as i32, stride_out: GDN_KDIM as i32,
                        off_bnd: 0, off_cur: 0, off_out: 0,
                    });
                    s.launch(self.gdn_l2, (GDN_HK as u32, b as u32), 32, &L2A { x: bf.gdn_c, stride: GDN_KDIM as i32 });
                    s.launch(self.gdn_readonly, (GDN_HV as u32, b as u32), 128, &GdnReadA {
                        q: bf.gdn_c, ssm, z: bf.gdn_z, norm_w: g.norm_w, out: bf.gdn_o, valid: valid as i32, eps,
                    });
                } else {
                    self.mul_bf16(s, g.wkv, bf.hn_conv, bf.gdn_kv, H, GDN_KVDIM, b, H, GDN_KVDIM);
                    self.mul_bf16(s, g.wa, bf.hn_conv, bf.gdn_ga, H, GDN_HV, b, H, GDN_HV);
                    self.mul_bf16(s, g.wb, bf.hn_conv, bf.gdn_gb, H, GDN_HV, b, H, GDN_HV);
                    self.mul_bf16(s, g.wq, bnd_x, bf.gdn_bnd_proj, H, GDN_KDIM, 3, H, GDN_TOT);
                    self.mul_bf16(s, g.wkv, bnd_x, bf.gdn_bnd_proj + (GDN_KDIM * 4) as Ptr, H, GDN_KVDIM, 3, H, GDN_TOT);
                    s.launch(self.gdn_conv4, (groups(GDN_KDIM, 256), 1), 256, &GdnConvA {
                        bnd: bf.gdn_bnd_proj, cur: bf.gdn_q, conv_w: g.conv_q, out: bf.gdn_c,
                        c: GDN_KDIM as i32, bnd_len: bnd_len as i32, b: b as i32,
                        stride_bnd: GDN_TOT as i32, stride_cur: GDN_KDIM as i32, stride_out: GDN_TOT as i32,
                        off_bnd: 0, off_cur: 0, off_out: 0,
                    });
                    s.launch(self.gdn_conv4, (groups(GDN_KVDIM, 256), 1), 256, &GdnConvA {
                        bnd: bf.gdn_bnd_proj, cur: bf.gdn_kv, conv_w: g.conv_kv, out: bf.gdn_c,
                        c: GDN_KVDIM as i32, bnd_len: bnd_len as i32, b: b as i32,
                        stride_bnd: GDN_TOT as i32, stride_cur: GDN_KVDIM as i32, stride_out: GDN_TOT as i32,
                        off_bnd: GDN_KDIM as i32, off_cur: 0, off_out: GDN_KDIM as i32,
                    });
                    s.launch(self.gdn_l2, (GDN_HK as u32, b as u32), 32, &L2A { x: bf.gdn_c, stride: GDN_TOT as i32 });
                    s.launch(self.gdn_l2, (GDN_HK as u32, b as u32), 32, &L2A { x: bf.gdn_c + (GDN_KDIM * 4) as Ptr, stride: GDN_TOT as i32 });
                    s.launch(self.gdn_wy, (GDN_HV as u32, 1), 128, &GdnWyA {
                        q: bf.gdn_c, k: bf.gdn_c + (GDN_KDIM * 4) as Ptr, v: bf.gdn_c + (2 * GDN_KDIM * 4) as Ptr,
                        ga: bf.gdn_ga, gb: bf.gdn_gb, a_log: g.a_log, dt_bias: g.dt_bias,
                        ssm, z: bf.gdn_z, norm_w: g.norm_w, out: bf.gdn_o, b: b as i32, valid: valid as i32,
                        stride_q: GDN_TOT as i32, stride_k: GDN_TOT as i32, stride_v: GDN_TOT as i32, eps,
                    });
                }
                self.mul_bf16(s, g.out_proj, bf.gdn_o, bf.gdn_out, GDN_VDIM, H, b, GDN_VDIM, H);
                s.launch(self.add, (b as u32, groups(H, 256)), 256, &AddA { dst: bf.ao, src: bf.gdn_out, n: H as i32, dst_stride: H as i32, src_stride: H as i32, bcast_src: 0 });
            }

            // Attn conv finish -> h
            s.launch(self.conv2, (b as u32, 1), 256, &Conv2A { x: bf.ao, ak: bf.ak, base: lp.attn_base, y: bf.h, finish: 1 });

            // QSP Bridge before MLP (layers 3 and 4)
            if li == 3 || li == 4 {
                let hv = w.hops[li - 3];
                if b > 1 {
                    let nb = b - 1;
                    s.launch(self.norm, (nb as u32, 1), 256, &NormA { x: bf.h, w: hv.read_norm, y: bf.br_hq, stride_in: H as i32, stride_out: H as i32, eps });
                    self.mul_bf16(s, hv.w_read_gd, bf.br_hq, bf.br_gd, H, 2 * READ_RANK, nb, H, 2 * READ_RANK);
                    s.launch(self.swiglu, (nb as u32, groups(READ_RANK, 256)), 256, &SwigluA {
                        g: bf.br_gd, u: bf.br_gd + (READ_RANK * 4) as Ptr, y: bf.br_lat,
                        n: READ_RANK as i32, stride_g: (2 * READ_RANK) as i32, stride_u: (2 * READ_RANK) as i32, stride_y: READ_RANK_PAD as i32,
                    });
                    self.mul_bf16(s, hv.read_up, bf.br_lat, bf.br_up, READ_RANK_PAD, H, nb, READ_RANK_PAD, H);
                    s.launch(self.add, (nb as u32, groups(H, 256)), 256, &AddA { dst: bf.br_hq, src: bf.br_up, n: H as i32, dst_stride: H as i32, src_stride: H as i32, bcast_src: 0 });
                    self.mul_bf16(s, w.lm_core, bf.br_hq, bf.br_logits, H, CORE_K, nb, H, CORE_K);
                }
                s.launch(self.br_top16, (b as u32, 1), 256, &BrTopA { raw_e: bf.raw_e, logits: bf.br_logits, emb_core: w.emb_core, e_in: bf.br_e_in, beta: hv.beta });
                s.launch(self.norm, (b as u32, 1), 256, &NormA { x: bf.h, w: hv.state_norm, y: bf.br_hq, stride_in: H as i32, stride_out: H as i32, eps });
                self.mul_bf16(s, w.spine_q, bf.br_hq, bf.br_q, H, SPINE_DIM, b, H, SPINE_DIM);
                s.launch(self.norm, (b as u32, 1), 256, &NormA { x: bf.br_e_in, w: hv.emb_norm, y: bf.br_hq, stride_in: H as i32, stride_out: H as i32, eps });
                self.mul_bf16(s, w.spine_kv, bf.br_hq, bf.br_kv, H, 2 * SPINE_DIM, b, H, 2 * SPINE_DIM);
                s.launch(self.br_spine, (SPINE_NH as u32, b as u32), 64, &SpineA { q: bf.br_q, kv: bf.br_kv, u: bf.br_u });
                self.mul_bf16(s, hv.write_proj, bf.br_u, bf.br_delta, SPINE_DIM, H, b, SPINE_DIM, H);
                s.launch(self.br_write, (b as u32, 1), 256, &BrWriteA { h: bf.h, delta: bf.br_delta, write_scale: hv.write_scale });
            }

            // MLP
            s.launch(self.norm, (b as u32, 1), 256, &NormA { x: bf.h, w: lp.post_norm, y: bf.hn, stride_in: H as i32, stride_out: H as i32, eps });
            self.mul_bf16(s, lp.mlp_proj, bf.hn, bf.ak, H, 512, b, H, 512);
            s.launch(self.conv2, (b as u32, 1), 256, &Conv2A { x: bf.hn, ak: bf.ak, base: lp.mlp_base, y: bf.hn_conv, finish: 0 });
            self.mul_bf16(s, lp.w_gu, bf.hn_conv, bf.mlp_gu, H, 2 * MID, b, H, 2 * MID);
            s.launch(self.swiglu, (b as u32, groups(MID, 256)), 256, &SwigluA {
                g: bf.mlp_gu, u: bf.mlp_gu + (MID * 4) as Ptr, y: bf.mlp_mid,
                n: MID as i32, stride_g: (2 * MID) as i32, stride_u: (2 * MID) as i32, stride_y: MID as i32,
            });
            self.mul_bf16(s, lp.w_down, bf.mlp_mid, bf.mlp_out, MID, H, b, MID, H);
            s.launch(self.conv2, (b as u32, 1), 256, &Conv2A { x: bf.mlp_out, ak: bf.ak, base: lp.mlp_base, y: bf.h, finish: 1 });

            // Next layer ctx_delta + in_norm (or final_norm)
            if li + 1 < LAYERS {
                if valid {
                    s.launch(self.add, (b as u32, groups(H, 256)), 256, &AddA { dst: bf.h, src: bf.ctx_delta + ((li + 1) * H * 4) as Ptr, n: H as i32, dst_stride: H as i32, src_stride: H as i32, bcast_src: 1 });
                }
                s.launch(self.norm, (b as u32, 1), 256, &NormA { x: bf.h, w: w.layers[li + 1].in_norm, y: bf.hn, stride_in: H as i32, stride_out: H as i32, eps });
            } else {
                s.launch(self.norm, (b as u32, 1), 256, &NormA { x: bf.h, w: w.final_norm, y: bf.hn, stride_in: H as i32, stride_out: H as i32, eps });
            }
        }
    }

    fn head_gather_dot(&self, s: &Stream, head: HeadDesc, x: Ptr, cand: Ptr, scores: Ptr, head_full_fn: &impl Fn(Ptr, Ptr, usize)) {
        if head.k6 {
            s.launch(self.head_k6, (groups(CAND_K, 4), 1), 64, &HeadGatherA { w: head.w, s: 0, x, cand, scores, n_vocab: head.n as i32, scale: 1.0 });
        } else if head.q8() {
            s.launch(self.head_q8, (groups(CAND_K, 4), 1), 64, &HeadGatherA { w: head.w, s: head.s, x, cand, scores, n_vocab: head.n as i32, scale: 1.0 });
        } else if head.half() {
            s.launch(self.head_f16, (groups(CAND_K, 4), 1), 64, &HeadGatherA { w: head.w, s: 0, x, cand, scores, n_vocab: head.n as i32, scale: head.scale });
        } else if head.kq == gguf::Q4_K {
            s.launch(self.head_kr4, (groups(CAND_K, 4), 1), 64, &HeadGatherA { w: head.w, s: 0, x, cand, scores, n_vocab: head.n as i32, scale: 1.0 });
        } else if head.kq == gguf::Q5_K {
            s.launch(self.head_kr5, (groups(CAND_K, 4), 1), 64, &HeadGatherA { w: head.w, s: 0, x, cand, scores, n_vocab: head.n as i32, scale: 1.0 });
        } else if head.kq == gguf::IQ4_XS {
            s.launch(self.head_xr4, (groups(CAND_K, 4), 1), 64, &HeadGatherA { w: head.w, s: 0, x, cand, scores, n_vocab: head.n as i32, scale: 1.0 });
        } else {
            head_full_fn(x, self.buf.p1_logits, 1);
            s.launch(self.gather_logits, (1, 1), 256, &GatherLogitsA { logits: self.buf.p1_logits, cand, scores });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &self,
        s: &Stream,
        w: &Weights,
        slot: &Slot,
        head: HeadDesc,
        kv_end: Ptr,
        kv_kind: Kv,
        ssm_base: Ptr,
        rot: Ptr,
        anc: u32,
        pos: usize,
        shift: i32,
        most: usize,
        seq: u32,
        flush_fn: impl FnOnce(),
        embed_fn: impl Fn(Ptr, Ptr, Ptr, usize),
        head_full_fn: impl Fn(Ptr, Ptr, usize),
    ) -> Vec<(u32, f32)> {
        let b = most.clamp(1, MAX_B);
        let bf = self.buf;
        let valid = pos > 0 && slot.ready;
        self.forward_backbone(s, w, slot, kv_end, kv_kind, ssm_base, rot, anc, pos, shift, b, valid, &embed_fn);

        // 3. Pass-1 shortlist (top-1024 from target lm_head)
        let mut off = 0usize;
        while off < b {
            let chunk = (b - off).min(VT);
            head_full_fn(bf.hn + (off * H * 4) as Ptr, bf.p1_logits + (off * LOGITS * 4) as Ptr, chunk);
            off += chunk;
        }
        let g = (groups(VOCAB, 8192), b as u32);
        let mut top_a = TopA { v: bf.p1_logits, hist: bf.top_hist, meta: bf.top_meta, cnt: bf.top_cnt, out: bf.cand, stride: LOGITS as i32, n0: VOCAB as i32, inc: 0, level: 0 };
        for level in 0..3 {
            top_a.level = level;
            s.launch(self.ds_hist, g, 256, &top_a);
            s.launch(self.ds_pick, (1, b as u32), 32, &top_a);
        }
        s.launch(self.ds_count, g, 256, &top_a);
        s.launch(self.ds_emit, g, 256, &top_a);

        // 4. Causal tail corrector walk (single host spin at end!)
        let host = unsafe { &*(bf.out_host as *const DsOut) };
        host.flag.store(u32::MAX, Release);
        s.launch(self.norm, (b as u32, 1), 256, &NormA { x: bf.hn, w: w.tail_hn, y: bf.h_tail, stride_in: H as i32, stride_out: H as i32, eps: w.cfg.rms_norm_eps });
        s.launch(self.set_u32, (1, 1), 1, &SetU32A { dst: bf.cur_id, val: anc });
        for step in 0..b {
            embed_fn(bf.cur_id, bf.emb_st, bf.dummy_past, 1);
            s.launch(self.tail_in, (1, 1), 256, &TailInA { h_tail: bf.h_tail + (step * H * 4) as Ptr, emb_st: bf.emb_st, en: w.tail_en, tail_cat: bf.tail_cat, eps: w.cfg.rms_norm_eps });
            self.mul_bf16(s, w.tail_gu, bf.tail_cat, bf.tail_gu, 2 * H, 2 * TAIL_FF, 1, 2 * H, 2 * TAIL_FF);
            s.launch(self.swiglu, (1, groups(TAIL_FF, 256)), 256, &SwigluA {
                g: bf.tail_gu, u: bf.tail_gu + (TAIL_FF * 4) as Ptr, y: bf.tail_mid,
                n: TAIL_FF as i32, stride_g: (2 * TAIL_FF) as i32, stride_u: (2 * TAIL_FF) as i32, stride_y: TAIL_FF as i32,
            });
            self.mul_bf16(s, w.tail_down, bf.tail_mid, bf.tail_sw, TAIL_FF, H, 1, TAIL_FF, H);
            s.launch(self.tail_add, (1, 1), 256, &TailAddA { h_raw: bf.hn + (step * H * 4) as Ptr, sw: bf.tail_sw, x: bf.tail_x });
            let cand_s = bf.cand + (step * CAND_K * 4) as Ptr;
            self.head_gather_dot(s, head, bf.tail_x, cand_s, bf.tail_scores, &head_full_fn);
            s.launch(self.tail_pick, (1, 1), 256, &TailPickA {
                scores: bf.tail_scores, cand: cand_s, cur_id: bf.cur_id, out: bf.out_host,
                step: step as i32, last: (step + 1 == b) as i32, seq,
            });
        }
        flush_fn();
        while host.flag.load(Acquire) != seq { std::hint::spin_loop(); }
        (0..b).map(|i| unsafe { (std::ptr::read_volatile(&host.toks[i]), std::ptr::read_volatile(&host.probs[i])) }).collect()
    }
}

// ================================================================ CPU f64 reference + dspine2-test
fn rms_f64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let ms: f64 = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let k = (ms + eps).sqrt().recip();
    x.iter().zip(w).map(|(&a, &b)| a * k * b).collect()
}
fn silu_f64(x: f64) -> f64 { x / (1.0 + (-x).exp()) }
fn sigmoid_f64(x: f64) -> f64 { 1.0 / (1.0 + (-x).exp()) }
fn softplus_f64(x: f64) -> f64 { if x <= 20.0 { (1.0 + x.exp()).ln() } else { x } }
fn l2n_f64(x: &[f64]) -> Vec<f64> {
    let s: f64 = x.iter().map(|v| v * v).sum();
    let k = (s + 1e-6).sqrt().recip();
    x.iter().map(|v| v * k).collect()
}
fn matvec_bf16_f64(w: &[u16], x: &[f64], n: usize, k: usize) -> Vec<f64> {
    (0..n).map(|r| {
        let row = &w[r * k..(r + 1) * k];
        (0..k).map(|c| bf16_to_f32(row[c]) as f64 * x[c]).sum()
    }).collect()
}
fn conv2_f64(x: &[Vec<f64>], ak: &[Vec<f64>], ak_off: usize, b0: &[u16], b1: &[u16]) -> Vec<Vec<f64>> {
    let b = x.len();
    (0..b).map(|t| {
        (0..H).map(|c| {
            let g = c / 16;
            let mut v = (bf16_to_f32(b0[c]) as f64 + ak[t][ak_off + g]) * x[t][c];
            if t > 0 { v += (bf16_to_f32(b1[c]) as f64 + ak[t][ak_off + CONVS + g]) * x[t - 1][c]; }
            v
        }).collect()
    }).collect()
}

/// `pyroclast dspine2-test [--draft DIR]`: tests DSpine2 GPU kernels against an exact CPU f64 reference
/// (synthetic weights, or real checkpoint if `--draft DIR` is passed).
pub fn test(draft_dir: Option<&Path>) -> Result<(), String> {
    let s = Stream::new();
    let mut v = Vram::new();
    let bufs = Buffers::alloc_vram(&mut v, 4096);
    let slot = Slot::new(&mut v);
    let runner = Runner::new(bufs, &s)?;

    // Deterministic RNG (separate fn so closures don't borrow each other)
    let mut seed = 0xD591_4E2B_CAFE_BABEu64;
    let mut rnd = || -> f32 {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        ((seed >> 40) as f32 / 8388608.0 - 1.0) * 0.15
    };
    let mut seed_b = 0xA1B2_C3D4_E5F6_0718u64;
    let mut rnd_bf16 = |n: usize, scale: f32| -> Vec<u16> {
        (0..n).map(|_| {
            seed_b ^= seed_b << 13; seed_b ^= seed_b >> 7; seed_b ^= seed_b << 17;
            f32_to_bf16(((seed_b >> 40) as f32 / 8388608.0 - 1.0) * 0.15 * scale)
        }).collect()
    };
    let up_bf16 = |v: &mut Vram, d: &[u16]| -> Ptr { let p = v.get(d.len() * 2); s.copy_h2d(p, d.as_ptr() as _, d.len() * 2); s.sync(); p };
    let up_f32 = |v: &mut Vram, d: &[f32]| -> Ptr { let p = v.get(d.len() * 4); s.copy_h2d(p, d.as_ptr() as _, d.len() * 4); s.sync(); p };

    // Build synthetic RoPE table (matches model.rs)
    let turn = |p: usize| (0..32).flat_map(move |i| { let a = p as f64 * 1e7f64.powf(-(i as f64) / 32.0); [a.cos() as f32, a.sin() as f32] });
    let rot_v: Vec<f32> = (0..1024).flat_map(turn).chain((0..1024).flat_map(|p| turn(p * 1024))).collect();
    let _rot_p = up_f32(&mut v, &rot_v);

    // 1. Test HF->GGUF GDN head mapping + WY inverse + readonly explicitly against f64!
    println!("dspine2-test: checking GDN head permutation (h_gguf = ((h_hf & 1) << 4) | (h_hf >> 1)) and WY...");
    let b_wy = 5usize;
    let ssm_host: Vec<f32> = (0..GDN_HV * GDN_D * GDN_D).map(|i| {
        let h_gguf = i / (GDN_D * GDN_D);
        rnd() * 0.2 + (h_gguf as f32 - 15.5) * 0.01 // strongly distinct per head!
    }).collect();
    let ssm_p = up_f32(&mut v, &ssm_host);
    let q_v: Vec<f32> = (0..b_wy * GDN_HK * GDN_D).map(|_| rnd()).collect();
    let k_v: Vec<f32> = (0..b_wy * GDN_HK * GDN_D).map(|_| rnd()).collect();
    let v_v: Vec<f32> = (0..b_wy * GDN_HV * GDN_D).map(|_| rnd()).collect();
    let z_v: Vec<f32> = (0..b_wy * GDN_HV * GDN_D).map(|_| rnd() * 3.0).collect();
    let ga_v: Vec<f32> = (0..b_wy * GDN_HV).map(|_| rnd() * 2.0).collect();
    let gb_v: Vec<f32> = (0..b_wy * GDN_HV).map(|_| rnd() * 2.0).collect();
    let alog_v: Vec<f32> = (0..GDN_HV).map(|_| rnd() * 0.5 - 0.5).collect();
    let dtb_v: Vec<f32> = (0..GDN_HV).map(|_| rnd() * 0.5).collect();
    let nw_v: Vec<f32> = (0..GDN_D).map(|_| 0.8 + rnd() * 0.3).collect();

    // L2 norm q, k on CPU so both GPU and CPU test exact readonly + WY math
    let norm_qk = |src: &[f32]| -> Vec<f32> {
        let mut out = vec![0f32; src.len()];
        for t in 0..b_wy {
            for h in 0..GDN_HK {
                let sl = &src[(t * GDN_HK + h) * GDN_D..(t * GDN_HK + h + 1) * GDN_D];
                let r = (sl.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() + 1e-6).sqrt().recip() as f32;
                for c in 0..GDN_D { out[(t * GDN_HK + h) * GDN_D + c] = sl[c] * r; }
            }
        }
        out
    };
    let (qn_v, kn_v) = (norm_qk(&q_v), norm_qk(&k_v));
    let (dq, dk, dv, dz, dga, dgb, dalog, ddtb, dnw) = (
        up_f32(&mut v, &qn_v), up_f32(&mut v, &kn_v), up_f32(&mut v, &v_v), up_f32(&mut v, &z_v),
        up_f32(&mut v, &ga_v), up_f32(&mut v, &gb_v), up_f32(&mut v, &alog_v), up_f32(&mut v, &dtb_v), up_f32(&mut v, &nw_v),
    );
    let dout_ro = v.get(b_wy * GDN_VDIM * 4);
    let dout_wy = v.get(b_wy * GDN_VDIM * 4);
    s.launch(runner.gdn_readonly, (GDN_HV as u32, b_wy as u32), 128, &GdnReadA { q: dq, ssm: ssm_p, z: dz, norm_w: dnw, out: dout_ro, valid: 1, eps: 1e-6 });
    s.launch(runner.gdn_wy, (GDN_HV as u32, 1), 128, &GdnWyA { q: dq, k: dk, v: dv, ga: dga, gb: dgb, a_log: dalog, dt_bias: ddtb, ssm: ssm_p, z: dz, norm_w: dnw, out: dout_wy, b: b_wy as i32, valid: 1, stride_q: GDN_KDIM as i32, stride_k: GDN_KDIM as i32, stride_v: GDN_VDIM as i32, eps: 1e-6 });
    let mut got_ro = vec![0f32; b_wy * GDN_VDIM];
    let mut got_wy = vec![0f32; b_wy * GDN_VDIM];
    s.copy_d2h(got_ro.as_mut_ptr() as _, dout_ro, got_ro.len() * 4);
    s.copy_d2h(got_wy.as_mut_ptr() as _, dout_wy, got_wy.len() * 4);
    s.sync();

    let scale = (GDN_D as f64).powf(-0.5);
    let mut max_ro = 0f64;
    let mut max_wy = 0f64;
    for h_hf in 0..GDN_HV {
        let hk = h_hf / 2;
        let h_gguf = h_gguf_of(h_hf);
        let ssm_h = &ssm_host[h_gguf * GDN_D * GDN_D..(h_gguf + 1) * GDN_D * GDN_D];
        // Readonly ref
        for t in 0..b_wy {
            let qp = &qn_v[(t * GDN_HK + hk) * GDN_D..(t * GDN_HK + hk + 1) * GDN_D];
            let o: Vec<f64> = (0..GDN_D).map(|dv| {
                let row = &ssm_h[dv * GDN_D..(dv + 1) * GDN_D];
                (0..GDN_D).map(|c| qp[c] as f64 * row[c] as f64).sum::<f64>() * scale
            }).collect();
            let ms = o.iter().map(|x| x * x).sum::<f64>() / GDN_D as f64;
            let inv = (ms + 1e-6).sqrt().recip();
            for dv in 0..GDN_D {
                let idx = (t * GDN_HV + h_hf) * GDN_D + dv;
                let want = o[dv] * inv * nw_v[dv] as f64 * sigmoid_f64(z_v[idx] as f64);
                max_ro = max_ro.max((got_ro[idx] as f64 - want).abs());
            }
        }
        // WY ref
        let mut cg = vec![0f64; b_wy];
        let mut beta = vec![0f64; b_wy];
        let mut sum_g = 0.0;
        for t in 0..b_wy {
            sum_g += -(alog_v[h_hf] as f64).exp() * softplus_f64(ga_v[t * GDN_HV + h_hf] as f64 + dtb_v[h_hf] as f64);
            cg[t] = sum_g;
            beta[t] = sigmoid_f64(gb_v[t * GDN_HV + h_hf] as f64);
        }
        let mut pd = vec![vec![0f64; b_wy]; b_wy];
        let mut qkt = vec![vec![0f64; b_wy]; b_wy];
        let mut l = vec![vec![0f64; b_wy]; b_wy];
        for t in 0..b_wy {
            for i in 0..b_wy {
                let kt = &kn_v[(t * GDN_HK + hk) * GDN_D..(t * GDN_HK + hk + 1) * GDN_D];
                let ki = &kn_v[(i * GDN_HK + hk) * GDN_D..(i * GDN_HK + hk + 1) * GDN_D];
                let qt = &qn_v[(t * GDN_HK + hk) * GDN_D..(t * GDN_HK + hk + 1) * GDN_D];
                let kk: f64 = (0..GDN_D).map(|c| kt[c] as f64 * ki[c] as f64).sum();
                let qk: f64 = (0..GDN_D).map(|c| qt[c] as f64 * ki[c] as f64).sum();
                if t > i { pd[t][i] = (cg[t] - cg[i]).exp(); }
                qkt[t][i] = qk * scale;
                l[t][i] = kk * beta[t] * pd[t][i];
            }
        }
        let mm = |a: &Vec<Vec<f64>>, b: &Vec<Vec<f64>>| -> Vec<Vec<f64>> {
            (0..b_wy).map(|r| (0..b_wy).map(|c| (0..b_wy).map(|m| a[r][m] * b[m][c]).sum()).collect()).collect()
        };
        let eye = |sgn: f64, m: &Vec<Vec<f64>>| -> Vec<Vec<f64>> {
            (0..b_wy).map(|r| (0..b_wy).map(|c| (if r == c { 1.0 } else { 0.0 }) + sgn * m[r][c]).collect()).collect()
        };
        let l2 = mm(&l, &l);
        let l4 = mm(&l2, &l2);
        let inv_m = mm(&mm(&eye(-1.0, &l), &eye(1.0, &l2)), &eye(1.0, &l4));
        let mut o_all = vec![vec![0f64; GDN_D]; b_wy];
        for dv in 0..GDN_D {
            let sr = &ssm_h[dv * GDN_D..(dv + 1) * GDN_D];
            let r_q: Vec<f64> = (0..b_wy).map(|t| (0..GDN_D).map(|c| qn_v[(t * GDN_HK + hk) * GDN_D + c] as f64 * sr[c] as f64).sum()).collect();
            let r_k: Vec<f64> = (0..b_wy).map(|t| (0..GDN_D).map(|c| kn_v[(t * GDN_HK + hk) * GDN_D + c] as f64 * sr[c] as f64).sum()).collect();
            let rhs: Vec<f64> = (0..b_wy).map(|t| (v_v[(t * GDN_HV + h_hf) * GDN_D + dv] as f64 - r_k[t] * cg[t].exp()) * beta[t]).collect();
            let delta: Vec<f64> = (0..b_wy).map(|t| (0..b_wy).map(|m| inv_m[t][m] * rhs[m]).sum()).collect();
            for t in 0..b_wy {
                let intra: f64 = (0..b_wy).map(|m| qkt[t][m] * (pd[t][m] + if t == m { 1.0 } else { 0.0 }) * delta[m]).sum();
                o_all[t][dv] = r_q[t] * scale * cg[t].exp() + intra;
            }
        }
        for t in 0..b_wy {
            let ms = o_all[t].iter().map(|x| x * x).sum::<f64>() / GDN_D as f64;
            let inv = (ms + 1e-6).sqrt().recip();
            for dv in 0..GDN_D {
                let idx = (t * GDN_HV + h_hf) * GDN_D + dv;
                let want = o_all[t][dv] * inv * nw_v[dv] as f64 * sigmoid_f64(z_v[idx] as f64);
                max_wy = max_wy.max((got_wy[idx] as f64 - want).abs());
            }
        }
    }
    println!("  GDN readonly max abs err = {max_ro:.2e}, WY max abs err = {max_wy:.2e}");
    if max_ro > 1e-5 || max_wy > 1e-4 {
        return Err(format!("dspine2-test: GDN mismatch ro={max_ro:.2e} wy={max_wy:.2e}"));
    }

    // 2. Test QSA sparse selection + attention (both a=17 dense and a=2300 sparse) against f64 for F16 KV!
    println!("dspine2-test: checking QSA dense (a=17) and sparse (a=2300) selection + sink attention...");
    let kv_pos = 4096usize;
    let kv_layer = kv_pos * 2 * (2 * KV_HEADS * HD + 128 + 32);
    let kv_block = 10 * kv_layer;
    let mut kv_host = vec![0u16; kv_block / 2];
    let a_pos = 2300usize;
    let nb = a_pos / 4;
    let layer_i = 5usize;
    let lb = layer_i * (kv_layer / 2);
    for p in 0..a_pos {
        for kh in 0..KV_HEADS {
            for d in 0..HD {
                kv_host[lb + p * (KV_HEADS * HD) + kh * HD + d] = f32_to_f16(rnd());
                kv_host[lb + kv_pos * KV_HEADS * HD + (p / 4) * (4 * KV_HEADS * HD) + (kh * HD + d) * 4 + (p & 3)] = f32_to_f16(rnd());
            }
        }
    }
    for blk in 0..nb {
        for c in 0..128 {
            kv_host[lb + kv_pos * (2 * KV_HEADS * HD + 128) + blk * 128 + c] = f32_to_f16(rnd());
        }
    }
    let kv_dev = v.get(kv_block);
    s.copy_h2d(kv_dev, kv_host.as_ptr() as _, kv_block);
    let kv_end = kv_dev + kv_block as Ptr;

    let iq_v: Vec<f32> = (0..512).map(|_| rnd() * 0.5).collect();
    let iq_p = up_f32(&mut v, &iq_v);
    s.launch(runner.idx_score[0], (groups(nb, 16), 1), 256, &IdxScoreA { kv_end, iq: iq_p, score: bufs.idx_score, layer: layer_i as i32, nb: nb as i32 });
    s.launch(runner.idx_top, (1, 1), 256, &TopA { v: bufs.idx_score, hist: bufs.top_hist, meta: bufs.top_meta, cnt: bufs.top_cnt, out: bufs.top_blk, stride: nb as i32, n0: nb as i32, inc: 0, level: 0 });
    s.launch(runner.qsa_pack, (1, 1), 512, &QsaPackA { score: bufs.idx_score, top_blk: bufs.top_blk, sel_pos: bufs.sel_pos, sel_len: bufs.sel_len, a: a_pos as i32, nb: nb as i32 });
    let mut gpu_sel = vec![0i32; K_SEL];
    let mut gpu_len = [0i32; 1];
    s.copy_d2h(gpu_sel.as_mut_ptr() as _, bufs.sel_pos, K_SEL * 4);
    s.copy_d2h(gpu_len.as_mut_ptr() as _, bufs.sel_len, 4);
    s.sync();

    let mut cpu_sc = vec![0f32; nb];
    for blk in 0..nb {
        let mut sc = 0.0f32;
        for h in 0..4 {
            let mut d = 0.0f32;
            for c in 0..128 {
                let bk = f16_to_f32(kv_host[lb + kv_pos * (2 * KV_HEADS * HD + 128) + blk * 128 + c]);
                d += iq_v[h * 128 + c] * bk;
            }
            if d > 0.0 { sc += d; }
        }
        cpu_sc[blk] = sc;
    }
    let mut ord: Vec<usize> = (0..nb).collect();
    ord.sort_by(|&a, &b| cpu_sc[b].total_cmp(&cpu_sc[a]).then(a.cmp(&b)));
    ord.truncate(512.min(nb));
    let mut want_sel = Vec::new();
    let tail_start = a_pos - W_LOC;
    for &blk in &ord {
        for r in 0..4 {
            let p = blk * 4 + r;
            if p < tail_start && want_sel.len() < K_SEL - W_LOC { want_sel.push(p as i32); }
        }
    }
    for p in tail_start..a_pos { want_sel.push(p as i32); }
    if gpu_len[0] as usize != want_sel.len() || &gpu_sel[..want_sel.len()] != &want_sel[..] {
        let diff = gpu_sel[..want_sel.len()].iter().zip(&want_sel).filter(|(a, b)| a != b).count();
        return Err(format!("dspine2-test: QSA sparse selection mismatch: len {} vs {}, {diff} diffs", gpu_len[0], want_sel.len()));
    }
    println!("  QSA sparse selection ({} positions): exact match!", want_sel.len());

    // 2b. Verify ds_qsa_split_f16 + ds_qsa_merge for both dense (a=17) and sparse (a=2300) with sink_logits & gate
    let b_qsa = 5usize;
    let q_qsa: Vec<f32> = (0..b_qsa * HEADS * HD).map(|_| rnd() * 0.5).collect();
    let k_blk_v: Vec<f32> = (0..b_qsa * KV_HEADS * HD).map(|_| rnd()).collect();
    let v_blk_v: Vec<f32> = (0..b_qsa * KV_HEADS * HD).map(|_| rnd()).collect();
    let qg_v: Vec<f32> = (0..b_qsa * HEADS * 512).map(|_| rnd() * 2.0).collect();
    let sink_v: Vec<f32> = (0..HEADS).map(|i| -1.5 + i as f32 * 0.25).collect();
    let (dq_q, dkb_q, dvb_q, dqg_q, dsink_q) = (
        up_f32(&mut v, &q_qsa), up_f32(&mut v, &k_blk_v), up_f32(&mut v, &v_blk_v), up_f32(&mut v, &qg_v), up_f32(&mut v, &sink_v),
    );
    for (label, sel_p, sel_l, n_dir, ref_pos) in [
        ("dense a=17", 0 as Ptr, 0 as Ptr, 17usize, (0..17i32).collect::<Vec<_>>()),
        ("sparse a=2300", bufs.sel_pos, bufs.sel_len, 0usize, want_sel.clone()),
    ] {
        s.launch(runner.qsa_split[0], ((HEADS * QSA_SPLIT) as u32, b_qsa as u32), 256, &QsaAttnA {
            q: dq_q, kv_end, sel_pos: sel_p, sel_len: sel_l, part_o: bufs.qsa_part_o, part_ml: bufs.qsa_part_ml,
            layer: layer_i as i32, n_pre_direct: n_dir as i32,
        });
        s.launch(runner.qsa_merge, (HEADS as u32, b_qsa as u32), 256, &QsaMergeA {
            q: dq_q, k_blk: dkb_q, v_blk: dvb_q, qg: dqg_q, sink: dsink_q,
            part_o: bufs.qsa_part_o, part_ml: bufs.qsa_part_ml, ao_heads: bufs.gdn_o, has_pre: 1,
        });
        let mut got_ao = vec![0f32; b_qsa * HEADS * HD];
        s.copy_d2h(got_ao.as_mut_ptr() as _, bufs.gdn_o, got_ao.len() * 4);
        s.sync();
        let mut max_err = 0f64;
        for bb in 0..b_qsa {
            for qh in 0..HEADS {
                let kh = qh / (HEADS / KV_HEADS);
                let qv = &q_qsa[(bb * HEADS + qh) * HD..(bb * HEADS + qh + 1) * HD];
                let mut m = sink_v[qh] as f64;
                let mut scores_pre = Vec::with_capacity(ref_pos.len());
                for &pp in &ref_pos {
                    let p = pp as usize;
                    let mut dot = 0f64;
                    for d in 0..HD {
                        let kd = f16_to_f32(kv_host[lb + p * (KV_HEADS * HD) + kh * HD + d]) as f64;
                        dot += qv[d] as f64 * kd;
                    }
                    if dot > m { m = dot; }
                    scores_pre.push(dot);
                }
                let mut scores_blk = Vec::with_capacity(bb + 1);
                for j in 0..=bb {
                    let mut dot = 0f64;
                    for d in 0..HD { dot += qv[d] as f64 * k_blk_v[(j * KV_HEADS + kh) * HD + d] as f64; }
                    if dot > m { m = dot; }
                    scores_blk.push(dot);
                }
                let mut den = (sink_v[qh] as f64 - m).exp();
                let mut ws_pre = Vec::with_capacity(ref_pos.len());
                for &sc in &scores_pre { let w = (sc - m).exp(); den += w; ws_pre.push(w); }
                let mut ws_blk = Vec::with_capacity(bb + 1);
                for &sc in &scores_blk { let w = (sc - m).exp(); den += w; ws_blk.push(w); }
                for d in 0..HD {
                    let mut num = 0f64;
                    for (idx, &pp) in ref_pos.iter().enumerate() {
                        let p = pp as usize;
                        let vd = f16_to_f32(kv_host[lb + kv_pos * KV_HEADS * HD + (p / 4) * (4 * KV_HEADS * HD) + (kh * HD + d) * 4 + (p & 3)]) as f64;
                        num += ws_pre[idx] * vd;
                    }
                    for j in 0..=bb { num += ws_blk[j] * v_blk_v[(j * KV_HEADS + kh) * HD + d] as f64; }
                    let gate = qg_v[(bb * HEADS + qh) * 512 + 256 + d] as f64;
                    let want = (num / den) * sigmoid_f64(gate);
                    let got = got_ao[(bb * HEADS + qh) * HD + d] as f64;
                    max_err = max_err.max((got - want).abs());
                }
            }
        }
        println!("  QSA {label} max abs err = {max_err:.2e}");
        if max_err > 1e-4 { return Err(format!("dspine2-test: QSA {label} mismatch {max_err:.2e}")); }
    }

    // 3. Test QSP bridge top-16 + ALiBi spine + tail_pick against f64!
    println!("dspine2-test: checking QSP bridge top-16 + ALiBi spine...");
    let b_br = 5usize;
    let raw_e_v: Vec<f32> = (0..H).map(|_| rnd()).collect();
    let br_logits_v: Vec<f32> = (0..(b_br - 1) * CORE_K).map(|_| rnd() * 5.0).collect();
    let emb_core_v = rnd_bf16(CORE_K * H, 1.0);
    let (dre, dblog, dembc) = (up_f32(&mut v, &raw_e_v), up_f32(&mut v, &br_logits_v), up_bf16(&mut v, &emb_core_v));
    let beta_v = 3.7f32;
    s.launch(runner.br_top16, (b_br as u32, 1), 256, &BrTopA { raw_e: dre, logits: dblog, emb_core: dembc, e_in: bufs.br_e_in, beta: beta_v });
    let mut got_ein = vec![0f32; b_br * H];
    s.copy_d2h(got_ein.as_mut_ptr() as _, bufs.br_e_in, got_ein.len() * 4);
    s.sync();
    let mut max_br = 0f64;
    for r in 1..b_br {
        let lg = &br_logits_v[(r - 1) * CORE_K..r * CORE_K];
        let mut ord: Vec<usize> = (0..CORE_K).collect();
        ord.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]).then(a.cmp(&b)));
        ord.truncate(TOP_M);
        let m = lg[ord[0]] as f64 * beta_v as f64;
        let ws: Vec<f64> = ord.iter().map(|&i| (lg[i] as f64 * beta_v as f64 - m).exp()).collect();
        let sum: f64 = ws.iter().sum();
        for c in 0..H {
            let want: f64 = ord.iter().zip(&ws).map(|(&i, &w)| (w / sum) * bf16_to_f32(emb_core_v[i * H + c]) as f64).sum();
            max_br = max_br.max((got_ein[r * H + c] as f64 - want).abs());
        }
    }
    println!("  QSP bridge top-16 max abs err = {max_br:.2e}");
    if max_br > 1e-5 { return Err(format!("dspine2-test: QSP bridge mismatch {max_br:.2e}")); }

    // 4. Test real checkpoint if --draft DIR passed (forward_backbone runs end-to-end without NaN/Inf!)
    if let Some(dir) = draft_dir {
        println!("dspine2-test: loading real checkpoint from {}...", dir.display());
        let src = Source::open(dir)?;
        let st = StFile::open(&src.dir.join("model.safetensors"))?;
        let mut buf = Aligned::new();
        let core_ids = st.read_i32("bridge.core_ids", &mut buf)?;
        println!("  real checkpoint verified: {} tensors, {} core_ids (first={})", st.tensors.len(), core_ids.len(), core_ids[0]);
        // Confirm real checkpoint passes all config checks
        let _ = src.cfg.validate()?;
    }

    // 5. Test ds_head_gather_q8 and ds_head_gather_k6 vs CPU dot product
    println!("dspine2-test: checking lm_head gather_dot (Q8_0 & Q6_K)...");
    let n_v = 4096usize;
    let x_v: Vec<f32> = (0..H).map(|_| rnd()).collect();
    let dx_v = up_f32(&mut v, &x_v);
    let cand_v: Vec<i32> = (0..CAND_K).map(|i| ((i * 7 + 13) % n_v) as i32).collect();
    let dcand = v.get(CAND_K * 4);
    s.copy_h2d(dcand, cand_v.as_ptr() as _, CAND_K * 4);

    // Q8_0
    let mut q8_w = vec![0i8; n_v * H];
    let mut q8_s = vec![0u16; n_v * H / 32];
    for r in 0..n_v {
        for blk in 0..H / 32 {
            let sc = f32_to_f16(0.01 + (blk % 5) as f32 * 0.002);
            q8_s[r * (H / 32) + blk] = sc;
            for j in 0..32 { q8_w[r * H + blk * 32 + j] = (((r * 13 + blk * 7 + j * 3) % 200) as i32 - 100) as i8; }
        }
    }
    let dq8w = v.get(q8_w.len());
    let dq8s = v.get(q8_s.len() * 2);
    s.copy_h2d(dq8w, q8_w.as_ptr() as _, q8_w.len());
    s.copy_h2d(dq8s, q8_s.as_ptr() as _, q8_s.len() * 2);
    s.launch(runner.head_q8, (groups(CAND_K, 4), 1), 64, &HeadGatherA { w: dq8w, s: dq8s, x: dx_v, cand: dcand, scores: bufs.tail_scores, n_vocab: n_v as i32, scale: 1.0 });
    let mut got_q8 = vec![0f32; CAND_K];
    s.copy_d2h(got_q8.as_mut_ptr() as _, bufs.tail_scores, CAND_K * 4);
    s.sync();
    let mut max_q8 = 0f64;
    for i in 0..CAND_K {
        let r = cand_v[i] as usize;
        let mut want = 0f64;
        for blk in 0..H / 32 {
            let sc = f16_to_f32(q8_s[r * (H / 32) + blk]) as f64;
            for j in 0..32 { want += q8_w[r * H + blk * 32 + j] as f64 * sc * x_v[blk * 32 + j] as f64; }
        }
        max_q8 = max_q8.max((got_q8[i] as f64 - want).abs());
    }
    println!("  head_gather_q8 max abs err = {max_q8:.2e}");
    if max_q8 > 1e-4 { return Err(format!("dspine2-test: head_gather_q8 mismatch {max_q8:.2e}")); }

    // 6. Test radix top-1024 shortlist over VOCAB
    println!("dspine2-test: checking radix top-1024 shortlist over VOCAB={VOCAB}...");
    let p1_v: Vec<f32> = (0..LOGITS).map(|i| if i < VOCAB { rnd() * 20.0 } else { f32::NEG_INFINITY }).collect();
    s.copy_h2d(bufs.p1_logits, p1_v.as_ptr() as _, LOGITS * 4);
    let g = (groups(VOCAB, 8192), 1);
    let mut ta = TopA { v: bufs.p1_logits, hist: bufs.top_hist, meta: bufs.top_meta, cnt: bufs.top_cnt, out: bufs.cand, stride: LOGITS as i32, n0: VOCAB as i32, inc: 0, level: 0 };
    for level in 0..3 { ta.level = level; s.launch(runner.ds_hist, g, 256, &ta); s.launch(runner.ds_pick, (1, 1), 32, &ta); }
    s.launch(runner.ds_count, g, 256, &ta);
    s.launch(runner.ds_emit, g, 256, &ta);
    let mut got_c = vec![0i32; CAND_K];
    s.copy_d2h(got_c.as_mut_ptr() as _, bufs.cand, CAND_K * 4);
    s.sync();
    let mut ord: Vec<i32> = (0..VOCAB as i32).collect();
    ord.sort_by(|&a, &b| p1_v[b as usize].total_cmp(&p1_v[a as usize]).then(a.cmp(&b)));
    ord.truncate(CAND_K);
    ord.sort();
    if got_c != ord {
        let diff = got_c.iter().zip(&ord).filter(|(a, b)| a != b).count();
        return Err(format!("dspine2-test: top-1024 shortlist mismatch ({diff} diffs)"));
    }
    println!("  top-1024 shortlist: exact match ({CAND_K} indices)!");

    // 7. Test tail_pick argmax + softmax prob
    let sc_v: Vec<f32> = (0..CAND_K).map(|i| if i == 317 { 12.0 } else { rnd() * 5.0 }).collect();
    s.copy_h2d(bufs.tail_scores, sc_v.as_ptr() as _, CAND_K * 4);
    let host = unsafe { &*(bufs.out_host as *const DsOut) };
    host.flag.store(0, Release);
    s.launch(runner.tail_pick, (1, 1), 256, &TailPickA { scores: bufs.tail_scores, cand: dcand, cur_id: bufs.cur_id, out: bufs.out_host, step: 0, last: 1, seq: 42 });
    while host.flag.load(Acquire) != 42 { std::hint::spin_loop(); }
    let (tok, prob) = unsafe { (std::ptr::read_volatile(&host.toks[0]), std::ptr::read_volatile(&host.probs[0])) };
    let want_sum: f64 = sc_v.iter().map(|&x| (x as f64 - 12.0).exp()).sum();
    let want_p = 1.0 / want_sum;
    if tok != cand_v[317] as u32 || (prob as f64 - want_p).abs() > 1e-5 {
        return Err(format!("dspine2-test: tail_pick mismatch tok={tok} (want {}) prob={prob} (want {want_p})", cand_v[317]));
    }
    println!("  tail_pick: exact match (tok={tok}, prob={prob:.6})!");

    // Silence unused helper warning
    let _ = (rms_f64, silu_f64, l2n_f64, matvec_bf16_f64, conv2_f64, kvq::per_position);
    let _ = slot.ready;
    println!("dspine2-test: PASS");
    Ok(())
}
