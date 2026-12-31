// Gemma 4's picture reader: a 27-layer transformer in a file of its own (mmproj-*.gguf) that turns every 48 x 48 pixels into the input of one
// token. Its 1.1 GiB stay in page-locked RAM and stream through the GPU layer by layer while a picture is read (kernels/gemmaeyes.h). All
// values between the layers are f32. The readers of the two models differ in little more than how wide their last matrix is.
use crate::gguf::{self, Aligned, Gguf};
use crate::hip::{self, Event, Ferry, Kernel, Module, Ptr, Stream};
use crate::mem;
use crate::picture::{each_chunk, EyesMemory, GEMMA_FOLD as FOLD, GEMMA_PATCH as PATCH, Kind, Picture, Reader};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

const D: usize = 1152;
const F: usize = 4304;
const FP: usize = 4320; // the same, filled up with zeros to what the matrix units take
const HEADS: usize = 16;
const HD: usize = 72;
const SPLIT: usize = HEADS * 128; // room for the numbers of all heads
const LAYERS: usize = 27;
const PX: usize = 3 * PATCH * PATCH;
const FREQS: usize = HD / 4;
const SIDE: usize = 10240; // places in the learned table, across and down
const QUERIES: usize = 256; // patches per attention batch
const PART: usize = 1024; // patches they look at per workgroup
const MLP: usize = 2048; // patches per pass of the wide layers

#[repr(C)] #[derive(Clone, Copy)] struct Norm { x: Ptr, w: Ptr, y: Ptr, add: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Mul { w: Ptr, x: Ptr, add: Ptr, y: Ptr, t: i32, k: i32, n: i32, gelu: i32, bias: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Split { x: Ptr, rot: Ptr, qn: Ptr, kn: Ptr, q: Ptr, k: Ptr, v: Ptr, n: i32, np: i32, gw: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Look { q: Ptr, k: Ptr, v: Ptr, s: Ptr, p: Ptr, z: Ptr, part: Ptr, o: Ptr, n: i32, np: i32, q0: i32, cnt: i32, parts: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Gated { x: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Fold { x: Ptr, bias: Ptr, scale: Ptr, y: Ptr, gw: i32, eps: f32 }

/// (tensors whose rows follow each other, inputs, outputs of each); in memory both are filled up to multiples of 32.
type Part = (&'static [&'static str], usize, usize);
const PARTS: [Part; 4] = [(&["attn_q", "attn_k", "attn_v"], D, D), (&["attn_out"], D, D), (&["ffn_gate", "ffn_up"], D, F), (&["ffn_down"], F, D)];
const fn full(n: usize) -> usize { n.next_multiple_of(32) }
const fn bytes(p: Part) -> usize { full(p.1) * full(p.2) * p.0.len() * 2 }
const NORMS: [(&str, usize); 6] = [("ln1", D), ("attn_q_norm", HD), ("attn_k_norm", HD), ("attn_post_norm", D), ("ln2", D), ("ffn_post_norm", D)];
/// Matrices one after another, then the norms.
const MATS: usize = bytes(PARTS[0]) + bytes(PARTS[1]) + bytes(PARTS[2]) + bytes(PARTS[3]);
const LAYER: usize = (MATS + (4 * D + 2 * HD) * 4).next_multiple_of(4096);

/// `wide`: numbers in the input of the model's tokens.
pub struct Eyes { w: *mut u8, locked: bool, first: Vec<f32>, places: Vec<f32>, wide: usize, eps: f32, k: Kernels }
unsafe impl Send for Eyes {}
#[derive(Clone, Copy)]
struct Kernels { norm: Kernel, mul: Kernel, split: Kernel, dot: Kernel, soft: Kernel, val: Kernel, sum: Kernel, gate: Kernel, fold: Kernel }

/// Bytes of the last matrix and of what is taken off and multiplied before it.
const fn tail(wide: usize) -> usize { D * wide * 2 + 2 * D * 4 }
const WIDEST: usize = 5376;

impl Eyes {
    /// Hands out the working memory for `n` patches from `at` on; returns it and where it ends.
    fn lay(at: Ptr, n: usize) -> ([Ptr; 14], Ptr) {
        let np = n.next_multiple_of(32);
        let split = np * SPLIT * 2 * 2;
        let scores = HEADS * QUERIES * np * 4;
        let mut at = at;
        let sizes = [LAYER, LAYER, n * D * 4, n * D * 4, split, split, split, scores.max(n.min(MLP) * FP * 4), scores, HEADS * QUERIES * np.div_ceil(PART) * 128 * 4, HEADS * QUERIES * 4, (n * 3 * D * 4).max(n.min(MLP) * 2 * FP * 4).max(n / 9 * WIDEST * 4), n * FREQS * 2 * 4, 2 * FP * 4];
        let p = sizes.map(|n| { let p = at; at += n.next_multiple_of(4096) as Ptr; p });
        (p, at.max(p[4] + tail(WIDEST) as Ptr)) // the last matrix takes the place of queries, keys and values
    }
    /// VRAM for a picture of so many tokens.
    pub fn most(tokens: usize) -> usize { Self::lay(0, tokens * FOLD * FOLD).1 as usize }
}

impl Reader for Eyes {
    fn load(file: &Path, _: EyesMemory) -> Result<Eyes, String> {
        let g = Gguf::open(file)?;
        let int = |k: &str| g.int(&format!("clip.vision.{k}")).unwrap_or(-1) as usize;
        let wide = int("projection_dim");
        if (int("block_count"), int("embedding_length"), int("feed_forward_length"), int("attention.head_count"), int("patch_size")) != (LAYERS, D, F, HEADS, PATCH) || Kind::of(&g) != Some(Kind::Gemma) || wide > WIDEST || wide % 32 != 0 {
            return Err(format!("{} is not the picture reader of Gemma 4 31B or 26B-A4B", file.display()));
        }
        if g.tensors.keys().any(|n| n.ends_with(".input_max") || n.ends_with(".output_max")) { return Err(format!("{}: its numbers are cut off at limits, which is not supported", file.display())); }
        let floats = |n: &str, len: usize| g.floats(n).and_then(|v| if v.len() == len { Ok(v) } else { Err(format!("{n}: unexpected size")) });
        let size = (LAYERS * LAYER + tail(wide)).next_multiple_of(4096);
        let w = mem::big_host(size)?;
        let locked = mem::lock(w, 1, size, 256 << 20) == 1;
        let put = |at: usize, v: &[f32]| unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, w.add(at), v.len() * 4) };
        unsafe { std::ptr::write_bytes(w, 0, size) };
        // (name, inputs, outputs, where it goes)
        let mut jobs: Vec<(String, usize, usize, usize)> = vec![];
        for l in 0..LAYERS {
            let mut at = l * LAYER;
            for p in PARTS { for n in p.0 { jobs.push((format!("v.blk.{l}.{n}.weight"), p.1, p.2, at)); at += full(p.1) * full(p.2) * 2; } }
            for (n, len) in NORMS { put(at, &floats(&format!("v.blk.{l}.{n}.weight"), len)?); at += len * 4; }
        }
        jobs.push(("mm.input_projection.weight".into(), D, wide, LAYERS * LAYER));
        for (i, n) in ["v.std_bias", "v.std_scale"].iter().enumerate() { put(LAYERS * LAYER + D * wide * 2 + i * D * 4, &floats(n, D)?); }
        for j in &jobs {
            let t = g.tensor(&j.0)?;
            if ![gguf::BF16, gguf::F16].contains(&t.ty) || t.dims[0] != j.1 || t.count() != j.1 * j.2 { return Err(format!("{}: unexpected type or size", j.0)); }
        }
        jobs.sort_by_key(|j| g.tensor(&j.0).unwrap().off);
        let (next, err, to) = (AtomicUsize::new(0), Mutex::new(None), w as usize);
        std::thread::scope(|s| for _ in 0..8 {
            s.spawn(|| {
                let mut buf = Aligned::new();
                while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) {
                    let t = g.tensor(&j.0).unwrap();
                    match g.read(t, 0, j.1 * j.2, &mut buf).and_then(|d| crate::picture::as_bf16(d, t.ty, &j.0)) {
                        Ok(d) => for (r, row) in d.chunks_exact(j.1 * 2).enumerate() { unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), (to + j.3 + r * full(j.1) * 2) as *mut u8, row.len()) }; },
                        Err(e) => { *err.lock().unwrap() = Some(e); break; }
                    }
                }
            });
        });
        if let Some(e) = err.into_inner().unwrap() { return Err(e); }
        // the first matrix, turned: for each value of a patch its weights
        let p = floats("v.patch_embd.weight", PX * D)?;
        let mut first = vec![0f32; PX * D];
        for o in 0..D { for k in 0..PX { first[k * D + o] = p[o * PX + k]; } }
        let module = Module::load(hip::gpu().gemmad(false))?;
        let k = |n: &str| module.get(n);
        let k = Kernels { norm: k("v_norm"), mul: k("v_mul"), split: k("v_split"), dot: k("v_dot"), soft: k("v_soft"), val: k("v_val"), sum: k("v_sum"), gate: k("v_gate"), fold: k("v_fold") };
        std::mem::forget(module);
        let eps = match g.meta.get("clip.vision.attention.layer_norm_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-6 };
        Ok(Eyes { w, locked, first, places: floats("v.position_embd.weight", 2 * SIDE * D)?, wide, eps, k })
    }

    fn room(p: &Picture) -> usize { Self::lay(0, p.fine.0 * p.fine.1).1 as usize }

    fn read(&mut self, pic: &Picture, at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) -> Result<(), String> {
        if pic.seen().is_some() { return Ok(()); }
        let px = pic.take_patches();
        let (gw, gh) = pic.fine;
        let n = gw * gh;
        let np = n.next_multiple_of(32);
        let k = &self.k;
        let ([wa, wb, x, h, q, kk, v, s, p, part, z, ta, rot, zeros], _) = Self::lay(at, n);
        // the first layer on the CPU, in strips of outputs that stay in its cache; then the learned places
        let mut e = vec![0f32; n * D];
        let (first, table) = (&self.first, &self.places);
        each_chunk(&mut e, 64 * D, |c, out| {
            for strip in (0..D).step_by(128) {
                for (i, o) in out.chunks_mut(D).enumerate() {
                    let o = &mut o[strip..strip + 128];
                    for (j, &a) in px[(c * 64 + i) * PX..][..PX].iter().enumerate() { let w = &first[j * D + strip..][..128]; for (o, w) in o.iter_mut().zip(w) { *o += a * w; } }
                }
            }
            for (i, o) in out.chunks_mut(D).enumerate() {
                let (col, row) = ((c * 64 + i) % gw, (c * 64 + i) / gw);
                for ((o, a), b) in o.iter_mut().zip(&table[col * D..]).zip(&table[(SIDE + row) * D..]) { *o += a + b; }
            }
        });
        // cosine and sine for every place and frequency
        let mut r = vec![0f32; gw.max(gh) * FREQS * 2];
        for (i, r) in r.chunks_exact_mut(2).enumerate() {
            let f = (i / FREQS) as f64 * 100f64.powf(-((i % FREQS) as f64) / FREQS as f64);
            (r[0], r[1]) = (f.cos() as f32, f.sin() as f32);
        }
        main.copy_h2d(x, e.as_ptr() as _, e.len() * 4);
        main.copy_h2d(rot, r.as_ptr() as _, r.len() * 4);
        main.zero(v, np * SPLIT * 2 * 2);
        main.zero(zeros, 2 * FP * 4);
        main.sync();
        let fetch = |to: Ptr, from: usize, n: usize| { let from = unsafe { self.w.add(from) } as *const u8; if self.locked { copy.copy_h2d(to, from, n) } else { ferry.copy_h2d(&copy, to, from, n) } };
        let g = |n: usize, per: usize| n.div_ceil(per) as u32;
        let norm = |x: Ptr, w: Ptr, y: Ptr, add: bool| main.launch(k.norm, (n as u32, 1), 128, &Norm { x, w, y, add: add as i32, eps: self.eps });
        let mul = |i: usize, o: usize, w: Ptr, t: usize, x: Ptr, y: Ptr| main.launch(k.mul, (g(t, 128), g(o, 128)), 128, &Mul { w, x, add: 0, y, t: t as i32, k: i as i32, n: o as i32, gelu: 0, bias: zeros });
        let part_of = |m: Part, w: Ptr, t: usize, x: Ptr, y: Ptr| mul(full(m.1), full(m.2) * m.0.len(), w, t, x, y);
        let (ready, done) = ([Event::new(), Event::new()], [Event::new(), Event::new()]);
        for l in 0..LAYERS {
            // one layer's weights travel while the one before computes
            let (i, w) = (l % 2, [wa, wb][l % 2]);
            copy.wait_event(done[i]);
            fetch(w, l * LAYER, LAYER);
            copy.record(ready[i]);
            main.wait_event(ready[i]);
            let mut at = w;
            let mat: [Ptr; 4] = PARTS.map(|m| { let p = at; at += bytes(m) as Ptr; p });
            let [ln1, qn, kn, post, ln2, last] = NORMS.map(|n| { let p = at; at += (n.1 * 4) as Ptr; p });
            norm(x, ln1, h, false);
            part_of(PARTS[0], mat[0], n, h, ta);
            main.launch(k.split, (n as u32, HEADS as u32), 128, &Split { x: ta, rot, qn, kn, q, k: kk, v, n: n as i32, np: np as i32, gw: gw as i32, eps: self.eps });
            for q0 in (0..n).step_by(QUERIES) {
                let cnt = QUERIES.min(n - q0);
                let a = Look { q, k: kk, v, s, p, z, part, o: h, n: n as i32, np: np as i32, q0: q0 as i32, cnt: cnt as i32, parts: np.div_ceil(PART) as i32 };
                main.launch(k.dot, ((HEADS * QUERIES / 128) as u32, g(n, 128)), 256, &a);
                main.launch(k.soft, (cnt as u32, HEADS as u32), 256, &a);
                main.launch(k.val, ((HEADS * QUERIES / 128) as u32, a.parts as u32), 256, &a);
                main.launch(k.sum, (cnt as u32, HEADS as u32), 128, &a);
            }
            part_of(PARTS[1], mat[1], n, h, ta);
            norm(ta, post, x, true);
            norm(x, ln2, h, false);
            // the middle is wide: a piece at a time, whose results take the place of the inputs
            for o in (0..n).step_by(MLP) {
                let (c, off) = (MLP.min(n - o), (o * D * 4) as Ptr);
                part_of(PARTS[2], mat[2], c, h + off, ta);
                main.launch(k.gate, (c as u32, 1), 256, &Gated { x: ta, y: s });
                part_of(PARTS[3], mat[3], c, s, h + off);
            }
            norm(h, last, x, true);
            main.record(done[i]);
        }
        // nine patches become one, then the model's own width
        main.sync();
        copy.sync();
        fetch(q, LAYERS * LAYER, tail(self.wide));
        copy.sync();
        let cells = pic.gw * pic.gh;
        let moved = q + (D * self.wide * 2) as Ptr;
        main.launch(k.fold, (cells as u32, 1), 128, &Fold { x, bias: moved, scale: moved + (D * 4) as Ptr, y: h, gw: gw as i32, eps: self.eps });
        mul(D, self.wide, q, cells, h, ta);
        let mut out = vec![0f32; cells * self.wide];
        main.sync();
        main.copy_d2h(out.as_mut_ptr() as _, ta, out.len() * 4);
        main.sync();
        for e in ready.into_iter().chain(done) { e.free(); }
        pic.set_seen(out);
        Ok(())
    }
}
