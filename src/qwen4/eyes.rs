// Qwen4's picture reader: a 27-layer transformer in a file of its own (mmproj-*.gguf) that turns every 32 x 32 pixels into the
// input of one token. It works like NemoChonk's (see picture.rs): its 0.8 GiB stay in page-locked RAM by default and stream
// through the GPU layer by layer while a picture is read; if RAM is short (or --eyes-memory file), they stay in the file.
// All values between the layers are f32.
use super::model::H;
use crate::gguf::{self, Aligned, Gguf};
use crate::hip::{self, Events, Ferry, Kernel, Module, Ptr, Stream};
use crate::picture::{as_bf16, each_chunk, floats_as, put_floats, EyesMemory, Picture, Reader, Weights, QWEN_PATCH as PATCH};
use std::path::Path;

const D: usize = 1152;
const F: usize = 4304;
const FP: usize = 4320; // the same, filled up with zeros to what the matrix units take
const HEADS: usize = 16;
const HD: usize = 128; // room per head; 72 are used
const SPLIT: usize = HEADS * HD;
const LAYERS: usize = 27;
const SIDE: usize = 48; // the learned places form a square
const PX: usize = 3 * PATCH * PATCH;
const FREQS: usize = 18;
const QUERIES: usize = 256; // patches per attention batch
const PART: usize = 1024; // patches they look at per workgroup
const MLP: usize = 2048; // patches per pass of the wide layers

#[repr(C)] #[derive(Clone, Copy)] struct Norm { x: Ptr, w: Ptr, y: Ptr, n: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Mul { w: Ptr, x: Ptr, add: Ptr, y: Ptr, t: i32, k: i32, n: i32, gelu: i32, bias: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Split { x: Ptr, rot: Ptr, q: Ptr, k: Ptr, v: Ptr, n: i32, np: i32, gw: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Look { q: Ptr, k: Ptr, v: Ptr, s: Ptr, p: Ptr, z: Ptr, part: Ptr, o: Ptr, n: i32, np: i32, q0: i32, cnt: i32, parts: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Fold { x: Ptr, y: Ptr, gw: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Act { x: Ptr, exact: i32 }

/// (name, inputs, outputs) in the file; a part's inputs and outputs in memory are filled up to multiples of 32.
type Part = (&'static str, usize, usize);
const PARTS: [Part; 4] = [("attn_qkv", D, 3 * D), ("attn_out", D, D), ("ffn_up", D, F), ("ffn_down", F, D)];
const ENDS: [Part; 2] = [("mm.0", 4 * D, 4 * D), ("mm.2", 4 * D, H)];
const fn full(n: usize) -> usize { n.next_multiple_of(32) }
const fn bytes(p: Part) -> usize { full(p.1) * full(p.2) * 2 + full(p.2) * 4 }
/// Matrices and what they add, one after another, then the two norms.
const LAYER: usize = bytes(PARTS[0]) + bytes(PARTS[1]) + bytes(PARTS[2]) + bytes(PARTS[3]) + 4 * D * 4;
const TAIL: usize = bytes(ENDS[0]) + bytes(ENDS[1]) + 2 * D * 4;

pub struct Eyes { w: Weights, first: Vec<f32>, add: Vec<f32>, places: Vec<f32>, eps: f32, k: Kernels }
unsafe impl Send for Eyes {}
#[derive(Clone, Copy)]
struct Kernels { norm: Kernel, gemm: Kernel, split: Kernel, dot: Kernel, soft: Kernel, val: Kernel, sum: Kernel, fold: Kernel, act: Kernel }

/// The learned places for `gw` x `gh` patches: between the points of the square in a straight line, its corners on the corners.
fn places(table: &[f32], gw: usize, gh: usize, x: usize, y: usize, out: &mut [f32]) {
    let on = |i: usize, n: usize| { let p = if n > 1 { i as f32 * ((SIDE - 1) as f32 / (n - 1) as f32) } else { 0.0 }; let a = (p as usize).min(SIDE - 1); (a, (a + 1).min(SIDE - 1), p - a as f32) };
    let ((x0, x1, fx), (y0, y1, fy)) = (on(x, gw), on(y, gh));
    for (px, py, f) in [(x0, y0, (1.0 - fx) * (1.0 - fy)), (x1, y0, fx * (1.0 - fy)), (x0, y1, (1.0 - fx) * fy), (x1, y1, fx * fy)] {
        if f != 0.0 { for (o, t) in out.iter_mut().zip(&table[(py * SIDE + px) * D..][..D]) { *o += t * f; } }
    }
}

impl Eyes {
    /// Hands out the working memory for `n` patches from `at` on; returns it and where it ends.
    fn lay(at: Ptr, n: usize) -> ([Ptr; 13], Ptr) {
        let np = n.next_multiple_of(32);
        let mut at = at;
        let split = np * SPLIT * 4;
        let sizes = [LAYER.max(TAIL), LAYER.max(TAIL), n * D * 4, n * D * 4, split, split, split, (n * 3 * D * 4).max(n.min(MLP) * FP * 4), HEADS * QUERIES * np * 4, HEADS * QUERIES * np * 4, HEADS * QUERIES * 4, HEADS * QUERIES * np.div_ceil(PART) * HD * 4, n * FREQS * 2 * 4];
        let p = sizes.map(|n| { let p = at; at += n.next_multiple_of(4096) as Ptr; p });
        (p, at)
    }
}

/// The matrices and the norms of piece `i` (see `picture::Weights`).
fn contents(i: usize) -> (Vec<(String, Part)>, Vec<String>) {
    if i < LAYERS { (PARTS.map(|p| (format!("v.blk.{i}.{}", p.0), p)).into(), ["ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"].map(|n| format!("v.blk.{i}.{n}")).into()) }
    else { (ENDS.map(|p| (p.0.into(), p)).into(), ["v.post_ln.weight", "v.post_ln.bias"].map(String::from).into()) }
}
fn matrix<'a>(g: &'a Gguf, name: &str, p: Part) -> Result<&'a gguf::Tensor, String> {
    let t = g.tensor(&format!("{name}.weight"))?;
    if ![gguf::BF16, gguf::F16].contains(&t.ty) || t.count() != p.1 * p.2 { return Err(format!("{name}: unexpected type or size")); }
    Ok(t)
}
/// Fills a piece: every matrix with its rows filled up and what it adds behind them, then the norms.
fn fill(g: &Gguf, i: usize, to: &mut [u8], buf: &mut Aligned) -> Result<(), String> {
    to.fill(0);
    let (matrices, norms) = contents(i);
    let mut at = 0;
    for (name, p) in matrices {
        let t = matrix(g, &name, p)?;
        let (k, r) = (full(p.1), full(p.2));
        let to = &mut to[at..at + bytes(p)];
        for (o, row) in to.chunks_exact_mut(k * 2).zip(as_bf16(g.read(t, 0, t.count(), buf)?, t.ty, &name)?.chunks_exact(p.1 * 2)) { o[..row.len()].copy_from_slice(row); }
        put_floats(&mut to[k * r * 2..], &floats_as(g, &format!("{name}.bias"), p.2)?);
        at += bytes(p);
    }
    for name in norms { put_floats(&mut to[at..at + D * 4], &floats_as(g, &name, D)?); at += D * 4; }
    Ok(())
}

impl Reader for Eyes {
    fn load(file: &Path, memory: EyesMemory) -> Result<Eyes, String> {
        let g = Gguf::open(file)?;
        let int = |k: &str| g.int(&format!("clip.vision.{k}")).unwrap_or(-1) as usize;
        let deep = matches!(g.meta.get("clip.vision.is_deepstack_layers"), Some(gguf::Value::Ints(v)) if v.iter().any(|&x| x != 0));
        if (int("block_count"), int("embedding_length"), int("feed_forward_length"), int("attention.head_count"), int("patch_size"), int("spatial_merge_size"), int("projection_dim")) != (LAYERS, D, F, HEADS, PATCH, 2, H) || crate::picture::Kind::of(&g) != Some(crate::picture::Kind::Qwen) || deep {
            return Err(format!("{} is not the picture reader of this Qwen model", file.display()));
        }
        for (matrices, norms) in (0..=LAYERS).map(contents) {
            for (name, p) in &matrices { matrix(&g, name, *p)?; }
            for (name, n) in matrices.iter().map(|(m, p)| (format!("{m}.bias"), p.2)).chain(norms.into_iter().map(|n| (n, D))) {
                let t = g.tensor(&name)?;
                if ![gguf::BF16, gguf::F16, gguf::F32].contains(&t.ty) || t.count() != n { return Err(format!("{name}: unexpected size or type")); }
            }
        }
        let w = Weights::load(file, memory, [LAYERS, LAYER, TAIL], Box::new(fill))?;
        let floats = |n: &str, len: usize| floats_as(&g, n, len);
        // The first matrix takes two frames of a film; a picture is the same frame twice. Turned: for each value of a patch its weights.
        let (a, b) = (floats("v.patch_embd.weight", PX * D)?, floats("v.patch_embd.weight.1", PX * D)?);
        let mut first = vec![0f32; PX * D];
        for o in 0..D { for k in 0..PX { first[k * D + o] = a[o * PX + k] + b[o * PX + k]; } }
        let add = floats("v.patch_embd.bias", D)?;
        let places = floats("v.position_embd.weight", SIDE * SIDE * D)?;
        let module = Module::load(hip::gpu().qwen4())?;
        let k = |n: &str| module.get(n);
        let k = Kernels { norm: k("v_norm"), gemm: k("v_gemm"), split: k("v_split"), dot: k("v_dot"), soft: k("v_soft"), val: k("v_val"), sum: k("v_sum"), fold: k("v_fold"), act: k("v_act") };
        std::mem::forget(module);
        let eps = match g.meta.get("clip.vision.attention.layer_norm_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-6 };
        Ok(Eyes { w, first, add, places, eps, k })
    }

    fn room(p: &Picture) -> usize { Self::lay(0, p.gw * p.gh * 4).1 as usize }
    fn read(&mut self, pic: &Picture, at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) -> Result<(), String> {
        if pic.seen().is_some() { return Ok(()); }
        let (gw, gh) = (pic.gw * 2, pic.gh * 2);
        let n = gw * gh;
        let np = n.next_multiple_of(32);
        let k = self.k;
        let eps = self.eps;
        let ([wa, wb, x, h, q, kk, v, ta, s, p, z, part, rot], _) = Self::lay(at, n);
        // the first layer on the CPU, in strips of outputs that stay in its cache; then the learned places
        let mut e = vec![0f32; n * D];
        let (first, add, table) = (&self.first, &self.add, &self.places);
        pic.with_patches(|px| each_chunk(&mut e, 64 * D, |c, out| {
            for strip in (0..D).step_by(128) {
                for (i, o) in out.chunks_mut(D).enumerate() {
                    let o = &mut o[strip..strip + 128];
                    for (j, &a) in px[(c * 64 + i) * PX..][..PX].iter().enumerate() { let w = &first[j * D + strip..][..128]; for (o, w) in o.iter_mut().zip(w) { *o += a * w; } }
                }
            }
            for (i, o) in out.chunks_mut(D).enumerate() {
                for (o, a) in o.iter_mut().zip(add) { *o += a; }
                places(table, gw, gh, (c * 64 + i) % gw, (c * 64 + i) / gw, o);
            }
        }));
        let side = gw.max(gh);
        let mut r = vec![0f32; side * FREQS * 2];
        for pos in 0..side { for i in 0..FREQS {
            let f = pos as f64 * 10000f64.powf(-(i as f64) / FREQS as f64);
            (r[(pos * FREQS + i) * 2], r[(pos * FREQS + i) * 2 + 1]) = (f.cos() as f32, f.sin() as f32);
        } }
        main.copy_h2d(x, e.as_ptr() as _, e.len() * 4);
        main.copy_h2d(rot, r.as_ptr() as _, r.len() * 4);
        main.zero(v, np * SPLIT * 4);
        main.sync();
        drop(e);
        let g = |n: usize, per: usize| n.div_ceil(per) as u32;
        let norm = |w: Ptr, y: Ptr| main.launch(k.norm, (n as u32, 1), 128, &Norm { x, w, y, n: D as i32, eps });
        // part `m` at `w` for t patches: to y, or added to `add`
        let mul = |m: Part, w: Ptr, t: usize, x: Ptr, y: Ptr, add: Ptr| {
            let (i, o) = (full(m.1), full(m.2));
            main.launch(k.gemm, (g(t, 128), g(o, 128)), 256, &Mul { w, x, add, y, t: t as i32, k: i as i32, n: o as i32, gelu: 0, bias: w + (i * o * 2) as Ptr });
        };
        let act = |x: Ptr, n: usize, exact: bool| main.launch(k.act, (g(n, 1024), 1), 256, &Act { x, exact: exact as i32 }); // the last group may run on into the rest of its 4096-byte page, which is free
        let ev = Events::<4>::new();
        for l in 0..LAYERS {
            // one layer's weights travel while the one before computes
            let (i, w) = (l % 2, [wa, wb][l % 2]);
            copy.wait_event(ev.0[2 + i]);
            self.w.send(l, w, &main, &copy, ferry)?;
            copy.record(ev.0[i]);
            main.wait_event(ev.0[i]);
            let mut at = w;
            let mat: [Ptr; 4] = PARTS.map(|m| { let p = at; at += bytes(m) as Ptr; p });
            norm(at, h);
            mul(PARTS[0], mat[0], n, h, ta, 0);
            main.launch(k.split, (n as u32, 1), 256, &Split { x: ta, rot, q, k: kk, v, n: n as i32, np: np as i32, gw: gw as i32 });
            for q0 in (0..n).step_by(QUERIES) {
                let cnt = QUERIES.min(n - q0);
                let a = Look { q, k: kk, v, s, p, z, part, o: h, n: n as i32, np: np as i32, q0: q0 as i32, cnt: cnt as i32, parts: np.div_ceil(PART) as i32 };
                main.launch(k.dot, ((HEADS * QUERIES / 128) as u32, g(n, 128)), 256, &a);
                main.launch(k.soft, (cnt as u32, HEADS as u32), 256, &a);
                main.launch(k.val, ((HEADS * QUERIES / 128) as u32, a.parts as u32), 256, &a);
                main.launch(k.sum, (cnt as u32, HEADS as u32), 128, &a);
            }
            mul(PARTS[1], mat[1], n, h, 0, x);
            norm(at + (2 * D * 4) as Ptr, h);
            for o in (0..n).step_by(MLP) {
                let (c, off) = (MLP.min(n - o), (o * D * 4) as Ptr);
                mul(PARTS[2], mat[2], c, h + off, ta, 0);
                act(ta, c * FP, false);
                mul(PARTS[3], mat[3], c, ta, 0, x + off);
            }
            main.record(ev.0[2 + i]);
        }
        // four patches become one, then the model's own width
        main.sync();
        copy.sync();
        self.w.send(LAYERS, wa, &main, &copy, ferry)?;
        copy.sync();
        let cells = n / 4;
        norm(wa + (TAIL - 2 * D * 4) as Ptr, h);
        main.launch(k.fold, (cells as u32, 1), 128, &Fold { x: h, y: ta, gw: gw as i32 });
        mul(ENDS[0], wa, cells, ta, h, 0);
        act(h, cells * 4 * D, true);
        mul(ENDS[1], wa + bytes(ENDS[0]) as Ptr, cells, h, ta, 0);
        let mut out = vec![0f32; cells * H];
        main.sync();
        main.copy_d2h(out.as_mut_ptr() as _, ta, out.len() * 4);
        main.sync();
        pic.set_seen(out);
        drop(pic.take_patches());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn learned_places() {
        let table: Vec<f32> = (0..SIDE * SIDE * D).map(|i| (i / D) as f32).collect(); // each place holds its own number
        let at = |gw, gh, x, y| { let mut o = vec![0f32; D]; places(&table, gw, gh, x, y, &mut o); o[7] };
        assert_eq!((at(48, 48, 5, 3), at(20, 10, 0, 0), at(20, 10, 19, 9)), ((3 * 48 + 5) as f32, 0.0, (48 * 48 - 1) as f32));
        assert!((at(95, 48, 1, 0) - 0.5).abs() < 1e-5 && (at(48, 95, 0, 1) - 24.0).abs() < 1e-4);
    }
}
