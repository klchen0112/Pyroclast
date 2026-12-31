// `pyroclast gemma-test`: Gemma's kernels without a model, against f64.
use super::{kvq, Attn};
use crate::muse::kvq as codes;
use crate::run::Kv;
use crate::gguf::{f16_to_f32, f32_to_f16};
use crate::hip::{self, Module, Ptr, Stream};



/// The sizes of a model's attention: `far` for the layers that see everything.
#[derive(Clone, Copy)]
struct Shape { heads: usize, kv: usize, d: usize, far: bool, tokens: usize, lanes: u32, prompt: usize }
impl Shape { fn row(&self) -> usize { (self.heads + 2 * self.kv) * self.d } fn name(&self, n: &str) -> String { format!("a_{n}_{}", if self.far { "far" } else { "near" }) } }

struct Dice(u32);
impl Dice {
    fn next(&mut self) -> u32 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 17; self.0 ^= self.0 << 5; self.0 }
    /// Roughly normal.
    fn bell(&mut self) -> f32 { (0..4).map(|_| (self.next() % 20001) as f32 / 10000.0 - 1.0).sum::<f32>() * 0.866 }
}
struct Card { s: Stream, all: std::cell::RefCell<Vec<Ptr>> }
impl Card {
    fn put<T: Copy>(&self, v: &[T]) -> Ptr { let n = std::mem::size_of_val(v); let p = self.room(n); self.s.copy_h2d(p, v.as_ptr() as _, n); self.s.sync(); p }
    fn room(&self, n: usize) -> Ptr { let p = hip::malloc(n.max(256)); self.all.borrow_mut().push(p); p }
    fn get<T: Copy + Default>(&self, p: Ptr, n: usize) -> Vec<T> { let mut v = vec![T::default(); n]; self.s.copy_d2h(v.as_mut_ptr() as _, p, n * std::mem::size_of::<T>()); self.s.sync(); v }
}
impl Drop for Card { fn drop(&mut self) { self.s.sync(); for p in self.all.borrow_mut().drain(..) { hip::free(p); } } }

fn attention(m: &Module, sh: Shape, pos: usize, t: usize, prompt: bool, tops: Option<(usize, usize)>, less: Kv) -> Result<(), String> {
    let (c, mut dice) = (Card { s: Stream::new(), all: Default::default() }, Dice(2463534242));
    let Shape { heads, kv, d, far, .. } = sh;
    let window = if far { 1 << 30 } else { 1024 };
    let ring = if far { pos + t + 32 } else { 1024 + t + 32 }.next_multiple_of(16);
    let y: Vec<f32> = (0..t * sh.row()).map(|_| dice.bell() * 3.0).collect();
    let (wq, wk): (Vec<f32>, Vec<f32>) = (0..d).map(|_| (0.1 + dice.bell() * 0.02, 1.0 + dice.bell() * 0.1)).unzip();
    let turns: Vec<f64> = (0..d / 2).map(|i| if far && i >= 64 { 0.0 } else { (if far { 1e6f64 } else { 1e4 }).powf(-2.0 * i as f64 / d as f64) / std::f64::consts::TAU }).collect();
    // fewer bits: how much is lost is not judged here, only that all kernels agree on what the codes stand for
    let (form, (kbits, vbits), last) = (kvq::Form::of(less, kv * d)?, kvq::bits(less), kvq::NAMES[kvq::which(less)]);
    let fill: Vec<u16> = (0..ring * kv * d).map(|_| f32_to_f16(dice.bell())).collect();
    let (gk, gv) = (c.put(&fill), c.put(&fill));
    let unit = if far { ((pos + 1).next_power_of_two() / 64).max(128) } else { 256 };
    let (u0, units) = { let lo = (pos + 1).saturating_sub(window); (lo / unit, (pos + t - 1) / unit - lo / unit + 1) };
    let parts = if prompt { 2 } else { units };
    let end: Vec<i32> = (0..t).map(|i| match tops { Some((a, b)) if (a..b).contains(&i) => pos + b - 1, _ => pos + i } as i32).collect();
    let a = Attn { y: c.put(&y), wq: c.put(&wq), wk: c.put(&wk), turns: c.put(&turns), k: gk, v: gv, part: c.room(t * parts * heads * d * 4), dots: c.room(t * parts * heads * 8), x: c.room(t * heads * d * 2),
        tops: if tops.is_some() { c.put(&end) } else { 0 }, old: 0, step: 0, kstep: (4096 * form.k) as i64, vstep: (4096 * form.v) as i64, pos: pos as i32, window: window as i32, ring: ring as i32, t: t as i32, unit: if prompt { 0 } else { unit as i32 }, u0: if prompt { 0 } else { u0 as i32 }, parts: parts as i32, first: 0 };
    if !last.is_empty() { // what stands before must be true codes: the kernel writes them, from the same numbers again and again
        let many: Vec<f32> = (0..256 * sh.row()).map(|_| dice.bell()).collect();
        let b = Attn { y: c.put(&many), ..a };
        for at in (0..pos).step_by(256) { c.s.launch(m.get(&(sh.name("prep") + last)), ((heads + 2 * kv) as u32, 256.min(pos - at) as u32), d as u32, &Attn { pos: at as i32, ..b }); }
    }
    c.s.launch(m.get(&(sh.name("prep") + last)), ((heads + 2 * kv) as u32, t as u32), d as u32, &a);
    let look = |a: &Attn| {
        let groups = ((a.t as usize).div_ceil(sh.tokens), a.parts as usize);
        let (name, grid) = if far && a.unit == 0 { ("p_far", (kv * (a.t as usize).div_ceil(sh.prompt), groups.1)) } else { (if far { "a_far" } else { "a_near" }, (kv * groups.1, groups.0)) };
        c.s.launch(m.get(&(name.to_string() + last)), (grid.0 as u32, grid.1 as u32), sh.lanes, a);
        c.s.launch(m.get(&(sh.name("join") + if last.is_empty() { "" } else { "_back" })), (heads as u32, a.t as u32), d as u32, a);
    };
    look(&a);
    let (q, k, v, x) = ((0..t).flat_map(|i| c.get::<f32>(a.y + (i * sh.row() * 4) as Ptr, heads * d)).collect::<Vec<f32>>(), c.get::<u16>(gk, ring * kv * d), c.get::<u16>(gv, ring * kv * d), c.get::<u16>(a.x, t * heads * d));
    // codes back to numbers, turned back: then everything below is as with f16
    let (kb, vb) = (unsafe { std::slice::from_raw_parts(k.as_ptr() as *const u8, k.len() * 2) }, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) });
    let back = |x: Vec<f64>, by: f64| -> Vec<f64> { let mut x = x; codes::turn(&mut x); x.iter().map(|x| x * by).collect() };
    let q: Vec<f32> = if last.is_empty() { q } else { q.chunks(d).flat_map(|q| back(q.iter().map(|&x| x as f64).collect(), 1.0)).map(|x| x as f32).collect() };
    let whole = |rec: Vec<f32>| back(rec.into_iter().map(|x| x as f64).collect(), 1.0 / d as f64);
    let (k, v): (Vec<f32>, Vec<f32>) = if last.is_empty() { (k.iter().map(|&x| f16_to_f32(x)).collect(), v.iter().map(|&x| f16_to_f32(x)).collect()) } else {
        let mut all = (vec![0f32; ring * kv * d], vec![0f32; ring * kv * d]);
        for p in pos.saturating_sub(if far { 1 << 30 } else { window })..pos + t { for h in 0..kv {
            let s = p % ring;
            for (j, x) in whole(codes::key::<512>(&kb[(s * kv + h) * (form.k / kv)..], kbits).to_vec()).into_iter().enumerate() { all.0[(s * kv + h) * d + j] = x as f32; }
            for (j, x) in whole(codes::value_of::<512>(&vb[(s / 4 * kv + h) * 4 * (form.v / kv)..], vbits, s % 4).to_vec()).into_iter().enumerate() { all.1[((s / 4 * kv + h) * d + j) * 4 + s % 4] = x as f32; }
        } }
        all
    };
    // queries, keys and values
    let (mut worst, mut lost) = ([0f64; 3], [0f64; 3]);
    for i in 0..t { for g in 0..heads + 2 * kv {
        let row = &y[(i * (heads + 2 * kv) + g) * d..][..d];
        let r = 1.0 / (row.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / d as f64 + 1e-6).sqrt();
        let slot = (pos + i) % ring;
        let (w, kind) = if g < heads { (Some(&wq), 0) } else if g < heads + kv { (Some(&wk), 1) } else { (None, 2) };
        let mut o: Vec<f64> = row.iter().enumerate().map(|(j, &x)| x as f64 * r * w.map_or(1.0, |w| w[j] as f64)).collect();
        if kind < 2 { for j in 0..d / 2 { let (sn, cs) = ((pos + i) as f64 * turns[j] * std::f64::consts::TAU).sin_cos(); let (a, b) = (o[j], o[j + d / 2]); o[j] = a * cs - b * sn; o[j + d / 2] = a * sn + b * cs; } }
        for (j, want) in o.iter().enumerate() {
            let got = match kind { 0 => q[(i * heads + g) * d + j] as f64, 1 => (k[(slot * kv + g - heads) * d + j]) as f64, _ => (v[((slot / 4 * kv + g - heads - kv) * d + j) * 4 + slot % 4]) as f64 };
            worst[kind] = worst[kind].max((got - want).abs() - if kind > 0 { want.abs() * 0.00049 } else { 0.0 });
            lost[kind] += (got - want).powi(2) / o.len() as f64;
        }
    } }
    // the attention itself, from what the kernels before have left
    let next = std::sync::atomic::AtomicUsize::new(0);
    let far_off = std::sync::Mutex::new(0f64);
    std::thread::scope(|s| for _ in 0..12 { s.spawn(|| loop {
        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if i >= t * heads { break; }
        if t * heads > 700 && i % 7 != 3 { continue; }
        let (tok, h) = (i / heads, i % heads);
        let (kh, q, top) = (h / (heads / kv), &q[i * d..][..d], end[tok] as usize);
        let lo = (pos + tok + 1).saturating_sub(window);
        let score: Vec<f64> = (lo..=top).map(|p| { let k = &k[(p % ring * kv + kh) * d..][..d]; q.iter().zip(k).map(|(a, b)| *a as f64 * *b as f64).sum() }).collect();
        let m = score.iter().cloned().fold(f64::MIN, f64::max);
        let (mut all, mut o) = (0.0, vec![0f64; d]);
        for (p, sc) in (lo..=top).zip(&score) { let (c, slot) = ((sc - m).exp(), p % ring); all += c; let at = (slot / 4 * kv + kh) * d; for (j, o) in o.iter_mut().enumerate() { *o += c * v[(at + j) * 4 + slot % 4] as f64; } }
        let size = (o.iter().map(|x| (x / all).powi(2)).sum::<f64>() / d as f64).sqrt();
        let off = o.iter().enumerate().map(|(j, o)| ((f16_to_f32(x[i * d + j]) as f64 - o / all).abs() - (o / all).abs() * 0.00049).max(0.0) / size).fold(0.0, f64::max);
        let mut f = far_off.lock().unwrap();
        if off.is_nan() || off > *f { *f = off; }
    }); });
    let off = far_off.into_inner().unwrap();
    // each token alone has to get the same bits
    let mut alone = 0;
    if !prompt { for i in 0..t {
        let one = Attn { y: a.y + (i * sh.row() * 4) as Ptr, x: c.room(heads * d * 2), pos: (pos + i) as i32, t: 1, u0: ((pos + i + 1).saturating_sub(window) / unit) as i32, parts: ((pos + i) / unit - (pos + i + 1).saturating_sub(window) / unit + 1) as i32, ..a };
        look(&one);
        let got = c.get::<u16>(one.x, heads * d);
alone += (got != x[i * heads * d..][..heads * d]) as usize;
    } }
    // rounding to 8 bits loses a hundredth of a number's size, to 4 a tenth
    let lost: [f64; 2] = std::array::from_fn(|i| (lost[i + 1] / (t * kv) as f64).sqrt());
    let most = |bits: usize| match bits { 16 => 1.0, 8 => 0.015, 6 => 0.05, _ => 0.13 };
    let ok = if last.is_empty() { worst.iter().all(|w| *w < 1e-5) && off < 2e-5 } else { worst[0] < 2e-5 && lost[0] < most(kbits) && lost[1] < most(vbits) && off < 2e-5 } && alone == 0;
    if !last.is_empty() { print!("  --kv {}: keys lose {:.4}, values {:.4} of their size; ", less.name(), lost[0], lost[1]); }
    println!("{} {t:3} tokens at {pos:5}{}: queries {:.0e}, keys {:.0e}, values {:.0e}, attention {off:.0e}{} {}", if far { "far " } else { "near" }, if prompt { ", prompt" } else { "" }, worst[0], worst[1], worst[2], if prompt { String::new() } else { format!(", {alone} differ from the token alone") }, if ok { "ok" } else { "WRONG" });
    if ok { Ok(()) } else { Err("Gemma's attention is wrong".into()) }
}
/// Milliseconds of one layer: a pass of `t` tokens, or a prompt's chunk.
fn speed(m: &Module, sh: Shape, pos: usize, t: usize, prompt: bool, batch: usize, parts: usize) -> f64 {
    let c = Card { s: Stream::new(), all: Default::default() };
    let Shape { heads, kv, d, far, .. } = sh;
    let window = if far { 1 << 30 } else { 1024 };
    let ring = if far { pos + t + 32 } else { 1024 + t + 32 }.next_multiple_of(16);
    let unit = if far { ((pos + 1).next_power_of_two() / 64).max(128) } else { 256 };
    let u0 = (pos + 1).saturating_sub(window) / unit;
    let parts = if prompt { parts } else { (pos + t - 1) / unit - u0 + 1 };
    let (k, v, y, part) = (c.room(ring * kv * d * 2), c.room(ring * kv * d * 2), c.room(t * sh.row() * 4), c.room(batch.min(t) * parts * heads * d * 4));
    for (p, n) in [(k, ring * kv * d * 2), (v, ring * kv * d * 2), (y, t * sh.row() * 4)] { c.s.zero(p, n); }
    let a = Attn { y, k, v, part, dots: c.room(batch.min(t) * parts * heads * 8), x: c.room(t * heads * d * 2), window: window as i32, ring: ring as i32, unit: if prompt { 0 } else { unit as i32 }, u0: if prompt { 0 } else { u0 as i32 }, parts: parts as i32, ..Default::default() };
    let (look, join) = (m.get(if far && prompt { "p_far" } else if far { "a_far" } else { "a_near" }), m.get(&sh.name("join")));
    let run = |n: usize| {
        for _ in 0..n { for at in (0..t).step_by(batch) {
            let n = (t - at).min(batch);
            let a = Attn { y: a.y + (at * sh.row() * 4) as Ptr, x: a.x + (at * heads * d * 2) as Ptr, pos: (pos + at) as i32, t: n as i32, ..a };
            c.s.launch(look, if far && prompt { ((kv * n.div_ceil(sh.prompt)) as u32, parts as u32) } else { ((kv * parts) as u32, n.div_ceil(sh.tokens) as u32) }, sh.lanes, &a);
            c.s.launch(join, (heads as u32, n as u32), d as u32, &a);
        } }
        c.s.sync();
    };
    run(2);
    let n = if prompt { 4 } else { 60 };
    (0..3).map(|_| { let t = std::time::Instant::now(); run(n); t.elapsed().as_secs_f64() * 1e3 / n as f64 }).fold(f64::MAX, f64::min)
}

/// `what`: "speed" or nothing. `file`: other kernels than the built-in ones, whose groups for the layers far have `shape` (waves, tokens).
pub fn run(what: Option<&str>, file: Option<&str>, shape: Option<&str>) -> Result<(), String> {
    let code = file.map(|f| std::fs::read(f).map_err(|e| format!("{f}: {e}"))).transpose()?;
    let of = |s: &str| -> Vec<usize> { s.split(',').filter_map(|x| x.parse().ok()).collect() };
    let shape = of(shape.unwrap_or("8,16,16,4")); // waves and tokens of a group near, and far
    for (name, own, heads, kv) in [("31B", hip::gpu().gemma(), 32, (16, 4)), ("26B", hip::gpu().gemmax(), 16, (8, 2))] {
        if code.is_some() && heads == 16 { continue; }
        let m = Module::load(code.as_deref().unwrap_or(own))?;
        let near = Shape { heads, kv: kv.0, d: 256, far: false, tokens: shape[1], lanes: shape[0] as u32 * 32, prompt: 0 };
        let far = Shape { heads, kv: kv.1, d: 512, far: true, tokens: shape[3], lanes: shape[2] as u32 * 32, prompt: *shape.get(4).unwrap_or(&super::PROMPT) };
        println!("{name}");
        if what == Some("long") { // a prompt's chunk by the length of the chat: tokens at a time, and parts of the keys
            for pos in [1000, 4000, 15000, 31000, 62000] { println!("  far, 1024 tokens at {pos}: {}", [(256, 2), (256, 4), (256, 8), (512, 4), (512, 8), (1024, 4)].map(|(b, p)| format!("{b} x {p}: {:.1}", speed(&m, far, pos, 1024, true, b, p))).join(", ")); }
            continue;
        }
        if what == Some("speed") {
            for pos in [4000, 30000] { println!("  far, at {pos}: a pass of 1 {:.3} ms, of 4 {:.3}, of 16 {:.3}; prompt of 1024 {:.2} ms (2 parts), {:.2} (4 parts), {:.2} (4 parts, 512 a time)", speed(&m, far, pos, 1, false, 16, 0), speed(&m, far, pos, 4, false, 16, 0), speed(&m, far, pos, 16, false, 16, 0), speed(&m, far, pos, 1024, true, 256, 2), speed(&m, far, pos, 1024, true, 256, 4), speed(&m, far, pos, 1024, true, 512, 4)); }
            println!("  near: a pass of 1 {:.3} ms, of 4 {:.3}, of 16 {:.3}; prompt of 1024 {:.2} ms (1 part), {:.2} (2 parts), {:.2} (4 parts)", speed(&m, near, 4000, 1, false, 16, 0), speed(&m, near, 4000, 4, false, 16, 0), speed(&m, near, 4000, 16, false, 16, 0), speed(&m, near, 4000, 1024, true, 512, 1), speed(&m, near, 4000, 1024, true, 512, 2), speed(&m, near, 4000, 1024, true, 512, 4));
            continue;
        }
        for (pos, t) in [(0, 1), (3, 6), (700, 16), (3003, 5), (4090, 16)] { attention(&m, near, pos, t, false, None, Kv::F16)?; attention(&m, far, pos, t, false, None, Kv::F16)?; }
        for (pos, t) in [(0, 50), (2041, 77)] { attention(&m, near, pos, t, true, None, Kv::F16)?; attention(&m, far, pos, t, true, None, Kv::F16)?; }
        attention(&m, near, 1500, 90, true, Some((20, 71)), Kv::F16)?; // a picture
        for less in [Kv::Int8, Kv::K6v4, Kv::Q4] { attention(&m, far, 700, 16, false, None, less)?; attention(&m, far, 4090, 16, false, None, less)?; attention(&m, far, 2041, 77, true, None, less)?; }
    }
    Ok(())
}
