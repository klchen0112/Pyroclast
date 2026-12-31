// Gemma 4: 31B, a dense model that lies in VRAM as a whole (dense/), and 26B-A4B with experts. What both share is here.
use crate::gguf::{Gguf, Value};
use crate::hip::Ptr;
use crate::picture::Picture;
use std::sync::Arc;
pub mod chat;
pub mod dense;
pub mod draft;
pub mod eyes;
pub mod kvq;
pub mod moe;
pub mod stamps;
pub mod test;

/// Tokens that the layers near see. The others are far and see the whole chat: every sixth layer.
pub const WINDOW: usize = 1024;
pub const VOCAB: usize = 262144;
/// Numbers in a head of the layers near, and far.
pub const NEAR: usize = 256;
pub const FAR: usize = 512;
pub fn far(layer: usize) -> bool { layer % 6 == 5 }

/// The arguments of the kernels in kernels/gattn.h.
#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct Attn { pub y: Ptr, pub wq: Ptr, pub wk: Ptr, pub turns: Ptr, pub k: Ptr, pub v: Ptr, pub part: Ptr, pub dots: Ptr, pub x: Ptr, pub tops: Ptr, pub old: Ptr, pub step: i64, /// from one block of the ring to the next, keys and values
    pub kstep: i64, pub vstep: i64, pub pos: i32, pub window: i32, pub ring: i32, pub t: i32, pub unit: i32, pub u0: i32, pub parts: i32, pub first: i32 }
/// Rows of a pass with a chat's keys and units of their own, see the end of kernels/gattn.h: what comes before it in rows, parts and groups.
#[repr(C)] #[derive(Clone, Copy)]
pub struct Span { pub k: Ptr, pub v: Ptr, pub old: Ptr, pos: i32, row: i32, t: i32, u0: i32, unit: i32, parts: i32, part: i32, group: i32 }
#[repr(C)] #[derive(Clone, Copy)]
pub struct Spans { a: Attn, s: [Span; SPANS] }
/// Most spans of a pass; the kernels know this number too.
pub const SPANS: usize = 16;
/// (first row, tokens, position, chat) of each chat's rows: cut where the unit changes.
pub fn cut(chats: &[(usize, usize, usize, usize)]) -> Vec<(usize, usize, usize, usize)> {
    let mut v = vec![];
    for &(row, n, pos, chat) in chats {
        let mut at = 0;
        while at < n { let t = room_to_step(pos + at).min(n - at); v.push((row + at, t, pos + at, chat)); at += t; }
    }
    v
}
impl Spans {
    /// `keys`: where a chat has its keys, its values and its older blocks. Also returns the groups of the look-up, of `tokens` tokens and one of `heads`.
    pub fn new(a: Attn, spans: &[(usize, usize, usize, usize)], far: bool, heads: usize, keys: &dyn Fn(usize) -> (Ptr, Ptr, Ptr)) -> (Spans, u32) {
        let none = Span { k: 0, v: 0, old: 0, pos: 0, row: i32::MAX, t: 0, u0: 0, unit: 16, parts: 1, part: 0, group: i32::MAX };
        let (mut s, mut part, mut group) = ([none; SPANS], 0, 0);
        for (s, &(row, t, pos, chat)) in s.iter_mut().zip(spans) {
            let ((u0, parts), (k, v, old)) = (units(pos, t, far), keys(chat));
            *s = Span { k, v, old, pos: pos as i32, row: row as i32, t: t as i32, u0: u0 as i32, unit: unit(pos, far) as i32, parts: parts as i32, part: part as i32, group: group as i32 };
            part += t * parts;
            group += heads * parts * t.div_ceil(GROUP[far as usize].0);
        }
        (Spans { a, s }, group as u32)
    }
}
/// Tokens that a group of the attention kernels takes at a time, near and far, and its threads.
pub const GROUP: [(usize, u32); 2] = [(16, 256), (4, 512)];
/// Tokens of a group in the layers far when a prompt is read (`p_far`).
pub const PROMPT: usize = 3;
/// How many keys a group takes in a pass of a chat of this length: always the same between two powers of two, so that a token's result does
/// not depend on where its pass began. Never more than a block of 4096 positions.
pub fn unit(pos: usize, far: bool) -> usize { if far { ((pos + 1).next_power_of_two() / UNITS).max(128) } else { 256 } }
/// Most units of a chat.
pub const UNITS: usize = 64;
/// Tokens that fit into a pass that begins at `pos`: it must not go past a length where the unit changes.
pub fn room_to_step(pos: usize) -> usize { let next = (pos + 1).next_power_of_two(); if unit(next, true) == unit(pos, true) { usize::MAX } else { next - pos } }
/// The first unit that a pass from `pos` on looks at, and how many up to its last token.
pub fn units(pos: usize, t: usize, far: bool) -> (usize, usize) {
    let u = unit(pos, far);
    let first = if far { 0 } else { (pos + 1).saturating_sub(WINDOW) / u };
    (first, (pos + t - 1) / u - first + 1)
}
type Pictures = [(usize, Arc<Picture>)];
/// Most tokens that `pieces` puts into a piece of `most`, up to 1024 of them.
pub const PIECE: usize = 1152;
/// Cuts `n` tokens from position `pos` on into pieces (where, how many) of `most` or fewer: a picture's tokens see each other in both directions, so it
/// is never cut. One that alone is longer than `most` gets a piece of its own.
pub fn pieces(pictures: &Pictures, pos: usize, n: usize, most: usize) -> Vec<(usize, usize)> {
    let (mut v, mut at) = (vec![], 0);
    while at < n {
        let mut end = (at + most).min(n);
        if let Some((a, p)) = pictures.iter().find(|(a, p)| *a < pos + end && pos + end < a + p.tokens()) { end = if *a > pos + at { a - pos } else { (a + p.tokens() - pos).min(n) }; }
        v.push((at, end - at));
        at = end;
    }
    v
}
/// For each of the tokens the last key it sees in the layers near: its own or, within a picture, that picture's last. False if there is no picture.
pub fn tops(pictures: &Pictures, pos: usize, to: &mut [i32]) -> bool {
    let mut any = false;
    for (i, t) in to.iter_mut().enumerate() { *t = (pos + i) as i32; }
    for (a, p) in pictures { for x in pos.max(*a)..(pos + to.len()).min(a + p.tokens()) { to[x - pos] = (a + p.tokens() - 1) as i32; any = true; } }
    any
}
/// How far each pair of a head's numbers is turned per position, in whole turns: 128 pairs for the layers near, then 256 for those far, of
/// which the file says how many are turned at all.
pub fn turns(g: &Gguf, arch: &str) -> Result<Vec<f64>, String> {
    let base = |k: &str| match g.meta.get(&format!("{arch}.rope.{k}")) { Some(Value::Float(x)) => Ok(*x), _ => Err(format!("{arch}.rope.{k} is missing")) };
    let (near, far) = (base("freq_base_swa")?, base("freq_base")?);
    let slower = g.floats("rope_freqs.weight")?;
    if slower.len() != FAR / 2 { return Err("rope_freqs.weight: unexpected size".into()); }
    let turn = |base: f64, i: usize, d: usize| base.powf(-2.0 * i as f64 / d as f64) / std::f64::consts::TAU;
    Ok((0..NEAR / 2).map(|i| turn(near, i, NEAR)).chain((0..FAR / 2).map(|i| if slower[i] > 1e20 { 0.0 } else { turn(far, i, FAR) / slower[i] as f64 })).collect())
}

#[test] fn pictures_stay_whole() {
    let img = |w: usize, h: usize| Arc::new(Picture::new(crate::picture::Kind::Gemma, 1, &crate::picture::Rgb { w, h, px: vec![0; w * h * 3] }).unwrap());
    let p = [(1000, img(960, 672)), (1282, img(960, 672))]; // 280 tokens each
    assert_eq!(pieces(&p, 0, 3000, 1024), [(0, 1000), (1000, 1024), (2024, 976)]); // both pictures fit into the second piece
    assert_eq!(pieces(&p, 1000, 500, 128), [(0, 280), (280, 2), (282, 218)]);
    assert_eq!(pieces(&[], 5, 2100, 1024), [(0, 1024), (1024, 1024), (2048, 52)]);
    let mut t = [0; 4];
    assert!(tops(&p, 998, &mut t) && t == [998, 999, 1279, 1279] && !tops(&p, 10, &mut t) && t == [10, 11, 12, 13]);
}
#[test] fn passes_are_cut_where_the_unit_changes() {
    assert_eq!(cut(&[(0, 5, 100, 0)]), [(0, 5, 100, 0)]);
    assert_eq!(cut(&[(0, 5, 8189, 0), (5, 2, 8192, 1), (7, 1, 8191, 2)]), [(0, 3, 8189, 0), (3, 2, 8192, 0), (5, 2, 8192, 1), (7, 1, 8191, 2)]);
    let (s, groups) = Spans::new(Attn::default(), &cut(&[(0, 5, 8189, 0), (5, 1, 20, 1)]), true, 2, &|c| (c as Ptr, 0, 0));
    assert_eq!((std::mem::size_of::<Span>(), std::mem::size_of::<Attn>()), (56, 144));
    let of = |i: usize| { let x = &s.s[i]; (x.k, x.row, x.unit, x.parts, x.part, x.group) };
    assert_eq!([of(0), of(1), of(2)], [(0, 0, 128, 64, 0, 0), (0, 3, 256, 33, 192, 128), (1, 5, 128, 1, 258, 194)]);
    assert_eq!((groups, s.s[3].row, s.s[3].group), (196, i32::MAX, i32::MAX));
}
#[test] fn units_hold_a_pass() {
    for pos in [0usize, 5, 127, 128, 1023, 1024, 5000, 8191, 8192, 100_000, 262_100] {
        for far in [false, true] {
            let t = room_to_step(pos).min(16);
            let ((u0, n), u) = (units(pos, t, far), unit(pos, far));
            assert_eq!(unit(pos + t - 1, far), u);
            assert!(u % 16 == 0 && 4096 % u == 0 && n <= if far { UNITS } else { 6 }, "{pos}: {n} units of {u}");
            assert!(u0 * u <= if far { 0 } else { (pos + 1).saturating_sub(WINDOW) } && (u0 + n) * u >= pos + t);
        }
    }
}
