// Measuring only: with PYROCLAST_STAMPS set, the GPU writes its clock after every step of an answer with Gemma 4 31B.
use crate::hip::{self, Kernel, Ptr, Stream};
use std::sync::{Mutex, OnceLock};

const MOST: usize = 1 << 17;
static AT: OnceLock<Option<usize>> = OnceLock::new();
static STEPS: Mutex<Vec<&'static str>> = Mutex::new(vec![]);

fn at() -> Option<usize> { *AT.get_or_init(|| std::env::var_os("PYROCLAST_STAMPS").map(|_| hip::host_alloc(MOST * 8, true) as usize)) }
/// `what`: the step that ends here; `d_stamp` is the kernel `k`. What begins with "-" is time that belongs to no step, such as that before a pass.
pub fn stamp(s: &Stream, k: Kernel, what: &'static str) {
    let Some(h) = at() else { return };
    let mut l = STEPS.lock().unwrap();
    if l.len() >= MOST { return; }
    s.launch(k, (1, 1), 1, &((h + l.len() * 8) as Ptr));
    l.push(what);
}
/// What was before an answer, such as its prompt, does not count.
pub fn forget() { if at().is_some() { STEPS.lock().unwrap().clear(); } }
/// With the queue empty: how long the GPU spent in each kind of step.
pub fn report() {
    let Some(h) = at() else { return };
    let l = std::mem::take(&mut *STEPS.lock().unwrap());
    let v = unsafe { std::slice::from_raw_parts(h as *const u64, l.len()) };
    let mut sum: Vec<(&str, f64, u32)> = vec![];
    for i in 1..l.len() {
        let us = (v[i] as f64 - v[i - 1] as f64) / 100.0;
        match sum.iter_mut().find(|x| x.0 == l[i]) { Some(x) => { x.1 += us; x.2 += 1; } None => sum.push((l[i], us, 1)) }
    }
    let all: f64 = sum.iter().map(|x| x.1).sum();
    println!("GPU: {:.1} ms from first to last stamp", all / 1000.0);
    for (n, us, times) in sum { println!("  {n:28} {:9.1} ms {:5.1} %  {times:6} x {:8.1} us", us / 1000.0, us / all * 100.0, us / times as f64); }
}
