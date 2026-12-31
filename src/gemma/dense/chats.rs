// Several chats at once for Gemma 4 31B (--slots). A part of engine.rs, after src/muse/chats.rs.
//
// Every slot has rings of its own for the layers near. The layers far share one memory of `ctx` positions, in which every chat has one stretch
// that grows and moves as needed. The present chat is in the engine's own fields and the others in their entries; `select` changes over, which
// only swaps pointers. A pass reads the weights once for the tokens of all chats, and what a chat gets is what it would get alone. The draft
// model keeps nothing: it looks at the keys of the chat it guesses for.
use super::*;
use crate::muse::engine::chats::same_draw;

/// Stretches of the shared memory begin and end at multiples of this.
const STEP: usize = 1024;
/// Positions that an answer has at least before its stretch has to grow.
const AMPLE: usize = 512;

/// An answer that is being written: what is needed to go on with it.
pub(super) struct Writing { pub input: u32, pub left: usize, pub sp: Sampling, pub repeats: Option<Repeats>, pub trust: Option<Box<super::Trust>>, pub over: bool, pub told: Told }

/// What belongs to one chat. The first part is empty for the present one, whose things are in the engine's fields.
pub(super) struct Chat {
    tokens: Vec<u32>, marks: Vec<Checkpoint>, held: (usize, usize), look: Lookup, splits: Vec<usize>, pictures: Vec<(usize, Arc<Picture>)>, cancel: Arc<AtomicBool>, last: Option<(u64, usize)>,
    base: usize, room: usize, // its stretch of the shared memory
    goal: usize, // positions it needs for the prompt that is being read
    used: Instant,
    answer: Option<Writing>,
    away: Option<Vec<u8>>, // its stretch, if it had to give way in the middle of its answer
}
impl Chat {
    pub(super) fn new(room: usize) -> Chat { Chat { tokens: vec![], marks: vec![], held: (0, 0), look: Lookup::default(), splits: vec![], pictures: vec![], cancel: Arc::default(), last: None, base: 0, room, goal: 0, used: Instant::now(), answer: None, away: None } }
}

/// A chat's part of a pass: its rows from `at` on.
pub(super) struct Part { pub slot: usize, pub at: usize, pub pos: usize, pub n: usize }

fn stretch(n: usize) -> usize { n.next_multiple_of(STEP) }

impl Engine {
    // ------------------------------------------------------------ whose turn it is
    fn exchange(&mut self) {
        use std::mem::swap;
        let c = &mut self.chats[self.cur];
        (swap(&mut self.tokens, &mut c.tokens), swap(&mut self.marks, &mut c.marks), swap(&mut self.held, &mut c.held), swap(&mut self.look, &mut c.look));
        (swap(&mut self.splits, &mut c.splits), swap(&mut self.pictures, &mut c.pictures), swap(&mut self.cancel, &mut c.cancel), swap(&mut self.last, &mut c.last));
    }
    /// Where a chat has the keys and the values of a layer.
    fn place(&self, layer: usize, slot: usize) -> (Ptr, Ptr) {
        let (h, base) = (self.home[layer], self.chats[slot].base);
        let (k, v) = if far(layer) { (base * self.form.k, base * self.form.v) } else { (slot * RING * SLOT, slot * RING * SLOT) };
        (h.0 + k as Ptr, h.1 + v as Ptr)
    }
    fn point(&mut self) { for i in 0..LAYERS { self.kv[i] = self.place(i, self.cur); } }
    /// Makes a chat the present one.
    pub(super) fn select(&mut self, i: usize) {
        if i == self.cur { return; }
        self.exchange();
        self.cur = i;
        self.exchange();
        self.point();
    }
    pub(super) fn chat(&self, i: usize) -> (&[u32], &[Checkpoint], usize) { if i == self.cur { (&self.tokens, &self.marks, self.held.0) } else { let c = &self.chats[i]; (&c.tokens, &c.marks, c.held.0) } }

    // ------------------------------------------------------------ the shared memory
    /// Positions a chat has or needs for its next steps.
    fn wants(&self, i: usize) -> usize { stretch((self.chat(i).0.len() + AMPLE).max(self.chats[i].goal)).min(self.ctx) }
    /// Positions a chat may not lose: one that is neither read nor written needs nothing beyond its end.
    fn needs(&self, i: usize) -> usize { if self.chats[i].answer.is_some() || self.chats[i].goal > 0 { self.wants(i) } else { stretch(self.chat(i).0.len().max(1)) } }
    fn whole_columns(&self) -> impl Iterator<Item = (Ptr, usize)> + '_ { self.home.iter().enumerate().filter(|x| far(x.0)).flat_map(|x| [(x.1.0, self.form.k), (x.1.1, self.form.v)]) }
    /// Copies the first `n` positions between two places of the shared memory; if they overlap, `to` has to be the lower one.
    fn shift(&self, from: usize, to: usize, n: usize) {
        let gap = if from > to { from - to } else { n };
        for (part, size) in self.whole_columns() {
            for at in (0..n).step_by(gap.max(1)) { self.main.copy_d2d(part + ((to + at) * size) as Ptr, part + ((from + at) * size) as Ptr, (n - at).min(gap) * size); }
        }
        self.main.sync();
    }
    /// The free stretches if every other chat gives back what it does not use, and with the place of chat `i` counted as free.
    fn gaps(&self, i: usize) -> Vec<(usize, usize)> {
        let mut taken: Vec<(usize, usize)> = (0..self.chats.len()).filter(|&j| j != i && self.chats[j].room > 0).map(|j| (self.chats[j].base, self.needs(j).min(self.chats[j].room))).collect();
        taken.sort();
        let (mut out, mut at) = (vec![], 0);
        for (base, room) in taken.into_iter().chain([(self.ctx, 0)]) { if base > at { out.push((at, base)); } at = base + room; }
        out
    }
    /// The others keep only what they need up to where chat `i` begins now.
    fn yield_to(&mut self, i: usize) {
        let base = self.chats[i].base;
        for (j, c) in self.chats.iter_mut().enumerate() { if j != i && c.room > 0 && c.base < base { c.room = c.room.min(base - c.base); } }
    }
    /// Gives chat `i` a stretch of at least `need` positions. `settle_chats` has made sure that there is room for all.
    fn grow_to(&mut self, i: usize, need: usize) {
        if self.chats[i].room >= need { return; }
        self.main.sync();
        let n = if self.chats[i].away.is_some() || self.chats[i].room == 0 { 0 } else { self.chat(i).0.len().next_multiple_of(16) };
        let (gaps, base) = (self.gaps(i), self.chats[i].base);
        // where it is, if that will do
        if let (true, Some(g)) = (n > 0, gaps.iter().find(|g| g.0 <= base && base + need <= g.1)) {
            self.chats[i].room = g.1 - base;
            return self.yield_to(i);
        }
        let best = gaps.iter().copied().max_by_key(|g| g.1 - g.0).unwrap_or((0, 0));
        // its own place counts as free: only without a copy, or if the new place lies apart from it or below
        if best.1 - best.0 >= need {
            let to = if best.0 == 0 { 0 } else { best.0 + (best.1 - best.0 - need) / 2 / STEP * STEP }; // the one before it has room to grow
            let to = if n > 0 && to > base && to < base + n { best.0 } else { to };
            if n == 0 || to <= base || to >= base + n {
                if n > 0 { self.shift(base, to, n); }
                (self.chats[i].base, self.chats[i].room) = (to, best.1 - to);
                self.yield_to(i);
                return self.point();
            }
        }
        // the room is in pieces: this one goes to RAM, the others move together, and it comes back behind them
        let out = n > 0;
        if out { self.shelve(i); }
        let mut order: Vec<usize> = (0..self.chats.len()).filter(|&j| j != i && self.chats[j].room > 0).collect();
        order.sort_by_key(|&j| self.chats[j].base);
        let mut at = 0;
        for j in order {
            let (keep, from) = (self.needs(j), self.chats[j].base);
            if from != at { self.shift(from, at, self.chat(j).0.len().next_multiple_of(16)); }
            (self.chats[j].base, self.chats[j].room) = (at, keep);
            at += keep;
        }
        assert!(self.ctx - at >= need, "no room for a chat that was promised some");
        (self.chats[i].base, self.chats[i].room) = (at, self.ctx - at);
        self.point();
        if out { self.unshelve(i); }
    }
    /// Takes a chat's stretch out of VRAM, in the middle of its answer. Everything else it has stays where it is.
    fn shelve(&mut self, i: usize) {
        self.select(i);
        self.main.sync();
        let n = self.tokens.len().next_multiple_of(16);
        let mut v = vec![0u8; n * self.form.both() * FULL_LAYERS];
        self.make_room(v.len());
        self.whole(n, n, v.as_mut_ptr(), false);
        self.main.sync();
        self.chats[i].away = Some(v);
        self.chats[i].room = 0;
    }
    fn unshelve(&mut self, i: usize) {
        self.select(i);
        let Some(v) = self.chats[i].away.take() else { return };
        let n = self.tokens.len().next_multiple_of(16);
        self.whole(n, n, v.as_ptr() as *mut u8, true);
        self.main.sync();
    }
    /// The chat in slot `i` goes to RAM if there is room for it, and its slot is empty.
    fn empty(&mut self, i: usize) {
        self.select(i);
        if self.tokens.len() >= 2048 && self.opt.park > 0 { self.set_aside(0); }
        crate::run::Engine::reset(self);
        self.chats[i].room = 0;
    }
    /// See run.rs.
    pub(super) fn settle_chats(&mut self, busy: &[usize]) -> Vec<usize> {
        let (mut stay, mut sum) = (vec![], 0);
        for &i in busy {
            let b = self.wants(i);
            if !stay.is_empty() && sum + b > self.ctx { break; }
            sum += b;
            stay.push(i);
        }
        for &i in busy { if !stay.contains(&i) && self.chats[i].away.is_none() && self.chats[i].room > 0 { self.shelve(i); } }
        let mut idle: Vec<usize> = (0..self.chats.len()).filter(|i| !busy.contains(i) && self.chats[*i].room > 0).collect();
        idle.sort_by_key(|&i| self.chats[i].used);
        let mut all: usize = idle.iter().map(|&i| self.needs(i)).sum();
        for i in idle { if sum + all > self.ctx { all -= self.needs(i); self.empty(i); } }
        for &i in &stay {
            let need = self.wants(i);
            self.grow_to(i, need);
            if self.chats[i].away.is_some() { self.unshelve(i); }
        }
        stay
    }
    /// Positions the present chat may use now.
    pub(super) fn room(&self) -> usize { self.chats[self.cur].room }
    /// Room for `n` tokens and a few more in the present chat, for those who use no `seat`.
    pub(super) fn fit(&mut self, n: usize) {
        if self.chats.len() == 1 || self.room() >= (n + AMPLE).min(self.ctx) { return; }
        let i = self.cur;
        self.chats[i].goal = n + AMPLE;
        self.settle_chats(&[i]);
        self.select(i);
        self.chats[i].goal = 0;
    }
    /// How far other chats begin like `ids`.
    pub(super) fn chats_common(&self, ids: &[u32]) -> Vec<usize> { self.chats.iter().map(|c| c.tokens.iter().zip(ids).take_while(|(a, b)| a == b).count()).collect() }
    pub(super) fn other_marks(&self) -> usize { self.chats.iter().map(|c| c.marks.len()).sum() }

    // ------------------------------------------------------------ who sits where
    /// How many tokens of `ids` a chat can keep.
    pub(super) fn keeps(&self, i: usize, ids: &[u32]) -> usize {
        let (tokens, marks, held) = self.chat(i);
        let same = tokens.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len().saturating_sub(1));
        if same.saturating_sub(WINDOW) >= held { same } else { marks.iter().map(|m| m.pos).filter(|&p| p <= same).max().unwrap_or(0) }
    }
    /// See run.rs.
    pub(super) fn seat_chat(&mut self, ids: &[u32], busy: &[usize]) -> Option<(usize, bool)> {
        let need = stretch(ids.len() + AMPLE).min(self.ctx);
        let taken: usize = busy.iter().map(|&i| self.wants(i)).sum();
        if !busy.is_empty() && taken + need > self.ctx { return None; }
        let free: Vec<usize> = (0..self.chats.len()).filter(|i| !busy.contains(i)).collect();
        // the slot whose chat goes on here, or an empty one, or the one that has been idle longest
        // A prompt that has all of a chat's last one goes on with it, however long the answer was: thoughts are not in the next prompt.
        let on = free.iter().copied().filter(|&i| { let (k, (t, m, _)) = (self.keeps(i, ids), self.chat(i)); k > 0 && (k >= t.len() / 4 * 3 || m.last().is_some_and(|m| k >= m.pos)) }).max_by_key(|&i| self.keeps(i, ids));
        let i = on.or_else(|| free.iter().copied().find(|&i| self.chat(i).0.is_empty())).or_else(|| free.iter().copied().min_by_key(|&i| self.chats[i].used))?;
        // it may also be longer than what goes on from it, and too long for the room there is: then only the part that fits comes back
        if !self.chat(i).0.is_empty() && (on.is_none() || taken + self.wants(i) > self.ctx) { self.empty(i); }
        self.chats[i].goal = need;
        let stay = self.settle_chats(&[busy, &[i]].concat());
        assert!(stay.contains(&i), "no room for a chat that was promised some");
        self.select(i);
        let back = Engine::switch_to(self, ids);
        // another chat may begin the same way: agents often share their first thousands of tokens
        let here = self.keeps(i, ids);
        let other = (0..self.chats.len()).filter(|&j| j != i && self.chats[j].away.is_none() && self.chats[j].room > 0).filter_map(|j| {
            let (t, m, _) = self.chat(j);
            let same = t.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
            m.iter().rposition(|m| m.pos <= same).map(|k| (m[k].pos, j, k))
        }).max();
        if let Some((pos, j, k)) = other { if pos > here + 1024 { self.branch_off(pos, j, k); } }
        Some((i, back))
    }
    /// The present chat becomes a copy of chat `j` up to its checkpoint `k`, at `pos`.
    fn branch_off(&mut self, pos: usize, j: usize, k: usize) {
        let splits = std::mem::take(&mut self.splits);
        crate::run::Engine::reset(self);
        self.splits = splits;
        let (from, to) = (self.chats[j].base, self.chats[self.cur].base);
        for (part, size) in self.whole_columns() { self.main.copy_d2d(part + (to * size) as Ptr, part + (from * size) as Ptr, pos.next_multiple_of(16) * size); }
        self.window(pos, self.chats[j].marks[k].buf, true);
        self.main.sync();
        self.tokens = self.chats[j].tokens[..pos].to_vec();
        self.held = (pos.saturating_sub(WINDOW), pos);
        self.mark(true);
    }
    /// Another chat gives up a checkpoint, if one has more than two.
    pub(super) fn borrow_mark(&mut self) {
        let Some(c) = self.chats.iter_mut().filter(|c| c.marks.len() > 2).max_by_key(|c| c.marks.len()) else { return };
        let m = c.marks.remove(0);
        self.spare.push(m.buf);
    }

    // ------------------------------------------------------------ writing
    pub(super) fn begin_answer(&mut self, first: u32, max: usize, sp: &Sampling) {
        let w = self.writing(first, max, sp);
        let c = &mut self.chats[self.cur];
        (c.answer, c.goal) = (Some(w), 0);
    }
    pub(super) fn finish_answer(&mut self, slot: usize) -> Told {
        if self.chats[slot].away.take().is_some() { self.select(slot); crate::run::Engine::reset(self); } // stopped while its context was in RAM
        let c = &mut self.chats[slot];
        (c.goal, c.used) = (0, Instant::now());
        c.answer.take().map(|w| w.told).unwrap_or_default()
    }
    pub(super) fn paused(&self) -> bool { self.pause.as_ref().is_some_and(|p| p.load(Relaxed)) }
    /// See run.rs.
    pub(super) fn write_all(&mut self, pens: &mut [Pen]) {
        let [one] = pens else { return self.together(pens) };
        self.select(one.slot);
        let mut w = self.chats[one.slot].answer.take().expect("begin comes first");
        self.go_on(&mut w, one.rules.as_deref_mut(), one.f);
        one.over = w.over;
        self.chats[one.slot].answer = Some(w);
    }
    /// Passes that serve all these chats at once, until one is over, needs more memory, or `pause` is set.
    fn together(&mut self, pens: &mut [Pen]) {
        let who: Vec<usize> = pens.iter().map(|p| p.slot).collect();
        let n_chats = who.len();
        for (p, &i) in pens.iter_mut().zip(&who) { if self.chat(i).0.len() + WIDEST >= self.ctx { p.over = true; return; } }
        let mut work: Vec<Writing> = who.iter().map(|&i| self.chats[i].answer.take().expect("begin comes first")).collect();
        let drafts = self.draft.is_some() && self.opt.guess > 0;
        let (mut over, mut turn) = (false, 0);
        while !over && !who.iter().any(|&i| self.chat(i).0.len() + WIDEST > self.chats[i].room) && (turn == 0 || !self.paused()) {
            // whether the draft model pays is measured: it works for one chat after the other, and they share the rows
            let (began, way) = (Instant::now(), if drafts { self.pays[n_chats].next() } else { 0 });
            let (mut parts, mut ids, mut us, mut adjust, mut said): (Vec<Part>, Vec<u32>, Vec<f32>, Vec<usize>, Vec<_>) = Default::default();
            for (j, w) in work.iter_mut().enumerate() {
                self.select(who[j]);
                let (at, pos) = (ids.len(), self.tokens.len());
                let share = WIDEST / n_chats + ((j + turn) % n_chats < WIDEST % n_chats) as usize;
                let (text, guess, sketched) = self.guesses(w, share.min(room_to_step(pos)).min(w.left), way == 1);
                ids.extend(std::iter::once(w.input).chain(guess.iter().copied()));
                let n = ids.len() - at;
                us.extend((0..n).map(|t| uniform(w.sp.seed, pos + t)));
                self.lists(w, &ids[at..], at, &mut adjust);
                parts.push(Part { slot: who[j], at, pos, n });
                said.push((text, guess, sketched));
            }
            self.pass_all(&parts, &ids);
            let mut j = 0;
            while j < n_chats { // chats with the same settings share the launches
                let (sp, a) = (work[j].sp, parts[j].at);
                while j < n_chats && same_draw(&work[j].sp, &sp) { j += 1; }
                let b = parts.get(j).map_or(ids.len(), |p| p.at);
                self.draw(a, b - a, &sp, &us[a..b], if adjust.is_empty() { &[] } else { &adjust[a..b] });
            }
            self.main.hand_over(self.ev[3]);
            // what came of it
            let mut news = 0;
            for (j, pen) in pens.iter_mut().enumerate() {
                self.select(who[j]);
                let (w, part, (text, guess, sketched)) = (&mut work[j], &parts[j], &said[j]);
                self.wrote(part.pos, part.n);
                news += self.take(w, guess, sketched, part.at, part.pos, &us, text, pen.rules.as_deref_mut(), pen.f, ids.len() - 1);
                w.over |= self.tokens.len() + WIDEST >= self.ctx;
                pen.over = w.over;
                over |= w.over;
            }
            self.stats.passes += 1;
            if turn > 0 && drafts { self.pays[n_chats].learn(way, news, (began.elapsed().as_secs_f32() * 1000.0).min(400.0)); }
            turn += 1;
        }
        self.main.sync();
        for (&i, w) in who.iter().zip(work) { self.chats[i].answer = Some(w); }
    }
    /// Takes what the model drew after the guesses of the present chat, whose rows begin at `at`; `last` is the last one of the pass. How many tokens there are now.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn take(&mut self, w: &mut Writing, guess: &[u32], sketched: &[(u32, f32)], at: usize, pos: usize, us: &[f32], text: &[u32], mut rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool, last: usize) -> usize {
        let (mut used, mut news) = (0, vec![]);
        loop {
            let t = used;
            let drawn = self.drawn(at + t);
            let tok = match drawn { Some(x) if rules.as_mut().is_none_or(|r| r.allows(x)) => x, _ => {
                let mut l = self.row(at + t);
                if let Some(r) = &mut rules { r.mask(&mut l); }
                pick(&l, &w.sp, if drawn.is_some() { uniform(w.sp.seed ^ 0xA5A5_5A5A_C3C3_3C3C, pos + t) } else { us[at + t] })
            } };
            if let Some(r) = &mut rules { r.take(tok); }
            if let Some(r) = &mut w.repeats { r.push(tok); }
            self.tokens.push(w.input);
            (used, w.left, w.input) = (used + 1, w.left - 1, tok);
            self.look.push(tok);
            news.push(tok);
            let right = guess.get(t) == Some(&tok);
            if !f(tok) || w.left == 0 { w.over = true; }
            if w.over && right { self.tokens.push(tok); } // already processed
            if w.over || !right { break; }
        }
        self.drawn(last); // the whole pass must be over before its buffers are used again
        self.last = Some((self.runs, at + self.tokens.len() - pos - 1));
        let trust = w.trust.as_deref_mut().unwrap_or(&mut self.trust);
        for (i, g) in sketched.iter().enumerate().take(used) { let r = &mut trust[i][draft::bin(g.1)]; *r += 0.03 * ((news[i] == g.0) as u32 as f32 - *r); }
        self.look.learn(text, &news);
        self.stats.guesses += guess.len() as u64;
        self.stats.right += used as u64 - 1;
        (w.told.passes, w.told.guesses, w.told.right) = (w.told.passes + 1, w.told.guesses + guess.len() as u64, w.told.right + used as u64 - 1);
        used
    }
    /// What the penalties change, for each row as if the guesses before it were right; if one is not, nothing after it counts.
    pub(super) fn lists(&mut self, w: &mut Writing, ids: &[u32], at: usize, adjust: &mut Vec<usize>) {
        let Some(r) = &mut w.repeats else { if !adjust.is_empty() { adjust.resize(at + ids.len(), 0); } return };
        if self.h_adjust.is_null() { self.h_adjust = hip::host_alloc(WIDEST * PENALIZED * 8, true) as _; }
        adjust.resize(at, 0);
        for t in 0..ids.len() {
            if t > 0 { r.push(ids[t]); }
            adjust.push(r.list(unsafe { std::slice::from_raw_parts_mut(self.h_adjust.add((at + t) * PENALIZED), PENALIZED) }));
        }
        for _ in 1..ids.len() { r.pop(); }
    }

    // ------------------------------------------------------------ the pass
    /// Queues a pass over the tokens of several chats, up to the scores.
    fn pass_all(&mut self, parts: &[Part], ids: &[u32]) {
        let at = unsafe { self.h_ids.add(self.ctx) };
        for (i, &id) in ids.iter().enumerate() { unsafe { *at.add(i) = word(id) }; }
        self.graph(p(at), 0, ids.len(), false, false, Some(parts));
        self.head(self.sc.x, ids.len());
        self.step = self.step.wrapping_add(1).max(1);
    }
    /// Attention of a layer in such a pass: all chats in one launch, each with its own keys, position and units.
    pub(super) fn look_all(&self, layer: usize, n: usize, spans: &[(usize, usize, usize, usize)], sums: Ptr) {
        let (f, k) = (far(layer), &self.k);
        let (d, kind) = (if f { FAR } else { NEAR }, f as usize);
        let [prep, look, join] = if f { self.far_all } else { [k.c_prep_near, k.c_near, k.c_join_near] };
        let (a, all) = Spans::new(self.keys(layer, 0, 0, n), spans, f, KV[kind], &|slot| { let (k, v) = self.place(layer, slot); (k, v, 0) });
        self.main.launch(prep, ((qkv(f) / d) as u32, n as u32), d as u32, &a);
        self.main.launch(look, (all, 1), GROUP[kind].1, &a);
        let g = (HEADS as u32, n as u32);
        if sums != 0 { self.main.launch(if f { self.far_sums[1] } else { k.c_join_near_s }, g, d as u32, &Summed { a, sums }); } else { self.main.launch(join, g, d as u32, &a); }
    }
    /// Does a token that shares its pass with other chats get the same bits as alone? Every chat repeats its last tokens.
    pub(super) fn compare_chats(&mut self) -> Result<String, String> {
        let who: Vec<usize> = (0..self.chats.len()).filter(|&i| self.chat(i).0.len() > 8 && self.chats[i].room > 0).collect();
        if who.len() < 2 { return Ok("no other chats".into()); }
        let each = (WIDEST / who.len()).min(7);
        let (mut want, mut parts, mut ids) = (vec![], vec![], vec![]);
        for &i in &who {
            self.select(i);
            let pos = self.tokens.len() - each;
            if room_to_step(pos) < each { return Ok("a chat is at a place where a pass has to end".into()); }
            let line = self.tokens[pos..].to_vec();
            self.tokens.truncate(pos);
            Engine::pass(self, &line, None, true);
            for t in 0..each { want.push(self.row(t)); }
            self.tokens.extend(&line);
            parts.push(Part { slot: i, at: ids.len(), pos, n: each });
            ids.extend(line);
        }
        self.pass_all(&parts, &ids);
        let bad = (0..ids.len()).filter(|&t| self.row(t).iter().zip(&want[t]).any(|(a, b)| a.to_bits() != b.to_bits())).count();
        self.main.sync();
        if bad == 0 { Ok(format!("{} chats in one pass: identical to the last bit", who.len())) } else { Err(format!("{bad} of {} tokens differ in a pass with other chats", ids.len())) }
    }
}
