// Adaptive speculative decoding length and cross-slot budget allocation.
//
// Combines three primary-source mechanisms with zero HIP kernel changes:
// 1. Online logistic acceptance calibration (vLLM PR #52228):
//    logit(p_i) = w * logit(q_max_i) + b_i, updated strictly conditionally on
//    reaching position i (i <= accepted) via damped diagonal Newton/IRLS.
// 2. Steady-cost + concave MoE latency surface (vLLM cost_surface.py, Muse Pace,
//    buun-llama-cpp speculative-dflash-adaptive.h): fits a + b*(n-1) + c*sqrt(n-1)
//    and picks verify length k* maximizing the global Dinkelbach objective
//    (1 + sum_{j<k} S_j) - rho * T_pass(1 + k).
// 3. Causal draft-block length adaptation, upward saturation probing, and
//    pre-gate exponential backoff (buun-llama-cpp, SGLang #23705 / #23994).
// 4. Cross-slot global top-B survival allocation (vLLM Adaptive Verification).

pub const MAX_POS: usize = 16;
const EPS: f32 = 1e-4;
const LOGIT_CLAMP: f32 = 5.5;
const W_PRIOR: f32 = 0.70;
const DECAY: f32 = 0.995;
const REG: f32 = 0.005;
const HYSTERESIS: f32 = 1.005; // wider k must beat incumbent by >= 0.5%

#[inline]
pub fn logit(p: f32) -> f32 {
    let q = p.clamp(EPS, 1.0 - EPS);
    (q / (1.0 - q)).ln().clamp(-LOGIT_CLAMP, LOGIT_CLAMP)
}

#[inline]
pub fn sigmoid(z: f32) -> f32 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// Online-fitted logistic acceptance estimator (K + 1 parameters).
/// Shared slope `w` captures global drafter sharpness/overconfidence while
/// per-position intercepts `b[i]` capture suffix decay and draft difficulty.
#[derive(Clone, Debug)]
pub struct AcceptanceEstimator {
    pub w: f32,
    pub b: [f32; MAX_POS],
    hw: f32,
    hb: [f32; MAX_POS],
    pub obs: u64,
}

impl Default for AcceptanceEstimator {
    fn default() -> Self {
        Self::new()
    }
}

impl AcceptanceEstimator {
    pub fn new() -> Self {
        Self {
            w: W_PRIOR,
            b: std::array::from_fn(|i| -0.10 * i as f32),
            hw: 0.0,
            hb: [0.0; MAX_POS],
            obs: 0,
        }
    }

    #[inline]
    pub fn predict(&self, pos: usize, raw_prob: f32) -> f32 {
        let bi = if pos < MAX_POS { self.b[pos] } else { self.b[MAX_POS - 1] };
        sigmoid(self.w * logit(raw_prob) + bi)
    }

    /// Cumulative prefix survival probabilities: S_0 = p_0, S_i = S_{i-1} * p_i.
    pub fn survivals(&self, raw_probs: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(raw_probs.len());
        let mut s = 1.0f32;
        for (i, &q) in raw_probs.iter().enumerate() {
            s *= self.predict(i, q);
            out.push(s);
        }
        out
    }

    /// Updates strictly on positions actually reached during verification:
    /// positions `0..accepted` were accepted (`y = 1`); position `accepted`
    /// (if `< raw_probs.len()`) was rejected (`y = 0`). Unobserved tail
    /// positions (`i > accepted`) are never updated.
    pub fn observe(&mut self, raw_probs: &[f32], accepted: usize) {
        let limit = raw_probs.len().min(accepted.saturating_add(1)).min(MAX_POS);
        if limit == 0 {
            return;
        }
        for (i, &q) in raw_probs[..limit].iter().enumerate() {
            if !q.is_finite() {
                continue;
            }
            let y = if i < accepted { 1.0 } else { 0.0 };
            let x = logit(q);
            let p = self.predict(i, q);
            let err = y - p;
            let v = p * (1.0 - p);

            self.hw = DECAY * self.hw + v * x * x;
            self.hb[i] = DECAY * self.hb[i] + v;
            let dw = ((err * x - REG * (self.w - W_PRIOR)) / (self.hw + 25.0)).clamp(-0.08, 0.08);
            let db = ((err - REG * self.b[i]) / (self.hb[i] + 10.0)).clamp(-0.15, 0.15);
            self.w = (self.w + dw).clamp(0.35, 2.0);
            self.b[i] = (self.b[i] + db).clamp(-4.0, 4.0);
        }
        self.obs += 1;
    }

    pub fn summary(&self, k: usize) -> String {
        let k = k.min(MAX_POS);
        let bs: Vec<String> = self.b[..k].iter().map(|v| format!("{v:+.2}")).collect();
        format!("w={:.2} b=[{}] (n={})", self.w, bs.join(" "), self.obs)
    }
}

/// Online hardware timing surface for draft and target verification passes.
/// Uses a steady-cost min envelope for the first 3 samples of each shape to
/// ignore cold warmup spikes, then an outlier-clamped EMA with gentle
/// proportional rescaling so context growth shifts the entire curve together.
#[derive(Clone, Debug)]
pub struct CostModel {
    pub pass_ms: [f32; MAX_POS + 2],
    pub pass_seen: [u32; MAX_POS + 2],
    pub draft_ms: [f32; MAX_POS + 1],
    pub draft_seen: [u32; MAX_POS + 1],
    pub default_slope_ratio: f32,
}

impl CostModel {
    pub fn new(is_moe: bool) -> Self {
        Self {
            pass_ms: [0.0; MAX_POS + 2],
            pass_seen: [0; MAX_POS + 2],
            draft_ms: [0.0; MAX_POS + 1],
            draft_seen: [0; MAX_POS + 1],
            default_slope_ratio: if is_moe { 0.16 } else { 0.02 },
        }
    }

    pub fn observe_pass(&mut self, n: usize, ms: f32) {
        if n == 0 || n >= self.pass_ms.len() || !ms.is_finite() || ms <= 0.0 || ms > 500.0 {
            return;
        }
        let seen = self.pass_seen[n];
        let old = self.pass_ms[n];
        if seen < 3 {
            self.pass_ms[n] = if seen == 0 { ms } else { old.min(ms) };
            self.pass_seen[n] = seen + 1;
        } else {
            let new = old + 0.08 * (ms.min(old * 1.5) - old);
            self.pass_ms[n] = new;
            self.pass_seen[n] = seen.saturating_add(1);
            if old > 0.0 {
                let ratio = (new / old).clamp(0.95, 1.05);
                for j in 1..self.pass_ms.len() {
                    if j != n && self.pass_seen[j] > 0 {
                        self.pass_ms[j] *= ratio;
                    }
                }
            }
        }
    }

    pub fn observe_draft(&mut self, d: usize, ms: f32) {
        if d == 0 || d >= self.draft_ms.len() || !ms.is_finite() || ms <= 0.0 || ms > 500.0 {
            return;
        }
        let seen = self.draft_seen[d];
        let old = self.draft_ms[d];
        if seen < 3 {
            self.draft_ms[d] = if seen == 0 { ms } else { old.min(ms) };
            self.draft_seen[d] = seen + 1;
        } else {
            self.draft_ms[d] = old + 0.08 * (ms.min(old * 1.5) - old);
            self.draft_seen[d] = seen.saturating_add(1);
        }
    }

    /// Regularized concave fit `a + b*(n-1) + c*sqrt(n-1)` over observed shapes
    /// when >= 3 distinct widths exist (b, c >= 0), falling back to the
    /// regularized affine fit `a + b*(n-1)` otherwise.
    fn concave_pass_fit(&self) -> Option<(f32, f32, f32)> {
        let mut pts: Vec<(f64, f64, f64)> = Vec::new(); // (x = n-1, y = ms, w)
        for n in 1..self.pass_ms.len() {
            let s = self.pass_seen[n];
            if s > 0 {
                pts.push(((n - 1) as f64, self.pass_ms[n] as f64, (s.min(20) as f64).sqrt()));
            }
        }
        if pts.is_empty() {
            return None;
        }
        let r = self.default_slope_ratio as f64;
        if pts.len() == 1 {
            let (x, y, _) = pts[0];
            let t1 = (y / (1.0 + r * x)).max(1e-4);
            return Some((t1 as f32, (t1 * r) as f32, 0.0));
        }
        let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(x, y, w) in &pts {
            sw += w;
            sx += w * x;
            sy += w * y;
            sxx += w * x * x;
            sxy += w * x * y;
        }
        let mean_x = sx / sw;
        let mean_y = sy / sw;
        let t1_prior = (mean_y / (1.0 + r * mean_x)).max(1e-4);
        let b_prior_aff = t1_prior * r;
        let prior_w = 6.0;
        if pts.len() < 3 {
            let sxx_c = (sxx - sx * sx / sw).max(0.0);
            let sxy_c = sxy - sx * sy / sw;
            let b = ((sxy_c + prior_w * b_prior_aff) / (sxx_c + prior_w)).max(0.0);
            let a = (mean_y - b * mean_x).max(1e-4);
            return Some((a as f32, b as f32, 0.0));
        }
        // Centered 2x2 ridge regression on (x, s = sqrt(x)):
        // y - mean_y ~ b*(x - mean_x) + c*(s - mean_s), with prior split 60/40 toward concave for MoE.
        let (b_p, c_p) = if r >= 0.08 { (b_prior_aff * 0.6, b_prior_aff * 0.6) } else { (b_prior_aff, 0.0) };
        let mean_s = pts.iter().map(|&(x, _, w)| w * x.sqrt()).sum::<f64>() / sw;
        let (mut m00, mut m01, mut m11, mut rhs0, mut rhs1) = (prior_w, 0.0, prior_w, prior_w * b_p, prior_w * c_p);
        for &(x, y, w) in &pts {
            let dx = x - mean_x;
            let ds = x.sqrt() - mean_s;
            let dy = y - mean_y;
            m00 += w * dx * dx;
            m01 += w * dx * ds;
            m11 += w * ds * ds;
            rhs0 += w * dx * dy;
            rhs1 += w * ds * dy;
        }
        let solve_b = || ((rhs0 - prior_w * b_p + prior_w * b_prior_aff) / m00.max(1e-9)).max(0.0);
        let solve_c = || (rhs1 / m11.max(1e-9)).max(0.0);
        let det = m00 * m11 - m01 * m01;
        let (mut b, mut c) = if det.abs() > 1e-12 {
            ((m11 * rhs0 - m01 * rhs1) / det, (-m01 * rhs0 + m00 * rhs1) / det)
        } else {
            (solve_b(), 0.0)
        };
        if b < 0.0 && c < 0.0 {
            b = 0.0;
            c = 0.0;
        } else if b < 0.0 {
            b = 0.0;
            c = solve_c();
        } else if c < 0.0 {
            c = 0.0;
            b = solve_b();
        }
        let a = (mean_y - b * mean_x - c * mean_s).max(1e-4);
        Some((a as f32, b as f32, c as f32))
    }

    #[cfg(test)]
    fn linear_pass_fit(&self) -> Option<(f32, f32)> {
        let (a, b, _) = self.concave_pass_fit()?;
        Some((a, b))
    }

    pub fn est_pass_ms(&self, n: usize) -> f32 {
        let n = n.clamp(1, self.pass_ms.len() - 1);
        let Some((a, b, c)) = self.concave_pass_fit() else {
            return 1.0 + self.default_slope_ratio * (n - 1) as f32;
        };
        let x = (n - 1) as f32;
        (a + b * x + c * x.sqrt()).max(1e-4)
    }

    pub fn est_draft_ms(&self, d: usize) -> f32 {
        let d = d.min(self.draft_ms.len() - 1);
        if d == 0 {
            return 0.0;
        }
        if self.draft_seen[d] > 0 {
            return self.draft_ms[d];
        }
        let lo = (1..d).rev().find(|&j| self.draft_seen[j] > 0);
        let hi = (d + 1..self.draft_ms.len()).find(|&j| self.draft_seen[j] > 0);
        match (lo, hi) {
            (Some(a), Some(b)) => {
                let t = (d - a) as f32 / (b - a) as f32;
                self.draft_ms[a] + t * (self.draft_ms[b] - self.draft_ms[a])
            }
            (Some(a), None) => self.draft_ms[a],
            (None, Some(b)) => self.draft_ms[b],
            (None, None) => 0.25 * self.est_pass_ms(1),
        }
    }

    /// Selects verify depth `k` maximizing the global Dinkelbach surrogate:
    ///   (1 + sum_{j<k} survivals[j]) - rho * T_pass(1 + k)
    /// where `rho` is the running global throughput (tok/ms). Prefers smaller `k`
    /// unless a wider `k` beats the incumbent by >= 0.5% of its pass cost.
    pub fn best_verify_len(&self, survivals: &[f32], rho: f32, allow_zero: bool) -> (usize, f32) {
        let rho = if rho.is_finite() && rho > 0.0 { rho } else { 1.0 / self.est_pass_ms(1) };
        let start = if allow_zero { 0 } else { 1.min(survivals.len()) };
        let mut prefix_sum = 0.0f32;
        for &s in &survivals[..start] {
            prefix_sum += s;
        }
        let mut best_k = start;
        let mut best_gain = (1.0 + prefix_sum) - rho * self.est_pass_ms(1 + start);
        for (idx, &s) in survivals.iter().enumerate().skip(start) {
            let k = idx + 1;
            prefix_sum += s;
            let pass_ms = self.est_pass_ms(1 + k);
            let gain = (1.0 + prefix_sum) - rho * pass_ms;
            if gain > best_gain + (HYSTERESIS - 1.0) * rho * pass_ms {
                best_k = k;
                best_gain = gain;
            }
        }
        (best_k, best_gain)
    }
}

/// Unified per-engine Adaptive DFlash controller.
#[derive(Clone, Debug)]
pub struct Adaptive {
    pub est: AcceptanceEstimator,
    pub cost: CostModel,
    pub max_cap: usize,
    pub draft_cap: usize,
    ema_k: f32,
    low_streak: u32,
    passes_since_probe: u32,
    empty_streak: u32,
    skip_left: u32,
    last_draft_n: usize,
    last_draft_ms: f32,
    last_verify_k: usize,
    last_tail_s: f32,
    rho: f32,
    rho_obs: u32,
}

impl Adaptive {
    pub fn new(max_cap: usize, is_moe: bool) -> Self {
        let max_cap = max_cap.clamp(1, MAX_POS);
        Self {
            est: AcceptanceEstimator::new(),
            cost: CostModel::new(is_moe),
            max_cap,
            draft_cap: max_cap,
            ema_k: max_cap as f32,
            low_streak: 0,
            passes_since_probe: 0,
            empty_streak: 0,
            skip_left: 0,
            last_draft_n: max_cap,
            last_draft_ms: 0.0,
            last_verify_k: max_cap,
            last_tail_s: 0.0,
            rho: 0.0,
            rho_obs: 0,
        }
    }

    #[inline]
    pub fn rho(&self) -> f32 {
        if self.rho_obs >= 4 && self.rho > 0.0 {
            self.rho
        } else {
            1.0 / self.cost.est_pass_ms(1)
        }
    }

    /// Pre-gate backoff: after >= 3 consecutive empty (`k* == 0`) decisions,
    /// skip calling the drafter for 1, 2, 4 cycles (always re-probing after <= 4).
    pub fn should_skip_draft(&mut self) -> bool {
        if self.skip_left > 0 {
            self.skip_left -= 1;
            return true;
        }
        false
    }

    /// Returns how many tokens the drafter should propose on this pass.
    /// Non-causal block drafters always draft at full ceiling and rely on
    /// adaptive verification truncation; causal drafters dynamically shrink
    /// and periodically probe back up to ceiling.
    pub fn draft_len(&mut self, ceiling: usize, is_causal: bool) -> usize {
        if ceiling == 0 {
            return 0;
        }
        if !is_causal || ceiling <= 2 {
            return ceiling;
        }
        if self.draft_cap == 0 || self.draft_cap > ceiling {
            self.draft_cap = ceiling;
        }
        if self.draft_cap < ceiling && self.passes_since_probe >= 16 {
            self.draft_cap = (self.draft_cap + 2).min(ceiling);
            self.passes_since_probe = 0;
        }
        self.draft_cap.clamp(3.min(ceiling), ceiling)
    }

    /// Chooses how many proposed tokens to submit to target verification.
    /// `T_draft` is already paid when this runs, so `k = 0` is only chosen if
    /// position 0 cannot repay `T_pass(2) - T_pass(1)` (never a sunk-cost comparison
    /// against `1 / T_pass(1)`).
    pub fn select_verify(&mut self, raw_probs: &[f32], draft_n: usize, draft_ms: f32, allow_zero: bool) -> usize {
        self.cost.observe_draft(draft_n, draft_ms);
        let survivals = self.est.survivals(raw_probs);
        let (k_star, _) = self.cost.best_verify_len(&survivals, self.rho(), allow_zero);
        self.last_draft_n = draft_n;
        self.last_draft_ms = if draft_ms.is_finite() && draft_ms > 0.0 && draft_ms < 500.0 { draft_ms } else { 0.0 };
        self.last_verify_k = k_star;
        self.last_tail_s = survivals.last().copied().unwrap_or(0.0);
        k_star
    }

    /// Records the outcome of a verified draft pass and updates calibration,
    /// global throughput `rho`, backoff state, and causal `draft_cap`.
    pub fn observe_verify(&mut self, raw_probs: &[f32], used: usize, pass_ms: f32, is_causal: bool, ceiling: usize) {
        let n = 1 + raw_probs.len();
        let accepted = used.saturating_sub(1);
        self.cost.observe_pass(n, pass_ms);
        self.est.observe(raw_probs, accepted);
        let total_ms = self.last_draft_ms + pass_ms;
        self.last_draft_ms = 0.0;
        if used > 0 && total_ms.is_finite() && total_ms > 0.0 && total_ms < 500.0 {
            let sample = used as f32 / total_ms;
            if self.rho_obs == 0 {
                self.rho = sample;
            } else {
                self.rho += 0.05 * (sample.clamp(self.rho * 0.5, self.rho * 2.0) - self.rho);
            }
            self.rho_obs = self.rho_obs.saturating_add(1);
        }

        if raw_probs.is_empty() {
            self.empty_streak = self.empty_streak.saturating_add(1).min(5);
            if self.empty_streak >= 3 {
                self.skip_left = (1u32 << (self.empty_streak - 3)).min(4);
            }
        } else if accepted > 0 {
            self.empty_streak = 0;
            self.skip_left = 0;
        }

        if is_causal && ceiling > 2 {
            self.ema_k = self.ema_k * 0.85 + self.last_verify_k as f32 * 0.15;
            if self.last_draft_n == self.draft_cap
                && (accepted == self.last_draft_n
                    || self.last_verify_k == self.last_draft_n
                    || self.last_tail_s >= 0.45)
            {
                self.draft_cap = ceiling;
                self.low_streak = 0;
                self.passes_since_probe = 0;
            } else if self.last_verify_k < self.draft_cap {
                self.low_streak += 1;
                self.passes_since_probe += 1;
                if self.low_streak >= 8 {
                    let target = (self.ema_k.ceil() as usize + 1).clamp(3.min(ceiling), ceiling);
                    if target < self.draft_cap {
                        self.draft_cap = target;
                        self.low_streak = 0;
                    }
                }
            } else {
                self.low_streak = 0;
                self.passes_since_probe += 1;
            }
        }
    }

    /// Resets per-sequence control state while keeping learned hardware timing
    /// and logistic calibration across turns.
    pub fn reset_sequence(&mut self) {
        self.draft_cap = self.max_cap;
        self.ema_k = self.max_cap as f32;
        self.low_streak = 0;
        self.passes_since_probe = 0;
        self.empty_streak = 0;
        self.skip_left = 0;
    }

    pub fn summary(&self, k: usize) -> String {
        let k = k.min(MAX_POS);
        let pass: Vec<String> = (1..=k + 1)
            .map(|n| format!("{:.2}", self.cost.est_pass_ms(n)))
            .collect();
        let draft: Vec<String> = (1..=k)
            .map(|d| format!("{:.2}", self.cost.est_draft_ms(d)))
            .collect();
        format!(
            "{} rho={:.3} cap={}/{} pass=[{}] draft=[{}]",
            self.est.summary(k),
            self.rho(),
            self.draft_cap,
            self.max_cap,
            pass.join(" "),
            draft.join(" "),
        )
    }
}

/// Global top-B cross-slot verification budget allocation (vLLM AV).
/// Assigns up to `spare_budget` extra draft rows across active chats in
/// descending order of cumulative survival probability `survivals[chat][pos]`.
pub fn allocate_slots(survivals: &[Vec<f32>], spare_budget: usize, max_per_chat: &[usize], min_survival: f32) -> Vec<usize> {
    let mut take = vec![0usize; survivals.len()];
    for _ in 0..spare_budget {
        let mut best: Option<(usize, f32)> = None;
        for (j, s) in survivals.iter().enumerate() {
            let cap = max_per_chat.get(j).copied().unwrap_or(s.len()).min(s.len());
            if take[j] < cap {
                let p = s[take[j]];
                if p >= min_survival && best.is_none_or(|b| p > b.1) {
                    best = Some((j, p));
                }
            }
        }
        let Some((j, _)) = best else { break };
        take[j] += 1;
    }
    take
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logistic_calibrates_sharp_and_overconfident_drafter() {
        let mut good = AcceptanceEstimator::new();
        let mut over = AcceptanceEstimator::new();
        let raw = [0.95f32; 4];
        for step in 0..600 {
            good.observe(&raw, if step % 10 == 0 { 0 } else { 4 });
            over.observe(&raw, if step % 10 < 3 { 4 } else { 0 });
        }
        let p_good = good.predict(0, 0.95);
        let p_over = over.predict(0, 0.95);
        assert!(p_good > 0.78, "well-calibrated drafter should stay high: {p_good}");
        assert!(p_over < 0.45, "overconfident drafter should be calibrated down: {p_over}");
    }

    #[test]
    fn logistic_learns_position_decay() {
        let mut est = AcceptanceEstimator::new();
        let raw = [0.85f32; 5];
        for step in 0..600 {
            let acc = if step % 2 == 0 { 2 } else { 3 };
            est.observe(&raw, acc);
        }
        let p0 = est.predict(0, 0.85);
        let p1 = est.predict(1, 0.85);
        let p3 = est.predict(3, 0.85);
        assert!(p0 > 0.8 && p1 > 0.8, "early positions should be high: {p0}, {p1}");
        assert!(p3 < 0.25, "position 3 should drop after repeated rejections: {p3}");
    }

    #[test]
    fn observe_leaves_unobserved_tail_untouched() {
        let mut est = AcceptanceEstimator::new();
        let b_before = est.b;
        let hb_before = est.hb;
        // Rejected at index 0 -> indices 1..5 are unobserved.
        est.observe(&[0.9, 0.9, 0.9, 0.9, 0.9], 0);
        assert_ne!(est.b[0], b_before[0]);
        assert_ne!(est.hb[0], hb_before[0]);
        for i in 1..5 {
            assert_eq!(est.b[i], b_before[i]);
            assert_eq!(est.hb[i], hb_before[i]);
        }
    }

    #[test]
    fn cost_model_monotonic_outlier_clamp_and_scaling() {
        let mut c = CostModel::new(true);
        // Warmup spike should be discarded by min envelope during first 3 samples.
        c.observe_pass(1, 30.0);
        c.observe_pass(1, 6.0);
        c.observe_pass(1, 5.0);
        assert!((c.pass_ms[1] - 5.0).abs() < 1e-4);
        // Seed width 6 with a lower noisy measurement; estimate must stay non-decreasing.
        c.observe_pass(6, 4.5);
        c.observe_pass(6, 4.5);
        let mut prev = c.est_pass_ms(1);
        for n in 2..=6 {
            let cur = c.est_pass_ms(n);
            assert!(cur >= prev, "non-monotonic at n={n}: {cur} < {prev}");
            prev = cur;
        }
        // EMA outlier clamp: huge 400 ms spike is clamped to 1.5 * old.
        let before = c.pass_ms[1];
        c.observe_pass(1, 400.0);
        let want = before + 0.08 * (before * 1.5 - before);
        assert!((c.pass_ms[1] - want).abs() < 1e-3);
        // Other observed shape should be proportionally scaled up slightly.
        assert!(c.pass_ms[6] > 4.5);
    }

    #[test]
    fn best_verify_len_prefers_short_on_steep_moe_and_full_on_flat_dense() {
        let mut moe = CostModel::new(true);
        let mut dense = CostModel::new(false);
        for k in 1..=6 {
            moe.observe_pass(k, 4.0 + 1.4 * (k - 1) as f32);
            moe.observe_pass(k, 4.0 + 1.4 * (k - 1) as f32);
            dense.observe_pass(k, 4.0 + 0.08 * (k - 1) as f32);
            dense.observe_pass(k, 4.0 + 0.08 * (k - 1) as f32);
        }
        moe.observe_draft(5, 1.5);
        dense.observe_draft(5, 1.5);
        let surv = [0.9, 0.72, 0.36, 0.14, 0.05];
        let (k_moe, _) = moe.best_verify_len(&surv, 0.30, true);
        let (k_dense, _) = dense.best_verify_len(&surv, 0.25, true);
        assert!(k_moe <= 2, "steep MoE should truncate low-survival tail: got {k_moe}");
        assert!(k_dense >= 4, "flat dense should keep extra tail tokens: got {k_dense}");
    }

    #[test]
    fn dinkelbach_tightens_cutoff_at_higher_global_throughput() {
        let mut moe = CostModel::new(true);
        for k in 1..=6 {
            let ms = 5.5 + 1.4 * (k - 1) as f32;
            moe.observe_pass(k, ms);
            moe.observe_pass(k, ms);
        }
        // Tail token has survival 0.30; marginal cost is 1.4 ms.
        // At rho = 0.18 tok/ms, threshold = 0.252 -> keep.
        // At rho = 0.26 tok/ms, threshold = 0.364 -> drop.
        let surv = [0.92, 0.75, 0.55, 0.30, 0.10];
        let (k_low, _) = moe.best_verify_len(&surv, 0.18, true);
        let (k_high, _) = moe.best_verify_len(&surv, 0.26, true);
        assert!(k_high < k_low, "higher rho should tighten verify depth: low={k_low} high={k_high}");
    }

    #[test]
    fn concave_fit_captures_sublinear_moe_curve() {
        let mut c = CostModel::new(true);
        for n in 1..=6 {
            let y = 5.0 + 0.6 * (n - 1) as f32 + 1.5 * ((n - 1) as f32).sqrt();
            for _ in 0..5 {
                c.observe_pass(n, y);
            }
        }
        let (_, _, cv) = c.concave_pass_fit().unwrap();
        assert!(cv > 0.2, "concave term should be positive on sublinear curve: {cv}");
        for n in 2..=6 {
            assert!(c.est_pass_ms(n) >= c.est_pass_ms(n - 1));
        }
    }

    #[test]
    fn causal_draft_cap_shrinks_saturates_and_probes() {
        let mut a = Adaptive::new(5, true);
        assert_eq!(a.draft_len(5, false), 5);
        assert_eq!(a.draft_len(5, true), 5);
        // Repeatedly selecting k=1 shrinks causal draft_cap to floor >= 3 after >= 8 passes.
        for _ in 0..10 {
            let d = a.draft_len(5, true);
            a.last_draft_n = d;
            a.last_verify_k = 1;
            a.last_tail_s = 0.05;
            a.observe_verify(&[0.5, 0.1, 0.1, 0.1, 0.1][..d], 1, 5.0, true, 5);
        }
        let shrunk = a.draft_cap;
        assert!((3..5).contains(&shrunk), "causal draft_cap should shrink into 3..5: {shrunk}");

        // Non-causal stays at full ceiling regardless.
        assert_eq!(a.draft_len(5, false), 5);

        // Saturation immediately restores ceiling.
        a.last_draft_n = shrunk;
        a.last_verify_k = shrunk;
        a.last_tail_s = 0.2;
        a.observe_verify(&vec![0.99; shrunk], shrunk + 1, 5.0, true, 5);
        assert_eq!(a.draft_cap, 5);

        // Shrink again and verify periodic upward probe after 16 passes.
        for _ in 0..10 {
            let d = a.draft_len(5, true);
            a.last_draft_n = d;
            a.last_verify_k = 1;
            a.last_tail_s = 0.05;
            a.observe_verify(&[0.5, 0.1, 0.1, 0.1, 0.1][..d], 1, 5.0, true, 5);
        }
        let shrunk2 = a.draft_cap;
        assert!(shrunk2 < 5);
        for _ in 0..16 {
            a.last_draft_n = shrunk2;
            a.last_verify_k = shrunk2.saturating_sub(1);
            a.last_tail_s = 0.1;
            a.observe_verify(&vec![0.5; shrunk2], 2, 5.0, true, 5);
        }
        assert!(a.draft_len(5, true) > shrunk2, "should probe upward after 16 passes");
    }

    #[test]
    fn pregate_backoff_waits_for_three_empties_and_resets() {
        let mut a = Adaptive::new(5, true);
        let expect = [0u32, 0, 1, 2, 4, 4];
        for &want in &expect {
            a.observe_verify(&[], 1, 5.0, true, 5);
            assert_eq!(a.skip_left, want);
            let mut skipped = 0;
            while a.should_skip_draft() {
                skipped += 1;
            }
            assert_eq!(skipped, want);
        }
        // Any accepted token resets backoff immediately.
        a.observe_verify(&[0.8], 2, 5.0, true, 5);
        assert_eq!(a.skip_left, 0);
        assert_eq!(a.empty_streak, 0);
        assert!(!a.should_skip_draft());
    }

    #[test]
    fn slope_prior_prevents_collapse_on_noisy_flat_samples() {
        let mut c = CostModel::new(true);
        c.observe_pass(1, 10.0);
        c.observe_pass(1, 10.0);
        c.observe_pass(6, 9.8);
        c.observe_pass(6, 9.8);
        let (_, b) = c.linear_pass_fit().unwrap();
        assert!(b > 0.2, "Bayesian slope prior should keep b > 0.2 on flat early noise: {b}");
    }

    #[test]
    fn select_verify_avoids_sunk_cost_zero_when_pos0_repays_marginal_cost() {
        let mut a = Adaptive::new(5, true);
        for k in 1..=6 {
            a.cost.observe_pass(k, 8.0 + 1.2 * (k - 1) as f32);
            a.cost.observe_pass(k, 8.0 + 1.2 * (k - 1) as f32);
        }
        // Even with expensive draft (3 ms), once drafted, p0=0.25 repays marginal 1.2 ms over k=0.
        let k = a.select_verify(&[0.25, 0.05, 0.02, 0.01, 0.01], 5, 3.0, true);
        assert!(k >= 1, "should verify pos 0 instead of throwing away already-paid draft: got {k}");
    }

    #[test]
    fn allocate_slots_prioritizes_higher_survival() {
        let surv = vec![
            vec![0.95, 0.90, 0.85, 0.55],
            vec![0.60, 0.20, 0.05],
            vec![0.30, 0.10],
        ];
        let take = allocate_slots(&surv, 4, &[4, 3, 2], 0.5);
        assert_eq!(take, vec![3, 1, 0]);
        let take_capped = allocate_slots(&surv, 4, &[2, 3, 2], 0.5);
        assert_eq!(take_capped, vec![2, 1, 0]);
    }
}
