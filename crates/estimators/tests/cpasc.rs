//! CP-ASC family correctness: pooled recovery across multiple treated units,
//! all three pooling modes, and conformal-inference behaviour (small p-value
//! under a real effect, large under the null, late-onset effects caught when
//! `block_len < t_post`).

use panelkit_estimators::Panel;
use panelkit_estimators::sc::cpasc::{CpascConfig, PoolMode, fit_at};
use panelkit_linalg::Mat;
use panelkit_linalg::rng::Xoshiro256pp;

/// Build a multi-treated panel: `n_treated` treated units (each an exact convex
/// combo of two donors in the pre-period) plus donors. A constant effect `tau`
/// turns on post-treatment for the treated units.
fn multi_treated_panel(n_treated: usize, tau: f64, seed: u64) -> (Panel, usize) {
    multi_treated_panel_onset(n_treated, tau, 0, seed)
}

/// As [`multi_treated_panel`] (T = 30, t0 = 22, so t_post = 8), but the effect
/// `tau` only switches on `onset` periods after `t0`. The random draws are the
/// same for every `tau`/`onset`, so `onset = 0` reproduces the panel above.
fn multi_treated_panel_onset(
    n_treated: usize,
    tau: f64,
    onset: usize,
    seed: u64,
) -> (Panel, usize) {
    let mut rng = Xoshiro256pp::seed_from_u64(seed);
    let n_donor = 8usize;
    let n = n_treated + n_donor;
    let t = 30usize;
    let t0 = 22usize;

    let mut y = Mat::zeros(n, t);
    // Donors are random walks (units n_treated..n).
    for u in n_treated..n {
        let mut level = rng.next_normal();
        for p in 0..t {
            level += 0.3 * rng.next_normal();
            y.set(u, p, 10.0 + level + 0.5 * (u as f64));
        }
    }
    // Treated units 0..n_treated: convex combo of the first two donors + noise.
    let d1 = n_treated;
    let d2 = n_treated + 1;
    let mut treated = Vec::new();
    for u in 0..n_treated {
        let a = 0.4 + 0.1 * (u as f64); // varied mixing per unit
        for p in 0..t {
            let base = a * y.get(d1, p) + (1.0 - a) * y.get(d2, p);
            let eff = if p >= t0 + onset { tau } else { 0.0 };
            y.set(u, p, base + eff + 0.05 * rng.next_normal());
        }
        treated.push(u);
    }
    (Panel::block(y, &treated, t0), t0)
}

#[test]
fn cpasc_mspe_recovers_pooled_effect() {
    let tau = 2.0;
    let (panel, t0) = multi_treated_panel(6, tau, 1);
    let cfg = CpascConfig {
        mode: PoolMode::Mspe,
        ..Default::default()
    };
    let fit = fit_at(&panel, t0, cfg);
    assert!(
        (fit.att - tau).abs() < 0.4,
        "CP-ASC att {} far from tau {}",
        fit.att,
        tau
    );
    // Weights sum to 1.
    let wsum: f64 = fit.units.iter().map(|u| u.weight).sum();
    assert!((wsum - 1.0).abs() < 1e-9);
    // Real effect → small conformal p-value.
    assert!(fit.p_value < 0.2, "expected small p, got {}", fit.p_value);
}

#[test]
fn cpasc_null_has_large_pvalue() {
    let (panel, t0) = multi_treated_panel(6, 0.0, 2);
    let cfg = CpascConfig::default();
    let fit = fit_at(&panel, t0, cfg);
    assert!(
        fit.att.abs() < 0.4,
        "null att should be ~0, got {}",
        fit.att
    );
    // No effect → conformal p-value not significant at the 5% level.
    assert!(
        fit.p_value > 0.05,
        "expected non-significant p under null, got {}",
        fit.p_value
    );
}

#[test]
fn stratified_and_cumulative_modes_run_and_pool() {
    let tau = 2.0;
    let (panel, t0) = multi_treated_panel(8, tau, 3);
    for mode in [PoolMode::Stratified { n_strata: 3 }, PoolMode::Cumulative] {
        let cfg = CpascConfig {
            mode,
            ..Default::default()
        };
        let fit = fit_at(&panel, t0, cfg);
        let wsum: f64 = fit.units.iter().map(|u| u.weight).sum();
        assert!((wsum - 1.0).abs() < 1e-9, "{:?} weights sum {}", mode, wsum);
        assert!(
            (fit.att - tau).abs() < 0.6,
            "{:?} att {} far from tau {}",
            mode,
            fit.att,
            tau
        );
    }
}

#[test]
fn conformal_pvalue_is_size_controlled_under_null() {
    // 200 seeded replications of the package's own multi-treated DGP with
    // tau = 0: P(p <= 0.10) must sit near/below the nominal 10% (the block
    // permutation has granularity 1/T = 1/30 here, so uniform-null mass at or
    // below 0.10 is exactly 3/30 = 0.10). The old pre/post-asymmetric residual
    // construction rejected at ~2x nominal on this DGP — precisely because the
    // per-unit fits are good here (in-hull treated units).
    let n_rep = 200usize;
    let mut reject = 0usize;
    for rep in 0..n_rep {
        let (panel, t0) = multi_treated_panel(4, 0.0, 1_000 + rep as u64);
        let fit = fit_at(&panel, t0, CpascConfig::default());
        if fit.p_value <= 0.10 {
            reject += 1;
        }
    }
    let rate = reject as f64 / n_rep as f64;
    // 0.16 = nominal 0.10 + ~3 MC standard errors at n=200.
    assert!(
        rate <= 0.16,
        "conformal test anti-conservative under the null: P(p<=0.1) = {rate}"
    );
}

#[test]
fn conformal_pvalue_keeps_power_under_real_effect() {
    // A valid permutation test pays for size with power: the null-imposed
    // refit absorbs part of a persistent effect into the weights, and circular
    // blocks overlapping the post window compete with it, so power rises
    // slowly in tau (measured on this DGP: ~0.57 at tau=2, ~0.92 at tau=6).
    // This is regression protection that a clear effect stays detectable —
    // the replications are seeded, so the rate is deterministic.
    let n_rep = 100usize;
    let mut detected = 0usize;
    for rep in 0..n_rep {
        let (panel, t0) = multi_treated_panel(4, 6.0, 9_000 + rep as u64);
        let fit = fit_at(&panel, t0, CpascConfig::default());
        if fit.p_value <= 0.10 {
            detected += 1;
        }
    }
    let rate = detected as f64 / n_rep as f64;
    assert!(
        rate >= 0.85,
        "conformal test lost its power under tau=6: detection rate {rate}"
    );
}

/// The pre-fix CP-ASC statistic: mean |residual| over the first `blk` post
/// periods `[t0, t0 + blk)`, ranked against every circular `blk`-block. Kept
/// here only to show the late-onset DGP below really exercises that bug.
fn first_block_pvalue(residual: &[f64], t0: usize, blk: usize) -> f64 {
    let t = residual.len();
    let block = |s: usize| (0..blk).map(|k| residual[(s + k) % t].abs()).sum::<f64>() / blk as f64;
    let observed = block(t0);
    (0..t).filter(|&s| block(s) >= observed).count() as f64 / t as f64
}

#[test]
fn late_onset_effect_is_detected_with_block_len_below_t_post() {
    // t_post = 8: no effect over the first 4 post periods, tau = 6 over the
    // last 4. With block_len < t_post the old test scored only [t0, t0 +
    // block_len), i.e. the untreated half, and the treated blocks it never
    // looked at sat in its reference set, so it detected none of these
    // (measured: 0/100 at both block lengths). The full-window statistic
    // must catch them. Measured on these seeds: 100/100 at block_len = 4
    // (max p = 2/30) and 90/100 at block_len = 2, where shifts by a multiple
    // of 2 share the peak block. Without the window-mean tie-break that case
    // detected 0/100.
    let n_rep = 100usize;
    for (blk, min_rate) in [(4usize, 0.95), (2, 0.80)] {
        let (mut detected, mut detected_first_block) = (0usize, 0usize);
        for rep in 0..n_rep {
            let (panel, t0) = multi_treated_panel_onset(4, 6.0, 4, 30_000 + rep as u64);
            let cfg = CpascConfig {
                block_len: Some(blk),
                ..Default::default()
            };
            let fit = fit_at(&panel, t0, cfg);
            if fit.p_value <= 0.10 {
                detected += 1;
            }
            if first_block_pvalue(&fit.null_residual, t0, blk) <= 0.10 {
                detected_first_block += 1;
            }
        }
        let rate = detected as f64 / n_rep as f64;
        let rate_first_block = detected_first_block as f64 / n_rep as f64;
        assert!(
            rate_first_block <= 0.05,
            "DGP no longer exercises the first-block bug (block_len={blk}): \
             old statistic detected {rate_first_block}"
        );
        assert!(
            rate >= min_rate,
            "late-onset effect missed with block_len={blk}: detection rate {rate}"
        );
    }
}

#[test]
fn block_len_below_t_post_keeps_pvalue_approximately_uniform_under_null() {
    // 400 seeded null replications per block length (t_post = 8, so 2 and 4
    // divide it and 3 and 5 exercise the end-anchored extra block). The
    // p-value lives on the lattice k/30, and α = 0.1, 0.2, 0.5 sit on it, so a
    // uniform null gives P(p <= α) = α exactly. Upper bounds: α + 3 MC
    // standard errors. The floor at α = 0.1 guards the other direction. Counting
    // exact block-max ties against the observed window (no tie-break) never
    // rejected at block_len = 2 (rate 0.000), a degenerate test.
    let n_rep = 400usize;
    let alphas = [0.10, 0.20, 0.50];
    for blk in [2usize, 3, 4, 5] {
        let mut hits = [0usize; 3];
        for rep in 0..n_rep {
            let (panel, t0) = multi_treated_panel(4, 0.0, 20_000 + rep as u64);
            let cfg = CpascConfig {
                block_len: Some(blk),
                ..Default::default()
            };
            let p = fit_at(&panel, t0, cfg).p_value;
            for (h, &a) in hits.iter_mut().zip(alphas.iter()) {
                if p <= a + 1e-12 {
                    *h += 1;
                }
            }
        }
        for (&h, &a) in hits.iter().zip(alphas.iter()) {
            let rate = h as f64 / n_rep as f64;
            let mc_se = (a * (1.0 - a) / n_rep as f64).sqrt();
            assert!(
                rate <= a + 3.0 * mc_se,
                "block_len={blk}: anti-conservative under the null, P(p<={a}) = {rate}"
            );
        }
        let rate_10 = hits[0] as f64 / n_rep as f64;
        assert!(
            rate_10 >= 0.04,
            "block_len={blk}: degenerate (never-rejecting) null distribution, P(p<=0.1) = {rate_10}"
        );
    }
}

#[test]
fn block_len_at_or_above_t_post_is_the_whole_window_test() {
    // One block covering the whole post window is CWZ's mean-|residual|
    // statistic, which is also what the default (`None`) has always computed,
    // so it must match the pre-fix statistic bit for bit. Values past t_post
    // clamp to it (they used to wrap the "post" block into the pre-period).
    let (panel, t0) = multi_treated_panel(4, 1.0, 77);
    let t_post = panel.n_periods() - t0;
    let p_of = |block_len: Option<usize>| {
        let cfg = CpascConfig {
            block_len,
            ..Default::default()
        };
        fit_at(&panel, t0, cfg)
    };
    let default = p_of(None);
    assert_eq!(
        default.p_value,
        first_block_pvalue(&default.null_residual, t0, t_post),
        "default p-value changed"
    );
    for b in [t_post, t_post + 1, panel.n_periods(), 1_000] {
        assert_eq!(
            p_of(Some(b)).p_value,
            default.p_value,
            "block_len={b} should equal the whole-window test"
        );
    }
}

/// A launch metric that is exactly zero before the test: every unit fits its
/// (all-zero) pre-period perfectly. The inverse-MSPE pooling weights used to
/// overflow to `inf / inf` and collapse to 0, reporting a pooled ATT of 0.
#[test]
fn mspe_pooling_survives_perfect_pre_fits() {
    let (n, t, t0, n_tr) = (12, 30, 24, 5);
    let mut y = Mat::zeros(n, t);
    let mut rng = Xoshiro256pp::seed_from_u64(4);
    for i in 0..n {
        for p in t0..t {
            let effect = if i < n_tr { 5.0 } else { 0.0 };
            y.set(i, p, 10.0 + effect + 0.3 * rng.next_normal());
        }
    }
    let treated: Vec<usize> = (0..n_tr).collect();
    let panel = Panel::block(y, &treated, t0);
    for mode in [PoolMode::Mspe, PoolMode::Stratified { n_strata: 2 }] {
        let cfg = CpascConfig {
            mode,
            ..CpascConfig::default()
        };
        let fit = fit_at(&panel, t0, cfg);
        let wsum: f64 = fit.units.iter().map(|u| u.weight).sum();
        assert!(
            (wsum - 1.0).abs() < 1e-12,
            "{mode:?}: weights sum to {wsum}"
        );
        assert!(
            (fit.att - 5.0).abs() < 1.0,
            "{mode:?}: pooled att {}",
            fit.att
        );
    }
}
