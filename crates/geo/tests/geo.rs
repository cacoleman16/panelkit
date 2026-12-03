//! Tests for the geo design engine: power monotonicity, MDE sanity, diagnostics,
//! and market selection.

use panelkit_geo::power::{power_curve, power_curve_ensemble};
use panelkit_geo::selection::{SelectConfig, select_markets};
use panelkit_geo::types::{BASE_METHODS, FitOptions, Method};
use panelkit_geo::{Diagnostics, diagnostics};
use panelkit_linalg::Mat;
use panelkit_linalg::opt::simplex::WeightBounds;
use panelkit_linalg::rng::Xoshiro256pp;

/// A clean factor-model geo panel: N markets, T periods, no real treatment.
/// Market 0 is a tight convex mix of two donors (so SC fits it well).
fn geo_panel(n: usize, t: usize, seed: u64) -> Mat {
    let mut rng = Xoshiro256pp::seed_from_u64(seed);
    let mut y = Mat::zeros(n, t);
    for u in 1..n {
        let mut level = 5.0 + rng.next_normal();
        for p in 0..t {
            level += 0.2 * rng.next_normal();
            y.set(u, p, 50.0 + 10.0 * level + 3.0 * (u as f64));
        }
    }
    for p in 0..t {
        let base = 0.5 * y.get(1, p) + 0.5 * y.get(2, p);
        y.set(0, p, base + 0.5 * rng.next_normal());
    }
    y
}

#[test]
fn power_increases_with_lift_and_mde_is_sane() {
    let y = geo_panel(15, 60, 1);
    let lifts = vec![0.0, 0.02, 0.05, 0.10, 0.20];
    let pr = power_curve(
        &y,
        &[0],
        10,
        &lifts,
        Method::Sc,
        0.10,
        0.8,
        20,
        None,
        FitOptions::default(),
    );

    // Power is (weakly) increasing in lift.
    for w in pr.points.windows(2) {
        assert!(
            w[1].power >= w[0].power - 0.2,
            "power should rise with lift: {:?}",
            pr.points
        );
    }
    // Null power (lift 0) is near the nominal alpha-ish level, not huge.
    assert!(
        pr.points[0].power <= 0.4,
        "null power too high: {}",
        pr.points[0].power
    );
    // Big lift is detected often.
    assert!(
        pr.points.last().unwrap().power >= 0.6,
        "20% lift should be detectable"
    );
    // MDE, if found, is within the grid range.
    if let Some(m) = pr.mde_pct {
        assert!(m > 0.0 && m <= 0.20 + 1e-9);
        assert!(pr.mde_abs_per_period.unwrap() > 0.0);
        assert!(pr.mde_cumulative.unwrap() > 0.0);
    }
}

#[test]
fn lookback_limits_to_recent_windows() {
    let y = geo_panel(15, 60, 1);
    let lifts = vec![0.0, 0.05];
    let all = power_curve(
        &y,
        &[0],
        10,
        &lifts,
        Method::Sc,
        0.10,
        0.8,
        20,
        None,
        FitOptions::default(),
    );
    let recent = power_curve(
        &y,
        &[0],
        10,
        &lifts,
        Method::Sc,
        0.10,
        0.8,
        20,
        Some(8),
        FitOptions::default(),
    );
    assert_eq!(recent.n_windows, 8, "lookback should cap to 8 windows");
    assert!(
        all.n_windows > recent.n_windows,
        "all-windows count should exceed lookback"
    );
}

#[test]
fn estimated_lift_tracks_true_lift() {
    let y = geo_panel(15, 60, 2);
    let lifts = vec![0.0, 0.10];
    let pr = power_curve(
        &y,
        &[0],
        10,
        &lifts,
        Method::Sc,
        0.10,
        0.8,
        20,
        None,
        FitOptions::default(),
    );
    // At a 10% injected lift, the mean estimated lift should be in the ballpark.
    let p10 = pr.points.last().unwrap();
    assert!(
        (p10.est_pct_mean - 0.10).abs() < 0.05,
        "estimated lift {} far from 10%",
        p10.est_pct_mean
    );
}

#[test]
fn diagnostics_reasonable_on_clean_panel() {
    let y = geo_panel(15, 60, 3);
    let d: Diagnostics = diagnostics(&y, &[0], 10);
    assert!(d.holdout_pct > 0.0 && d.holdout_pct < 1.0);
    assert!(d.confidence >= 0.0 && d.confidence <= 100.0);
    assert!(d.stability_score >= 0.0 && d.stability_score <= 1.0);
    // Market 0 is an exact donor mix → SC should beat naive DiD.
    assert!(d.improvement_vs_naive >= 0.0);
}

#[test]
fn all_three_methods_run() {
    let y = geo_panel(15, 60, 4);
    let lifts = vec![0.0, 0.10];
    for m in [Method::Sc, Method::Asc, Method::Sdid] {
        let pr = power_curve(
            &y,
            &[0],
            10,
            &lifts,
            m,
            0.10,
            0.8,
            20,
            None,
            FitOptions::default(),
        );
        assert_eq!(pr.method, m);
        assert_eq!(pr.points.len(), 2);
    }
}

#[test]
fn market_selection_ranks_candidates() {
    let y = geo_panel(12, 60, 5);
    let cfg = SelectConfig {
        eligible: (0..12).collect(),
        include: vec![],
        max_treated: 3,
        test_len: 10,
        target_lift: 0.10,
        method: Method::Sc,
        alpha: 0.10,
        target_power: 0.8,
        min_pre: 20,
        n_candidates: 20,
        seed: 7,
        exact_size: None,
        lookback: None,
        opts: FitOptions::default(),
    };
    let ranked = select_markets(&y, &cfg);
    assert!(!ranked.is_empty());
    // Sorted descending by score.
    for w in ranked.windows(2) {
        assert!(w[0].score >= w[1].score - 1e-12);
    }
    // exact_size: every candidate has exactly that many markets.
    let cfg2 = SelectConfig {
        exact_size: Some(2),
        ..cfg.clone()
    };
    let ranked2 = select_markets(&y, &cfg2);
    assert!(ranked2.iter().all(|c| c.treated.len() == 2));
    // include: market 5 is forced into every candidate set.
    let cfg3 = SelectConfig {
        include: vec![5],
        ..cfg.clone()
    };
    let ranked3 = select_markets(&y, &cfg3);
    assert!(!ranked3.is_empty());
    assert!(ranked3.iter().all(|c| c.treated.contains(&5)));
    assert!(ranked3.iter().all(|c| c.treated.len() <= 3));
    // Every candidate has a valid holdout and confidence.
    for c in &ranked {
        assert!(c.holdout_pct > 0.0 && c.holdout_pct < 1.0);
        assert!(c.confidence >= 0.0 && c.confidence <= 100.0);
    }
}

#[test]
fn every_base_method_produces_a_sane_power_curve() {
    let y = geo_panel(15, 60, 9);
    let lifts = vec![0.0, 0.05, 0.20];
    for m in BASE_METHODS {
        let pr = power_curve(
            &y,
            &[0],
            10,
            &lifts,
            m,
            0.10,
            0.8,
            20,
            None,
            FitOptions::default(),
        );
        assert_eq!(pr.method.name(), m.name());
        assert!(
            pr.points[0].power <= pr.points[2].power + 1e-12,
            "{}: power should not fall as lift grows",
            m.name()
        );
        assert!(pr.se_null.is_finite() && pr.se_null >= 0.0);
    }
}

#[test]
fn ensemble_accepts_any_member_set_and_reports_matching_weights() {
    let y = geo_panel(15, 60, 10);
    let lifts = vec![0.0, 0.05, 0.20];
    for members in [
        &[Method::Sc, Method::Asc, Method::Sdid][..],
        &[Method::Sc, Method::Asc, Method::Sdid, Method::Fp][..],
        &BASE_METHODS[..],
        &[Method::Fp][..],
    ] {
        let (pr, w) = power_curve_ensemble(
            &y,
            &[0],
            10,
            &lifts,
            0.10,
            0.8,
            20,
            None,
            members,
            None,
            FitOptions::default(),
        );
        assert_eq!(pr.method.name(), "ENSEMBLE");
        assert_eq!(w.len(), members.len(), "one weight per member");
        let sum: f64 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12 && w.iter().all(|&x| x >= 0.0));
    }
    // A single-member ensemble must reproduce that member exactly.
    let (ens, _) = power_curve_ensemble(
        &y,
        &[0],
        10,
        &lifts,
        0.10,
        0.8,
        20,
        None,
        &[Method::Sdid],
        None,
        FitOptions::default(),
    );
    let solo = power_curve(
        &y,
        &[0],
        10,
        &lifts,
        Method::Sdid,
        0.10,
        0.8,
        20,
        None,
        FitOptions::default(),
    );
    assert!((ens.se_null - solo.se_null).abs() < 1e-12);
    assert_eq!(ens.mde_pct, solo.mde_pct);
}

#[test]
fn explicit_ensemble_weights_are_normalized_and_honoured() {
    let y = geo_panel(15, 60, 11);
    let lifts = vec![0.0, 0.05];
    let members = [Method::Sc, Method::Sdid, Method::Fp];
    let (_, w) = power_curve_ensemble(
        &y,
        &[0],
        10,
        &lifts,
        0.10,
        0.8,
        20,
        None,
        &members,
        Some(&[2.0, 1.0, 1.0]),
        FitOptions::default(),
    );
    assert!((w[0] - 0.5).abs() < 1e-12 && (w[1] - 0.25).abs() < 1e-12);
}

#[test]
fn donor_weight_bounds_change_the_power_curve() {
    let y = geo_panel(15, 60, 12);
    let lifts = vec![0.0, 0.05];
    let opts = FitOptions {
        bounds: WeightBounds::max_weight(0.2),
    };
    let free = power_curve(
        &y,
        &[0],
        10,
        &lifts,
        Method::Sc,
        0.10,
        0.8,
        20,
        None,
        FitOptions::default(),
    );
    let capped = power_curve(&y, &[0], 10, &lifts, Method::Sc, 0.10, 0.8, 20, None, opts);
    // Market 0 is a 50/50 mix of two donors, so a 20% cap must bind and widen
    // the historical-null spread.
    assert!(
        (free.se_null - capped.se_null).abs() > 1e-9,
        "cap did not affect the fit: {} vs {}",
        free.se_null,
        capped.se_null
    );
    assert!(capped.se_null.is_finite());
}

/// A panel on a strong common linear trend: every market's level rises ~30×
/// over the history, so a test window's level is far from the full-history mean.
/// Market 0 is a 50/50 mix of two donors (an exact fit for every method).
fn trending_panel(n: usize, t: usize, seed: u64) -> Mat {
    let mut rng = Xoshiro256pp::seed_from_u64(seed);
    let mut y = Mat::zeros(n, t);
    for u in 1..n {
        let intercept = 5.0 + 2.0 * u as f64;
        let slope = 4.0 + 0.3 * u as f64;
        for p in 0..t {
            y.set(u, p, intercept + slope * p as f64 + 0.5 * rng.next_normal());
        }
    }
    for p in 0..t {
        let base = 0.5 * y.get(1, p) + 0.5 * y.get(2, p);
        y.set(0, p, base + 0.5 * rng.next_normal());
    }
    y
}

/// Mean over treated units and periods `[s, end)`.
fn treated_level(y: &Mat, treated: &[usize], s: usize, end: usize) -> f64 {
    let mut sum = 0.0;
    for &u in treated {
        for p in s..end {
            sum += y.get(u, p);
        }
    }
    sum / (treated.len() * (end - s)) as f64
}

#[test]
fn est_pct_is_unbiased_on_a_trending_panel() {
    // On a trend, the windows sit well above the full-history mean on average
    // (they start after `min_pre`), so scaling every window's ATT by that one
    // mean inflates the % estimate (~13% read for a 10% lift here). Each window
    // must be read against its own level.
    let (n, t, test_len, min_pre) = (12, 60, 8, 20);
    let y = trending_panel(n, t, 21);
    let treated = [0];
    let lifts = vec![0.0, 0.05, 0.10, 0.20];

    let single = power_curve(
        &y,
        &treated,
        test_len,
        &lifts,
        Method::Sc,
        0.10,
        0.8,
        min_pre,
        None,
        FitOptions::default(),
    );
    let (ensemble, _) = power_curve_ensemble(
        &y,
        &treated,
        test_len,
        &lifts,
        0.10,
        0.8,
        min_pre,
        None,
        &[Method::Sc, Method::Asc, Method::Sdid],
        None,
        FitOptions::default(),
    );

    let recent = treated_level(&y, &treated, t - test_len, t);
    for pr in [&single, &ensemble] {
        let name = pr.method.name();
        for p in &pr.points {
            assert!(
                (p.est_pct_mean - p.lift_pct).abs() < 0.005,
                "{name}: mean est {:.4} at true lift {:.2} (biased by the baseline)",
                p.est_pct_mean,
                p.lift_pct
            );
            assert!(
                p.est_pct_lo <= p.est_pct_mean && p.est_pct_mean <= p.est_pct_hi,
                "{name}: CI [{}, {}] excludes mean {}",
                p.est_pct_lo,
                p.est_pct_hi,
                p.est_pct_mean
            );
        }
        // The absolute readouts are anchored to the most recent window's level
        // (the last `test_len` periods), not the full-history mean.
        let m = pr.mde_pct.expect("a near-perfect fit reaches target power");
        let abs = pr.mde_abs_per_period.unwrap();
        let cum = pr.mde_cumulative.unwrap();
        assert!(
            (abs - m * recent).abs() <= 1e-9 * recent,
            "{name}: abs MDE {abs} != mde {m} × recent level {recent}"
        );
        let want_cum = m * recent * treated.len() as f64 * test_len as f64;
        assert!(
            (cum - want_cum).abs() <= 1e-9 * want_cum,
            "{name}: cumulative MDE {cum} != {want_cum}"
        );
    }
}

#[test]
fn est_pct_is_nan_when_the_baseline_changes_sign() {
    // A demeaned outcome: window levels straddle zero, so "% of baseline" is
    // undefined. Power is still well-defined; the % readout must be NaN rather
    // than an ATT divided by a near-zero window level.
    let mut y = geo_panel(15, 60, 13);
    for u in 0..y.rows() {
        let mean = (0..y.cols()).map(|p| y.get(u, p)).sum::<f64>() / y.cols() as f64;
        for p in 0..y.cols() {
            y.set(u, p, y.get(u, p) - mean);
        }
    }
    let pr = power_curve(
        &y,
        &[0],
        10,
        &[0.0, 0.10],
        Method::Sc,
        0.10,
        0.8,
        20,
        None,
        FitOptions::default(),
    );
    for p in &pr.points {
        assert!(p.power.is_finite());
        assert!(p.est_pct_mean.is_nan() && p.est_pct_lo.is_nan() && p.est_pct_hi.is_nan());
    }
}

/// The detection threshold controls false positives for the *upcoming* test at
/// any window count: at lift 0, the share of historical windows flagged never
/// exceeds α, and with too few windows to reach level α nothing is flagged.
#[test]
fn null_detection_rate_never_exceeds_alpha() {
    let y = geo_panel(15, 60, 3);
    for (lookback, alpha) in [(5, 0.1), (9, 0.1), (19, 0.1), (40, 0.1), (25, 0.2)] {
        let r = power_curve(
            &y,
            &[0],
            4,
            &[0.0, 0.05],
            Method::Sc,
            alpha,
            0.8,
            8,
            Some(lookback),
            FitOptions::default(),
        );
        assert_eq!(r.n_windows, lookback);
        let p0 = r.points[0].power;
        assert!(
            p0 <= alpha + 1e-12,
            "{lookback} windows, alpha {alpha}: null power {p0}"
        );
        if (lookback as f64) < 1.0 / alpha - 1.0 {
            assert!(r.crit.is_infinite() && r.mde_pct.is_none());
        }
    }
}
