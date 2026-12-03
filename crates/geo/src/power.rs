//! Power analysis by **historical placebo with injected lift** — the realistic
//! way to power a geo test.
//!
//! Rather than a synthetic data-generating process, we reuse the *real* panel:
//! slide a test window of length `L` across the historical series, inject a known
//! multiplicative lift on the treated units within that window, refit the
//! estimator, and record whether the effect is detected. Power at lift `τ` is the
//! detection rate across windows. The detection threshold comes from the same
//! procedure with **no** injected lift (the historical null), so it reflects the
//! data's actual noise — not an assumed variance.
//!
//! Percentages are read **per window**: each window's estimated ATT is divided
//! by that window's own treated level (the treated mean over its test periods,
//! which is what the lift multiplies), so a trending or seasonal level does not
//! bias the % estimate. The absolute MDE readouts are anchored to the most
//! recent window's level; see [`PowerResult`].
//!
//! The fits are the heavy part (windows × lifts × methods × candidate markets);
//! they run in parallel via the `parallel` feature.

use crate::types::{FitOptions, Method, PowerPoint, PowerResult};
use panelkit_estimators::sc::{
    AscConfig, FpConfig, RscConfig, ScConfig, SdidConfig, fit_asc_at, fit_at as fit_sc_at,
    fit_fp_at, fit_rsc_at, fit_sdid_at,
};
use panelkit_estimators::{Panel, ScFit};
use panelkit_inference::par_map_items;
use panelkit_linalg::Mat;

/// Fit the chosen estimator on a (sub-)panel with first post-period `t0`.
pub(crate) fn fit_method(panel: &Panel, t0: usize, method: Method, opts: FitOptions) -> ScFit {
    match method {
        Method::Sc => fit_sc_at(
            panel,
            t0,
            ScConfig {
                bounds: opts.bounds,
                ..ScConfig::default()
            },
        ),
        Method::Asc => fit_asc_at(
            panel,
            t0,
            AscConfig {
                bounds: opts.bounds,
                ..AscConfig::default()
            },
        ),
        Method::Sdid => fit_sdid_at(
            panel,
            t0,
            SdidConfig {
                bounds: opts.bounds,
                ..SdidConfig::default()
            },
        ),
        Method::Fp => fit_fp_at(
            panel,
            t0,
            FpConfig {
                bounds: opts.bounds,
                ..FpConfig::default()
            },
        ),
        // RSC has no simplex weights to bound (see `Method::honours_weight_bounds`).
        Method::Rsc => fit_rsc_at(panel, t0, RscConfig::default()),
        Method::Ensemble => {
            unreachable!("Ensemble is combined across methods, not a single fit")
        }
    }
}

/// Normalize (clamped-nonnegative) weights to sum to 1. Falls back to equal
/// weights if the inputs are degenerate (all ≤ 0).
fn normalize_weights(w: &[f64]) -> Vec<f64> {
    let c: Vec<f64> = w.iter().map(|x| x.max(0.0)).collect();
    let s: f64 = c.iter().sum();
    if s > 0.0 {
        c.iter().map(|x| x / s).collect()
    } else {
        vec![1.0 / c.len().max(1) as f64; c.len()]
    }
}

/// Inverse-variance ("precision") weights from each method's null variance:
/// a method with a tighter placebo distribution gets more weight. A small floor
/// (relative to the mean variance) keeps a near-perfect fit from taking all the
/// weight and avoids divide-by-zero.
fn inverse_variance_weights(var: &[f64]) -> Vec<f64> {
    let k = var.len().max(1) as f64;
    let mean = var.iter().sum::<f64>() / k;
    let floor = 1e-6 * mean + f64::MIN_POSITIVE;
    let prec: Vec<f64> = var.iter().map(|v| 1.0 / (v + floor)).collect();
    normalize_weights(&prec)
}

/// Build the sub-panel on periods `[0, end)` with a multiplicative `lift` applied
/// to the treated units over the test window `[s, end)`.
fn injected_subpanel(y: &Mat, treated: &[usize], s: usize, end: usize, lift: f64) -> Panel {
    let n = y.rows();
    let mut m = Mat::zeros(n, end);
    for u in 0..n {
        let is_treated = treated.contains(&u);
        for t in 0..end {
            let mut v = y.get(u, t);
            if is_treated && t >= s && lift != 0.0 {
                v *= 1.0 + lift;
            }
            m.set(u, t, v);
        }
    }
    Panel::block(m, treated, s)
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (n as f64 - 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Detection threshold from the sorted |ATT| null of `n` historical windows:
/// the conformal order statistic `|ATT|_(k)`, `k = ⌈(1 − α)(n + 1)⌉`.
///
/// The upcoming test is one more window exchangeable with the historical ones,
/// so `P(|ATT_new| > |ATT|_(k)) ≤ α` exactly — false-positive control holds at
/// any `n`. (An interpolated `1 − α` quantile does not: with 5 windows at
/// α = 0.1 it flags a zero effect 20% of the time.) With `n < 1/α − 1` windows
/// no threshold achieves level α, so this is `+∞`: nothing is detectable and the
/// MDE is reported as not reached rather than overstated.
fn conformal_crit(sorted_abs: &[f64], alpha: f64) -> f64 {
    let n = sorted_abs.len();
    // Small slack so e.g. (1 − 0.05)·20 = 19.000000000000004 still ceils to 19.
    let k = ((1.0 - alpha) * (n as f64 + 1.0) - 1e-9).ceil().max(1.0) as usize;
    if k > n {
        f64::INFINITY
    } else {
        sorted_abs[k - 1]
    }
}

fn std_dev(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 {
        return 0.0;
    }
    let m = x.iter().sum::<f64>() / n as f64;
    (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n as f64 - 1.0)).sqrt()
}

/// Treated baseline level over periods `[s, end)`: the mean over the treated
/// units and those periods. `injected_subpanel` multiplies exactly these cells by
/// `1 + lift`, and the estimators' ATT is the post-period mean of the
/// treated-average gap, so a perfectly estimated injected ATT on the window
/// `[s, end)` is `lift × treated_level(y, treated, s, end)`.
fn treated_level(y: &Mat, treated: &[usize], s: usize, end: usize) -> f64 {
    let mut sum = 0.0;
    for &u in treated {
        for p in s..end {
            sum += y.get(u, p);
        }
    }
    sum / (treated.len() * (end - s)).max(1) as f64
}

/// Each placebo window's own baseline: the treated level over its test periods
/// `[s, s + test_len)`, the level the injected lift is applied to.
///
/// `None` when a "% of baseline" readout is undefined: a window whose level is
/// ~zero, or levels that change sign across windows (an all-zero, centered or
/// demeaned outcome). A percentage of such a level is noise divided by ~zero.
fn window_baselines(
    y: &Mat,
    treated: &[usize],
    starts: &[usize],
    test_len: usize,
) -> Option<Vec<f64>> {
    let bases: Vec<f64> = starts
        .iter()
        .map(|&s| treated_level(y, treated, s, s + test_len))
        .collect();
    let scale = bases.iter().fold(0.0_f64, |m, b| m.max(b.abs()));
    let tol = 1e-9 * scale;
    let one_sign = bases.iter().all(|&b| b > tol) || bases.iter().all(|&b| b < -tol);
    one_sign.then_some(bases)
}

/// Summarize one lift's per-window ATTs: the detection rate against `crit`, and
/// the distribution of each window's ATT as a fraction of *that window's*
/// baseline (all NaN when `bases` is `None`).
fn power_point(
    lift: f64,
    atts: &[f64],
    crit: f64,
    bases: Option<&[f64]>,
    alpha: f64,
) -> PowerPoint {
    let power = atts.iter().filter(|a| a.abs() > crit).count() as f64 / atts.len() as f64;
    let (mean, lo, hi) = match bases {
        Some(bases) => {
            let mut est: Vec<f64> = atts.iter().zip(bases).map(|(a, b)| a / b).collect();
            let mean = est.iter().sum::<f64>() / est.len() as f64;
            est.sort_by(f64::total_cmp);
            (
                mean,
                quantile(&est, alpha / 2.0),
                quantile(&est, 1.0 - alpha / 2.0),
            )
        }
        None => (f64::NAN, f64::NAN, f64::NAN),
    };
    PowerPoint {
        lift_pct: lift,
        power,
        est_pct_mean: mean,
        est_pct_lo: lo,
        est_pct_hi: hi,
    }
}

/// The absolute MDE readouts `(per period per treated unit, cumulative)`, both
/// anchored to the level of the **most recent** placebo window (the treated
/// mean over the last `test_len` periods): the closest observed proxy for the
/// level the planned test will run at. Anchoring to the full-history mean
/// would understate the MDE on a rising series and overstate it on a falling
/// one.
fn mde_readouts(
    mde_pct: Option<f64>,
    y: &Mat,
    treated: &[usize],
    test_len: usize,
) -> (Option<f64>, Option<f64>) {
    let t = y.cols();
    let level = treated_level(y, treated, t - test_len, t);
    match mde_pct {
        Some(m) => (
            Some(m * level),
            Some(m * level * (treated.len() * test_len) as f64),
        ),
        None => (None, None),
    }
}

/// Run the power analysis for one method.
///
/// `y` is the historical (untreated) panel, `treated` the candidate treatment
/// markets, `test_len` the planned test duration, `lifts` the grid of true
/// multiplicative lifts to evaluate (include `0.0` to anchor the null visually),
/// `alpha` the two-sided significance level, `target_power` for the MDE.
#[allow(clippy::too_many_arguments)]
pub fn power_curve(
    y: &Mat,
    treated: &[usize],
    test_len: usize,
    lifts: &[f64],
    method: Method,
    alpha: f64,
    target_power: f64,
    min_pre: usize,
    lookback: Option<usize>,
    opts: FitOptions,
) -> PowerResult {
    let t = y.cols();
    assert!(test_len >= 1 && test_len < t, "test_len out of range");
    let first = min_pre.max(1);
    assert!(
        first <= t - test_len,
        "not enough periods for the requested pre-window + test_len"
    );
    // Every valid sliding test-window start position is one historical placebo.
    // We power over MANY of them (the count is `n_windows`). `lookback`, when set,
    // keeps only the most-recent K windows: those are the most representative of
    // the upcoming test (recent dynamics, longest pre-periods), at the cost of
    // fewer placebo samples.
    let mut starts: Vec<usize> = (first..=(t - test_len)).collect();
    if let Some(k) = lookback {
        let k = k.max(1);
        if starts.len() > k {
            starts = starts.split_off(starts.len() - k);
        }
    }
    let n_windows = starts.len();
    let bases = window_baselines(y, treated, &starts, test_len);

    // Historical null: ATT estimates with no injected lift.
    let null_atts: Vec<f64> = par_map_items(starts.clone(), |s| {
        let panel = injected_subpanel(y, treated, s, s + test_len, 0.0);
        fit_method(&panel, s, method, opts).att
    });
    let mut abs_null: Vec<f64> = null_atts.iter().map(|a| a.abs()).collect();
    abs_null.sort_by(f64::total_cmp);
    let crit = conformal_crit(&abs_null, alpha);
    let se_null = std_dev(&null_atts);

    // Power at each lift.
    let mut points = Vec::with_capacity(lifts.len());
    for &lift in lifts {
        let atts: Vec<f64> = if lift == 0.0 {
            null_atts.clone()
        } else {
            par_map_items(starts.clone(), |s| {
                let panel = injected_subpanel(y, treated, s, s + test_len, lift);
                fit_method(&panel, s, method, opts).att
            })
        };
        // Each window's ATT is read as a % of that window's own level — the
        // level the lift was injected on — so trends and seasonality don't bias
        // the % estimate. Undefined (NaN) for a ~zero or sign-changing level.
        points.push(power_point(lift, &atts, crit, bases.as_deref(), alpha));
    }

    // MDE: smallest lift reaching target_power (linear interpolation on the grid).
    let mde_pct = mde_from_points(&points, target_power);
    let (mde_abs_per_period, mde_cumulative) = mde_readouts(mde_pct, y, treated, test_len);

    PowerResult {
        method,
        points,
        mde_pct,
        mde_abs_per_period,
        mde_cumulative,
        crit,
        se_null,
        n_windows,
    }
}

/// Power analysis for a **weighted-average ensemble** of several base methods.
///
/// Each historical placebo window is fit with every member and combined into a
/// single ATT, `Σ wₘ · ATTₘ`, *before* the null distribution and power are
/// computed — so this reports the power of the averaged estimator (which is
/// generally more stable than any single one), not the average of the members'
/// powers.
///
/// `members` lists the estimators to blend (any of [`crate::types::BASE_METHODS`]);
/// `weights` is one non-negative number per member, or `None` for data-driven
/// inverse-variance weights from each method's historical-null spread. Returns the
/// result plus the (normalized) weights actually used.
#[allow(clippy::too_many_arguments)]
pub fn power_curve_ensemble(
    y: &Mat,
    treated: &[usize],
    test_len: usize,
    lifts: &[f64],
    alpha: f64,
    target_power: f64,
    min_pre: usize,
    lookback: Option<usize>,
    members: &[Method],
    weights: Option<&[f64]>,
    opts: FitOptions,
) -> (PowerResult, Vec<f64>) {
    let t = y.cols();
    assert!(test_len >= 1 && test_len < t, "test_len out of range");
    let first = min_pre.max(1);
    assert!(
        first <= t - test_len,
        "not enough periods for the requested pre-window + test_len"
    );
    let mut starts: Vec<usize> = (first..=(t - test_len)).collect();
    if let Some(k) = lookback {
        let k = k.max(1);
        if starts.len() > k {
            starts = starts.split_off(starts.len() - k);
        }
    }
    let n_windows = starts.len();
    let bases = window_baselines(y, treated, &starts, test_len);
    let members: Vec<Method> = members.to_vec();
    assert!(!members.is_empty(), "ensemble needs at least one member");
    let k = members.len();

    // Per-window null ATTs for every member (one fit-set, reused for both weight
    // estimation and the lift-0 power point).
    let null_by_window: Vec<Vec<f64>> = par_map_items(starts.clone(), |s| {
        let panel = injected_subpanel(y, treated, s, s + test_len, 0.0);
        members
            .iter()
            .map(|&m| fit_method(&panel, s, m, opts).att)
            .collect()
    });

    let w = match weights {
        Some(w) => {
            assert_eq!(w.len(), k, "one ensemble weight per member");
            normalize_weights(w)
        }
        None => {
            let var: Vec<f64> = (0..k)
                .map(|m| {
                    let col: Vec<f64> = null_by_window.iter().map(|a| a[m]).collect();
                    let sd = std_dev(&col);
                    sd * sd
                })
                .collect();
            inverse_variance_weights(&var)
        }
    };
    let combine = |a: &[f64]| -> f64 { (0..k).map(|m| w[m] * a[m]).sum() };

    let null_atts: Vec<f64> = null_by_window.iter().map(|a| combine(a)).collect();
    let mut abs_null: Vec<f64> = null_atts.iter().map(|a| a.abs()).collect();
    abs_null.sort_by(f64::total_cmp);
    let crit = conformal_crit(&abs_null, alpha);
    let se_null = std_dev(&null_atts);

    let mut points = Vec::with_capacity(lifts.len());
    for &lift in lifts {
        let atts: Vec<f64> = if lift == 0.0 {
            null_atts.clone()
        } else {
            par_map_items(starts.clone(), |s| {
                let panel = injected_subpanel(y, treated, s, s + test_len, lift);
                let atts: Vec<f64> = members
                    .iter()
                    .map(|&m| fit_method(&panel, s, m, opts).att)
                    .collect();
                combine(&atts)
            })
        };
        points.push(power_point(lift, &atts, crit, bases.as_deref(), alpha));
    }

    let mde_pct = mde_from_points(&points, target_power);
    let (mde_abs_per_period, mde_cumulative) = mde_readouts(mde_pct, y, treated, test_len);

    (
        PowerResult {
            method: Method::Ensemble,
            points,
            mde_pct,
            mde_abs_per_period,
            mde_cumulative,
            crit,
            se_null,
            n_windows,
        },
        w,
    )
}

/// Smallest lift with power ≥ `target`, interpolating between bracketing grid
/// points. Assumes `points` are in ascending lift order.
fn mde_from_points(points: &[PowerPoint], target: f64) -> Option<f64> {
    let mut prev: Option<&PowerPoint> = None;
    for p in points {
        if p.power >= target {
            return Some(match prev {
                Some(q) if p.power > q.power => {
                    // linear interpolation in (power, lift)
                    let frac = (target - q.power) / (p.power - q.power);
                    q.lift_pct + frac * (p.lift_pct - q.lift_pct)
                }
                _ => p.lift_pct,
            });
        }
        prev = Some(p);
    }
    None
}
