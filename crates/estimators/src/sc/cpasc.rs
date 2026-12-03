//! The CP-ASC family — Conformal Pooled Augmented Synthetic Control and its
//! variants (novel to this project).
//!
//! Motivation: with several treated units (e.g. a multi-DMA marketing test),
//! fitting one augmented SC per treated unit and then *pooling* the per-unit
//! effects yields a conservative, well-calibrated estimator. The pooling is
//! empirical-Bayes: units that fit poorly (high pre-period MSPE) are
//! down-weighted.
//!
//! Inference is by **conformal block permutation under a null-imposed refit**
//! (Chernozhukov–Wüthrich–Zhu style): to test H₀ of no effect, each treated
//! unit's SC weights are re-estimated on **all T periods** (under H₀ the post
//! periods are just more untreated observations), the resulting residual paths
//! are pooled with weights computed from the same full-sample fit, and the
//! whole post-period window of that path is compared against every
//! circularly-shifted window (CWZ moving-block permutations; `block_len` sets
//! the block scale at which each window is scored — see [`CpascConfig`]).
//! Estimating everything symmetrically in time is what makes the shifted
//! windows (approximately) exchangeable under H₀ — permuting the *main* fit's
//! residuals would mix in-sample pre-period imbalance with out-of-sample
//! post-period prediction error and reject too often exactly when the fit is
//! good.
//!
//! Three pooling targets:
//! - [`PoolMode::Mspe`] (**CP-ASC**): weight unit `d` by `1 / (m_d + median(m))`,
//!   where `m_d` is its pre-period MSPE — the empirical-Bayes shrinkage pool.
//! - [`PoolMode::Stratified`] (**Strat-CP-ASC**): stratify units by size (log
//!   baseline level) into quantile bins, MSPE-pool within each stratum, then
//!   average strata by unit count. This protects against a single extremal large
//!   unit dominating the heterogeneous-effect pool.
//! - [`PoolMode::Cumulative`] (**C-AS-CP-ASC**): weight by baseline size, which
//!   targets the baseline-weighted *cumulative* ATT — the quantity that maps to
//!   total dollar lift, rather than the equal-weighted average effect.

use crate::panel::Panel;
use crate::sc::augmented::{AscConfig, fit_series as asc_fit_series};
use panelkit_linalg::Mat;
use panelkit_linalg::ops::matmul::matvec;
use panelkit_linalg::opt::simplex::sc_weights_bounded;

/// Pooling target for the CP-ASC family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolMode {
    /// CP-ASC: empirical-Bayes inverse-MSPE pooling.
    Mspe,
    /// Strat-CP-ASC: stratify by size into `n_strata` bins, pool within, average.
    Stratified { n_strata: usize },
    /// C-AS-CP-ASC: baseline-size-weighted (cumulative-dollar) target.
    Cumulative,
}

/// Configuration for the CP-ASC family.
#[derive(Clone, Copy, Debug)]
pub struct CpascConfig {
    pub asc: AscConfig,
    pub mode: PoolMode,
    /// Block length (periods) for the conformal moving-block test. The test
    /// always uses the **whole** post window: every circular shift of the
    /// residual path is scored on its full `t_post`-period window, cut into
    /// consecutive `block_len`-period blocks, by the largest block mean
    /// |residual| (exact ties broken by the window mean). Set it near the
    /// length of the shortest effect episode the test should be sharp against
    /// (e.g. a late-onset or transient effect). `None`, or any value
    /// `>= t_post`, scores the window as one block: the CWZ whole-window mean
    /// |residual|, the most powerful choice for an effect that persists
    /// through the post period.
    pub block_len: Option<usize>,
}

impl Default for CpascConfig {
    fn default() -> Self {
        CpascConfig {
            asc: AscConfig::default(),
            mode: PoolMode::Mspe,
            block_len: None,
        }
    }
}

/// Per-treated-unit fit summary.
#[derive(Clone, Debug)]
pub struct UnitFit {
    pub unit: usize,
    /// Per-unit ATT.
    pub att: f64,
    /// Pre-period MSPE (fit quality; drives empirical-Bayes weight).
    pub mspe: f64,
    /// Baseline (mean pre-period level) — the size proxy.
    pub baseline: f64,
    /// Pooling weight assigned to this unit.
    pub weight: f64,
    /// Full residual path (pre then post), length `T`.
    pub residual: Vec<f64>,
}

/// Result of a CP-ASC-family fit.
#[derive(Clone, Debug)]
pub struct CpascFit {
    /// Pooled ATT.
    pub att: f64,
    /// Per-unit fits.
    pub units: Vec<UnitFit>,
    /// Pooled residual path of the **main** fit (Σ_d w_d residual_d, pre-period
    /// SC imbalance then post-period effects), length `T`. Descriptive — the
    /// p-value is computed from `null_residual`, not from this path.
    pub pooled_residual: Vec<f64>,
    /// Pooled residual path of the **null-imposed full-sample refit** (the
    /// exchangeable path the conformal permutation actually tests), length `T`.
    pub null_residual: Vec<f64>,
    /// Conformal block-permutation p-value for H₀: no effect.
    pub p_value: f64,
    /// First post-period index.
    pub t0: usize,
}

/// Fit a CP-ASC-family estimator on a block-treatment panel.
pub fn fit(panel: &Panel, cfg: CpascConfig) -> CpascFit {
    let t0 = panel
        .common_treat_time()
        .expect("CP-ASC requires a single common treatment time");
    fit_at(panel, t0, cfg)
}

/// Fit treating `t0` as the first post-period.
pub fn fit_at(panel: &Panel, t0: usize, cfg: CpascConfig) -> CpascFit {
    let treated = panel.treated_units();
    assert!(!treated.is_empty(), "no treated units");
    let (z0, donor_ids) = panel.donor_pre(t0);
    let (donor_post, _) = panel.donor_post(t0);
    assert!(!donor_ids.is_empty(), "no donor units");
    let t = panel.n_periods();

    // Per-unit ASC fits.
    let mut units: Vec<UnitFit> = Vec::with_capacity(treated.len());
    for &u in &treated {
        let y_pre: Vec<f64> = (0..t0).map(|p| panel.outcome(u, p)).collect();
        let y_post: Vec<f64> = (t0..t).map(|p| panel.outcome(u, p)).collect();
        let fit = asc_fit_series(
            &y_pre,
            &y_post,
            &z0,
            &donor_post,
            donor_ids.clone(),
            cfg.asc,
        );

        // Pre-period residual = y_pre − Z₀ w (the SC imbalance); post = att_path.
        let pre_hat = matvec(&z0, &fit.weights);
        let pre_resid: Vec<f64> = y_pre
            .iter()
            .zip(pre_hat.iter())
            .map(|(a, b)| a - b)
            .collect();
        let mspe = pre_resid.iter().map(|r| r * r).sum::<f64>() / pre_resid.len().max(1) as f64;
        let baseline = y_pre.iter().sum::<f64>() / y_pre.len().max(1) as f64;

        let mut residual = pre_resid;
        residual.extend_from_slice(&fit.att_path);

        units.push(UnitFit {
            unit: u,
            att: fit.att,
            mspe,
            baseline,
            weight: 0.0,
            residual,
        });
    }

    // Assign pooling weights by mode.
    assign_weights(&mut units, cfg.mode);

    // Pooled ATT and residual path.
    let att = units.iter().map(|u| u.weight * u.att).sum();
    let mut pooled_residual = vec![0.0; t];
    for uf in &units {
        for (k, &r) in uf.residual.iter().enumerate() {
            pooled_residual[k] += uf.weight * r;
        }
    }

    // --- Conformal inference under the imposed null (CWZ-style). ---
    // Under H₀ (no effect) every period is untreated, so the SC weights may be
    // estimated on the FULL sample; the resulting residual path treats all T
    // periods symmetrically and its blocks are (approximately) exchangeable.
    // The main fit's residuals are NOT exchangeable — the pre block is the
    // in-sample quantity the weight solve minimizes while the post block is
    // out-of-sample prediction error — which made the old permutation reject
    // ~2× the nominal rate precisely when the model fit well. The pooling
    // weights for the null path are likewise computed from full-sample
    // (time-symmetric) MSPE / baseline.
    let mut z_full = Mat::zeros(t, donor_ids.len());
    for (jc, &d) in donor_ids.iter().enumerate() {
        for p in 0..t {
            z_full.set(p, jc, panel.outcome(d, p));
        }
    }
    let mut null_units: Vec<UnitFit> = Vec::with_capacity(treated.len());
    for &u in &treated {
        let y_full: Vec<f64> = (0..t).map(|p| panel.outcome(u, p)).collect();
        // Same (possibly bounded) weight problem as the per-unit ASC fits.
        let w = sc_weights_bounded(&z_full, &y_full, cfg.asc.sc_ridge, cfg.asc.bounds).w;
        let fit_full = matvec(&z_full, &w);
        let residual: Vec<f64> = y_full
            .iter()
            .zip(fit_full.iter())
            .map(|(a, b)| a - b)
            .collect();
        let mspe = residual.iter().map(|r| r * r).sum::<f64>() / t.max(1) as f64;
        let baseline = y_full.iter().sum::<f64>() / t.max(1) as f64;
        null_units.push(UnitFit {
            unit: u,
            att: 0.0,
            mspe,
            baseline,
            weight: 0.0,
            residual,
        });
    }
    assign_weights(&mut null_units, cfg.mode);
    let mut null_residual = vec![0.0; t];
    for uf in &null_units {
        for (k, &r) in uf.residual.iter().enumerate() {
            null_residual[k] += uf.weight * r;
        }
    }
    let p_value = conformal_pvalue(&null_residual, t0, cfg.block_len);

    CpascFit {
        att,
        units,
        pooled_residual,
        null_residual,
        p_value,
        t0,
    }
}

/// Median of a slice (copy + sort).
fn median(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Empirical-Bayes inverse-MSPE pooling weights `∝ 1/(mspe_i + median)`,
/// normalized to sum to 1.
///
/// Evaluated as `1/(mspe_i/median + 1)`, which is the same up to the common
/// factor but bounded in `(0, 1]`, so it cannot overflow however small the MSPEs
/// are. (Flooring the median at `f64::MIN_POSITIVE` instead made four or more
/// perfectly fitting units sum to `inf` and every weight collapse to 0.) When
/// the median itself is 0, the `median → 0` limit splits the weight equally
/// among the units that fit perfectly.
fn inv_mspe_weights(mspes: &[f64]) -> Vec<f64> {
    let med = median(mspes);
    let raw: Vec<f64> = if med > 0.0 {
        mspes.iter().map(|&m| 1.0 / (m / med + 1.0)).collect()
    } else {
        mspes
            .iter()
            .map(|&m| if m <= 0.0 { 1.0 } else { 0.0 })
            .collect()
    };
    let total: f64 = raw.iter().sum();
    raw.into_iter().map(|r| r / total).collect()
}

/// Assign per-unit pooling weights according to the mode (weights sum to 1).
fn assign_weights(units: &mut [UnitFit], mode: PoolMode) {
    let n = units.len();
    if n == 0 {
        return;
    }
    match mode {
        PoolMode::Mspe => {
            let mspes: Vec<f64> = units.iter().map(|u| u.mspe).collect();
            for (u, w) in units.iter_mut().zip(inv_mspe_weights(&mspes)) {
                u.weight = w;
            }
        }
        PoolMode::Cumulative => {
            // Weight by baseline size (baseline-weighted cumulative target).
            let total: f64 = units.iter().map(|u| u.baseline.abs()).sum();
            if total > 0.0 {
                for u in units.iter_mut() {
                    u.weight = u.baseline.abs() / total;
                }
            } else {
                for u in units.iter_mut() {
                    u.weight = 1.0 / n as f64;
                }
            }
        }
        PoolMode::Stratified { n_strata } => {
            let n_strata = n_strata.max(1).min(n);
            // Order units by size (log baseline). Sort indices by baseline.
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| units[a].baseline.total_cmp(&units[b].baseline));
            // Assign each unit to a stratum by rank.
            let mut stratum_of = vec![0usize; n];
            for (rank, &idx) in order.iter().enumerate() {
                let s = (rank * n_strata) / n; // 0..n_strata-1
                stratum_of[idx] = s.min(n_strata - 1);
            }
            // Within-stratum MSPE weights, scaled by stratum unit-share.
            for s in 0..n_strata {
                let members: Vec<usize> = (0..n).filter(|&i| stratum_of[i] == s).collect();
                if members.is_empty() {
                    continue;
                }
                let mspes: Vec<f64> = members.iter().map(|&i| units[i].mspe).collect();
                let stratum_share = members.len() as f64 / n as f64;
                for (&i, w) in members.iter().zip(inv_mspe_weights(&mspes)) {
                    units[i].weight = stratum_share * w;
                }
            }
        }
    }
}

/// Conformal moving-block permutation p-value for H₀: no effect
/// (Chernozhukov, Wüthrich & Zhu 2021, *JASA*, "moving block" permutations).
///
/// **Reference set.** The `t` circular shifts of the null-imposed residual
/// path. Shift `j` is scored on its full `t_post`-period window
/// `[j, j + t_post)` (circular), so the observed window `[t0, t)` holds *every*
/// post period. Under H₀ the residual path is (approximately) invariant to
/// circular shifts, and because the shifts form a group the p-value is valid for
/// *any* statistic of the window (CWZ Thm. 1). It is exact under exact
/// exchangeability and asymptotically valid under weak dependence and
/// stationarity. Windows that straddle the pre/post boundary belong in the
/// reference set: under the imposed null no period is treated. Dropping them
/// would break the group property that delivers validity. Under an alternative,
/// a shifted window can only hold a strict subset of the treated periods, so
/// straddling costs some power but can never hide the effect.
///
/// **Statistic.** The window is cut into consecutive `blk`-period blocks
/// (`blk = block_len`, clamped to `1..=t_post`). If `blk` does not divide
/// `t_post`, one extra block is anchored at the window's end, so every period
/// is covered and every block has the same length and noise level. The
/// statistic is the pair
///
/// ```text
/// S(w) = ( max over blocks b of mean_{i∈b} |w_i| ,  mean_i |w_i| )
/// ```
///
/// compared lexicographically. The p-value is the share of shifts with
/// `S ≥ S_observed`, so the granularity is `1/t`. With `blk = t_post`
/// (`block_len` `None` or ≥ `t_post`) there is one block, and `S` is CWZ's
/// `q = 1` statistic (the whole-window mean |residual|). That case is
/// bit-identical to the previous single-block test.
///
/// **Why this statistic.** An earlier version scored only the first `blk` post
/// periods `[t0, t0 + blk)`, so effects in `[t0 + blk, t)` were never tested.
/// Worse, the reference blocks lying inside the later post window carried
/// exactly the effect being missed. A late-onset effect therefore gave a
/// near-uniform (or large) p-value. The full-window design fixes that and
/// keeps the moving-block meaning of `block_len`: residuals are judged in
/// contiguous blocks, and each block is ranked against the same circular
/// blocks as before. Taking the max over blocks is the min-p (Tippett)
/// combination of those per-block tests. It is calibrated jointly under the
/// shift group, so it needs no multiplicity correction, and it localizes: a
/// block-length episode anywhere in the post window drives `S`.
///
/// The alternative, averaging the per-block p-values, was rejected for two
/// reasons:
/// - The mean of dependent p-values is not itself a valid p-value. It needs a
///   factor of 2 (Rüschendorf 1982; Vovk & Wang 2020).
/// - The untreated blocks of a late-onset effect contribute roughly uniform
///   p-values that pull the average toward 1/2. In simulation it detected no
///   late-onset effects at all.
///
/// The whole-window mean alone would also be valid, but it ignores
/// `block_len`. It also dilutes a short episode: every shift that still
/// contains the full episode competes with the observed window.
///
/// **Tie-break.** A shift by a multiple of `blk` shares blocks with the
/// observed window, so the block max often ties *exactly*. Block means are
/// computed once and reused, so shared blocks are bit-identical. Counting
/// those ties against the observed window made the test strongly conservative,
/// down to never rejecting at α = 0.1 for `blk = t_post / 4`. Ordering exact
/// ties by the whole-window mean restores near-exact size.
///
/// **Choosing `block_len`.** Power is best when `block_len` is near the length
/// of the shortest effect episode the test should catch. Blocks much shorter
/// than the episode let several shifted windows contain a fully affected block,
/// each competing with the observed one. A persistent effect is caught best by
/// the single whole-window block.
fn conformal_pvalue(residual: &[f64], t0: usize, block_len: Option<usize>) -> f64 {
    let t = residual.len();
    if t0 >= t {
        return 1.0; // no post periods: no evidence against H₀
    }
    let t_post = t - t0;
    let blk = block_len.unwrap_or(t_post).clamp(1, t_post);

    // Block offsets within a window: consecutive blocks from the window start,
    // plus an end-anchored block when `blk` does not divide `t_post`.
    let mut offsets: Vec<usize> = (0..=t_post - blk).step_by(blk).collect();
    if t_post % blk != 0 {
        offsets.push(t_post - blk);
    }

    // Mean |residual| over the circular run of `len` periods from `start`.
    let run_mean = |start: usize, len: usize| -> f64 {
        let mut s = 0.0;
        for k in 0..len {
            s += residual[(start + k) % t].abs();
        }
        s / len as f64
    };
    // Every circular block mean, computed once so that windows sharing a block
    // see the same value (exact ties are then broken by the window mean, not
    // by rounding noise).
    let block_mean: Vec<f64> = (0..t).map(|s| run_mean(s, blk)).collect();
    let stat = |start: usize| -> (f64, f64) {
        let peak = offsets
            .iter()
            .map(|&o| block_mean[(start + o) % t])
            .fold(f64::NEG_INFINITY, f64::max);
        (peak, run_mean(start, t_post))
    };

    let observed = stat(t0);
    let at_least_as_extreme =
        |s: (f64, f64)| s.0 > observed.0 || (s.0 == observed.0 && s.1 >= observed.1);
    let n_extreme = (0..t).filter(|&j| at_least_as_extreme(stat(j))).count();
    n_extreme as f64 / t as f64
}
