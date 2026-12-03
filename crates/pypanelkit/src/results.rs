//! Python-facing result objects (`#[pyclass]`).

use pyo3::prelude::*;

/// Result of a synthetic-control-family fit, exposed to Python.
#[pyclass(name = "SCResult", module = "panelkit._panelkit", frozen)]
#[derive(Clone)]
pub struct PyScResult {
    /// Average post-period ATT.
    #[pyo3(get)]
    pub att: f64,
    /// Per-post-period ATT path.
    #[pyo3(get)]
    pub att_path: Vec<f64>,
    /// Estimated post-period counterfactual.
    #[pyo3(get)]
    pub counterfactual: Vec<f64>,
    /// Observed (aggregated) treated outcome on the post-period.
    #[pyo3(get)]
    pub treated_post: Vec<f64>,
    /// Donor weights.
    #[pyo3(get)]
    pub weights: Vec<f64>,
    /// Donor unit indices matching `weights`.
    #[pyo3(get)]
    pub donor_ids: Vec<usize>,
    /// Pre-period RMSPE (fit quality).
    #[pyo3(get)]
    pub pre_rmspe: f64,
    /// Post-period RMSPE.
    #[pyo3(get)]
    pub post_rmspe: f64,
    /// Placebo p-value, if inference was requested.
    #[pyo3(get)]
    pub p_value: Option<f64>,
    /// ATT-scale standard error (outcome units), if inference was requested.
    /// For placebo inference this is the spread of the placebo ATTs, not of
    /// the dimensionless RMSPE ratios.
    #[pyo3(get)]
    pub se: Option<f64>,
    /// ATT-scale confidence bounds, if inference was requested.
    #[pyo3(get)]
    pub ci_lower: Option<f64>,
    #[pyo3(get)]
    pub ci_upper: Option<f64>,
    /// The test-statistic null distribution (placebo RMSPE ratios — the
    /// dimensionless statistics behind `p_value`), if available.
    #[pyo3(get)]
    pub inference_distribution: Option<Vec<f64>>,
    /// Placebo ATTs in outcome units (one per donor refit as pseudo-treated)
    /// — the ATT-scale null behind `se`/`ci_*`, if placebo inference ran.
    #[pyo3(get)]
    pub placebo_atts: Option<Vec<f64>>,
}

#[pymethods]
impl PyScResult {
    fn __repr__(&self) -> String {
        let p = self
            .p_value
            .map(|v| format!(", p={v:.4}"))
            .unwrap_or_default();
        format!(
            "SCResult(att={:.6}{}, pre_rmspe={:.4}, post_rmspe={:.4}, n_donors={})",
            self.att,
            p,
            self.pre_rmspe,
            self.post_rmspe,
            self.donor_ids.len()
        )
    }
}

/// Result of a difference-in-differences fit, exposed to Python.
#[pyclass(name = "DiDResult", module = "panelkit._panelkit", frozen)]
#[derive(Clone)]
pub struct PyDidResult {
    /// Overall ATT.
    #[pyo3(get)]
    pub att: f64,
    /// Standard error of the overall ATT (cluster-robust / IF-based).
    #[pyo3(get)]
    pub se: f64,
    /// Event-study relative periods.
    #[pyo3(get)]
    pub event_time: Vec<i64>,
    /// Event-study coefficients matching `event_time`.
    #[pyo3(get)]
    pub event_att: Vec<f64>,
    /// Event-study standard errors matching `event_time`.
    #[pyo3(get)]
    pub event_se: Vec<f64>,
    /// Simultaneous (sup-t) band bounds per event time, when the multiplier
    /// bootstrap ran (`bands=True`); empty otherwise.
    #[pyo3(get)]
    pub event_lo: Vec<f64>,
    #[pyo3(get)]
    pub event_hi: Vec<f64>,
    /// The sup-t band critical value (in SE units), when bands ran.
    #[pyo3(get)]
    pub band_crit: Option<f64>,
    /// Per-cohort ("group") aggregation: cohorts, their ATT_g and SEs.
    /// Callaway & Sant'Anna only; empty for TWFE / Sun-Abraham.
    #[pyo3(get)]
    pub group_cohort: Vec<i64>,
    #[pyo3(get)]
    pub group_att: Vec<f64>,
    #[pyo3(get)]
    pub group_se: Vec<f64>,
    /// Cohort-size-weighted average of ATT_g (C&S's recommended headline
    /// aggregation), when available.
    #[pyo3(get)]
    pub overall_group_att: Option<f64>,
    #[pyo3(get)]
    pub overall_group_se: Option<f64>,
}

#[pymethods]
impl PyDidResult {
    fn __repr__(&self) -> String {
        format!(
            "DiDResult(att={:.6}, se={:.6}, n_event_times={})",
            self.att,
            self.se,
            self.event_time.len()
        )
    }
}

/// Result of a CP-ASC-family fit, exposed to Python.
#[pyclass(name = "CPASCResult", module = "panelkit._panelkit", frozen)]
#[derive(Clone)]
pub struct PyCpascResult {
    /// Pooled ATT.
    #[pyo3(get)]
    pub att: f64,
    /// Conformal block-permutation p-value.
    #[pyo3(get)]
    pub p_value: f64,
    /// Treated unit indices.
    #[pyo3(get)]
    pub unit_ids: Vec<usize>,
    /// Per-unit ATT.
    #[pyo3(get)]
    pub unit_att: Vec<f64>,
    /// Per-unit pre-period MSPE (fit quality).
    #[pyo3(get)]
    pub unit_mspe: Vec<f64>,
    /// Per-unit pooling weight.
    #[pyo3(get)]
    pub unit_weight: Vec<f64>,
    /// Pooled residual path of the main fit (length T; descriptive).
    #[pyo3(get)]
    pub pooled_residual: Vec<f64>,
    /// Pooled residual path of the null-imposed full-sample refit (length T)
    /// — the exchangeable path the conformal permutation tests.
    #[pyo3(get)]
    pub null_residual: Vec<f64>,
    /// First post-period index.
    #[pyo3(get)]
    pub t0: usize,
}

#[pymethods]
impl PyCpascResult {
    fn __repr__(&self) -> String {
        format!(
            "CPASCResult(att={:.6}, p={:.4}, n_treated={})",
            self.att,
            self.p_value,
            self.unit_ids.len()
        )
    }
}

/// Power-analysis result for one estimator (flattened for easy plotting).
#[pyclass(name = "PowerResult", module = "panelkit._panelkit", frozen)]
#[derive(Clone)]
pub struct PyPowerResult {
    #[pyo3(get)]
    pub method: String,
    /// True injected lifts (x-axis), as fractions.
    #[pyo3(get)]
    pub lifts: Vec<f64>,
    /// Detection rate at each lift.
    #[pyo3(get)]
    pub power: Vec<f64>,
    /// Mean estimated lift (fraction) at each true lift; each placebo window's
    /// ATT is read against that window's own treated level. NaN when the level
    /// is ~zero or changes sign.
    #[pyo3(get)]
    pub est_mean: Vec<f64>,
    /// Percentile CI on the estimated lift: `alpha/2` quantile.
    #[pyo3(get)]
    pub est_lo: Vec<f64>,
    /// Percentile CI on the estimated lift: `1 - alpha/2` quantile.
    #[pyo3(get)]
    pub est_hi: Vec<f64>,
    #[pyo3(get)]
    pub mde_pct: Option<f64>,
    /// `mde_pct` × the mean treated outcome over the last `test_len` periods
    /// (per period, per treated market).
    #[pyo3(get)]
    pub mde_abs_per_period: Option<f64>,
    /// `mde_abs_per_period` × treated markets × `test_len`.
    #[pyo3(get)]
    pub mde_cumulative: Option<f64>,
    #[pyo3(get)]
    pub crit: f64,
    #[pyo3(get)]
    pub se_null: f64,
    #[pyo3(get)]
    pub n_windows: usize,
    /// For the ensemble method: the normalized `[w_sc, w_asc, w_sdid]` weights
    /// used. `None` for single-method results.
    #[pyo3(get)]
    pub ensemble_weights: Option<Vec<f64>>,
}

#[pymethods]
impl PyPowerResult {
    fn __repr__(&self) -> String {
        format!(
            "PowerResult(method={}, mde_pct={:?}, n_windows={})",
            self.method, self.mde_pct, self.n_windows
        )
    }
}

/// Design diagnostics, exposed to Python.
#[pyclass(name = "GeoDiagnostics", module = "panelkit._panelkit", frozen)]
#[derive(Clone)]
pub struct PyGeoDiagnostics {
    #[pyo3(get)]
    pub holdout_pct: f64,
    #[pyo3(get)]
    pub pre_fit_rel: f64,
    #[pyo3(get)]
    pub improvement_vs_naive: f64,
    #[pyo3(get)]
    pub seasonality_strength: f64,
    #[pyo3(get)]
    pub stability_score: f64,
    #[pyo3(get)]
    pub confidence: f64,
    #[pyo3(get)]
    pub warnings: Vec<String>,
}

#[pymethods]
impl PyGeoDiagnostics {
    fn __repr__(&self) -> String {
        format!(
            "GeoDiagnostics(confidence={:.0}, holdout={:.1}%, n_warnings={})",
            self.confidence,
            100.0 * self.holdout_pct,
            self.warnings.len()
        )
    }
}

/// One ranked candidate treatment-market set.
#[pyclass(name = "MarketCandidate", module = "panelkit._panelkit", frozen)]
#[derive(Clone)]
pub struct PyMarketCandidate {
    #[pyo3(get)]
    pub treated: Vec<usize>,
    #[pyo3(get)]
    pub power_at_target: f64,
    #[pyo3(get)]
    pub mde_pct: Option<f64>,
    #[pyo3(get)]
    pub holdout_pct: f64,
    #[pyo3(get)]
    pub pre_fit_rel: f64,
    #[pyo3(get)]
    pub stability_score: f64,
    #[pyo3(get)]
    pub confidence: f64,
    #[pyo3(get)]
    pub score: f64,
}

#[pymethods]
impl PyMarketCandidate {
    fn __repr__(&self) -> String {
        format!(
            "MarketCandidate(treated={:?}, power={:.2}, confidence={:.0}, score={:.3})",
            self.treated, self.power_at_target, self.confidence, self.score
        )
    }
}

/// One 2×2 comparison in a Goodman-Bacon decomposition.
#[pyclass(name = "BaconComponent", module = "panelkit._panelkit", frozen)]
#[derive(Clone)]
pub struct PyBaconComponent {
    /// "treated_vs_untreated", "earlier_vs_later", or "later_vs_earlier_forbidden".
    #[pyo3(get)]
    pub kind: String,
    #[pyo3(get)]
    pub treated_cohort: usize,
    #[pyo3(get)]
    pub comparison_cohort: Option<usize>,
    #[pyo3(get)]
    pub weight: f64,
    #[pyo3(get)]
    pub estimate: f64,
}

#[pymethods]
impl PyBaconComponent {
    fn __repr__(&self) -> String {
        format!(
            "BaconComponent(kind={}, treated={}, comparison={:?}, weight={:.4}, estimate={:.4})",
            self.kind, self.treated_cohort, self.comparison_cohort, self.weight, self.estimate
        )
    }
}

/// Result of a Goodman-Bacon decomposition.
#[pyclass(name = "BaconResult", module = "panelkit._panelkit", frozen)]
#[derive(Clone)]
pub struct PyBaconResult {
    /// Weighted-average estimate `Σ wᵢ βᵢ` — equals the TWFE coefficient.
    #[pyo3(get)]
    pub twfe: f64,
    /// Total weight on forbidden (later-vs-earlier) comparisons.
    #[pyo3(get)]
    pub forbidden_weight: f64,
    /// All 2×2 comparisons.
    #[pyo3(get)]
    pub components: Vec<PyBaconComponent>,
}

#[pymethods]
impl PyBaconResult {
    fn __repr__(&self) -> String {
        format!(
            "BaconResult(twfe={:.6}, forbidden_weight={:.4}, n_components={})",
            self.twfe,
            self.forbidden_weight,
            self.components.len()
        )
    }
}
