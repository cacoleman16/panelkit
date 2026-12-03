"""Type stubs for the compiled Rust extension `panelkit._panelkit`.

Kept in sync with the binding by `python -m mypy.stubtest panelkit._panelkit`
(run in CI). The result classes are frozen and cannot be subclassed.
"""

from collections.abc import Sequence
from typing import final

import numpy as np
import numpy.typing as npt

__all__ = [
    "version",
    "fit_sc",
    "fit_asc",
    "fit_sdid",
    "fit_fp",
    "fit_rsc",
    "fit_mcnnm",
    "fit_cpasc",
    "bootstrap_mean",
    "fit_many",
    "fit_twfe_py",
    "fit_callaway_py",
    "fit_sunab_py",
    "bacon_decompose_py",
    "geo_power",
    "geo_power_ensemble",
    "geo_diagnostics",
    "geo_select",
    "PowerResult",
    "GeoDiagnostics",
    "MarketCandidate",
    "SCResult",
    "CPASCResult",
    "DiDResult",
    "BaconComponent",
    "BaconResult",
]

_F64Matrix = npt.NDArray[np.float64]

# ---------------------------------------------------------------- results

@final
class SCResult:
    @property
    def att(self) -> float: ...
    @property
    def att_path(self) -> list[float]: ...
    @property
    def counterfactual(self) -> list[float]: ...
    @property
    def treated_post(self) -> list[float]: ...
    @property
    def weights(self) -> list[float]: ...
    @property
    def donor_ids(self) -> list[int]: ...
    @property
    def pre_rmspe(self) -> float: ...
    @property
    def post_rmspe(self) -> float: ...
    @property
    def p_value(self) -> float | None: ...
    @property
    def se(self) -> float | None: ...
    @property
    def ci_lower(self) -> float | None: ...
    @property
    def ci_upper(self) -> float | None: ...
    @property
    def inference_distribution(self) -> list[float] | None: ...
    @property
    def placebo_atts(self) -> list[float] | None: ...

@final
class CPASCResult:
    @property
    def att(self) -> float: ...
    @property
    def p_value(self) -> float: ...
    @property
    def unit_ids(self) -> list[int]: ...
    @property
    def unit_att(self) -> list[float]: ...
    @property
    def unit_mspe(self) -> list[float]: ...
    @property
    def unit_weight(self) -> list[float]: ...
    @property
    def pooled_residual(self) -> list[float]: ...
    @property
    def null_residual(self) -> list[float]: ...
    @property
    def t0(self) -> int: ...

@final
class DiDResult:
    @property
    def att(self) -> float: ...
    @property
    def se(self) -> float: ...
    @property
    def event_time(self) -> list[int]: ...
    @property
    def event_att(self) -> list[float]: ...
    @property
    def event_se(self) -> list[float]: ...
    @property
    def event_lo(self) -> list[float]: ...
    @property
    def event_hi(self) -> list[float]: ...
    @property
    def band_crit(self) -> float | None: ...
    @property
    def group_cohort(self) -> list[int]: ...
    @property
    def group_att(self) -> list[float]: ...
    @property
    def group_se(self) -> list[float]: ...
    @property
    def overall_group_att(self) -> float | None: ...
    @property
    def overall_group_se(self) -> float | None: ...

@final
class BaconComponent:
    @property
    def kind(self) -> str: ...
    @property
    def treated_cohort(self) -> int: ...
    @property
    def comparison_cohort(self) -> int | None: ...
    @property
    def weight(self) -> float: ...
    @property
    def estimate(self) -> float: ...

@final
class BaconResult:
    @property
    def twfe(self) -> float: ...
    @property
    def forbidden_weight(self) -> float: ...
    @property
    def components(self) -> list[BaconComponent]: ...

@final
class PowerResult:
    @property
    def method(self) -> str: ...
    @property
    def lifts(self) -> list[float]: ...
    @property
    def power(self) -> list[float]: ...
    @property
    def est_mean(self) -> list[float]: ...
    @property
    def est_lo(self) -> list[float]: ...
    @property
    def est_hi(self) -> list[float]: ...
    @property
    def mde_pct(self) -> float | None: ...
    @property
    def mde_abs_per_period(self) -> float | None: ...
    @property
    def mde_cumulative(self) -> float | None: ...
    @property
    def crit(self) -> float: ...
    @property
    def se_null(self) -> float: ...
    @property
    def n_windows(self) -> int: ...
    @property
    def ensemble_weights(self) -> list[float] | None: ...

@final
class GeoDiagnostics:
    @property
    def holdout_pct(self) -> float: ...
    @property
    def pre_fit_rel(self) -> float: ...
    @property
    def improvement_vs_naive(self) -> float: ...
    @property
    def seasonality_strength(self) -> float: ...
    @property
    def stability_score(self) -> float: ...
    @property
    def confidence(self) -> float: ...
    @property
    def warnings(self) -> list[str]: ...

@final
class MarketCandidate:
    @property
    def treated(self) -> list[int]: ...
    @property
    def power_at_target(self) -> float: ...
    @property
    def mde_pct(self) -> float | None: ...
    @property
    def holdout_pct(self) -> float: ...
    @property
    def pre_fit_rel(self) -> float: ...
    @property
    def stability_score(self) -> float: ...
    @property
    def confidence(self) -> float: ...
    @property
    def score(self) -> float: ...

# ---------------------------------------------------- synthetic control

def version() -> str: ...
def fit_sc(
    y: _F64Matrix,
    treated: Sequence[int],
    treat_time: int,
    ridge: float = 0.0,
    placebo: bool = False,
    level: float = 0.95,
    penalty: float = 0.0,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> SCResult: ...
def fit_asc(
    y: _F64Matrix,
    treated: Sequence[int],
    treat_time: int,
    sc_ridge: float = 0.0,
    aug_lambda: float | None = None,
    placebo: bool = False,
    level: float = 0.95,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> SCResult: ...
def fit_sdid(
    y: _F64Matrix,
    treated: Sequence[int],
    treat_time: int,
    zeta_scale: float = 1.0,
    inference: str = "none",
    level: float = 0.95,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> SCResult: ...
def fit_fp(
    y: _F64Matrix,
    treated: Sequence[int],
    treat_time: int,
    ridge: float = 0.0,
    placebo: bool = False,
    level: float = 0.95,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> SCResult: ...
def fit_rsc(
    y: _F64Matrix,
    treated: Sequence[int],
    treat_time: int,
    rank: int | None = None,
    energy: float = 0.999,
    ridge: float = 0.0,
    placebo: bool = False,
    level: float = 0.95,
) -> SCResult: ...
def fit_mcnnm(
    y: _F64Matrix,
    treated: Sequence[int],
    treat_time: int,
    lambda_: float | None = None,
    max_iter: int = 200,
    tol: float = 1e-5,
    seed: int = 0,
    max_rank: int | None = None,
) -> SCResult: ...
def fit_cpasc(
    y: _F64Matrix,
    treated: Sequence[int],
    treat_time: int,
    mode: str = "mspe",
    n_strata: int = 3,
    block_len: int | None = None,
    sc_ridge: float = 0.0,
    aug_lambda: float | None = None,
) -> CPASCResult: ...
def bootstrap_mean(
    series: Sequence[float],
    kind: str = "block",
    block_len: int = 4,
    n_reps: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]: ...
def fit_many(
    y3: npt.NDArray[np.float64],
    treated: Sequence[int],
    treat_time: int,
    method: str = "sc",
    ridge: float = 0.0,
    zeta_scale: float = 1.0,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    penalty: float = 0.0,
    aug_lambda: float | None = None,
    rank: int | None = None,
    energy: float = 0.999,
) -> npt.NDArray[np.float64]: ...

# ------------------------------------------------ difference-in-differences

def fit_twfe_py(y: _F64Matrix, cohorts: Sequence[int]) -> DiDResult: ...
def fit_callaway_py(
    y: _F64Matrix,
    cohorts: Sequence[int],
    control: str = "never",
    covariates: _F64Matrix | None = None,
    anticipation: int = 0,
    bands: bool = False,
    n_reps: int = 999,
    seed: int = 0,
    level: float = 0.95,
) -> DiDResult: ...
def fit_sunab_py(y: _F64Matrix, cohorts: Sequence[int]) -> DiDResult: ...
def bacon_decompose_py(y: _F64Matrix, cohorts: Sequence[int]) -> BaconResult: ...

# ------------------------------------------------------------- geo design

def geo_power(
    y: _F64Matrix,
    treated: Sequence[int],
    test_len: int,
    lifts: Sequence[float],
    method: str = "sdid",
    alpha: float = 0.1,
    target_power: float = 0.8,
    min_pre: int = 0,
    lookback: int | None = None,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> PowerResult: ...
def geo_power_ensemble(
    y: _F64Matrix,
    treated: Sequence[int],
    test_len: int,
    lifts: Sequence[float],
    alpha: float = 0.1,
    target_power: float = 0.8,
    min_pre: int = 0,
    lookback: int | None = None,
    weights: Sequence[float] | None = None,
    members: Sequence[str] | None = None,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> PowerResult: ...
def geo_diagnostics(y: _F64Matrix, treated: Sequence[int], test_len: int) -> GeoDiagnostics: ...
def geo_select(
    y: _F64Matrix,
    eligible: Sequence[int],
    max_treated: int,
    test_len: int,
    target_lift: float,
    method: str = "sdid",
    alpha: float = 0.1,
    target_power: float = 0.8,
    min_pre: int = 0,
    n_candidates: int = 200,
    seed: int = 0,
    exact_size: int | None = None,
    lookback: int | None = None,
    include: Sequence[int] | None = None,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> list[MarketCandidate]: ...
