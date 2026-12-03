"""Python-layer tests for the DiD family, including TWFE bias under staggered
heterogeneous adoption."""

import numpy as np
import pytest

from panelkit import TWFE, CallawaySantAnna, GoodmanBacon, SunAbraham


def staggered(eff_early, eff_late, seed=0):
    rng = np.random.default_rng(seed)
    per_group, T = 25, 16
    N = per_group * 3
    g1, g2 = 5, 10
    unit_fe = 3.0 + rng.normal(size=N)
    time_fe = np.cumsum(0.05 * rng.normal(size=T))
    treat_start, Y = [], np.zeros((N, T))
    es = ec = 0.0
    for i in range(N):
        grp = i // per_group
        start, eff = {0: (None, 0.0), 1: (g1, eff_early), 2: (g2, eff_late)}[grp]
        treat_start.append(-1 if start is None else start)
        for t in range(T):
            v = unit_fe[i] + time_fe[t] + 0.1 * rng.normal()
            if start is not None and t >= start:
                v += eff
                es += eff
                ec += 1
            Y[i, t] = v
    return Y, treat_start, es / ec


def test_callaway_recovers_truth():
    Y, ts, true_att = staggered(1.0, 5.0, seed=1)
    res = CallawaySantAnna().fit(Y, ts)
    assert abs(res.att - true_att) < 0.4
    assert res.se > 0
    assert len(res.event_time) == len(res.event_att) == len(res.event_se)


def test_sunab_recovers_truth():
    Y, ts, true_att = staggered(1.0, 5.0, seed=2)
    res = SunAbraham().fit(Y, ts)
    assert abs(res.att - true_att) < 0.4


def test_twfe_more_biased_than_modern():
    Y, ts, true_att = staggered(1.0, 8.0, seed=3)
    twfe = TWFE().fit(Y, ts).att
    cs = CallawaySantAnna().fit(Y, ts).att
    assert abs(twfe - true_att) > abs(cs - true_att)


def test_none_means_never_treated():
    # Accept None as never-treated marker.
    Y, ts, true_att = staggered(2.0, 2.0, seed=4)
    ts2 = [None if c < 0 else c for c in ts]
    res = CallawaySantAnna().fit(Y, ts2)
    assert abs(res.att - true_att) < 0.4


def test_callaway_not_yet_treated():
    Y, ts, true_att = staggered(1.0, 5.0, seed=7)
    res = CallawaySantAnna(control_group="notyet").fit(Y, ts)
    assert abs(res.att - true_att) < 0.4


def test_callaway_bad_control_raises():
    Y, ts, _ = staggered(1.0, 5.0, seed=8)
    with pytest.raises(ValueError):
        CallawaySantAnna(control_group="bogus").fit(Y, ts)


def test_callaway_covariate_adjustment_runs():
    Y, ts, true_att = staggered(2.0, 2.0, seed=9)
    n = Y.shape[0]
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 2))            # 2 unit covariates
    res = CallawaySantAnna().fit(Y, ts, covariates=X)
    assert abs(res.att - true_att) < 0.6   # adjustment shouldn't break recovery
    # 1-D covariate also accepted
    res1 = CallawaySantAnna().fit(Y, ts, covariates=X[:, 0])
    assert res1.att == res1.att  # not NaN


def test_callaway_covariate_shape_check():
    Y, ts, _ = staggered(2.0, 2.0, seed=10)
    with pytest.raises(ValueError):
        CallawaySantAnna().fit(Y, ts, covariates=np.zeros((3, 2)))  # wrong N


def test_bacon_reproduces_twfe():
    Y, ts, _ = staggered(1.0, 8.0, seed=5)
    twfe = TWFE().fit(Y, ts).att
    bacon = GoodmanBacon().fit(Y, ts)
    assert abs(bacon.twfe - twfe) < 1e-9
    assert sum(c.weight for c in bacon.components) == pytest.approx(1.0)


def test_bacon_has_forbidden_weight():
    Y, ts, _ = staggered(1.0, 8.0, seed=6)
    bacon = GoodmanBacon().fit(Y, ts)
    assert bacon.forbidden_weight > 0.0
    kinds = {c.kind for c in bacon.components}
    assert "later_vs_earlier_forbidden" in kinds


def test_unidentified_staggered_designs_raise_instead_of_reporting_zero():
    """Every unit adopts at period 3 and nobody is left to compare against:
    the effect is not identified. TWFE already refused; C&S (not-yet-treated)
    and Goodman-Bacon used to report a confident att = 0 ± 0."""
    from panelkit import TWFE, CallawaySantAnna, GoodmanBacon

    rng = np.random.default_rng(0)
    y = rng.normal(size=(8, 10)).cumsum(axis=1)
    y[:, 3:] += 10.0
    starts = [3] * 8
    for est in (TWFE(), CallawaySantAnna(control_group="notyet"), GoodmanBacon()):
        with pytest.raises(ValueError, match="identif"):
            est.fit(y, starts)


def test_cs_covariate_adjustment_is_invariant_to_covariate_units():
    """Rescaling a covariate (GDP in dollars vs trillions) must not change the
    regression-adjusted ATT. A scale-dependent rank threshold in the QR solve
    used to zero the large-unit covariate's coefficient."""
    from panelkit import CallawaySantAnna

    rng = np.random.default_rng(3)
    n, t = 60, 8
    gdp_t = rng.uniform(5.0, 15.0, n)                 # trillions
    share = rng.uniform(0.2, 0.8, n)
    starts = np.where(np.arange(n) < 30, 4, -1)
    y = (rng.normal(size=(n, t)) * 0.3 + np.arange(t) * (0.2 + 0.05 * gdp_t[:, None])
         + 3.0 * share[:, None] * np.arange(t))
    y[starts == 4, 4:] += 1.0
    cs = CallawaySantAnna()
    a_trn = cs.fit(y, starts, covariates=np.c_[gdp_t, share]).att
    a_usd = cs.fit(y, starts, covariates=np.c_[gdp_t * 1e12, share]).att
    assert a_usd == pytest.approx(a_trn, rel=1e-6)
