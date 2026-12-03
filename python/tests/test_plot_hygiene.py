"""Plotting must not touch the caller's matplotlib state.

panelkit builds every figure with the object-oriented ``Figure`` API: it never
switches the backend, never registers figures with pyplot (so a returned figure
displays once in Jupyter, and saving in a loop leaks nothing), and never leaves
rcParams modified.
"""

import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")

from panelkit import CallawaySantAnna  # noqa: E402
from panelkit.design import GeoDesign  # noqa: E402


def _geo_panel(n=16, t=48, seed=3):
    rng = np.random.default_rng(seed)
    f = np.cumsum(rng.normal(0.0, 1.0, t))
    return 100.0 + rng.uniform(0.5, 1.5, (n, 1)) * f + rng.normal(0.0, 0.5, (n, t))


def _figures(tmp_path):
    Y = _geo_panel()
    d = GeoDesign(Y)
    rep = d.evaluate([0], treat_start=40, methods=["SC", "SDID"])
    yield "power", lambda p: d.power([0], test_len=6, lifts=[0.0, 0.05, 0.1],
                                     methods=["SC"]).plot(p)
    yield "diagnose", lambda p: d.diagnose([0], test_len=6).plot(p)
    yield "multi_cell", lambda p: d.multi_cell({"A": [0], "B": [1]}, test_len=6).plot(p)
    yield "evaluate", rep.plot
    yield "effect_over_time", rep.plot_effect_over_time
    yield "scenarios", lambda p: d.recommend(test_lengths=[6], n_geos_options=[1],
                                             target_lift=0.1, n_candidates=6).plot(p)
    yc = Y[:, :12].copy()
    yc[:4, 6:] += 3.0
    yield "event_study", CallawaySantAnna().fit(yc, [6] * 4 + [-1] * 12).plot


def test_plots_leave_matplotlib_state_alone(tmp_path):
    import matplotlib.pyplot as plt

    mpl.use("svg")  # a non-default backend that a forced switch would clobber
    before_rc = dict(mpl.rcParams)
    try:
        for name, render in _figures(tmp_path):
            out = tmp_path / f"{name}.png"
            fig = render(str(out))
            assert out.stat().st_size > 0, name
            assert fig is not None, name
            assert mpl.get_backend().lower() == "svg", f"{name} switched the backend"
            assert plt.get_fignums() == [], f"{name} registered a pyplot figure"
            changed = {k for k, v in mpl.rcParams.items() if before_rc.get(k) != v}
            assert not changed, f"{name} mutated rcParams: {sorted(changed)}"
    finally:
        mpl.use("Agg")
