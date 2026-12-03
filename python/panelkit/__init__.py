"""panelkit — fast, from-scratch causal-inference estimators for panel data.

The compiled core lives in :mod:`panelkit._panelkit` (Rust, via PyO3). This
package re-exports a small, sklearn-style Python surface on top of it.
"""

from ._panelkit import version as _version
from .design import GeoDesign
from .estimators import (
    CPASC,
    MCNNM,
    TWFE,
    AugmentedSC,
    CallawaySantAnna,
    DemeanedSC,
    GoodmanBacon,
    RobustSC,
    SunAbraham,
    SyntheticControl,
    SyntheticDiD,
)

__all__ = [
    "__version__",
    "GeoDesign",
    "SyntheticControl",
    "AugmentedSC",
    "SyntheticDiD",
    "DemeanedSC",
    "RobustSC",
    "MCNNM",
    "CPASC",
    "TWFE",
    "CallawaySantAnna",
    "SunAbraham",
    "GoodmanBacon",
]

__version__ = _version()
