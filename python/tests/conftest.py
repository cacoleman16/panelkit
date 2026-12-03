"""Shared pytest configuration."""

import os

# Render figures headlessly on every CI runner. The library itself never picks
# a backend (it builds figures with the object-oriented API), so this belongs to
# the test session, not to panelkit.
os.environ.setdefault("MPLBACKEND", "Agg")
