//! Python bindings for panelkit. This crate is the *only* place that depends on
//! `pyo3`/`numpy`; the numerical core and estimators stay Python-agnostic.

use pyo3::prelude::*;

mod api_did;
mod api_geo;
mod api_sc;
mod convert;
mod results;
mod validate;

/// The panelkit version string.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// The compiled extension module `panelkit._panelkit`.
///
/// `gil_used = false` declares the module safe for free-threaded CPython
/// (3.14t+), so importing it does not re-enable the GIL. That holds because
/// every result class is a `frozen` (immutable) pyclass, the numerical core has
/// no global mutable state, and each entry point copies its input array before
/// detaching from the interpreter.
#[pymodule(gil_used = false)]
fn _panelkit(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(api_sc::fit_sc, m)?)?;
    m.add_function(wrap_pyfunction!(api_sc::fit_asc, m)?)?;
    m.add_function(wrap_pyfunction!(api_sc::fit_sdid, m)?)?;
    m.add_function(wrap_pyfunction!(api_sc::fit_fp, m)?)?;
    m.add_function(wrap_pyfunction!(api_sc::fit_rsc, m)?)?;
    m.add_function(wrap_pyfunction!(api_sc::fit_mcnnm, m)?)?;
    m.add_function(wrap_pyfunction!(api_sc::fit_cpasc, m)?)?;
    m.add_function(wrap_pyfunction!(api_sc::bootstrap_mean, m)?)?;
    m.add_function(wrap_pyfunction!(api_sc::fit_many, m)?)?;
    m.add_function(wrap_pyfunction!(api_did::fit_twfe_py, m)?)?;
    m.add_function(wrap_pyfunction!(api_did::fit_callaway_py, m)?)?;
    m.add_function(wrap_pyfunction!(api_did::fit_sunab_py, m)?)?;
    m.add_function(wrap_pyfunction!(api_did::bacon_decompose_py, m)?)?;
    m.add_function(wrap_pyfunction!(api_geo::geo_power, m)?)?;
    m.add_function(wrap_pyfunction!(api_geo::geo_power_ensemble, m)?)?;
    m.add_function(wrap_pyfunction!(api_geo::geo_diagnostics, m)?)?;
    m.add_function(wrap_pyfunction!(api_geo::geo_select, m)?)?;
    m.add_class::<results::PyPowerResult>()?;
    m.add_class::<results::PyGeoDiagnostics>()?;
    m.add_class::<results::PyMarketCandidate>()?;
    m.add_class::<results::PyScResult>()?;
    m.add_class::<results::PyCpascResult>()?;
    m.add_class::<results::PyDidResult>()?;
    m.add_class::<results::PyBaconComponent>()?;
    m.add_class::<results::PyBaconResult>()?;
    Ok(())
}
