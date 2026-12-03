//! The difference-in-differences family: two-way fixed effects, Callaway &
//! Sant'Anna group-time ATTs, and the Sun & Abraham interaction-weighted event
//! study.

pub mod bacon;
pub mod callaway;
pub mod sunab;
pub mod twfe;

pub use bacon::{BaconComponent, BaconKind, BaconResult, decompose as bacon_decompose};
pub use callaway::{
    AggEffect, ControlGroup, CsResult, GroupTimeAtt, fit as fit_callaway,
    fit_with as fit_callaway_with, fit_with_anticipation as fit_callaway_with_anticipation,
};
pub use sunab::{SaResult, fit as fit_sunab};
pub use twfe::{TwfeFit, fit as fit_twfe, treatment_matrix};
