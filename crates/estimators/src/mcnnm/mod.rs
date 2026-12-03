//! Matrix completion estimators.

pub mod softimpute;

pub use softimpute::{McnnmConfig, fit as fit_mcnnm, fit_at as fit_mcnnm_at};
