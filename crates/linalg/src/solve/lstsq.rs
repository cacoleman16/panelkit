//! Ordinary and ridge least squares.
//!
//! [`ols`] uses Householder QR with aliasing (stable, the default for design
//! matrices that may be ill-conditioned or rank-deficient). [`ols_normal`] and
//! [`ridge`] use the Cholesky-on-Gram route, which is faster and is the natural
//! form for ridge (`XᵀX + λI` is SPD by construction).

use crate::error::{LinalgError, Result};
use crate::factor::cholesky::Cholesky;
use crate::matrix::Mat;
use crate::ops::matmul::{matvec, matvec_t, syrk_ata};
use crate::ops::norms::nrm2;
use crate::ops::transform::Householder;

/// A column is aliased when the part of it orthogonal to the columns already
/// accepted is below this fraction of its own norm. Relative to the column
/// itself, so the decision is invariant to each column's units.
const ALIAS_TOL: f64 = 1e-10;

/// Solve `min_b ‖X b − y‖₂`. `X` is `n×p` with `n >= p`.
///
/// Householder QR that processes columns in order and **aliases** any column
/// lying (numerically) in the span of the columns before it — R's `lm`
/// convention: an aliased column gets coefficient 0 and consumes no pivot row,
/// so the other coefficients are the exact least-squares fit of the reduced
/// design. The test is relative to each column's own norm, so a full-rank
/// design whose columns differ by many orders of magnitude (dollars next to
/// shares) is never mistaken for a rank-deficient one. All-zero columns are
/// aliased too.
pub fn ols(x: &Mat, y: &[f64]) -> Result<Vec<f64>> {
    let (m, n) = (x.rows(), x.cols());
    if m < n {
        return Err(LinalgError::DimMismatch {
            expected: n,
            got: m,
        });
    }
    if y.len() != m {
        return Err(LinalgError::DimMismatch {
            expected: m,
            got: y.len(),
        });
    }
    let mut a = x.clone();
    let mut b = y.to_vec();
    // `accepted[i]` is the original column whose pivot sits in row i.
    let mut accepted: Vec<usize> = Vec::with_capacity(n);
    for j in 0..n {
        let k = accepted.len(); // rows already used as pivots
        let norm_j = nrm2(x.col(j));
        let tail_norm = nrm2(&a.col(j)[k..]);
        if norm_j == 0.0 || tail_norm <= ALIAS_TOL * norm_j {
            continue; // aliased: in the span of the accepted columns
        }
        let h = Householder::new(&a.col(j)[k..]);
        if h.beta != 0.0 {
            let reflect = |v: &mut [f64]| {
                let w = h.beta * h.v.iter().zip(v.iter()).map(|(p, q)| p * q).sum::<f64>();
                for (vi, hi) in v.iter_mut().zip(&h.v) {
                    *vi -= w * hi;
                }
            };
            for c in (j + 1)..n {
                reflect(&mut a.col_mut(c)[k..]);
            }
            reflect(&mut b[k..]);
        }
        a.set(k, j, h.alpha); // R[k, k] (nonzero: |alpha| = tail_norm > 0)
        accepted.push(j);
    }
    // Back-substitute the r×r triangle R[i, l] = a[i, accepted[l]].
    let r = accepted.len();
    let mut z = vec![0.0; r];
    for i in (0..r).rev() {
        let mut s = b[i];
        for l in (i + 1)..r {
            s -= a.get(i, accepted[l]) * z[l];
        }
        z[i] = s / a.get(i, accepted[i]);
    }
    let mut coef = vec![0.0; n];
    for (l, &j) in accepted.iter().enumerate() {
        coef[j] = z[l];
    }
    Ok(coef)
}

/// OLS via the normal equations `XᵀX b = Xᵀy` (Cholesky). Faster than QR but
/// squares the condition number — prefer [`ols`] when conditioning is in doubt.
pub fn ols_normal(x: &Mat, y: &[f64]) -> Result<Vec<f64>> {
    let xtx = syrk_ata(x);
    let xty = matvec_t(x, y);
    let chol = Cholesky::new(&xtx)?;
    Ok(chol.solve_vec(&xty))
}

/// Result of a ridge fit, carrying the coefficients and enough to reproduce
/// fitted values / residuals.
pub struct RidgeFit {
    pub coef: Vec<f64>,
}

impl RidgeFit {
    /// Fitted values `X b`.
    pub fn fitted(&self, x: &Mat) -> Vec<f64> {
        matvec(x, &self.coef)
    }

    /// Residuals `y − X b`.
    pub fn residuals(&self, x: &Mat, y: &[f64]) -> Vec<f64> {
        let f = self.fitted(x);
        y.iter().zip(f.iter()).map(|(a, b)| a - b).collect()
    }

    /// Residual sum of squares.
    pub fn rss(&self, x: &Mat, y: &[f64]) -> f64 {
        let r = self.residuals(x, y);
        nrm2(&r).powi(2)
    }
}

/// Ridge regression: `b = (XᵀX + λI)⁻¹ Xᵀy`, solved (not inverted) via Cholesky.
pub fn ridge(x: &Mat, y: &[f64], lambda: f64) -> Result<RidgeFit> {
    let xtx = syrk_ata(x);
    let xty = matvec_t(x, y);
    let chol = Cholesky::new_ridge(&xtx, lambda)?;
    Ok(RidgeFit {
        coef: chol.solve_vec(&xty),
    })
}
