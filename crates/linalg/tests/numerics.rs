//! Correctness gate for the from-scratch numerical core.
//!
//! Strategy: known-answer cases by hand, structural property checks on random
//! matrices, and the SVD cross-oracle (one-sided Jacobi vs the Gram-eig path).

#![allow(clippy::needless_range_loop)]

use panelkit_linalg::factor::cholesky::Cholesky;
use panelkit_linalg::factor::eig_sym::SymEig;
use panelkit_linalg::factor::qr::Qr;
use panelkit_linalg::factor::svd::Svd;
use panelkit_linalg::factor::svd_gram::{singular_values_via_gram, svd_via_gram};
use panelkit_linalg::matrix::Mat;
use panelkit_linalg::ops::matmul::{matmul, matvec};
use panelkit_linalg::ops::norms::frobenius;
use panelkit_linalg::opt::simplex::{
    WeightBounds, project_bounded_simplex, project_simplex, sc_weights, sc_weights_bounded,
    solve_bounded, solve_fw, solve_pg,
};
use panelkit_linalg::opt::softthresh::svt;
use panelkit_linalg::rng::Xoshiro256pp;

const TOL: f64 = 1e-9;

fn rand_mat(rng: &mut Xoshiro256pp, r: usize, c: usize) -> Mat {
    let mut m = Mat::zeros(r, c);
    for v in m.as_mut_slice().iter_mut() {
        *v = rng.next_normal();
    }
    m
}

fn diff_frob(a: &Mat, b: &Mat) -> f64 {
    assert_eq!(a.shape(), b.shape());
    let mut acc = 0.0;
    for (x, y) in a.as_slice().iter().zip(b.as_slice().iter()) {
        acc += (x - y).powi(2);
    }
    acc.sqrt()
}

#[test]
fn gemm_known_answer() {
    let a = Mat::from_row_major(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = Mat::from_row_major(3, 2, &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let c = matmul(&a, &b);
    // [1 2 3]·[7 9 11]ᵀcols → [[58,64],[139,154]]
    assert!((c.get(0, 0) - 58.0).abs() < TOL);
    assert!((c.get(0, 1) - 64.0).abs() < TOL);
    assert!((c.get(1, 0) - 139.0).abs() < TOL);
    assert!((c.get(1, 1) - 154.0).abs() < TOL);
}

#[test]
fn cholesky_reconstructs_and_solves() {
    // SPD matrix A = MᵀM + I.
    let mut rng = Xoshiro256pp::seed_from_u64(1);
    let m = rand_mat(&mut rng, 6, 4);
    let mut a = panelkit_linalg::ops::matmul::syrk_ata(&m);
    for i in 0..4 {
        a.add_to(i, i, 1.0);
    }
    let chol = Cholesky::new(&a).unwrap();
    // L Lᵀ ≈ A
    let l = chol.l();
    let lt = l.transpose();
    let recon = matmul(l, &lt);
    assert!(diff_frob(&recon, &a) < 1e-8, "LLᵀ != A");
    // Solve A x = b.
    let xtrue = vec![1.0, -2.0, 0.5, 3.0];
    let b = matvec(&a, &xtrue);
    let x = chol.solve_vec(&b);
    for i in 0..4 {
        assert!((x[i] - xtrue[i]).abs() < 1e-8);
    }
}

#[test]
fn qr_orthonormal_and_reconstructs() {
    let mut rng = Xoshiro256pp::seed_from_u64(2);
    let a = rand_mat(&mut rng, 7, 4);
    let qr = Qr::new(&a).unwrap();
    let q = qr.q_thin();
    let r = qr.r();
    // QᵀQ ≈ I
    let qtq = panelkit_linalg::ops::matmul::syrk_ata(&q);
    let id = Mat::identity(4);
    assert!(diff_frob(&qtq, &id) < 1e-8, "QᵀQ != I");
    // Q R ≈ A
    let recon = matmul(&q, &r);
    assert!(diff_frob(&recon, &a) < 1e-8, "QR != A");
}

#[test]
fn qr_least_squares_matches_normal_equations() {
    let mut rng = Xoshiro256pp::seed_from_u64(3);
    let x = rand_mat(&mut rng, 20, 3);
    let btrue = vec![2.0, -1.0, 0.5];
    let mut y = matvec(&x, &btrue);
    // Add small noise.
    for yi in y.iter_mut() {
        *yi += 0.01 * rng.next_normal();
    }
    let qr = Qr::new(&x).unwrap();
    let bhat = qr.solve_lstsq(&y);
    let bnorm = panelkit_linalg::solve::lstsq::ols_normal(&x, &y).unwrap();
    for i in 0..3 {
        assert!(
            (bhat[i] - bnorm[i]).abs() < 1e-7,
            "QR vs normal-eq disagree"
        );
    }
}

#[test]
fn svd_reconstructs_and_is_orthonormal() {
    let mut rng = Xoshiro256pp::seed_from_u64(4);
    for &(r, c) in &[(8, 5), (5, 8), (6, 6)] {
        let a = rand_mat(&mut rng, r, c);
        let svd = Svd::new(&a);
        let recon = svd.reconstruct();
        assert!(diff_frob(&recon, &a) < 1e-8, "UΣVᵀ != A for {r}x{c}");
        // Orthonormal U, V columns.
        let utu = panelkit_linalg::ops::matmul::syrk_ata(svd.u());
        let vtv = panelkit_linalg::ops::matmul::syrk_ata(svd.v());
        let k = r.min(c);
        let id = Mat::identity(k);
        assert!(diff_frob(&utu, &id) < 1e-8, "UᵀU != I");
        assert!(diff_frob(&vtv, &id) < 1e-8, "VᵀV != I");
        // Non-increasing singular values.
        let s = svd.singular_values();
        for i in 1..s.len() {
            assert!(s[i] <= s[i - 1] + 1e-12);
        }
    }
}

#[test]
fn svd_cross_oracle_singular_values() {
    // The headline correctness test: one-sided Jacobi vs the Gram-eig path.
    let mut rng = Xoshiro256pp::seed_from_u64(5);
    for _ in 0..10 {
        let a = rand_mat(&mut rng, 9, 6);
        let s_jacobi = Svd::new(&a).singular_values().to_vec();
        let s_gram = singular_values_via_gram(&a);
        for i in 0..s_jacobi.len() {
            assert!(
                (s_jacobi[i] - s_gram[i]).abs() < 1e-9,
                "singular value {i} disagrees: {} vs {}",
                s_jacobi[i],
                s_gram[i]
            );
        }
    }
}

#[test]
fn svd_known_diagonal() {
    // A diagonal matrix has its diagonal as singular values (up to sign/order).
    let a = Mat::from_row_major(3, 3, &[3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0]);
    let s = Svd::new(&a).singular_values().to_vec();
    assert!((s[0] - 3.0).abs() < TOL);
    assert!((s[1] - 2.0).abs() < TOL);
    assert!((s[2] - 1.0).abs() < TOL);
}

#[test]
fn svd_gram_full_reconstructs() {
    let mut rng = Xoshiro256pp::seed_from_u64(55);
    let a = rand_mat(&mut rng, 7, 4);
    let (u, s, v) = svd_via_gram(&a);
    let recon = u.clone();
    // Build U Σ Vᵀ manually.
    let mut us = u;
    for t in 0..s.len() {
        let col = us.col_mut(t);
        for x in col.iter_mut() {
            *x *= s[t];
        }
    }
    let recon2 = matmul(&us, &v.transpose());
    let _ = recon;
    assert!(diff_frob(&recon2, &a) < 1e-8, "Gram SVD reconstruct failed");
}

#[test]
fn sym_eig_reconstructs() {
    let mut rng = Xoshiro256pp::seed_from_u64(6);
    let m = rand_mat(&mut rng, 5, 5);
    // Symmetrize.
    let mut a = Mat::zeros(5, 5);
    for i in 0..5 {
        for j in 0..5 {
            a.set(i, j, 0.5 * (m.get(i, j) + m.get(j, i)));
        }
    }
    let eig = SymEig::new(&a);
    let v = eig.vectors();
    let vals = eig.values();
    // V Λ Vᵀ ≈ A
    let mut vl = v.clone();
    for t in 0..5 {
        let col = vl.col_mut(t);
        for x in col.iter_mut() {
            *x *= vals[t];
        }
    }
    let recon = matmul(&vl, &v.transpose());
    assert!(diff_frob(&recon, &a) < 1e-8, "VΛVᵀ != A");
}

#[test]
fn sym_eig_known_2x2() {
    // [[2,1],[1,2]] has eigenvalues 3 and 1.
    let a = Mat::from_row_major(2, 2, &[2.0, 1.0, 1.0, 2.0]);
    let eig = SymEig::new(&a);
    let vals = eig.values();
    assert!((vals[0] - 3.0).abs() < TOL);
    assert!((vals[1] - 1.0).abs() < TOL);
}

#[test]
fn simplex_projection_basic() {
    let p = project_simplex(&[0.5, 0.1, 0.4]);
    let sum: f64 = p.iter().sum();
    assert!((sum - 1.0).abs() < TOL);
    assert!(p.iter().all(|&x| x >= -TOL));
    // Already on simplex → unchanged.
    let q = project_simplex(&[0.2, 0.3, 0.5]);
    assert!((q[0] - 0.2).abs() < 1e-9 && (q[2] - 0.5).abs() < 1e-9);
    // Negative entries get clipped, mass redistributed.
    let r = project_simplex(&[-1.0, 2.0, -1.0]);
    assert!((r[1] - 1.0).abs() < 1e-9);
    assert!(r[0].abs() < 1e-9 && r[2].abs() < 1e-9);
}

#[test]
fn sc_weights_recover_planted_convex_combo() {
    // Build donors whose convex combination exactly reproduces the target in the
    // pre-period; SC must recover (close to) the planted weights.
    let mut rng = Xoshiro256pp::seed_from_u64(7);
    let m = 30usize; // pre-periods
    let j = 4usize; // donors
    let y0 = rand_mat(&mut rng, m, j);
    let wtrue = project_simplex(&[0.5, 0.2, 0.0, 0.3]);
    let y = matvec(&y0, &wtrue);
    let sol = sc_weights(&y0, &y, 0.0);
    // Fitted target should match closely.
    let yhat = matvec(&y0, &sol.w);
    let mut err = 0.0;
    for t in 0..m {
        err += (yhat[t] - y[t]).powi(2);
    }
    assert!(
        err.sqrt() < 1e-6,
        "SC pre-fit error too large: {}",
        err.sqrt()
    );
    // Weights on the simplex.
    let sum: f64 = sol.w.iter().sum();
    assert!((sum - 1.0).abs() < 1e-8);
    assert!(sol.w.iter().all(|&x| x >= -1e-9));
}

#[test]
fn simplex_fw_and_pg_agree() {
    let mut rng = Xoshiro256pp::seed_from_u64(8);
    let m = 20usize;
    let j = 5usize;
    let y0 = rand_mat(&mut rng, m, j);
    let y: Vec<f64> = (0..m).map(|_| rng.next_normal()).collect();
    let gram = panelkit_linalg::ops::matmul::syrk_ata(&y0);
    let b = panelkit_linalg::ops::matmul::matvec_t(&y0, &y);
    let fw = solve_fw(&gram, &b, 1e-6, 20000, 1e-12);
    let pg = solve_pg(&gram, &b, 1e-6, 50000, 1e-12);
    // Compare objective values rather than weights (optimum may be on a face).
    let obj = |w: &[f64]| {
        let r = matvec(&y0, w);
        let mut s = 0.0;
        for t in 0..m {
            s += (y[t] - r[t]).powi(2);
        }
        s
    };
    let of = obj(&fw.w);
    let op = obj(&pg.w);
    assert!(
        (of - op).abs() < 1e-5,
        "FW {of} vs PG {op} objective disagree"
    );
}

#[test]
fn svt_thresholds_spectrum() {
    let mut rng = Xoshiro256pp::seed_from_u64(9);
    let a = rand_mat(&mut rng, 6, 6);
    let s = Svd::new(&a).singular_values().to_vec();
    let lambda = s[2]; // threshold between the 3rd and 4th singular value
    let (thr, _nuc) = svt(&a, lambda);
    // The thresholded matrix's singular values must equal max(s - lambda, 0).
    let st = Svd::new(&thr).singular_values().to_vec();
    for i in 0..s.len() {
        let expect = (s[i] - lambda).max(0.0);
        assert!((st[i] - expect).abs() < 1e-7, "SVT spectrum off at {i}");
    }
}

#[test]
fn randomized_svd_recovers_low_rank_spectrum() {
    use panelkit_linalg::factor::randomized::randomized_svd;
    // Build an exactly rank-3 matrix; randomized SVD should match the top-3
    // singular values of the full Jacobi SVD closely.
    let mut rng = Xoshiro256pp::seed_from_u64(101);
    let m = 60;
    let n = 40;
    let r = 3;
    let a_factor = rand_mat(&mut rng, m, r);
    let b_factor = rand_mat(&mut rng, r, n);
    let a = matmul(&a_factor, &b_factor); // rank 3

    let full = Svd::new(&a);
    let rsvd = randomized_svd(&a, r, 8, 2, 42);
    for i in 0..r {
        let rel =
            (rsvd.s[i] - full.singular_values()[i]).abs() / full.singular_values()[i].max(1e-12);
        assert!(
            rel < 1e-6,
            "sv {i}: rand {} vs full {}",
            rsvd.s[i],
            full.singular_values()[i]
        );
    }
    // Reconstruction (no thresholding) recovers A.
    let recon = rsvd.reconstruct_with(&rsvd.s);
    assert!(
        diff_frob(&recon, &a) < 1e-6,
        "randomized reconstruction off"
    );
}

#[test]
fn svt_truncated_matches_full_svt_on_low_rank() {
    use panelkit_linalg::opt::softthresh::{svt, svt_truncated};
    let mut rng = Xoshiro256pp::seed_from_u64(202);
    let a_factor = rand_mat(&mut rng, 50, 4);
    let b_factor = rand_mat(&mut rng, 4, 30);
    let mut a = matmul(&a_factor, &b_factor);
    // add tiny noise so it's near-rank-4
    for v in a.as_mut_slice().iter_mut() {
        *v += 0.001 * rng.next_normal();
    }
    let s = Svd::new(&a).singular_values().to_vec();
    let lambda = s[3] * 0.5;
    let (full_thr, _) = svt(&a, lambda);
    let (trunc_thr, _) = svt_truncated(&a, lambda, 8, 7);
    assert!(
        diff_frob(&full_thr, &trunc_thr) / frobenius(&full_thr) < 1e-3,
        "truncated SVT differs from full SVT"
    );
}

#[test]
fn frobenius_norm_matches_manual() {
    let a = Mat::from_row_major(2, 2, &[3.0, 4.0, 0.0, 0.0]);
    assert!((frobenius(&a) - 5.0).abs() < TOL);
}

// ---------------------------------------------------------------------------
// Scale-robustness regressions: every case below used to return silently
// wrong results (zeroed solutions, identity eigenvectors, wrong singular
// values, oscillating PG iterates) at extreme-but-valid float scales.
// ---------------------------------------------------------------------------

#[test]
fn qr_lstsq_is_scale_invariant_at_tiny_scales() {
    // cond(A) == 1 regardless of units; the rank threshold must be relative.
    // The old absolute 1e-12 floor returned x = 0 here.
    for scale in [1e-13, 1e-30, 1.0, 1e30] {
        let mut a = Mat::zeros(4, 4);
        for i in 0..4 {
            a.set(i, i, scale);
        }
        let b = vec![scale; 4];
        let qr = Qr::new(&a).unwrap();
        let x = qr.solve_lstsq(&b);
        for xi in &x {
            assert!(
                (xi - 1.0).abs() < 1e-10,
                "scale {scale:e}: expected 1.0, got {xi}"
            );
        }
    }
}

#[test]
fn eig_sym_converges_for_tiny_norm_matrices() {
    // ‖A‖ ≈ 3e-16: the old `.max(1.0)` convergence floor accepted the input
    // unrotated (eigenvectors = identity). True pairs: 3e-16 and 1e-16 with
    // ±45° eigenvectors.
    let a = Mat::from_row_major(2, 2, &[2e-16, 1e-16, 1e-16, 2e-16]);
    let eig = SymEig::new(&a);
    let v = eig.values();
    assert!((v[0] - 3e-16).abs() < 1e-22, "λ1 = {}", v[0]);
    assert!((v[1] - 1e-16).abs() < 1e-22, "λ2 = {}", v[1]);
    let vec0 = eig.vectors().col(0);
    assert!(
        (vec0[0].abs() - core::f64::consts::FRAC_1_SQRT_2).abs() < 1e-8,
        "eigenvector not rotated: {vec0:?}"
    );
}

#[test]
fn svd_is_scale_invariant_at_extreme_scales() {
    // σ(c·A) = c·σ(A); the raw Gram accumulation used to overflow at 1e200
    // (inf <= inf → "converged") and flush to zero at 1e-180.
    let phi = (1.0 + 5.0_f64.sqrt()) / 2.0; // singular values of [[1,1],[0,1]]
    for scale in [1e200, 1e-180, 1.0] {
        let a = Mat::from_row_major(2, 2, &[scale, scale, 0.0, scale]);
        let s = Svd::new(&a).singular_values().to_vec();
        assert!(
            (s[0] / scale - phi).abs() < 1e-12,
            "scale {scale:e}: σ1/c = {} (want {phi})",
            s[0] / scale
        );
        assert!(
            (s[1] / scale - 1.0 / phi).abs() < 1e-12,
            "scale {scale:e}: σ2/c = {} (want {})",
            s[1] / scale,
            1.0 / phi
        );
    }
}

#[test]
fn householder_qr_survives_huge_columns() {
    // The unscaled column norm overflowed for entries ≳ 1e154 → R = -inf and
    // lstsq returned 0. hypot-based norms keep it exact.
    let a = Mat::from_row_major(2, 1, &[1e200, 1e200]);
    let qr = Qr::new(&a).unwrap();
    let x = qr.solve_lstsq(&[1e200, 1e200]);
    assert!((x[0] - 1.0).abs() < 1e-12, "got {x:?}");
}

#[test]
fn solve_pg_handles_adversarial_gram() {
    // G's top eigenvector [1,-1]/√2 is orthogonal to PG's deterministic
    // power-iteration start (all-ones), so the old Lipschitz estimate was λ₂
    // (a LOWER bound) and the iteration oscillated to w = [0,1] with
    // objective 1.0. True optimum: w* = [31/60, 29/60], objective ≈ 0.19917.
    let gram = Mat::from_row_major(2, 2, &[2.0, -1.0, -1.0, 2.0]);
    let b = vec![0.1, 0.0];
    let pg = solve_pg(&gram, &b, 0.0, 50_000, 1e-12);
    let fw = solve_fw(&gram, &b, 0.0, 50_000, 1e-12);
    for i in 0..2 {
        assert!(
            (pg.w[i] - fw.w[i]).abs() < 1e-6,
            "PG {:?} != FW {:?}",
            pg.w,
            fw.w
        );
    }
    assert!((pg.w[0] - 31.0 / 60.0).abs() < 1e-6, "w = {:?}", pg.w);
}

#[test]
fn nan_input_does_not_panic_sorters() {
    // NaN must propagate as NaN output, not kill the comparator.
    let a = Mat::from_row_major(2, 2, &[1.0, f64::NAN, 0.0, 1.0]);
    let svd = Svd::new(&a);
    assert!(svd.singular_values().iter().any(|s| s.is_nan()));
    let _ = SymEig::new(&a); // must not panic
    let _ = project_simplex(&[f64::NAN, 0.5]); // must not panic
}

#[test]
#[should_panic(expected = "empty range")]
fn gen_range_zero_panics_in_release_too() {
    Xoshiro256pp::seed_from_u64(0).gen_range(0);
}

#[test]
#[should_panic(expected = "rhs length")]
fn cholesky_solve_rejects_wrong_length_rhs() {
    let a = Mat::from_row_major(2, 2, &[4.0, 1.0, 1.0, 3.0]);
    let chol = Cholesky::new(&a).unwrap();
    let _ = chol.solve_vec(&[1.0, 2.0, 77.0, -5.0]);
}

#[test]
#[should_panic(expected = "square")]
fn eig_sym_rejects_non_square_in_release_too() {
    let a = Mat::from_row_major(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let _ = SymEig::new(&a);
}

// ---------------------------------------------------------------------------
// Bounded ("capped") simplex weights.
// ---------------------------------------------------------------------------

/// Brute-force optimum of `½‖y − Y₀w‖²` over a fine grid of the bounded simplex
/// for J = 3 — an independent oracle for the accelerated projected-gradient
/// solver.
fn brute_force_bounded(y0: &Mat, y: &[f64], bounds: WeightBounds, steps: usize) -> (Vec<f64>, f64) {
    let m = y0.rows();
    let obj = |w: &[f64]| {
        let r = matvec(y0, w);
        (0..m).map(|t| (y[t] - r[t]).powi(2)).sum::<f64>()
    };
    let mut best = (vec![1.0 / 3.0; 3], f64::INFINITY);
    for i in 0..=steps {
        for j in 0..=(steps - i) {
            let w = [
                i as f64 / steps as f64,
                j as f64 / steps as f64,
                (steps - i - j) as f64 / steps as f64,
            ];
            if w.iter()
                .any(|&x| x < bounds.lo - 1e-12 || x > bounds.hi + 1e-12)
            {
                continue;
            }
            let v = obj(&w);
            if v < best.1 {
                best = (w.to_vec(), v);
            }
        }
    }
    best
}

#[test]
fn bounded_projection_respects_box_and_sums_to_one() {
    let b = WeightBounds::new(0.05, 0.4);
    for seed in 0..25u64 {
        let mut rng = Xoshiro256pp::seed_from_u64(seed);
        let j = 4 + (seed as usize % 7);
        let v: Vec<f64> = (0..j).map(|_| 3.0 * rng.next_normal()).collect();
        let w = project_bounded_simplex(&v, b);
        let feas = b.feasible_for(j);
        let sum: f64 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12, "sum {sum} for j={j}");
        for &x in &w {
            assert!(
                x >= feas.lo - 1e-12 && x <= feas.hi + 1e-12,
                "w={w:?} out of [{}, {}]",
                feas.lo,
                feas.hi
            );
        }
        // Projection is idempotent on its own image.
        let w2 = project_bounded_simplex(&w, b);
        for i in 0..j {
            assert!((w[i] - w2[i]).abs() < 1e-10, "not idempotent: {w:?} {w2:?}");
        }
    }
}

#[test]
fn bounded_projection_is_the_nearest_feasible_point() {
    // Against a brute-force search over a fine simplex grid (J = 3).
    let bounds = WeightBounds::new(0.1, 0.5);
    let v = [0.9, 0.05, 0.05];
    let w = project_bounded_simplex(&v, bounds);
    let steps = 2000usize;
    let mut best = (vec![0.0; 3], f64::INFINITY);
    for i in 0..=steps {
        for j in 0..=(steps - i) {
            let c = [
                i as f64 / steps as f64,
                j as f64 / steps as f64,
                (steps - i - j) as f64 / steps as f64,
            ];
            if c.iter()
                .any(|&x| x < bounds.lo - 1e-12 || x > bounds.hi + 1e-12)
            {
                continue;
            }
            let d: f64 = (0..3).map(|k| (c[k] - v[k]).powi(2)).sum();
            if d < best.1 {
                best = (c.to_vec(), d);
            }
        }
    }
    for k in 0..3 {
        assert!(
            (w[k] - best.0[k]).abs() < 2e-3,
            "projection {w:?} vs brute force {:?}",
            best.0
        );
    }
}

#[test]
fn bounded_solver_matches_brute_force() {
    let mut rng = Xoshiro256pp::seed_from_u64(21);
    let m = 12usize;
    let y0 = rand_mat(&mut rng, m, 3);
    let y: Vec<f64> = (0..m).map(|_| rng.next_normal()).collect();
    let obj = |w: &[f64]| {
        let r = matvec(&y0, w);
        (0..m).map(|t| (y[t] - r[t]).powi(2)).sum::<f64>()
    };
    for &(lo, hi) in &[(0.0, 0.5), (0.2, 1.0), (0.15, 0.45), (0.0, 0.34)] {
        let bounds = WeightBounds::new(lo, hi);
        let sol = sc_weights_bounded(&y0, &y, 0.0, bounds);
        let (_, best) = brute_force_bounded(&y0, &y, bounds, 1500);
        let got = obj(&sol.w);
        // Grid resolution is 1/1500, so the grid optimum can only be *worse*;
        // the solver must not be meaningfully worse than it.
        assert!(
            got <= best + 1e-4,
            "bounds ({lo}, {hi}): solver {got} vs brute force {best}"
        );
        let sum: f64 = sol.w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "sum {sum}");
        let feas = bounds.feasible_for(3);
        assert!(
            sol.w
                .iter()
                .all(|&x| x >= feas.lo - 1e-9 && x <= feas.hi + 1e-9)
        );
    }
}

#[test]
fn bounded_solver_falls_through_to_fw_when_bounds_do_not_bind() {
    let mut rng = Xoshiro256pp::seed_from_u64(5);
    let m = 15usize;
    let j = 6usize;
    let y0 = rand_mat(&mut rng, m, j);
    let y: Vec<f64> = (0..m).map(|_| rng.next_normal()).collect();
    let gram = panelkit_linalg::ops::matmul::syrk_ata(&y0);
    let b = panelkit_linalg::ops::matmul::matvec_t(&y0, &y);
    let fw = solve_fw(&gram, &b, 0.0, 5000, 1e-10);
    let bd = solve_bounded(&gram, &b, 0.0, WeightBounds::default(), 5000, 1e-10);
    assert_eq!(fw.w, bd.w, "unbounded path must be bit-identical to FW");
}

#[test]
fn bounded_solver_caps_a_dominant_donor() {
    // Donor 0 *is* the target, so unbounded SC puts all weight on it. A 30% cap
    // must bind, spread the rest, and still sum to one.
    let mut rng = Xoshiro256pp::seed_from_u64(99);
    let m = 30usize;
    let j = 5usize;
    let y0 = rand_mat(&mut rng, m, j);
    let y: Vec<f64> = (0..m).map(|t| y0.get(t, 0)).collect();
    let free = sc_weights_bounded(&y0, &y, 0.0, WeightBounds::default());
    assert!(free.w[0] > 0.99, "unbounded weights {:?}", free.w);
    let capped = sc_weights_bounded(&y0, &y, 0.0, WeightBounds::max_weight(0.3));
    assert!(
        (capped.w[0] - 0.3).abs() < 1e-6,
        "cap not binding: {:?}",
        capped.w
    );
    let sum: f64 = capped.w.iter().sum();
    assert!((sum - 1.0).abs() < 1e-9);
    assert!(capped.w.iter().all(|&x| (-1e-12..=0.3 + 1e-9).contains(&x)));
    // A floor must lift every donor to at least `lo`.
    let floored = sc_weights_bounded(&y0, &y, 0.0, WeightBounds::new(0.1, 1.0));
    assert!(
        floored.w.iter().all(|&x| x >= 0.1 - 1e-9),
        "floor not enforced: {:?}",
        floored.w
    );
}

#[test]
fn infeasible_bounds_are_relaxed_not_panicked() {
    // 5 donors cannot all carry ≥ 0.5, nor all be ≤ 0.1 — the bounds get relaxed
    // to the nearest feasible pair instead of producing an empty feasible set.
    let mut rng = Xoshiro256pp::seed_from_u64(3);
    let y0 = rand_mat(&mut rng, 10, 5);
    let y: Vec<f64> = (0..10).map(|_| rng.next_normal()).collect();
    for &(lo, hi) in &[(0.5, 1.0), (0.0, 0.1), (0.4, 0.05)] {
        let sol = sc_weights_bounded(&y0, &y, 0.0, WeightBounds::new(lo, hi));
        let sum: f64 = sol.w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "bounds ({lo},{hi}) sum {sum}");
        assert!(sol.w.iter().all(|&x| x.is_finite()));
    }
}

#[test]
fn bounded_solver_is_invariant_to_outcome_scale() {
    // The duality gap carries the objective's units, so a fixed absolute
    // stopping tolerance is unreachable once outcomes are in the thousands (the
    // solver then burns its whole iteration budget and can stop short of the
    // optimum). Solving the same problem at 1× and 1000× must give the same
    // weights: the QP is scale-equivariant, so any scale dependence is the
    // stopping rule leaking in.
    let mut rng = Xoshiro256pp::seed_from_u64(4242);
    let (m, j) = (40usize, 25usize);
    let mut z = Mat::zeros(m, j);
    for c in 0..j {
        let level = 0.5 + 2.0 * (c as f64 / j as f64);
        for t in 0..m {
            z.set(
                t,
                c,
                level * (1.0 + 0.05 * rng.next_normal()) + 0.01 * t as f64,
            );
        }
    }
    let y: Vec<f64> = (0..m)
        .map(|t| 1.5 * (1.0 + 0.05 * rng.next_normal()) + 0.01 * t as f64)
        .collect();

    let scale = 1000.0;
    let mut z_big = z.clone();
    for v in z_big.as_mut_slice().iter_mut() {
        *v *= scale;
    }
    let y_big: Vec<f64> = y.iter().map(|v| v * scale).collect();

    for cap in [0.2, 0.5] {
        let bounds = WeightBounds::max_weight(cap);
        let small = sc_weights_bounded(&z, &y, 0.0, bounds);
        let big = sc_weights_bounded(&z_big, &y_big, 0.0, bounds);
        for i in 0..j {
            assert!(
                (small.w[i] - big.w[i]).abs() < 1e-6,
                "cap {cap}: weight {i} differs across scales: {} vs {}",
                small.w[i],
                big.w[i]
            );
        }
        // Feasible at both scales, and the tight cap actually binds (otherwise
        // the test would pass trivially through the unbounded fall-through).
        assert!(small.w.iter().all(|&x| x <= cap + 1e-9 && x >= -1e-12));
        if cap == 0.2 {
            let top = small.w.iter().cloned().fold(0.0_f64, f64::max);
            assert!(
                (top - cap).abs() < 1e-6,
                "cap not binding: top weight {top}"
            );
        }
    }
}

// ---- least squares: scale invariance and rank deficiency ----------------------

/// Reference least-squares fit on a design with columns of wildly different
/// units (dollars ~1e13 next to shares ~0.5). Rank is a property of each
/// column's direction, not its units, so nothing may be zeroed.
#[test]
fn ols_is_invariant_to_column_units() {
    use panelkit_linalg::solve::ols;
    let n = 50;
    let mut rng = panelkit_linalg::rng::Xoshiro256pp::seed_from_u64(9);
    let mut rows = Vec::with_capacity(n * 3);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let gdp = 1e13 + 3e12 * rng.next_normal();
        let share = 0.5 + 0.1 * rng.next_normal();
        rows.extend_from_slice(&[1.0, gdp, share]);
        y.push(1.0 + 2e-13 * gdp + 5.0 * share + 0.05 * rng.next_normal());
    }
    let x = Mat::from_row_major(n, 3, &rows);
    let b = ols(&x, &y).unwrap();
    assert!((b[1] - 2e-13).abs() < 2e-14, "gdp coef {}", b[1]);
    assert!((b[2] - 5.0).abs() < 0.5, "share coef {}", b[2]);
    // Rescaling a column rescales its coefficient and nothing else.
    let mut rows_t = rows.clone();
    for r in 0..n {
        rows_t[3 * r + 1] *= 1e-12; // dollars -> trillions
    }
    let bt = ols(&Mat::from_row_major(n, 3, &rows_t), &y).unwrap();
    assert!((bt[1] * 1e-12 - b[1]).abs() < 1e-9 * b[1].abs());
    assert!((bt[0] - b[0]).abs() < 1e-8 && (bt[2] - b[2]).abs() < 1e-8);
}

/// A column that duplicates (or is a combination of) earlier columns is
/// aliased: its coefficient is 0 (R's `lm` convention: the later column is
/// dropped) and the remaining coefficients are the least-squares fit of the
/// reduced design — wherever the aliased column sits.
#[test]
fn ols_drops_aliased_columns_and_stays_least_squares() {
    use panelkit_linalg::solve::ols;
    let xs = [1.0, 3.0, 3.0, 4.0];
    let y = [4.0, 0.0, 0.0, 3.0];
    // Reduced-design truth: y ~ 1 + x.
    let (slope, icpt) = (-13.0 / 19.0, 69.0 / 19.0);
    for design in [
        |x: f64| [1.0, 1.0, x], // duplicate intercept in the middle
        |x: f64| [1.0, 0.0, x], // all-zero column in the middle
        |x: f64| [1.0, x, 1.0], // duplicate intercept last
    ] {
        let rows: Vec<f64> = xs.iter().flat_map(|&x| design(x)).collect();
        let b = ols(&Mat::from_row_major(4, 3, &rows), &y).unwrap();
        let fitted: Vec<f64> = xs
            .iter()
            .map(|&x| {
                let r = design(x);
                r[0] * b[0] + r[1] * b[1] + r[2] * b[2]
            })
            .collect();
        for (f, &x) in fitted.iter().zip(&xs) {
            assert!((f - (icpt + slope * x)).abs() < 1e-12, "{b:?}");
        }
    }
    let b = ols(
        &Mat::from_row_major(
            4,
            3,
            &[1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 3.0, 1.0, 1.0, 4.0],
        ),
        &y,
    )
    .unwrap();
    assert_eq!(b[1], 0.0, "the later duplicate is the aliased one");
    assert!((b[2] - slope).abs() < 1e-12 && (b[0] - icpt).abs() < 1e-12);
}

#[test]
fn ols_rejects_mismatched_response_length() {
    use panelkit_linalg::solve::ols;
    let x = Mat::from_row_major(3, 1, &[1.0, 1.0, 1.0]);
    assert!(ols(&x, &[1.0, 2.0, 3.0, 100.0]).is_err());
    assert!(ols(&x, &[1.0, 2.0]).is_err());
}

/// Power iterations must sharpen, never degrade, the randomized SVD — even on a
/// fast-decaying spectrum where repeated `A(AᵀY)` without re-orthonormalizing
/// collapses every sample column onto the top singular direction.
#[test]
fn randomized_svd_power_iterations_are_stable() {
    use panelkit_linalg::factor::randomized::randomized_svd;
    let (m, n, k) = (60, 40, 8);
    let mut rng = panelkit_linalg::rng::Xoshiro256pp::seed_from_u64(5);
    let mut gauss = |r: usize, c: usize| {
        let mut g = Mat::zeros(r, c);
        for v in g.as_mut_slice().iter_mut() {
            *v = rng.next_normal();
        }
        Qr::new(&g).unwrap().q_thin()
    };
    let (u, v) = (gauss(m, n), gauss(n, n));
    for decay in [0.5_f64, 1.0] {
        let sig: Vec<f64> = (0..n).map(|i| 10f64.powf(-decay * i as f64)).collect();
        let mut us = u.clone();
        for j in 0..n {
            for x in us.col_mut(j) {
                *x *= sig[j];
            }
        }
        let a = matmul(&us, &v.transpose());
        for n_iter in [0, 1, 2, 4] {
            let r = randomized_svd(&a, k, 6, n_iter, 11);
            for i in 0..k {
                let rel = (r.s[i] - sig[i]).abs() / sig[i];
                assert!(
                    rel < 1e-4,
                    "decay {decay}, n_iter {n_iter}: σ_{i} off by {rel:.2e}"
                );
            }
        }
    }
}

#[test]
fn cholesky_ridge_rejects_non_square_without_panicking() {
    assert!(Cholesky::new_ridge(&Mat::zeros(3, 2), 1.0).is_err());
}
