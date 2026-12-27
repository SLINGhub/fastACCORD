use anyhow::Result;
use fastaccord::{Config, Logger, Mode, accord_snh, accord_snh_deb};
use tch::{Device, Kind, Tensor};

fn input() -> Tensor {
    Tensor::from_slice2(&[
        [1_f64, -2., 1., 4.],
        [0., 1., 0., -2.],
        [1., 0., -2., 0.],
        [2., 0., 2., 1.],
        [-1., -1., 1., -2.],
    ])
}

fn settings() -> Config {
    let mut cfg = Config::parse(include_str!("../cfg/config.yaml"), Mode::Fit).unwrap();
    cfg.eps = 1e-10;
    cfg
}

fn check_matrix(omega: &Tensor, expected: [[f64; 4]; 2]) {
    // these are python results, allow for differences between blas builds here
    let expected = Tensor::from_slice2(&expected);
    assert!(omega.allclose(&expected, 0., 1e-12, false));
    assert!(omega.ne(0.).equal(&expected.ne(0.)));
}

#[test]
fn fit_and_debias_a_partial_range() -> Result<()> {
    let (x, cfg, log) = (input(), settings(), Logger::silent());
    let fit = accord_snh(&x, (0.25, 0.1), &cfg, &log, 1..3, None)?;
    assert!(fit.finished);
    check_matrix(
        &fit.omega,
        [
            [
                -0.014511016892955848,
                1.0924670220403212,
                0.08744981847769795,
                0.2845500014727617,
            ],
            [
                0.,
                0.09560573477671959,
                0.7101771576074434,
                -0.03238677459670654,
            ],
        ],
    );
    let deb = accord_snh_deb(&x, 0.04, &cfg, &log, 1..3, fit.omega)?;
    assert!(deb.finished);
    check_matrix(
        &deb.omega,
        [
            [
                -0.49040568919571564,
                1.3507429759034502,
                0.281761775765813,
                0.5397675483226221,
            ],
            [
                0.,
                0.3573682519771955,
                0.7560469624398284,
                -0.0065572156326090935,
            ],
        ],
    );
    Ok(())
}

#[test]
fn accord_only_returns_the_previous_iterate_at_the_limit() -> Result<()> {
    let cfg = Config {
        max_round: 0,
        max_outer: 4,
        tau_init: 0.8,
        ..settings()
    };
    let fit = accord_snh(&input(), (0.25, 0.1), &cfg, &Logger::silent(), 1..3, None)?;
    assert!(!fit.finished);
    check_matrix(
        &fit.omega,
        [
            [
                0.,
                0.9804164658332146,
                0.07045770123403972,
                0.2717383928671096,
            ],
            [
                -0.008803826613593815,
                0.07102512372380143,
                0.7645849114267196,
                -0.07437551587726898,
            ],
        ],
    );
    Ok(())
}

#[test]
fn identity_start_can_already_be_optimal() -> Result<()> {
    let x = Tensor::from_slice2(&[[1_f32, 1.], [1., -1.]]);
    let solved = accord_snh(
        &x,
        (0.1, 0.),
        &Config::default(),
        &Logger::silent(),
        1..2,
        None,
    )?;
    assert!(solved.finished);
    assert_eq!(Vec::<f32>::try_from(solved.omega.get(0))?, [0., 1.]);
    Ok(())
}

#[test]
fn invalid_warm_starts_return_errors() {
    let log = Logger::silent();
    let zero = Tensor::zeros([2, 4], (Kind::Double, Device::Cpu));
    assert!(
        accord_snh(
            &input(),
            (0., 0.),
            &settings(),
            &log,
            0..3,
            Some(zero.copy())
        )
        .is_err()
    );
    assert!(accord_snh_deb(&input(), 0.01, &settings(), &log, 1..3, zero).is_err());
}

#[test]
fn block_penalty_residual_and_accord_update_match_python() -> Result<()> {
    use fastaccord::{sparse, utils::lambda_mat};
    let x = input();
    let options = (x.kind(), x.device());
    let w = Tensor::eye(4, options).narrow(0, 1, 2);
    let diag = Tensor::from_slice(&[1_i64, 2]);
    let d = -w.matmul(&x.tr()).matmul(&x) / 5;
    let lambda = lambda_mat(&[0, 2, 4], 1..3, (0.2, 0.1), options)?;
    let cfg = Config {
        max_inner: 2,
        max_outer: 3,
        ..settings()
    };
    let coo = w.f_to_sparse_sparse_dim(2)?;
    let residual = sparse::obj_f2_sp(&coo, &d, &lambda, &diag)?;
    let expected = Tensor::from_slice(&[1.254513681676702_f64, 0.42294901687515774]);
    assert!(residual.allclose(&expected, 0., 1e-14, false));
    let fit = sparse::accord_update_sp(&x, &w, &diag, &lambda, &cfg, &Logger::silent())?;
    assert!(!fit.finished);
    check_matrix(
        &fit.omega,
        [
            [
                0.,
                0.9963502341431881,
                0.00976811904527583,
                0.029178317454068882,
            ],
            [
                -0.005812399960007999,
                0.009778599940011998,
                0.9805859741257208,
                -0.011492799920015997,
            ],
        ],
    );
    Ok(())
}

#[test]
fn sparse_backtracking_and_proximal_step_follow_the_dense_formulas() -> Result<()> {
    use fastaccord::{sparse, utils::lambda_mat};
    let x = input();
    let options = (x.kind(), x.device());
    let w = Tensor::eye(4, options).narrow(0, 1, 2);
    let diag = Tensor::from_slice(&[1_i64, 2]);
    let d = -w.matmul(&x.tr()).matmul(&x) / 5;
    let lambda = lambda_mat(&[0, 2, 4], 1..3, (0.2, 0.1), options)?;
    let cfg = Config {
        max_inner: 2,
        max_outer: 3,
        gamma: 1.,
        ..settings()
    };
    let coo = w.f_to_sparse_sparse_dim(2)?;
    let (f2, after, _) =
        sparse::backtrack_line_search_sp((&coo, &d), (&(&coo * 5.), &d), &lambda, &diag, &cfg)?;
    assert!(
        after
            .to_dense(None, false)
            .allclose(&(&w * 1.36), 0., 1e-14, false)
    );
    assert!(f2.allclose(
        &Tensor::from_slice(&[1.2883105327119917_f64, 0.5484800018141411]),
        0.,
        1e-14,
        false
    ));
    let (next, dual) =
        sparse::proxg_update_sp(&x, &coo, &diag, &lambda, &cfg, &Logger::silent(), 0)?;
    check_matrix(
        &next,
        [
            [0., 0.9980198408793051, 0.005, 0.015],
            [-0.003, 0.005, 0.9900999900019994, -0.006],
        ],
    );
    assert!(dual.allclose(&(-next.matmul(&x.tr()).matmul(&x) / 5), 0., 1e-14, false));
    Ok(())
}

#[test]
fn single_row_block_update_accepts_a_scalar_diagonal() -> Result<()> {
    use fastaccord::{sparse, utils::lambda_mat};
    let x = input();
    let log = Logger::silent();
    let cfg = settings();
    let options = (x.kind(), x.device());
    let w = Tensor::eye(4, options).narrow(0, 1, 1);
    let indices = Tensor::from_slice(&[1_i64]);
    let lambda = lambda_mat(&[0, 2, 4], 1..2, (0.2, 0.1), options)?;
    let (expected, dual) = sparse::proxg_update_sp(&x, &w, &indices, &lambda, &cfg, &log, 0)?;
    let (actual, d) =
        sparse::proxg_update_sp(&x, &w, &indices.get(0), &lambda.get(0), &cfg, &log, 0)?;
    assert!(actual.equal(&expected));
    assert!(d.equal(&dual));
    Ok(())
}

#[test]
fn newton_batches_preserve_row_order_and_debias_support() -> Result<()> {
    let x = fastaccord::npy::read(std::path::Path::new("data_sample/X_100.npy"))?;
    let log = Logger::silent();
    let parallel = Config {
        row_divide: 1,
        total_device: 1,
        ..settings()
    };
    // reserve the full thread budget for other partitions to force serial row solves
    let serial = Config {
        total_device: tch::get_num_threads() as usize,
        row_divide: tch::get_num_threads() as usize,
        ..parallel.clone()
    };
    let fit = |cfg| accord_snh(&x, (0.2, 0.01), cfg, &log, 7..96, None);
    let a = fit(&parallel)?;
    let b = fit(&serial)?;
    assert!(a.omega.equal(&b.omega));
    assert_eq!(a.finished, b.finished);
    let debias = |cfg, omega| accord_snh_deb(&x, 0.1, cfg, &log, 7..96, omega);
    let a = debias(&parallel, a.omega)?;
    let b = debias(&serial, b.omega)?;
    assert!(a.omega.equal(&b.omega));
    Ok(())
}
