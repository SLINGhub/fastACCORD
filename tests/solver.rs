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
