use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use anyhow::Result;
use fastaccord::npz;
use tempfile::tempdir;

fn run(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fastaccord"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}

fn config(dir: &Path, extra: &str) -> Result<()> {
    let sample = Path::new(env!("CARGO_MANIFEST_DIR")).join("data_sample/X_100.npy");
    let yaml = format!(
        "data_file: '{}'
out_file: out/Xout
log_file: worker_logs/Xout
row_min: 10
row_max: 15
row_divide: 3
label_offset: 7
total_device: 2
max_round: 2
float64: true
{extra}
",
        sample.display()
    );
    fs::write(dir.join("cfg.yaml"), yaml)?;
    Ok(())
}

#[test]
fn process_help_lists_commands_and_flags() -> Result<()> {
    let dir = tempdir()?;
    let out = run(dir.path(), &["process", "--help"]);
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout)?;
    for token in [
        "fit",
        "debias",
        "process",
        "--config",
        "--log",
        "--run-hash",
    ] {
        assert!(stdout.contains(token), "missing {token} in help");
    }
    Ok(())
}

#[test]
fn fit_and_debias_keep_the_python_usage_lines() -> Result<()> {
    let dir = tempdir()?;
    for (args, program) in [
        (vec![], "main.py"),
        (vec!["fit"], "main.py"),
        (vec!["--config", "debias"], "main.py"),
        (vec!["debias"], "main_debias.py"),
    ] {
        let usage = format!("usage: {program} [-h] [--config CONFIG] [--log LOG]");
        for flag in ["-h", "--help"] {
            let output = run(dir.path(), &[args.as_slice(), &[flag]].concat());
            assert!(output.status.success());
            assert!(output.stderr.is_empty());
            assert_eq!(
                String::from_utf8(output.stdout)?.lines().next(),
                Some(usage.as_str())
            );
        }
        for (flags, reason) in [
            (vec!["--bogus", "x"], "unrecognized arguments: --bogus x"),
            (vec!["--config"], "argument --config: expected one argument"),
            (vec!["--log"], "argument --log: expected one argument"),
        ] {
            let output = run(dir.path(), &[args.as_slice(), &flags].concat());
            assert_eq!(output.status.code(), Some(2));
            assert!(output.stdout.is_empty());
            assert_eq!(
                String::from_utf8(output.stderr)?,
                format!("{usage}\n{program}: error: {reason}\n")
            );
        }
    }
    Ok(())
}

#[test]
fn malformed_configs_and_missing_inputs_fail() -> Result<()> {
    let dir = tempdir()?;
    let root = dir.path();
    for yaml in [
        "l12: [unclosed",
        "data_file: missing.npy\nout_file: out/x\nrow_max: 1",
    ] {
        fs::write(root.join("cfg.yaml"), yaml)?;
        let output = run(root, &["--config", "cfg.yaml"]);
        assert!(!output.status.success());
        assert!(!output.stderr.is_empty());
    }
    config(root, "l12: [0.01]")?;
    let output = run(root, &["debias", "--config", "cfg.yaml"]);
    assert!(!output.status.success());
    assert!(String::from_utf8(output.stderr)?.contains("resume_from_whole"));
    // don't start a later penalty from scratch if the requested checkpoint is missing
    config(
        root,
        "l12: ['0.4, 0.01', '0.35, 0.01']\nresume: missing_run",
    )?;
    let output = run(root, &["--config", "cfg.yaml"]);
    assert!(!output.status.success());
    assert!(String::from_utf8(output.stderr)?.contains("missing_run_"));
    assert!(!root.join("out").exists());
    assert!(root.join("main.log").is_file());
    Ok(())
}

#[test]
fn partitioned_fit_and_resume() -> Result<()> {
    let dir = tempdir()?;
    let root = dir.path();
    let penalties = "l12: ['0.4, 0.01', '0.35, 0.01']";
    config(root, penalties)?;
    let output = run(
        root,
        &[
            "--config",
            "cfg.yaml",
            "--log",
            "main_logs/main.log",
            "--run-hash",
            "fix1",
        ],
    );
    assert!(output.status.success(), "{output:?}");
    assert!(root.join("main_logs/main.log").is_file());
    assert!(root.join("worker_logs/Xout_0.log").is_file());
    assert!(root.join("worker_logs/Xout_1.log").is_file());
    assert_eq!(fs::read_dir(root.join("out"))?.count(), 6);

    // the extra rows go to the first two partitions
    for i in 0..2 {
        for (label, rows) in [(7, 2), (8, 2), (9, 1)] {
            let file = root.join(format!("out/Xout_fix1_{i}_{label}.npz"));
            assert_eq!(npz::read(&file)?.shape(), [rows, 100]);
        }
    }
    let expected = npz::read(&root.join("out/Xout_fix1_1_9.npz"))?;
    fs::remove_file(root.join("out/Xout_fix1_1_9.npz"))?;
    config(
        root,
        &format!("{penalties}\nresume: out/Xout_fix1\nl12_offset: 1"),
    )?;
    let output = run(root, &["fit", "--config", "cfg.yaml"]);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(expected, npz::read(&root.join("out/Xout_fix1_1_9.npz"))?);

    // offset zero takes a prefix that already includes the previous penalty
    let cpu_only = !tch::Cuda::is_available();
    config(
        root,
        &format!("l12: ['0.35, 0.01']\nresume: out/Xout_fix1_0\nCUDA: {cpu_only}"),
    )?;
    let output = run(
        root,
        &["fit", "--config", "cfg.yaml", "--run-hash", "again"],
    );
    assert!(output.status.success(), "{output:?}");
    if cpu_only {
        assert!(
            String::from_utf8(output.stdout)?
                .lines()
                .next()
                .unwrap()
                .contains("] Start Time: ")
        );
    }
    for label in 7..10 {
        let expected = fs::read(root.join(format!("out/Xout_fix1_1_{label}.npz")))?;
        assert_eq!(
            expected,
            fs::read(root.join(format!("out/Xout_again_0_{label}.npz")))?
        );
    }
    Ok(())
}

const PROCESS: &[&str] = &[
    "process",
    "--config",
    "process.yaml",
    "--results-dir",
    "merged",
];

fn write_process_fixture(root: &Path, l12_offset: usize, scales: &[(usize, f64)]) -> Result<()> {
    use tch::{Device, Kind, Tensor};
    let sample = Path::new(env!("CARGO_MANIFEST_DIR")).join("data_sample/X_100.npy");
    let cfg = format!(
        "data_file: '{}'
out_file: out/test
row_max: 100
row_divide: 3
label_offset: 5
l12: ['0.4, 0.01', '0.35, 0.01']
l12_offset: {l12_offset}
run_hash: book
",
        sample.display()
    );
    fs::write(root.join("process.yaml"), cfg)?;
    for &(penalty, scale) in scales {
        let matrix = Tensor::eye(100, (Kind::Double, Device::Cpu)) * scale;
        for (label, start, count) in [(5, 0, 34), (6, 34, 33), (7, 67, 33)] {
            let path = root.join(format!("out/test_book_{penalty}_{label}.npz"));
            npz::Matrix::from_tensor(&matrix.narrow(0, start, count))?.save(&path)?;
        }
    }
    Ok(())
}

#[test]
fn process_respects_offsets_and_leaves_scores_intact_on_a_bad_partition() -> Result<()> {
    use tch::{Device, Kind, Tensor};
    let dir = tempdir()?;
    let root = dir.path();
    write_process_fixture(root, 1, &[(1, 1.)])?;
    let id = Tensor::eye(100, (Kind::Double, Device::Cpu));
    let path = |label| root.join(format!("out/test_book_1_{label}.npz"));
    let output = run(root, PROCESS);
    assert!(output.status.success(), "{output:?}");
    let merged = npz::read(&root.join("merged/test_book_1_omega.npz"))?;
    assert!(merged.rows(0..100)?.equal(&id));
    let scores = root.join("merged/test_book_scores.csv");
    let csv = fs::read_to_string(&scores)?;
    assert_eq!(csv.lines().count(), 2);
    assert!(csv.lines().nth(1).unwrap().starts_with("1,0,"));

    fs::copy(path(5), path(6))?;
    let output = run(root, PROCESS);
    assert!(!output.status.success());
    assert!(String::from_utf8(output.stderr)?.contains("unexpected partition shape"));
    assert_eq!(fs::read_to_string(scores)?, csv);
    Ok(())
}

#[test]
fn failed_export_keeps_later_files_and_cleans_up_pending_writes() -> Result<()> {
    use tch::{Device, Kind, Tensor};
    // different scales make it easy to spot a mixup between penalties or matrices
    let outputs = [
        ("test_book_0_omega.npz", 2.),
        ("test_book_0_theta.npz", 4.),
        ("test_book_0_pcor.npz", 1.),
        ("test_book_1_omega.npz", 3.),
        ("test_book_1_theta.npz", 9.),
        ("test_book_1_pcor.npz", 1.),
    ];
    for fail_at in 3..=outputs.len() {
        let dir = tempdir()?;
        let root = dir.path();
        write_process_fixture(root, 0, &[(0, 2.), (1, 3.)])?;
        let merged = root.join("merged");
        let scores = merged.join("test_book_scores.csv");
        let blocked = outputs
            .get(fail_at)
            .map_or_else(|| scores.clone(), |(name, _)| merged.join(name));
        fs::create_dir_all(&blocked)?;
        for (name, _) in outputs.iter().skip(fail_at + 1) {
            fs::write(merged.join(name), "old matrix")?;
        }
        if blocked != scores {
            fs::write(&scores, "old scores")?;
        }

        let output = run(root, PROCESS);
        assert!(!output.status.success(), "expected failure at {blocked:?}");
        assert!(!output.stderr.is_empty());
        assert!(blocked.is_dir());
        for &(name, scale) in &outputs[..fail_at] {
            let expected = Tensor::eye(100, (Kind::Double, Device::Cpu)) * scale;
            assert!(
                npz::read(&merged.join(name))?
                    .rows(0..100)?
                    .equal(&expected)
            );
        }
        if blocked != scores {
            assert_eq!(fs::read_to_string(&scores)?, "old scores");
        }
        for (name, _) in outputs.iter().skip(fail_at + 1) {
            assert_eq!(fs::read_to_string(merged.join(name))?, "old matrix");
        }
        // no temporary files left behind
        assert_eq!(fs::read_dir(merged)?.count(), outputs.len() + 1);
    }
    Ok(())
}
