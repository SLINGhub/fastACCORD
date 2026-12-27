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
fn help_lists_commands_and_flags() -> Result<()> {
    let dir = tempdir()?;
    let out = run(dir.path(), &["--help"]);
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
        assert!(String::from_utf8(output.stdout)?.contains("CUDA unavailable, using CPU"));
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

#[test]
fn process_respects_offsets_and_leaves_scores_intact_on_a_bad_partition() -> Result<()> {
    use tch::{Device, Kind, Tensor};
    let dir = tempdir()?;
    let root = dir.path();
    let sample = Path::new(env!("CARGO_MANIFEST_DIR")).join("data_sample/X_100.npy");
    let cfg = format!(
        "data_file: '{}'
out_file: out/test
row_max: 100
row_divide: 3
label_offset: 5
l12: ['0.4, 0.01', '0.35, 0.01']
l12_offset: 1
run_hash: book
",
        sample.display()
    );
    fs::write(root.join("process.yaml"), cfg)?;
    let id = Tensor::eye(100, (Kind::Double, Device::Cpu));
    let path = |label| root.join(format!("out/test_book_1_{label}.npz"));
    for (label, start, count) in [(5, 0, 34), (6, 34, 33), (7, 67, 33)] {
        npz::Matrix::from_tensor(&id.narrow(0, start, count))?.save(&path(label))?;
    }
    let args = [
        "process",
        "--config",
        "process.yaml",
        "--results-dir",
        "merged",
    ];
    let output = run(root, &args);
    assert!(output.status.success(), "{output:?}");
    let merged = npz::read(&root.join("merged/test_book_1_omega.npz"))?;
    assert!(merged.rows(0..100)?.equal(&id));
    let scores = root.join("merged/test_book_scores.csv");
    let csv = fs::read_to_string(&scores)?;
    assert_eq!(csv.lines().count(), 2);
    assert!(csv.lines().nth(1).unwrap().starts_with("1,0,"));

    fs::copy(path(5), path(6))?;
    let output = run(root, &args);
    assert!(!output.status.success());
    assert!(String::from_utf8(output.stderr)?.contains("unexpected partition shape"));
    assert_eq!(fs::read_to_string(scores)?, csv);
    Ok(())
}
