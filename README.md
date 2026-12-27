# fastACCORD

fastACCORD estimates sparse precision matrices using semismooth Newton steps and proximal gradient descent. This branch provides a Rust library and a command-line program for fitting, debiasing and processing results. It keeps the original Python code and [notebook](sample_process.ipynb) for comparison.

## Build

Use a current stable Rust toolchain, a C++ compiler and LibTorch 2.16.0. Rust manages the solver, scheduling and file formats. LibTorch supplies the same tensor and linear algebra operations as PyTorch. The executable does not start Python.

With standalone LibTorch, extract the distribution into `libtorch/` at the project root or set `LIBTORCH` to its root directory. Then run `cargo build --release --locked`.

To build with the libraries from a PyTorch installation and run the Python comparisons, use these commands from the project root on macOS or Linux. The pinned environment was tested with Python 3.14.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export LIBTORCH_USE_PYTORCH=1
cargo build --release --locked
```

Keep the libraries in place after building. In a new shell, activate the environment and export `LIBTORCH_USE_PYTORCH=1` again before running Cargo. For CUDA, use a CUDA-enabled distribution of the same version.

## Run the sample

The sample uses 50 observations and 100 variables. Run these commands in order from the project root.

```sh
./run.sh --run-hash 1af5
target/release/fastaccord process --config cfg/config.yaml --run-hash 1af5
./run_debias.sh --run-hash f135
target/release/fastaccord process --config cfg/config_debias.yaml --run-hash f135 --debiased --reference data_sample/P_100.mtx
```

The hashes match the notebook. The [debias config](cfg/config_debias.yaml) reads the second fitted penalty from `results/Xout_1af5_1_omega.npz`. Reusing a hash with the same output prefix replaces matching checkpoints.

## Run your data

Start with [config.yaml](cfg/config.yaml) and the [configuration guide](cfg/config_guide.md). Provide a normalized, two-dimensional NumPy array with observations in rows and variables in columns. Paths in the YAML are relative to the working directory.

```sh
target/release/fastaccord fit --config cfg/config.yaml --log main.log
target/release/fastaccord process --config cfg/config.yaml --run-hash HASH
```

Use the hash printed by `fit` in place of `HASH`. Set `resume_from_whole` to the merged omega for the penalty you want to debias. Run `fastaccord debias --config cfg/config_debias.yaml`, then pass that run's hash, config and `--debiased` to `process`.

You can omit `fit`. Fit and debias show the original Python help and progress messages. Use `fastaccord process --help` for the additional Rust options. If you omit `--log`, the two commands write to `main.log` and `main_debias.log` respectively. A failed task returns a nonzero exit code, even when other partitions have finished.

With one worker, each penalty runs across all partitions before the next penalty starts. With multiple workers, the next penalty for a partition joins the queue when that partition finishes. Completion order and worker assignments can vary.

- Each fit partition starts at the identity or a supplied checkpoint. Later penalties reuse its previous solution. Queued partitions share a 64 MiB sparse cache and reload larger solutions from their checkpoints. Each debias penalty starts from the same fitted rows.
- Each checkpoint is a SciPy CSR archive named `<out_file>_<hash>_<penalty>_<label>.npz`. Debiased files end in `_debias.npz`. Checkpoints are replaced atomically.
- `process` requires all rows. It merges each penalty's partitions and writes omega, the precision matrix (theta), upper-triangular partial correlations (pcor) and a CSV of BIC and extended pseudo-BIC scores. Use `--results-dir` to change the default `results/` directory.
- Scoring uses the notebook's threshold of `1e-5` and gamma of `0.1`. The exported matrices retain small entries. The log reports the penalty index with minimum epBIC.
- `--reference` also exports reference theta and pcor from a real coordinate Matrix Market file with general or symmetric storage. The original notebook contains the plotting examples.

## Rust library

Use `fastaccord::run` for a complete configured run. To fit a row range in memory, call `accord_snh` with the input tensor, penalties and a half-open range. The returned `Solution` contains the fitted tensor and the original solver's completion flag.

```rust
use fastaccord::{Config, Logger, Mode, accord_snh, accord_snh_deb, npy};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let cfg = Config::load(Path::new("cfg/config.yaml"), Mode::Fit)?;
    let x = npy::read(&cfg.data_file)?.to_kind(tch::Kind::Double);
    let log = Logger::silent();
    let fit = accord_snh(&x, (0.3, 0.01), &cfg, &log, 0..100, None)?;
    let deb = accord_snh_deb(&x, 0.01, &cfg, &log, 0..100, fit.omega)?;
    println!("{:?}", deb.omega.size());
    Ok(())
}
```

The library also exposes sparse COO conversions and the experimental block-penalty helpers. The latter use supported Torch operations for sparse backtracking and the first proximal step. The standard fit and debias commands use the original uniform-penalty algorithms.

## Verify

```sh
cargo test --locked
cargo clippy --all-targets --locked -- -D warnings
cargo build --release --locked
python tests/parity.py
python tests/cli_parity.py
```

The solver comparison checks float32 and float64 results, compressed checkpoint bytes, warm starts, iteration limits, merged matrices, partial correlations and scores. The CLI comparison runs both Python scripts against the Rust binary and checks help, logs, filenames and checkpoint bytes with one and two workers. Use `python tests/parity.py --cuda` on a CUDA host. Compare builds with matching Torch, hardware, NumPy, SciPy and zlib versions since kernels, reductions and archive bytes can vary across environments.

For end-to-end CPU timings run `python tests/benchmark.py`. It runs both CLIs on the sample and four seeded matrices up to 512 × 4,096, including startup and checkpoint writes. Each case has a warmup followed by five timed runs per CLI in alternating order. The script reports medians and checks every archive byte for byte. Pass `--repeats N` to change the number of timed runs.
