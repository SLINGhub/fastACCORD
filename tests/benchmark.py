"""Time the original and Rust CLIs, checking every compressed checkpoint."""

import argparse
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from scipy import sparse
import yaml

ROOT = Path(__file__).resolve().parents[1]


def run(command, directory, cfg):
    directory.mkdir(exist_ok=True)
    for path in directory.glob("*.npz"):
        path.unlink()
    config = directory / "config.yaml"
    config.write_text(yaml.safe_dump(dict(cfg, out_file=str(directory / "Xout"),
                                          log_file=str(directory / "worker"))))
    args = [*command, "--config", config, "--log", directory / "main.log"]
    start = perf_counter()
    result = subprocess.run(args, capture_output=True, text=True, timeout=300)
    elapsed = perf_counter() - start
    if result.returncode or "Error" in result.stdout:
        raise RuntimeError(result.stdout + result.stderr)
    return elapsed


def compare(root, cfg, binary, repeats, debias=False):
    mode = "debias" if debias else "fit"
    script = "main_debias.py" if debias else "main.py"
    commands = [[sys.executable, ROOT / script], [binary, mode]]
    output = [root / "python", root / "rust"]
    samples = [[], []]
    count = cfg["row_divide"] * len(cfg["l12"])
    for i in range(repeats + 1):
        # skip one warmup per binary and alternate which goes first
        for j in (i % 2, 1 - i % 2):
            seconds = run(commands[j], output[j], cfg)
            if i:
                samples[j].append(seconds)
        expected = sorted(output[0].glob("*.npz"))
        actual = sorted(output[1].glob("*.npz"))
        if len(expected) != count or len(actual) != count:
            raise AssertionError(f"expected {count} archives per run")
        for left, right in zip(expected, actual):
            if left.name != right.name or left.read_bytes() != right.read_bytes():
                raise AssertionError(f"checkpoint mismatch in {root.name}, {left.name}")
    python, rust = map(median, samples)
    print(f"{root.name} {mode}  python {python:.3f}s  rust {rust:.3f}s  "
          f"{python / rust:.2f}x  {count} identical files per run", flush=True)


def bench(root, binary, repeats):
    sample = yaml.safe_load((ROOT / "cfg/config.yaml").read_text())
    sample.update(data_file=str(ROOT / sample["data_file"]), run_hash="bench", CUDA=False)
    compare(root, sample, binary, repeats)
    whole = root / "whole.npz"
    parts = [sparse.load_npz(root / "python" / f"Xout_bench_1_{i}.npz")
             for i in range(sample["row_divide"])]
    sparse.save_npz(whole, sparse.vstack(parts))
    compare(root, dict(sample, resume_from_whole=str(whole), l12=[0.01, 0.1]),
            binary, repeats, debias=True)

    for n, p, workers, parts, double, penalties in [
        (128, 1200, 2, 6, True, [0.32, 0.26]),
        (96, 820, 1, 4, False, [0.24, 0.18]),
        (128, 512, 2, 4, True, [0.13, 0.10]),
        (512, 4096, 1, 8, True, [0.18]),
    ]:
        case = root.parent / f"{n}x{p}"
        case.mkdir()
        x = np.random.default_rng(42).standard_normal((n, p))
        x -= x.mean(axis=0)
        x /= x.std(axis=0)
        np.save(case / "x.npy", x)
        cfg = dict(sample, data_file=str(case / "x.npy"), float64=double,
                   row_max=p, total_device=workers, row_divide=parts,
                   l12=[f"{v}, 0.01" for v in penalties])
        compare(case, cfg, binary, repeats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/fastaccord")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "50x100"
        folder.mkdir()
        bench(folder, args.binary.resolve(), args.repeats)
