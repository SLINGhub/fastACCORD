"""Compare Rust checkpoints against the original solvers on the same machine."""

import argparse
import filecmp
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy import sparse
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.accord_snh import accord_snh
from src.accord_snh_deb import accord_snh_deb
from src.utils import partition_range


class Log:
    def __init__(self):
        self.lines = []

    def info(self, line):
        self.lines.append(line)


def compare(expected, actual):
    a, b = sparse.load_npz(expected), sparse.load_npz(actual)
    assert a.shape == b.shape and a.format == b.format, actual
    for key in ("indices", "indptr", "data"):
        left, right = getattr(a, key), getattr(b, key)
        assert left.dtype == right.dtype, (actual, key)
        np.testing.assert_array_equal(left, right, err_msg=f"{actual} {key}")
    assert filecmp.cmp(expected, actual, shallow=False), f"archive bytes differ in {actual}"


def cli(binary, cfg, command, *options):
    base = Path(cfg["out_file"]).parent
    path = base / f"{command}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    result = subprocess.run(
        [binary, command, "--config", path, "--log", base / "main.log", *options],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


def check(binary, cfg, debias=False):
    root = Path(cfg["out_file"]).parent
    oracle = root / "python"
    oracle.mkdir(parents=True)
    log = Log()
    ref = dict(cfg, out_file=str(oracle / "Xout"))
    kind = torch.float64 if cfg["float64"] else torch.float32
    device = "cuda:0" if cfg["CUDA"] else "cpu"
    x = torch.from_numpy(np.load(cfg["data_file"])).to(device=device, dtype=kind)
    parts = partition_range(cfg["row_min"], cfg["row_max"], cfg["row_divide"])
    whole = sparse.load_npz(cfg["resume_from_whole"]) if cfg.get("resume_from_whole") else None
    unfinished = []
    for task, part in enumerate(parts):
        warm = None
        if whole is not None:
            warm = torch.from_numpy(whole[slice(*part)].toarray()).to(device=device, dtype=kind)
        for i, penalty in enumerate(cfg["l12"]):
            if i < cfg.get("l12_offset", 0):
                continue
            solve = accord_snh_deb if debias else accord_snh
            value = penalty if debias else tuple(map(float, penalty.split(",")))
            result, finished = solve(
                x, value, ref, log, part, omega=warm, device=device,
                penalty_idx=i, task_idx=task + cfg.get("label_offset", 0),
            )
            if not finished:
                unfinished.append(f"{task}-{i}")
            if not debias:
                warm = result
    output = cli(binary, cfg, "debias" if debias else "fit")
    if unfinished:
        assert output.splitlines()[-1].split("] ", 1)[1] == ", ".join(unfinished)
    else:
        assert "maximum loop" not in output
    expected = sorted(oracle.glob("*.npz"))
    assert len(expected) == len(parts) * (len(cfg["l12"]) - cfg.get("l12_offset", 0))
    assert [p.name for p in expected] == sorted(p.name for p in root.glob("*.npz"))
    for path in expected:
        compare(path, root / path.name)
    if cfg["total_device"] == 1:
        lines = Path(cfg["log_file"] + "_0.log").read_text().splitlines()
        messages = [line.split("] ", 1)[1] for line in lines]
        assert log.lines == [line for line in messages if not line.startswith("Task ")], root
    print(f"{root.name}  {len(expected)} identical archives")


def settings(root, name, double, cuda, **overrides):
    folder = root / name
    cfg = yaml.safe_load((ROOT / "cfg/config.yaml").read_text())
    cfg.update(data_file=str(ROOT / cfg["data_file"]), out_file=str(folder / "Xout"),
               log_file=str(folder / "log"), run_hash="test", max_active=1000,
               float64=double, CUDA=cuda, total_device=1 if cuda else 2)
    cfg.update(overrides)
    return cfg


def suite(binary, root, double, cuda):
    precision = "64" if double else "32"
    fit = settings(root, "fit" + precision, double, cuda)
    check(binary, fit)
    whole = root / f"whole{precision}.npz"
    chunks = [sparse.load_npz(f"{fit['out_file']}_test_1_{i}.npz") for i in range(2)]
    sparse.save_npz(whole, sparse.vstack(chunks))
    check(binary, settings(root, "debias" + precision, double, cuda,
                           l12=[0.01, 0.1], resume_from_whole=str(whole)), debias=True)

    # these force proximal updates, rejected steps, active set limits and the final buffer swap
    rng = np.random.default_rng(1729)
    data = root / f"x{precision}.npy"
    np.save(data, np.asfortranarray(rng.standard_normal((11, 37))))
    cases = [
        dict(max_active=0, tau_init=0.8, max_outer=8, max_round=3),
        dict(max_round=0, tau_init=1.8, max_outer=13),
        dict(max_inner=1, max_outer=4, max_round=2, gamma=0., sigma=0.49),
        dict(max_inner=2, max_outer=7, max_round=1, l12=["0.0, 0.0"]),
    ]
    for i, case in enumerate(cases):
        cfg = settings(root, f"case{i}-{precision}", double, cuda, data_file=str(data),
                       row_min=3, row_max=27, row_divide=3, total_device=1,
                       l12=["0.03, 0.25"], label_offset=4, eps=1e-8)
        cfg.update(case)
        check(binary, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/fastaccord")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if args.cuda and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    with tempfile.TemporaryDirectory() as tmp:
        for double in (True, False):
            suite(args.binary.resolve(), Path(tmp), double, args.cuda)
