"""Compare Rust checkpoints against the original solvers on the same machine."""

import argparse
import csv
import filecmp
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy import sparse
from scipy.io import mmread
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
    start = cfg.get("l12_offset", 0)
    for i, penalty in enumerate(cfg["l12"]):
        if i < start:
            continue
        for task, part in enumerate(parts):
            label = task + cfg.get("label_offset", 0)
            warm = None
            if not debias and i > start:
                path = oracle / f"Xout_{cfg['run_hash']}_{i - 1}_{label}.npz"
                warm = torch.from_numpy(sparse.load_npz(path).toarray()).to(device=device, dtype=kind)
            elif whole is not None:
                warm = torch.from_numpy(whole[slice(*part)].toarray()).to(device=device, dtype=kind)
            solve = accord_snh_deb if debias else accord_snh
            value = penalty if debias else tuple(map(float, penalty.split(",")))
            log.info(f"Task {task} - row size: {part[1] - part[0]}, starting from: {part[0]}")
            _, finished = solve(
                x, value, ref, log, part, omega=warm, device=device,
                penalty_idx=i, task_idx=label,
            )
            if not finished:
                unfinished.append((task, i))
    output = cli(binary, cfg, "debias" if debias else "fit")
    if unfinished:
        assert output.splitlines()[-1].split("] ", 1)[1] == ", ".join(f"{task}-{i}" for task, i in sorted(unfinished))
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
        assert log.lines == messages, root
    print(f"{root.name}  {len(expected)} identical archives")


def process(binary, cfg, debias=False, reference_path=None):
    base = Path(cfg["out_file"]).parent
    results = base / "results"
    suffix = "_debias" if debias else ""
    args = ["--results-dir", results]
    if debias:
        args.append("--debiased")
    if reference_path is not None:
        args.extend(["--reference", reference_path])
    output = cli(binary, cfg, "process", *args)
    prefix = f"Xout_{cfg['run_hash']}"
    if reference_path is not None:
        reference = mmread(reference_path, spmatrix=True).tocsr()
        s = sparse.diags(1 / np.sqrt(reference.diagonal()))
        pcor = -s @ reference @ s
        pcor.setdiag(1)
        for key, expected in [("theta", reference), ("pcor", sparse.triu(pcor).tocsr())]:
            path = f"{prefix}_reference_{key}.npz"
            sparse.save_npz(base / "python" / path, sparse.csr_matrix(expected))
            compare(base / "python" / path, results / path)
    with (results / f"{prefix}_scores{suffix}.csv").open() as file:
        scores = list(csv.DictReader(file))
    x = np.load(cfg["data_file"])
    n, p = x.shape
    expected_scores = []
    assert len(scores) == len(cfg["l12"])
    for i, score in enumerate(scores):
        name = f"{prefix}_{i}"
        chunks = [sparse.load_npz(base / f"{name}_{j}{suffix}.npz") for j in range(cfg["row_divide"])]
        omega = sparse.vstack(chunks)
        merged = f"{name}_omega{suffix}.npz"
        sparse.save_npz(base / "python" / merged, omega)
        compare(base / "python" / merged, results / merged)

        # the notebook thresholds theta for scoring only
        d = sparse.diags(omega.diagonal())
        theta = (d @ omega + omega.T @ d) / 2
        s = sparse.diags(1 / np.sqrt(theta.diagonal()))
        pcor = -s @ theta @ s
        pcor.setdiag(1)
        for key, reference in [("theta", theta), ("pcor", sparse.triu(pcor))]:
            actual = sparse.load_npz(results / f"{name}_{key}{suffix}.npz")
            assert actual.dtype == reference.dtype and actual.shape == reference.shape
            assert actual.nnz == reference.nnz and (actual != reference).nnz == 0, (name, key)

        t = (omega.T @ d + d @ omega) / 2
        t.data[np.abs(t.data) < 1e-5] = 0
        t.eliminate_zeros()
        count = (t.nnz - p) / 2
        bic = count * np.log(n) + np.sum((x @ (t @ sparse.diags(1 / omega.diagonal()))) ** 2) - n * np.sum(np.log(t.diagonal()))
        epbic = bic + 4 * 0.1 * count * np.log(p)
        expected_scores.append(epbic)
        assert int(score["penalty_idx"]) == i and int(score["num_params"]) == count
        assert float(score["bic"]) == bic and float(score["epbic"]) == epbic, (name, score, bic, epbic)
    assert f"Minimum epBIC at penalty {np.argmin(expected_scores)}" in output
    print(f"{base.name}  {len(scores)} matching merged matrices, precision matrices, correlations and scores")
    return results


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
    results = process(binary, fit)
    whole = results / "Xout_test_1_omega.npz"
    debias = settings(root, "debias" + precision, double, cuda,
                      l12=[0.01, 0.1], resume_from_whole=str(whole))
    check(binary, debias, debias=True)
    process(binary, debias, debias=True, reference_path=ROOT / "data_sample/P_100.mtx")

    # scipy expands csc rows in fortran order, even on a partial warm start
    rng = np.random.default_rng(0)
    data = root / f"csc{precision}.npy"
    initial = root / f"csc{precision}.npz"
    np.save(data, rng.standard_normal((7, 27)))
    w = rng.standard_normal((27, 27)) * 0.25 * (rng.random((27, 27)) < 0.3)
    np.fill_diagonal(w, rng.uniform(0.1, 1.75, 27))
    sparse.save_npz(initial, sparse.csc_matrix(w), compressed=False)
    for deb in (False, True):
        cfg = settings(root, ("csc-debias" if deb else "csc-fit") + precision, double, cuda,
                       data_file=str(data), resume_from_whole=str(initial),
                       row_min=3, row_max=21, row_divide=1, total_device=1,
                       max_round=5, rho=0.5, l12=[0.05, 0.2] if deb else ["0.4, 0.2", "0.2, 0.2"])
        check(binary, cfg, debias=deb)

    no_search = settings(root, "no-search" + precision, double, cuda, data_file=str(data),
                         resume_from_whole=str(initial), row_max=27, row_divide=1,
                         max_inner=0, max_round=2, l12=[0.2], total_device=1)
    check(binary, no_search, debias=True)

    # exercise both sides of the 256 column cholesky cutoff on the same worker
    data = root / f"cutoff{precision}.npy"
    initial = root / f"cutoff{precision}.npz"
    np.save(data, rng.standard_normal((64, 257)))
    warm = np.eye(257)
    warm[0, 1:256] = warm[1, 2:] = 0.02
    warm[1, 0] = 0.02
    sparse.save_npz(initial, sparse.csr_matrix(warm))
    cutoff = settings(root, "cutoff" + precision, double, cuda, data_file=str(data),
                      resume_from_whole=str(initial), row_max=2, row_divide=1,
                      max_round=2, l12=[0.25], total_device=1)
    check(binary, cutoff, debias=True)

    for dtype in (np.float16, np.bool_):
        data = root / f"{dtype.__name__}-{precision}.npy"
        values = rng.standard_normal((17, 21))
        np.save(data, values.astype(dtype) if dtype == np.float16 else values > 0)
        cfg = settings(root, data.stem, double, cuda, data_file=str(data),
                       row_max=21, row_divide=1, l12=["0.28, 0.2"], total_device=1)
        check(binary, cfg)

    # this crosses 8192 values and catches reductions that restart between buffers
    rng = np.random.default_rng(2223)
    large = settings(root, "score" + precision, double, cuda, row_max=51, row_divide=1, l12=["0.15, 0.01"])
    folder = Path(large["out_file"]).parent
    (folder / "python").mkdir(parents=True)
    large["data_file"] = str(folder / "x.npy")
    np.save(large["data_file"], rng.standard_normal((161, 51)))
    m = rng.standard_normal((51, 51)) * (rng.random((51, 51)) < 0.2)
    np.fill_diagonal(m, rng.random(51) + 0.1)
    m[0, 1:3] = 1e-8
    m[1:3, 0] = 0
    sparse.save_npz(folder / "Xout_test_0_0.npz", sparse.csr_matrix(m.astype(np.float64 if double else np.float32)))
    process(binary, large)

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
