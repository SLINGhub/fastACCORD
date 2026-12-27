"""Compare the real Python entry points and Rust CLI, including progress and checkpoint bytes."""

import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from scipy import sparse
import yaml

ROOT = Path(__file__).resolve().parents[1]
ELAPSED = re.compile(r"^\[\d+\.\d{2}\] (.*)$")
CLOCK = re.compile(r"^(Start Time|All processes completed): \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
DONE = re.compile(r"Task (\d+)-(\d+) Completed \[(\d+)\]")
START = re.compile(r"Task (\d+) - row size: \d+, starting from: \d+")


def run(cmd, cwd):
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0 and not result.stderr, (cmd, result.stdout, result.stderr)
    return result.stdout


def messages(text):
    assert not text or text.endswith("\n")
    for line in text.splitlines():
        match = ELAPSED.fullmatch(line)
        assert match, line
        yield match[1]


def transcript(folder, cfg, stdout):
    workers = cfg["total_device"]
    main = (folder / "main.log").read_text()
    # python workers can write to stdout and the shared log in different orders
    if workers == 1:
        assert stdout == main
    else:
        assert sorted(stdout.splitlines()) == sorted(main.splitlines())

    lines = [CLOCK.sub(r"\1: <time>", line) for line in messages(main)]
    tasks = []
    assignments = Counter()
    for line in lines:
        if match := DONE.fullmatch(line):
            penalty, part, rank = map(int, match.groups())
            assert 0 <= rank < workers
            tasks.append((penalty, part))
            assignments[rank, part] += 1
    expected = [(i, part) for i in range(cfg.get("l12_offset", 0), len(cfg["l12"]))
                for part in range(cfg["row_divide"])]
    assert (tasks if workers == 1 else sorted(tasks)) == expected, tasks

    logs = sorted(folder.glob("worker_*.log"))
    assert [p.name for p in logs] == [f"worker_{i}.log" for i in range(workers)]
    blocks = []
    for rank, path in enumerate(logs):
        block = []
        for line in messages(path.read_text()):
            if match := START.fullmatch(line):
                assert not block, block
                assignments[rank, int(match[1])] -= 1
            else:
                assert block, line
            block.append(line)
            if line == "Saving Complete!":
                blocks.append(block)
                block = []
        assert not block, block
    assert not any(assignments.values()), assignments
    if workers > 1:
        # compare whole task transcripts, only the rank and completion order can vary
        lines = [line for line in lines if not DONE.fullmatch(line)]
        blocks.sort()
    return lines, blocks


def compare(root, binary, cfg, debias=False):
    script = "main_debias.py" if debias else "main.py"
    mode = "debias" if debias else "fit"
    # exercise both the default fit invocation and the explicit mode
    flags = [mode] if debias or cfg["total_device"] > 1 else []
    outputs = []
    for name, cmd in [("python", [sys.executable, ROOT / script]), ("rust", [binary, *flags])]:
        folder = root / name
        folder.mkdir(parents=True)
        config = dict(cfg, out_file="Xout", log_file="worker")
        (folder / "cfg.yaml").write_text(yaml.safe_dump(config))
        stdout = run([*cmd, "--config", "cfg.yaml", "--log", "main.log"], folder)
        outputs.append(transcript(folder, cfg, stdout))
    assert outputs[0] == outputs[1], (root.name, outputs)
    archives = sorted((root / "python").glob("*.npz"))
    assert len(archives) == cfg["row_divide"] * (len(cfg["l12"]) - cfg.get("l12_offset", 0))
    assert [p.name for p in archives] == sorted(p.name for p in (root / "rust").glob("*.npz"))
    for path in archives:
        assert path.read_bytes() == (root / "rust" / path.name).read_bytes(), path.name
    print(f"{root.name}  matching logs and {len(archives)} identical archives")


def suite(binary, root):
    for script, args in [("main.py", []), ("main_debias.py", ["debias"])]:
        expected = run([sys.executable, ROOT / script, "--help"], root)
        assert run([binary, *args, "--help"], root) == expected, script

    sample = root / "sample.npy"
    np.save(sample, np.load(ROOT / "data_sample/X_100.npy")[:, :12])
    cfg = yaml.safe_load((ROOT / "cfg/config.yaml").read_text())
    cfg.update(data_file=str(sample), row_max=12, run_hash="clip", CUDA=False, float64=True)
    whole = root / "whole.npz"
    for workers in (1, 2):
        cfg.update(total_device=workers, row_divide=workers + 1, row_max=13 - workers)
        fit = root / f"fit-{workers}"
        compare(fit, binary, dict(cfg, l12=["0.4000,0.0100", "0.3500, 0.0200"]))
        if workers == 1:
            parts = [sparse.load_npz(fit / "python" / f"Xout_clip_1_{i}.npz") for i in range(2)]
            sparse.save_npz(whole, sparse.vstack(parts))
        debias = dict(cfg, resume_from_whole=str(whole), l12=[0.01, 0.1])
        compare(root / f"debias-{workers}", binary, debias, debias=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/fastaccord")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        suite(args.binary.resolve(), Path(tmp))
