# Configuration guide
This document explains each parameter in the YAML configuration with examples.

---

## 1. Data I/O

### `data_file`
Path to the input dataset.
- Expected format: NumPy `.npy`.
- Typically shaped `(n, p)` where `n` = samples and `p` = variables/features.

### `out_file`
Output directory where results/checkpoints will be written.

---

## 2. Regularization (L1 & L2 penalties)

### `l12:`
A list of `(l1_penalty, l2_penalty)` pairs. The solver typically runs once per pair.

Example:
l12:
  - 0.46, 0.01
  - 0.43, 0.01
  - 0.40, 0.01

Meaning:
- `l1_penalty`: Lasso-type sparsity-inducing penalty.
- `l2_penalty`: Ridge-type regularity penalty.

---

## 3. Line search / acceptance controls

### `rho`
Backtracking shrink factor.
- In Newton updates, it damps an overly aggressive Newton step (moves closer to the previous iterate).
- In proximal updates, it reduces the step size `tau` when an acceptance test fails.
Smaller `rho` ⇒ stronger shrinkage (more conservative); larger `rho` ⇒ weaker shrinkage (more aggressive).

### `sigma`
Armijo-type constant for Newton backtracking.
- It controls how much the merit must decrease before a Newton step is accepted.
Larger `sigma` ⇒ stricter acceptance (more backtracking); smaller `sigma` ⇒ easier acceptance.

### `gamma`
Early-stop threshold for proximal updates.
- It decides whether the proximal phase has improved enough (relative reduction of the merit) to terminate.
Larger `gamma` ⇒ stops earlier; smaller `gamma` ⇒ requires more improvement (runs longer).

---

## 4. Step size and numerical tolerances

### `tau_init`
Initial step size for proximal gradient steps.
- Too large → frequent backtracking or instability.
- Too small → slower progress.

### `eps`
Numerical tolerance used for convergence checks and sparsity thresholding.
Common uses:
- Marking rows as converged if a residual/merit function is below `eps`.
- Counting nonzeros via `|omega_ij| > eps`.

---

## 5. Iteration limits

### `max_round`
Maximum number of global outer rounds (top-level iterations).

### `max_outer`
Maximum iterations for an outer loop inside proximal methods (e.g., PGD iterations).

### `max_inner`
Maximum iterations for inner loops, commonly used for:
- backtracking line search iterations, and/or
- inner updates per outer iteration.

### `max_active`
Maximum number of active varialbes allowed for updating the row with semismooth Newton update
- If the number of active rows exceeds `max_active`, only a subset of rows will be updated.
- Excessive `max_active` will slow down solving the linear system in the Newton update process. Also, avoid setting `max_active` bigger than the number of samples in the dataset if L2 penalty is 0.

---

## 6. Large-scale row partitioning (multi-GPU / chunking)

These parameters specify which rows of the problem are processed and how rows are chunked.

### `row_min`
Starting row index.

### `row_max`
Ending row index.
- Often equals `p` when computing all rows.

### `row_divide`
Row chunk size per partition.
- Smaller → lower memory per chunk but more overhead.
- Larger → better throughput but higher memory usage.

### `total_device`
Number of Processes used for the run. When CUDA is enabled, each process uses separate GPU.

### `label_offset`
Integer offset added to each `task_id` when naming/saving outputs.
- Useful when splitting a large run into multiple batches and you want output indices to continue from a previous run.

### `l12_offset`
The index of the penalty in the `l12` list to start from. 
- Useful for resuming a run from a specific penalty. 
- When used, you should typically also set `resume` to point to the results of the penalty exactly before this index (i.e. `l12_offset - 1`).

---

## 7. Logging

### `log_file`
log file for each process.

### `log_interval`
How frequently to log progress (every `log_interval` iterations).

---

## 8. Resume / Warm start (optional)

### `resume`
Path prefix for resuming from previously saved partition-level results.
- If set, the runner attempts to load the saved `omega` for each `(lambda, task_id)` and continue.
- Useful for restarting an interrupted run using per-partition checkpoints.

### `resume_from_whole`
Path to a saved **full** solution matrix (typically a `.npz` saved via `scipy.sparse`).
- If set, the runner slices the rows corresponding to the current partition and uses the slice as the initial `omega_old`.

---

## 9. Device and precision

### `CUDA`
Enable CUDA (GPU) execution.

### `float64`
Numeric precision setting:
- `False` → float32 (`torch.float32`)
- `True` → float64 (`torch.float64`)

Notes:
- float64 improves numerical stability but costs ~2× memory and can be much slower on many GPUs.
- For very large `p`, float32 is often necessary to avoid OOM.

---

## Practical Tips

- If out of memory error occurs, increase `row_divide`, reduce `max_active` and/or keep `float64: False`.
- If progress is slow, consider tuning `tau_init`, `rho`, and `sigma` to reduce excessive backtracking.