# Configuration guide

See [config.yaml](config.yaml) for fitting and [config_debias.yaml](config_debias.yaml) for debiasing. Both use zero-based row, penalty and partition indices. Paths resolve from the working directory.

## Input and output

| Key | Meaning |
| --- | --- |
| `data_file` | A normalized NumPy `.npy` matrix of shape `(n, p)`, with observations in rows and variables in columns. The solver uses the values as supplied. |
| `out_file` | File prefix such as `out/Xout`. The runner creates the parent directory. |
| `log_file` | Worker log prefix. Worker 0 appends to `<log_file>_0.log`. Pass `--log` separately for the main log. |
| `run_hash` | Optional run identifier. The CLI override `--run-hash` takes priority. Otherwise the runner uses this value, the last underscore-delimited part of `resume`, or four random hexadecimal digits. Use an existing hash for processing. |

The fit checkpoint for penalty 1 and partition label 3 with hash `1af5` is `out/Xout_1af5_1_3.npz`. Debias adds `_debias` before the extension. Changing the hash keeps prior output files separate.

## Penalty path

Fit accepts a sequence of L1 and L2 pairs. L1 sets the off-diagonal threshold and L2 regularizes the linear systems. Each partition continues from the preceding penalty.

```yaml
l12:
  - 0.4, 0.01
  - 0.35, 0.01
  - 0.3, 0.01
```

Debias takes one L2 value per entry and recomputes each solution on the support of the same fitted matrix.

```yaml
l12: [0.01, 0.1]
resume_from_whole: results/Xout_1af5_1_omega.npz
```

## Partitioning and devices

| Key | Meaning |
| --- | --- |
| `row_min`, `row_max` | Solve rows in `[row_min, row_max)`. Set these to `0` and `p` to fit the full matrix. |
| `row_divide` | Number of partitions. For 10 rows and 3 partitions the sizes are 4, 3 and 3. Increasing the count reduces the dense working set per partition. |
| `total_device` | Number of concurrent partition workers, capped at the partition count. CPU workers share the input. With CUDA, each worker uses its own visible device. |
| `CUDA` | Use CUDA when available. The CLI logs a CPU fallback when CUDA is unavailable and reports a device-count error if too few GPUs are visible. |
| `float64` | Use float64 when true and float32 otherwise. Input and warm starts are converted to this precision. |
| `label_offset` | Added to partition indices in checkpoint names, including the names used for resume. The numerical row range still comes from `row_min` and `row_max`. |

On CPU, independent Newton row solves can run in parallel within each partition. Set `RAYON_NUM_THREADS=1` to serialize those batches. Torch also controls its own kernel threads. Partition boundaries can affect the joint proximal line search. Keep the same partitioning and precision when comparing runs.

## Resume

`l12_offset` is the first penalty index to run or process. For example, to resume fitting at penalty 2 using the existing results from penalty 1, use the same input, penalty list, row bounds and partition labels.

```yaml
resume: out/Xout_1af5
l12_offset: 2
```

For partition label 3 this reads `out/Xout_1af5_1_3.npz` and writes `out/Xout_1af5_2_3.npz`. When the offset is zero, the input name is `<resume>_<label>.npz`.

`resume_from_whole` takes a sparse `p × p` omega archive. The runner reads it once and extracts each worker's rows. Fit gives `resume` priority if both settings are present. Debias always requires `resume_from_whole`. Use a new hash to write a separate run.

## Solver controls

| Key | Meaning |
| --- | --- |
| `eps` | Residual tolerance for row convergence. Debias fixes the support to entries with `abs(omega) > eps`. |
| `rho` | Backtracking factor in `(0, 1]`. Multiplies the trial step after a rejected update. |
| `sigma` | Controls the required decrease in the Newton merit function. |
| `gamma` | The proximal phase can end when the new summed merit falls below `gamma` times its initial value. |
| `tau_init` | Initial step size for each proximal iteration. |
| `max_round` | Maximum global rounds. Setting this to zero during fitting sends remaining rows directly to the ACCORD-only phase. |
| `max_outer` | Maximum iterations per proximal or ACCORD-only call. |
| `max_inner` | Maximum Newton updates per fit round and backtracking limit. Debias performs one Newton update per round and allows zero backtracking steps. |
| `max_active` | Fit tries Newton updates when a row has at most `max(n, max_active)` active entries. The sample count is a lower bound on this limit. Other unconverged rows use the proximal step. |
| `log_interval` | Frequency of proximal progress reports. The ACCORD-only phase also tests objective convergence at this interval, so changing it can change the result. |

A fit that exhausts its final iteration limit still saves a checkpoint. The main log lists unfinished `partition-penalty` pairs. Debias retains the Python completion flag even if it reaches `max_round`. Check the converged row count in the worker logs.
