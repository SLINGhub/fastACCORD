use std::collections::VecDeque;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::thread;

use anyhow::{Context, Result, anyhow, ensure};
use chrono::Local;
use tch::{Cuda, Device, Kind, Tensor};
use uuid::Uuid;

use crate::npz::{Matrix, WarmStart};
use crate::utils::partition_range;
use crate::{Config, Logger, Mode, Penalty, npy, solve};

#[derive(Debug)]
pub struct RunSummary {
    pub run_hash: String,
    pub unfinished: Vec<(usize, usize)>,
}

pub(crate) fn run_hash(cfg: &Config, generate: bool) -> Result<String> {
    let mut hash = cfg.run_hash.clone().or_else(|| {
        cfg.resume
            .as_ref()?
            .file_name()?
            .to_str()?
            .rsplit('_')
            .next()
            .map(str::to_owned)
    });
    if generate && hash.is_none() {
        hash = Some(Uuid::new_v4().simple().to_string()[..4].to_owned());
    }
    let hash = hash.context("provide --run-hash or set run_hash in the config")?;
    ensure!(
        !hash.trim().is_empty() && !hash.contains(['/', '\\', '\0']),
        "invalid run hash"
    );
    Ok(hash)
}

pub(crate) fn append(prefix: &Path, suffix: &str) -> PathBuf {
    let mut path = prefix.as_os_str().to_owned();
    path.push(suffix);
    path.into()
}

pub(crate) fn checkpoint(
    cfg: &Config,
    hash: &str,
    penalty: usize,
    task: usize,
    mode: Mode,
) -> PathBuf {
    let label = task + cfg.label_offset;
    let suffix = if mode == Mode::Debias { "_debias" } else { "" };
    append(
        &cfg.out_file,
        &format!("_{hash}_{penalty}_{label}{suffix}.npz"),
    )
}

fn resume_path(prefix: &Path, offset: usize, label: usize) -> PathBuf {
    match offset.checked_sub(1) {
        Some(previous) => append(prefix, &format!("_{previous}_{label}.npz")),
        None => append(prefix, &format!("_{label}.npz")),
    }
}

fn penalty_list(cfg: &Config, mode: Mode) -> String {
    let start = if mode == Mode::Fit { cfg.l12_offset } else { 0 };
    let values = cfg.l12[start..]
        .iter()
        .enumerate()
        .map(|(i, p)| {
            // library callers can replace penalties after loading the config
            if let Some((original, label)) = cfg.l12_labels.get(start + i)
                && p == original
            {
                return label.clone();
            }
            match p {
                Penalty::Fit(a, b) => format!("'{a}, {b}'"),
                Penalty::Debias(b) => crate::config::python_float(*b),
            }
        })
        .collect::<Vec<_>>();
    format!("[{}]", values.join(", "))
}

pub fn run(cfg: &Config, mode: Mode, main: &Logger) -> Result<RunSummary> {
    cfg.validate(mode)?;
    let hash = run_hash(cfg, true)?;
    let parts = partition_range(cfg.row_min..cfg.row_max, cfg.row_divide)?;
    let workers = cfg.total_device.min(parts.len());
    let cuda = cfg.cuda && Cuda::is_available();
    if cuda {
        ensure!(
            workers <= Cuda::device_count() as usize,
            "requested {workers} workers but only {} CUDA devices are visible",
            Cuda::device_count()
        );
    }
    main.info(format_args!(
        "Start Time: {}",
        Local::now().format("%Y-%m-%d %H:%M:%S")
    ))?;
    main.info(format_args!("Run Hash: {hash}"))?;
    main.info(format_args!("L12 Penalties: {}", penalty_list(cfg, mode)))?;

    let kind = if cfg.float64 {
        Kind::Double
    } else {
        Kind::Float
    };
    let x = npy::read(&cfg.data_file)?.f_to_kind(kind)?;
    let p = x.size()[1] as usize;
    ensure!(
        cfg.row_max <= p,
        "row_max exceeds the {p} columns of data_file"
    );
    let whole = match mode {
        Mode::Debias => Some(
            cfg.resume_from_whole
                .as_deref()
                .context("debias requires resume_from_whole")?,
        ),
        Mode::Fit if cfg.resume.is_some() => None,
        Mode::Fit => cfg.resume_from_whole.as_deref(),
    }
    .map(WarmStart::read)
    .transpose()?;
    if let Some(m) = &whole {
        ensure!(
            m.shape() == [p as u64, p as u64],
            "resume_from_whole must have shape {p} x {p}, got {:?}",
            m.shape()
        );
    }

    let pending = (0..parts.len())
        .map(|partition| Task {
            partition,
            penalty: cfg.l12_offset,
            previous: None,
        })
        .collect();
    let job = Job {
        cfg,
        mode,
        hash: &hash,
        main,
        parts,
        whole,
        pending: Mutex::new(pending),
    };
    let job = &job;
    let mut unfinished = thread::scope(|scope| -> Result<Vec<_>> {
        let mut handles = Vec::with_capacity(workers);
        for rank in 0..workers {
            let x = x.shallow_clone();
            let device = if cuda {
                Device::Cuda(rank)
            } else {
                Device::Cpu
            };
            handles.push(
                thread::Builder::new()
                    .name(format!("worker-{rank}"))
                    .spawn_scoped(scope, move || job.worker(rank, &x.f_to_device(device)?))?,
            );
        }
        let mut unfinished = Vec::new();
        for handle in handles {
            unfinished.extend(
                handle
                    .join()
                    .map_err(|_| anyhow!("solver worker panicked"))??,
            );
        }
        Ok(unfinished)
    })?;
    unfinished.sort_unstable();
    main.info(format_args!(
        "All processes completed: {}",
        Local::now().format("%Y-%m-%d %H:%M:%S")
    ))?;
    if !unfinished.is_empty() {
        main.info("Check following processes with maximum loop:")?;
        main.info(
            unfinished
                .iter()
                .map(|(task, penalty)| format!("{task}-{penalty}"))
                .collect::<Vec<_>>()
                .join(", "),
        )?;
    }
    Ok(RunSummary {
        run_hash: hash,
        unfinished,
    })
}

struct Task {
    partition: usize,
    penalty: usize,
    previous: Option<Matrix>,
}

struct Job<'a> {
    cfg: &'a Config,
    mode: Mode,
    hash: &'a str,
    main: &'a Logger,
    parts: Vec<Range<usize>>,
    whole: Option<WarmStart>,
    pending: Mutex<VecDeque<Task>>,
}

impl Job<'_> {
    fn queue(&self) -> Result<std::sync::MutexGuard<'_, VecDeque<Task>>> {
        self.pending
            .lock()
            .map_err(|_| anyhow!("task queue lock poisoned"))
    }

    fn worker(&self, rank: usize, x: &Tensor) -> Result<Vec<(usize, usize)>> {
        let cfg = self.cfg;
        let log = Logger::worker(&cfg.log_file, rank)?;
        let mut unfinished = Vec::new();
        loop {
            let next = self.queue()?.pop_front();
            let Some(next) = next else {
                break;
            };
            let (task, i) = (next.partition, next.penalty);
            let part = self.parts[task].clone();
            let start = self
                .start(next, x)
                .with_context(|| format!("starting task {task}"))?;
            log.info(format_args!(
                "Task {task} - row size: {}, starting from: {}",
                part.len(),
                part.start
            ))?;
            let result = solve(x, cfg.l12[i], cfg, &log, part, start)
                .with_context(|| format!("task {i}-{task} failed on worker {rank}"))?;
            log.info("Saving Results")?;
            let matrix = Matrix::from_tensor(&result.omega)?;
            matrix.save(&checkpoint(cfg, self.hash, i, task, self.mode))?;
            log.info("Saving Complete!")?;
            if !result.finished {
                unfinished.push((task, i));
            }
            self.main
                .info(format_args!("Task {i}-{task} Completed [{rank}]"))?;

            // python queues the next penalty behind the other partitions as each task finishes
            if i + 1 < cfg.l12.len() {
                // bound the combined cache, larger warm starts can use the checkpoint we just wrote
                const CACHE_BYTES: usize = 64 * 1024 * 1024;
                let keep = self.mode == Mode::Fit
                    && matrix.storage_bytes() <= CACHE_BYTES / self.parts.len();
                self.queue()?.push_back(Task {
                    partition: task,
                    penalty: i + 1,
                    previous: keep.then_some(matrix),
                });
            }
        }
        Ok(unfinished)
    }

    fn start(&self, next: Task, x: &Tensor) -> Result<Option<Tensor>> {
        let task = next.partition;
        let part = self.parts[task].clone();
        let cfg = self.cfg;
        // only fit continues from a previous penalty, debias always uses the same fitted rows
        let omega = if self.mode == Mode::Fit && next.penalty > cfg.l12_offset {
            let matrix = match next.previous {
                Some(matrix) => matrix,
                None => crate::npz::read(&checkpoint(
                    cfg,
                    self.hash,
                    next.penalty - 1,
                    task,
                    self.mode,
                ))?,
            };
            matrix.rows(0..part.len())?
        } else if let Some(whole) = &self.whole {
            whole.rows(part)?
        } else if let Some(prefix) = &cfg.resume {
            let path = resume_path(prefix, cfg.l12_offset, task + cfg.label_offset);
            let chunk = WarmStart::read(&path)?;
            ensure!(
                chunk.shape() == [part.len() as u64, x.size()[1] as u64],
                "wrong partition shape in {}",
                path.display()
            );
            chunk.rows(0..part.len())?
        } else {
            return Ok(None);
        };
        Ok(Some(omega.f_to_kind(x.kind())?.f_to_device(x.device())?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penalty_labels_follow_the_python_slice_and_number_format() -> Result<()> {
        let base = "data_file: x.npy\nout_file: out/x\nrow_max: 1\nl12_offset: 1\n";
        let mut fit = Config::parse(
            &format!("{base}l12: ['0.4, 0.1', '0.3000,0.0100']"),
            Mode::Fit,
        )?;
        assert_eq!(penalty_list(&fit, Mode::Fit), "['0.3000,0.0100']");
        fit.l12[1] = Penalty::Fit(0.2, 0.1);
        assert_eq!(penalty_list(&fit, Mode::Fit), "['0.2, 0.1']");
        let debias = Config::parse(
            &format!("{base}l12: [0, 1.0e-5, 2.0, 1.0e+18]"),
            Mode::Debias,
        )?;
        assert_eq!(
            penalty_list(&debias, Mode::Debias),
            "[0, 1e-05, 2.0, 1e+18]"
        );
        Ok(())
    }

    #[test]
    fn a_warm_start_can_fall_back_to_the_saved_partition() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cfg = Config {
            out_file: dir.path().join("Xout"),
            label_offset: 7,
            ..Config::default()
        };
        let job = Job {
            cfg: &cfg,
            mode: Mode::Fit,
            hash: "test",
            main: &Logger::silent(),
            parts: vec![0..2, 2..4],
            whole: None,
            pending: Mutex::default(),
        };
        let x = Tensor::eye(4, (Kind::Double, Device::Cpu));
        let omega = x.narrow(0, 2, 2);
        let matrix = Matrix::from_tensor(&omega)?;
        matrix.save(&dir.path().join("Xout_test_1_8.npz"))?;
        for previous in [None, Some(matrix)] {
            let task = Task {
                partition: 1,
                penalty: 2,
                previous,
            };
            assert!(job.start(task, &x)?.unwrap().equal(&omega));
        }
        Ok(())
    }

    #[test]
    fn resume_uses_the_previous_penalty_and_global_label() -> Result<()> {
        let prefix = Path::new("out/one.two_442a");
        let mut cfg = Config {
            resume: Some(prefix.into()),
            ..Config::default()
        };
        assert_eq!(run_hash(&cfg, false)?, "442a");
        assert_eq!(
            resume_path(prefix, 0, 3),
            Path::new("out/one.two_442a_3.npz")
        );
        assert_eq!(
            resume_path(prefix, 2, 3),
            Path::new("out/one.two_442a_1_3.npz")
        );
        cfg.run_hash = Some("override".into());
        assert_eq!(run_hash(&cfg, false)?, "override");
        Ok(())
    }
}
