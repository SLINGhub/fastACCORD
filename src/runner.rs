use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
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
        .map(|p| match p {
            Penalty::Fit(a, b) => format!("'{a}, {b}'"),
            Penalty::Debias(b) => format!("{b:?}"),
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
    } else if cfg.cuda {
        main.info("CUDA unavailable, using CPU")?;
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

    let job = Job {
        cfg,
        mode,
        hash: &hash,
        main,
        parts,
        whole,
        next: AtomicUsize::new(0),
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

struct Job<'a> {
    cfg: &'a Config,
    mode: Mode,
    hash: &'a str,
    main: &'a Logger,
    parts: Vec<Range<usize>>,
    whole: Option<WarmStart>,
    next: AtomicUsize,
}

impl Job<'_> {
    fn worker(&self, rank: usize, x: &Tensor) -> Result<Vec<(usize, usize)>> {
        let cfg = self.cfg;
        let log = Logger::worker(&cfg.log_file, rank)?;
        let mut unfinished = Vec::new();
        loop {
            let task = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(part) = self.parts.get(task) else {
                break;
            };
            let mut warm = self
                .start(task, part.clone(), x)
                .with_context(|| format!("starting task {task}"))?;
            for i in cfg.l12_offset..cfg.l12.len() {
                log.info(format_args!(
                    "Task {task} - row size: {}, starting from: {}",
                    part.len(),
                    part.start
                ))?;
                // fit continues the last penalty in memory, debias always starts from the same fitted rows
                let start = match self.mode {
                    Mode::Fit => warm.take(),
                    Mode::Debias => warm.as_ref().map(Tensor::shallow_clone),
                };
                let result = solve(x, cfg.l12[i], cfg, &log, part.clone(), start)
                    .with_context(|| format!("task {i}-{task} failed on worker {rank}"))?;
                log.info("Saving Results")?;
                let path = checkpoint(cfg, self.hash, i, task, self.mode);
                Matrix::from_tensor(&result.omega)?.save(&path)?;
                log.info("Saving Complete!")?;
                if self.mode == Mode::Fit && i + 1 < cfg.l12.len() {
                    // later penalties reload a csr checkpoint in python, even if the first was csc
                    warm = Some(result.omega.contiguous());
                }
                if !result.finished {
                    unfinished.push((task, i));
                }
                self.main
                    .info(format_args!("Task {i}-{task} Completed [{rank}]"))?;
            }
        }
        Ok(unfinished)
    }

    fn start(&self, task: usize, part: Range<usize>, x: &Tensor) -> Result<Option<Tensor>> {
        let cfg = self.cfg;
        let omega = if let Some(whole) = &self.whole {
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
