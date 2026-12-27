use std::fmt::Display;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};

#[derive(Debug)]
pub struct Logger {
    start: Instant,
    file: Option<Mutex<File>>,
    echo: bool,
}

impl Logger {
    pub fn main(path: &Path) -> Result<Self> {
        Self::open(path, true)
    }

    pub fn worker(prefix: &Path, rank: usize) -> Result<Self> {
        let mut path = prefix.as_os_str().to_owned();
        path.push(format!("_{rank}.log"));
        Self::open(Path::new(&path), false)
    }

    fn open(path: &Path, echo: bool) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("opening {}", path.display()))?;
        Ok(Self {
            start: Instant::now(),
            file: Some(Mutex::new(file)),
            echo,
        })
    }

    pub fn stdout() -> Self {
        Self {
            echo: true,
            ..Self::silent()
        }
    }

    pub fn silent() -> Self {
        Self {
            start: Instant::now(),
            file: None,
            echo: false,
        }
    }

    pub fn info(&self, message: impl Display) -> Result<()> {
        if self.file.is_none() && !self.echo {
            return Ok(());
        }
        let line = format!("[{:.2}] {message}\n", self.start.elapsed().as_secs_f64());
        let mut file = self
            .file
            .as_ref()
            .map(Mutex::lock)
            .transpose()
            .map_err(|_| anyhow!("log file lock poisoned"))?;
        if let Some(output) = &mut file {
            output.write_all(line.as_bytes())?;
        }
        if self.echo {
            io::stdout().lock().write_all(line.as_bytes())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_worker_logs_by_rank() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let prefix = dir.path().join("log/out.v1");
        Logger::worker(&prefix, 3)?.info("first")?;
        let logger = Logger::worker(&prefix, 3)?;
        std::thread::scope(|s| {
            for i in 0..4 {
                let logger = &logger;
                s.spawn(move || logger.info(i).unwrap());
            }
        });
        let contents = fs::read_to_string(dir.path().join("log/out.v1_3.log"))?;
        assert_eq!(contents.lines().count(), 5);
        assert!(contents.lines().next().unwrap().ends_with("] first"));
        Ok(())
    }
}
