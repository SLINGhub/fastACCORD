mod cli;

use anyhow::Result;
use clap::Parser;
use std::path::Path;

use cli::{Args, Command};
use fastaccord::{Config, Logger, Mode, run};

fn main() -> Result<()> {
    let args = Args::parse();
    let (mode, default_log) = match args.command {
        Command::Fit => (Mode::Fit, "main.log"),
        Command::Debias => (Mode::Debias, "main_debias.log"),
    };
    let mut cfg = Config::load(&args.config, mode)?;
    if let Some(hash) = args.run_hash {
        cfg.run_hash = Some(hash);
    }
    let logger = Logger::main(args.log.as_deref().unwrap_or(Path::new(default_log)))?;
    if let Err(err) = run(&cfg, mode, &logger) {
        logger.info(format_args!("Error: {err:#}"))?;
        return Err(err);
    }
    Ok(())
}
