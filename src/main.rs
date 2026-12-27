mod cli;

use anyhow::{Result, ensure};
use clap::Parser;
use std::path::Path;

use cli::{Args, Command};
use fastaccord::{Config, Logger, Mode, run};

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.debiased || args.command == Command::Process,
        "--debiased is for processing debiased partitions"
    );
    ensure!(
        args.reference.is_none() || args.command == Command::Process,
        "--reference is for processing fitted or debiased partitions"
    );
    let (mode, default_log) = match args.command {
        Command::Fit => (Mode::Fit, "main.log"),
        Command::Debias => (Mode::Debias, "main_debias.log"),
        Command::Process if args.debiased => (Mode::Debias, "process_debias.log"),
        Command::Process => (Mode::Fit, "process.log"),
    };
    let mut cfg = Config::load(&args.config, mode)?;
    if let Some(hash) = args.run_hash {
        cfg.run_hash = Some(hash);
    }
    let logger = Logger::main(args.log.as_deref().unwrap_or(Path::new(default_log)))?;
    let result = match args.command {
        Command::Process => fastaccord::process::run(
            &cfg,
            mode,
            &args.results_dir,
            args.reference.as_deref(),
            &logger,
        )
        .map(|_| ()),
        _ => run(&cfg, mode, &logger).map(|_| ()),
    };
    if let Err(err) = result {
        logger.info(format_args!("Error: {err:#}"))?;
        return Err(err);
    }
    Ok(())
}
