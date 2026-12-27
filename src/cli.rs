use std::path::PathBuf;

use clap::{Parser, ValueEnum};

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum Command {
    #[default]
    #[value(help = "Fit precision matrices")]
    Fit,
    #[value(help = "Debias fitted precision matrices")]
    Debias,
    #[value(help = "Merge partitions and compute precision, partial correlations and epBIC")]
    Process,
}

#[derive(Debug, Parser)]
#[command(
    name = "fastaccord",
    version,
    about = "Sparse precision matrix estimation with fastACCORD"
)]
pub struct Args {
    #[arg(value_enum, default_value_t = Command::Fit, help = "Mode to run")]
    pub command: Command,

    #[arg(long, value_name = "PATH", help = "Path to the config file")]
    pub config: PathBuf,

    #[arg(long, value_name = "PATH", help = "Path to the main log file")]
    pub log: Option<PathBuf>,

    #[arg(long, value_name = "HASH", help = "Override run hash")]
    pub run_hash: Option<String>,

    #[arg(
        long,
        value_name = "DIR",
        default_value = "results",
        help = "Directory for processed outputs"
    )]
    pub results_dir: PathBuf,

    #[arg(
        long,
        value_name = "MTX",
        help = "Also process a reference precision matrix in Matrix Market format"
    )]
    pub reference: Option<PathBuf>,

    #[arg(long, help = "Process debiased outputs")]
    pub debiased: bool,
}
