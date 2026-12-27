use std::ffi::OsString;
use std::path::PathBuf;

use clap::error::ErrorKind;
use clap::{CommandFactory, Parser, ValueEnum};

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
    args_override_self = true,
    infer_long_args = true,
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

// keep the two python entry points' help and diagnostics, process has its own clap help
const OPTIONS: &str = "options:
  -h, --help       show this help message and exit
  --config CONFIG
  --log LOG";

pub fn parse() -> Args {
    let raw: Vec<_> = std::env::args_os().collect();
    Args::try_parse_from(&raw).unwrap_or_else(|err| {
        let Some((program, error)) = diagnostic(&raw[1..], err.kind()) else {
            err.exit()
        };
        let usage = format!("usage: {program} [-h] [--config CONFIG] [--log LOG]");
        if let Some(message) = error {
            eprintln!("{usage}\n{program}: error: {message}");
            std::process::exit(2);
        }
        println!("{usage}\n\n{OPTIONS}");
        std::process::exit(0);
    })
}

fn diagnostic(raw: &[OsString], kind: ErrorKind) -> Option<(&'static str, Option<String>)> {
    if kind == ErrorKind::DisplayVersion {
        return None;
    }
    let spec = Args::command();
    let mut program = "main.py";
    let mut positional = true;
    let mut unknown = Vec::new();
    let mut args = raw.iter();
    while let Some(arg) = args.next() {
        let name = arg.to_string_lossy();
        match name.as_ref() {
            "process" if positional => return None,
            "fit" | "debias" if positional => {
                positional = false;
                if name == "debias" {
                    program = "main_debias.py";
                }
            }
            "--" => {
                unknown.push(name);
                unknown.extend(args.map(|a| a.to_string_lossy()));
                break;
            }
            "-h" | "--help" => return Some((program, None)),
            _ => {
                // skip flag values so a file named debias doesn't change the usage line
                let flag = name.strip_prefix("--").unwrap_or_default();
                let key = flag.split('=').next().unwrap_or_default();
                if let Some(option) = spec.get_arguments().find(|a| a.get_long() == Some(key)) {
                    if option.get_action().takes_values()
                        && !flag.contains('=')
                        && args
                            .next()
                            .is_none_or(|a| a != "-" && a.as_encoded_bytes().starts_with(b"-"))
                    {
                        return Some((
                            program,
                            Some(format!("argument {name}: expected one argument")),
                        ));
                    }
                } else {
                    unknown.push(name);
                }
            }
        }
    }
    let message = if kind == ErrorKind::DisplayHelp {
        return Some((program, None));
    } else if !unknown.is_empty() {
        format!("unrecognized arguments: {}", unknown.join(" "))
    } else if kind == ErrorKind::MissingRequiredArgument {
        "the following arguments are required: --config".to_owned()
    } else {
        return None;
    };
    Some((program, Some(message)))
}
