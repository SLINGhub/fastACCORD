#![doc = include_str!("../README.md")]

mod config;
mod logger;
pub mod npy;
pub mod npz;
pub mod process;
mod runner;
mod solver;
pub mod utils;

pub use config::{Config, Mode, Penalty};
pub use logger::Logger;
pub use runner::{RunSummary, run};
pub use solver::{Solution, accord_snh, accord_snh_deb, solve, sparse};
