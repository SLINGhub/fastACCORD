use std::fmt::Display;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Deserializer, de};
use serde_yaml::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Fit,
    Debias,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Penalty {
    Fit(f64, f64),
    Debias(f64),
}

impl Penalty {
    pub(crate) fn mode(self) -> Mode {
        match self {
            Self::Fit(..) => Mode::Fit,
            Self::Debias(_) => Mode::Debias,
        }
    }

    fn parse(value: &Value) -> Result<Self> {
        fn number(value: &Value) -> Result<f64> {
            match value {
                Value::String(s) => Ok(s.trim().parse()?),
                _ => value.as_f64().context("expected a numeric penalty"),
            }
        }

        let penalty = match value {
            Value::String(s) if s.contains(',') => {
                let (a, b) = s.split_once(',').unwrap();
                Self::Fit(a.trim().parse()?, b.trim().parse()?)
            }
            Value::Sequence(pair) => {
                ensure!(pair.len() == 2, "expected two penalties");
                Self::Fit(number(&pair[0])?, number(&pair[1])?)
            }
            _ => Self::Debias(number(value)?),
        };
        let (a, b) = match penalty {
            Self::Fit(a, b) => (a, b),
            Self::Debias(b) => (0., b),
        };
        ensure!(
            a.is_finite() && b.is_finite() && a >= 0. && b >= 0.,
            "penalties must be finite and nonnegative"
        );
        Ok(penalty)
    }
}

fn penalty_label(value: &Value) -> String {
    match value {
        Value::String(s) => format!("'{s}'")
            .replace('\t', "\\t")
            .replace('\n', "\\n")
            .replace('\r', "\\r"),
        Value::Number(n) if n.is_f64() => python_float(n.as_f64().unwrap()),
        Value::Number(n) => n.to_string(),
        Value::Sequence(pair) => {
            format!("[{}, {}]", penalty_label(&pair[0]), penalty_label(&pair[1]))
        }
        _ => unreachable!("penalties were already validated"),
    }
}

pub(crate) fn python_float(v: f64) -> String {
    let text = format!("{v:?}");
    if let Some((fraction, exp)) = text.split_once('e') {
        format!("{fraction}e{:+03}", exp.parse::<i32>().unwrap())
    } else {
        text
    }
}

fn penalties<'de, D: Deserializer<'de>>(input: D) -> Result<Vec<Penalty>, D::Error> {
    let items = Vec::<Value>::deserialize(input)?;
    items
        .iter()
        .enumerate()
        .map(|(i, v)| Penalty::parse(v).map_err(|e| de::Error::custom(format!("l12[{i}] {e}"))))
        .collect()
}

// python also accepts quoted numbers and scientific notation in the yaml
fn number<'de, D, T>(input: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: FromStr,
    T::Err: Display,
{
    String::deserialize(input)?
        .trim()
        .parse()
        .map_err(de::Error::custom)
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Config {
    pub data_file: PathBuf,
    pub out_file: PathBuf,
    pub log_file: PathBuf,
    pub resume: Option<PathBuf>,
    pub resume_from_whole: Option<PathBuf>,
    pub run_hash: Option<String>,
    #[serde(deserialize_with = "penalties")]
    pub l12: Vec<Penalty>,
    #[serde(skip)]
    pub l12_labels: Vec<(Penalty, String)>,
    #[serde(deserialize_with = "number")]
    pub eps: f64,
    #[serde(deserialize_with = "number")]
    pub beta: f64,
    #[serde(deserialize_with = "number")]
    pub sigma: f64,
    #[serde(deserialize_with = "number")]
    pub gamma: f64,
    #[serde(deserialize_with = "number")]
    pub rho: f64,
    #[serde(deserialize_with = "number")]
    pub tau_init: f64,
    #[serde(deserialize_with = "number")]
    pub max_round: usize,
    #[serde(deserialize_with = "number")]
    pub max_outer: usize,
    #[serde(deserialize_with = "number")]
    pub max_inner: usize,
    #[serde(deserialize_with = "number")]
    pub max_active: usize,
    #[serde(deserialize_with = "number")]
    pub row_min: usize,
    #[serde(deserialize_with = "number")]
    pub row_max: usize,
    #[serde(deserialize_with = "number")]
    pub row_divide: usize,
    #[serde(deserialize_with = "number")]
    pub total_device: usize,
    #[serde(deserialize_with = "number")]
    pub worker_per_device: usize,
    #[serde(deserialize_with = "number")]
    pub label_offset: usize,
    #[serde(deserialize_with = "number")]
    pub l12_offset: usize,
    #[serde(deserialize_with = "number")]
    pub log_interval: usize,
    #[serde(rename = "CUDA")]
    pub cuda: bool,
    pub float64: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            data_file: PathBuf::new(),
            out_file: PathBuf::new(),
            log_file: "log/Xout".into(),
            resume: None,
            resume_from_whole: None,
            run_hash: None,
            l12: vec![Penalty::Fit(0.2, 0.01)],
            l12_labels: Vec::new(),
            eps: 1e-7,
            beta: 0.5,
            sigma: 0.2,
            gamma: 0.8,
            rho: 0.5,
            tau_init: 0.5,
            max_round: 10,
            max_outer: 100,
            max_inner: 10,
            max_active: 1000,
            row_min: 0,
            row_max: 0,
            row_divide: 1,
            total_device: 1,
            worker_per_device: 1,
            label_offset: 0,
            l12_offset: 0,
            log_interval: 1,
            cuda: false,
            float64: false,
        }
    }
}

impl Config {
    pub fn load(path: &Path, mode: Mode) -> Result<Self> {
        let yaml =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&yaml, mode).with_context(|| format!("invalid config {}", path.display()))
    }

    pub fn parse(yaml: &str, mode: Mode) -> Result<Self> {
        let mut cfg: Self = serde_yaml::from_str(yaml)?;
        cfg.validate(mode)?;

        // python prints the yaml items before parsing the fit pairs, keep their spacing and trailing zeros
        #[derive(Deserialize)]
        struct Labels {
            #[serde(default)]
            l12: Vec<Value>,
        }
        let labels: Labels = serde_yaml::from_str(yaml)?;
        cfg.l12_labels = cfg
            .l12
            .iter()
            .copied()
            .zip(labels.l12.iter().map(penalty_label))
            .collect();
        Ok(cfg)
    }

    pub fn validate(&self, mode: Mode) -> Result<()> {
        for (key, path) in [
            ("data_file", &self.data_file),
            ("out_file", &self.out_file),
            ("log_file", &self.log_file),
        ] {
            ensure!(!path.as_os_str().is_empty(), "{key} is required");
        }
        ensure!(
            self.row_min < self.row_max,
            "row_max must be greater than row_min"
        );
        ensure!(
            self.row_divide > 0 && self.row_divide <= self.row_max - self.row_min,
            "invalid row_divide for this row range"
        );
        ensure!(
            self.label_offset.checked_add(self.row_divide - 1).is_some(),
            "label_offset is too large"
        );
        ensure!(self.total_device > 0, "total_device must be positive");
        ensure!(
            self.l12_offset < self.l12.len(),
            "l12 must include a penalty at l12_offset"
        );
        for (i, penalty) in self.l12.iter().enumerate() {
            match (mode, penalty) {
                (Mode::Fit, Penalty::Debias(_)) => {
                    bail!("l12[{i}] needs an l1, l2 pair for fitting")
                }
                (Mode::Debias, Penalty::Fit(..)) => {
                    bail!("l12[{i}] needs a single l2 value for debiasing")
                }
                _ => {}
            }
        }
        self.validate_solver(mode)
    }

    pub(crate) fn validate_solver(&self, mode: Mode) -> Result<()> {
        ensure!(self.eps.is_finite() && self.eps >= 0., "invalid eps");
        ensure!(self.rho > 0. && self.rho <= 1., "invalid rho");
        ensure!(self.sigma.is_finite(), "invalid sigma");
        // debias can skip backtracking entirely and never enters the proximal loop
        if mode == Mode::Fit {
            ensure!(self.log_interval > 0, "log_interval must be positive");
            ensure!(
                self.max_inner > 0 || self.max_outer == 0,
                "max_inner must be positive for proximal updates"
            );
            ensure!(
                self.tau_init.is_finite() && self.tau_init > 0.,
                "invalid tau_init"
            );
            ensure!(self.gamma.is_finite(), "invalid gamma");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_both_sample_configs() -> Result<()> {
        let fit = Config::parse(include_str!("../cfg/config.yaml"), Mode::Fit)?;
        assert_eq!(
            fit.l12,
            [
                Penalty::Fit(0.4, 0.01),
                Penalty::Fit(0.35, 0.01),
                Penalty::Fit(0.3, 0.01)
            ]
        );
        assert_eq!((fit.eps, fit.max_active, fit.float64), (1e-5, 1000, true));
        let deb = Config::parse(include_str!("../cfg/config_debias.yaml"), Mode::Debias)?;
        assert_eq!(deb.l12, [Penalty::Debias(0.01), Penalty::Debias(0.1)]);
        assert!(deb.resume_from_whole.is_some());
        Ok(())
    }

    const BASE: &str = "data_file: x.npy\nout_file: out/x\nrow_max: 10\nmax_round: 0\n";

    #[test]
    fn numeric_strings_and_penalty_lists() -> Result<()> {
        let yaml = format!(
            "{BASE}eps: '1e-5'\nrow_divide: '2'\nrun_hash: 1234\nl12: [[0.2, '0.01'], '1e-2, 0']\nCUDA: True"
        );
        let fit = Config::parse(&yaml, Mode::Fit)?;
        assert_eq!(fit.l12, [Penalty::Fit(0.2, 0.01), Penalty::Fit(0.01, 0.)]);
        assert_eq!((fit.eps, fit.max_round, fit.row_divide), (1e-5, 0, 2));
        assert_eq!(fit.run_hash.as_deref(), Some("1234"));
        assert!(fit.cuda);
        assert_eq!(Config::parse(BASE, Mode::Fit)?.row_divide, 1);
        Ok(())
    }

    #[test]
    fn rejects_bad_partitions_and_penalties() {
        for field in [
            "row_divide: 0",
            "row_divide: 11",
            "l12: []",
            "l12: [0.4]",
            "l12: ['0.4, -1']",
            "eps: NaN",
            "log_interval: 0",
            "l12_offset: 1",
        ] {
            assert!(
                Config::parse(&format!("{BASE}{field}"), Mode::Fit).is_err(),
                "{field}"
            );
        }
        assert!(Config::parse(BASE, Mode::Debias).is_err());
    }
}
