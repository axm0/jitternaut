//! Fixed-horizon analysis of paired timings. No file or process access.
use num_bigint::BigUint;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Study {
    pub schema: u32,
    pub margin: f64,
    pub required: Vec<String>,
    pub faster: Vec<String>,
    #[serde(default)]
    pub ties: Vec<String>,
    pub cases: Vec<Case>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub name: String,
    /// Baseline, repeat, candidate in the same block.
    pub blocks: Vec<[f64; 3]>,
}

#[derive(Serialize, Debug, PartialEq)]
pub struct Report {
    pub schema: u32,
    pub margin: f64,
    pub blocks: usize,
    pub cases: Vec<Finding>,
    pub unmet: Vec<String>,
    pub unmet_ties: Vec<String>,
    pub exit: u8,
}
#[derive(Serialize, Debug, PartialEq)]
pub struct Finding {
    pub name: String,
    pub control: Interval,
    pub vs_fastest: Interval,
    pub vs_slowest: Interval,
    pub outside: usize,
    pub slow_blocks: usize,
    pub worst_change: f64,
    pub tail_veto: bool,
    pub p90_disagreement: f64,
    pub unstable_interval: bool,
    pub unstable_spread: bool,
    pub direction: Option<&'static str>,
    pub verdict: &'static str,
}
#[derive(Serialize, Debug, PartialEq)]
pub struct Interval {
    pub median: f64,
    pub low: f64,
    pub high: f64,
}
impl Interval {
    fn from(values: &mut [f64], rank: usize) -> Self {
        values.sort_unstable_by(f64::total_cmp);
        let n = values.len();
        let (a, b) = (values[(n - 1) / 2], values[n / 2]);
        Self {
            median: a.midpoint(b),
            low: values[rank - 1],
            high: values[n - rank],
        }
    }
    fn within(&self, m: f64) -> bool {
        self.low >= -m && self.high <= m
    }
}

// Largest rank k whose binomial lower tail through k-1 fits the
// two-sided 5% budget split across every comparison in every case.
fn rank(n: usize, cases: usize) -> Result<usize, String> {
    let total = BigUint::from(1u8) << n;
    let factor = BigUint::from(cases) * 120u32;
    let mut term = BigUint::from(1u8);
    let mut tail = BigUint::default();
    for k in 0..n / 2 {
        tail += &term;
        if &tail * &factor > total {
            return if k == 0 {
                Err("too few blocks for the number of cases".into())
            } else {
                Ok(k)
            };
        }
        term = term * (n - k) / (k + 1);
    }
    Err("invalid interval".into())
}

fn change(a: f64, b: f64, denom: f64, m: f64) -> Result<f64, String> {
    let d = (b - a) / denom * 100.;
    if !d.is_finite() {
        return Err("unrepresentable timing change".into());
    }
    // Allow for subtraction error near an inclusive decimal threshold.
    if (d.abs() - m).abs() <= 400. * f64::EPSILON {
        Ok(m.copysign(d))
    } else {
        Ok(d)
    }
}

fn assess(case: Case, n: usize, k: usize, m: f64) -> Result<Finding, String> {
    if case.blocks.len() != n {
        return Err(format!("{}: unequal block counts", case.name));
    }
    let mut aa = Vec::with_capacity(n);
    let mut ab = Vec::with_capacity(n);
    let mut cb = Vec::with_capacity(n);
    for [a, c, b] in case.blocks {
        if ![a, c, b].iter().all(|v| v.is_finite() && *v > 0.) {
            return Err(format!("{}: invalid time", case.name));
        }
        aa.push(change(a, c, a.min(c), m)?);
        ab.push(change(a.min(c), b, a.min(c), m)?);
        cb.push(change(a.max(c), b, a.max(c), m)?);
    }
    let control = Interval::from(&mut aa, k);
    let vs_fastest = Interval::from(&mut ab, k);
    let vs_slowest = Interval::from(&mut cb, k);
    let outside = aa.iter().filter(|v| v.abs() > m).count();
    for d in &mut aa {
        *d = d.abs();
    }
    aa.sort_unstable_by(f64::total_cmp);
    let p90_disagreement = aa[(9 * n).div_ceil(10) - 1];
    let unstable_interval = !control.within(m);
    let unstable_spread = outside * 10 > n;
    // The slowest control is the most forgiving comparison for the candidate.
    let slow_blocks = cb.iter().filter(|&&v| v > m).count();
    let worst_change = cb[n - 1];
    let tail_veto = slow_blocks * 10 > n || worst_change >= 100.;
    let direction = if vs_slowest.low > m {
        Some("slower")
    } else if vs_fastest.high < -m {
        Some("faster")
    } else {
        None
    };
    let verdict = if direction == Some("slower") {
        "slower"
    } else if tail_veto {
        "tail risk"
    } else if direction == Some("faster") {
        "faster"
    } else if unstable_interval || unstable_spread {
        "noisy control"
    } else if vs_fastest.within(m) && vs_slowest.within(m) {
        "within margin"
    } else {
        "inconclusive"
    };
    Ok(Finding {
        name: case.name,
        control,
        vs_fastest,
        vs_slowest,
        outside,
        slow_blocks,
        worst_change,
        tail_veto,
        p90_disagreement,
        unstable_interval,
        unstable_spread,
        direction,
        verdict,
    })
}

pub fn evaluate(study: Study) -> Result<Report, String> {
    let margin = study.margin;
    if study.schema != 2 || !(margin > 0. && margin < 100.) {
        return Err("invalid schema or margin".into());
    }
    let n = study.cases.first().ok_or("empty study")?.blocks.len();
    if !(12..=1000).contains(&n) {
        return Err("expected 12 to 1000 blocks".into());
    }
    let k = rank(n, study.cases.len())?;
    let mut names = BTreeSet::new();
    for c in &study.cases {
        if c.name
            .chars()
            .all(|v| v.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&v))
            || !names.insert(&c.name)
        {
            return Err("empty or duplicate case".into());
        }
    }
    for name in study
        .required
        .iter()
        .chain(&study.faster)
        .chain(&study.ties)
    {
        if !names.contains(name) {
            return Err(format!("missing required case {name}"));
        }
    }
    let mut targets: BTreeSet<_> = study.faster.into_iter().collect();
    let mut ties: BTreeSet<_> = study.ties.into_iter().collect();
    if !targets.is_disjoint(&ties) {
        return Err("a case cannot require both a speedup and a tie".into());
    }
    let mut cases = Vec::new();
    let mut exit = 0;
    for case in study.cases {
        let row = assess(case, n, k, margin)?;
        match row.verdict {
            "slower" => exit = 1,
            "faster" => {
                targets.remove(&row.name);
            }
            "within margin" => {
                ties.remove(&row.name);
            }
            _ if exit == 0 => exit = 2,
            _ => (),
        }
        cases.push(row);
    }
    if !(targets.is_empty() && ties.is_empty()) && exit == 0 {
        exit = 2
    }
    Ok(Report {
        schema: 2,
        margin,
        blocks: n,
        cases,
        unmet_ties: ties.into_iter().collect(),
        unmet: targets.into_iter().collect(),
        exit,
    })
}
