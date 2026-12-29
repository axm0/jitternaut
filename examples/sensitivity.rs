//! Single-threaded calibration. Run with --release, redirect stdout to JSONL.
use jitternaut::{Case, Study, evaluate};
use serde_json::json;
use std::{hint::black_box, time::Instant};

struct Random(u64);
impl Random {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2.0 * (-self.uniform()).ln_1p()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
    fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            let j = (self.uniform() * (i + 1) as f64) as usize;
            x.swap(i, j);
        }
    }
}

fn verdict(blocks: Vec<[f64; 3]>) -> &'static str {
    let study = Study {
        schema: 2,
        margin: 2.,
        required: vec![],
        faster: vec![],
        ties: vec![],
        cases: vec![Case {
            name: "single".into(),
            blocks,
        }],
    };
    evaluate(study).unwrap().cases[0].verdict
}

const DELTAS: [i32; 6] = [-5, -3, -2, 0, 3, 5];
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

// Every pass computes the same value. Vary redundant work, never rescale timings.
#[inline(never)]
fn work(reps: i32, inner: usize) -> u64 {
    let mut result = 0;
    for _ in 0..reps {
        result = black_box(1u64);
        for _ in 0..inner {
            result = result.rotate_left(11).wrapping_add(17);
        }
        black_box(result);
    }
    result
}

fn cpu(rng: &mut Random, batch: i32, trials: std::ops::Range<usize>) {
    let work = |reps| work(reps, 2048);
    let expected = work(100 * batch);
    for _ in 0..200 {
        assert_eq!(work(100 * batch), expected);
    }
    for trial in trials {
        let mut effects = DELTAS;
        rng.shuffle(&mut effects);
        for effect in effects {
            let mut blocks = vec![];
            let mut sequence = vec![];
            for _ in 0..8 {
                let mut orders = ORDERS;
                rng.shuffle(&mut orders);
                for order in orders {
                    let mut times = [0.; 3];
                    for role in order {
                        let reps = if role == 2 { 100 + effect } else { 100 };
                        let start = Instant::now();
                        let result = work(reps * batch);
                        times[role] = start.elapsed().as_nanos() as f64;
                        assert_eq!(result, expected);
                    }
                    blocks.push(times);
                    sequence.push(order);
                }
            }
            println!(
                "{}",
                json!({"trial":trial,"work_pct":effect,"order":sequence,"ns":blocks,"verdict":verdict(blocks.clone())})
            );
        }
    }
}

fn simulate(rng: &mut Random) {
    for noise in [0.5, 1., 2., 3.] {
        for n in [24, 48, 96, 192] {
            for effect in DELTAS {
                let mut counts = std::collections::BTreeMap::new();
                for _ in 0..1000 {
                    let mut jitter = || (noise / 100. * rng.normal()).exp();
                    let blocks = (0..n)
                        .map(|_| {
                            [
                                100. * jitter(),
                                100. * jitter(),
                                (100. + effect as f64) * jitter(),
                            ]
                        })
                        .collect();
                    *counts.entry(verdict(blocks)).or_insert(0usize) += 1;
                }
                println!(
                    "{}",
                    json!({"blocks":n,"noise_pct":noise,"time_pct":effect,"counts":counts})
                );
            }
        }
    }
}
#[path = "support/stability.rs"]
mod stability;
fn main() {
    if cfg!(debug_assertions) {
        panic!("use --release");
    }
    let mut rng = Random(20261228);
    match std::env::args().nth(1).as_deref() {
        Some("cpu") => cpu(&mut rng, 1, 0..100),
        Some("cpu-long") => cpu(&mut Random(20261229), 4, 0..100),
        Some("repeat") => {
            let launch: usize = std::env::args()
                .nth(2)
                .expect("launch number 0..9")
                .parse()
                .unwrap();
            assert!(launch < 10);
            cpu(
                &mut Random(20261300 + launch as u64),
                1,
                launch * 10..launch * 10 + 10,
            );
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        Some("layout") => layout(
            std::env::args()
                .nth(2)
                .expect("launch 0..9")
                .parse()
                .unwrap(),
        ),
        Some("stability") => stability::run(
            std::env::args()
                .nth(2)
                .expect("launch 0..11")
                .parse()
                .unwrap(),
            std::env::args().nth(3).expect("inner").parse().unwrap(),
        ),
        Some("simulate") => simulate(&mut rng),
        _ => panic!("choose cpu, cpu-long, repeat, layout (Apple silicon), stability or simulate"),
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
core::arch::global_asm!(include_str!("layout_macos.S"));

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn layout(launch: usize) {
    unsafe extern "C" {
        fn kp_aligned(n: u64) -> u64;
        fn kp_inside(n: u64) -> u64;
        fn kp_cross(n: u64) -> u64;
        fn kp_page(n: u64) -> u64;
    }
    assert!(launch < 10);
    let mut rng = Random(53000 + launch as u64);
    let funcs: [unsafe extern "C" fn(u64) -> u64; 4] = [kp_aligned, kp_inside, kp_cross, kp_page];
    // Each symbol in layout_macos.S is exactly seven 4-byte instructions.
    for (f, offset) in funcs.iter().zip([0, 32, 116, 16372]) {
        assert_eq!(*f as usize % 16384, offset);
        // SAFETY: the four symbols refer to the readable text defined above.
        unsafe {
            assert_eq!(
                std::slice::from_raw_parts(*f as *const u8, 28),
                std::slice::from_raw_parts(funcs[0] as *const u8, 28)
            );
        }
    }
    // SAFETY: the assembly decrements a strictly positive counter, uses only
    // caller-saved registers and returns a u64. It accesses no data memory.
    let call = |f: unsafe extern "C" fn(u64) -> u64| unsafe { f(204800) };
    let expected = call(funcs[0]);
    for _ in 0..50 {
        for f in funcs {
            assert_eq!(call(f), expected);
        }
    }
    let mut pairs: Vec<_> = (1..4)
        .flat_map(|other| [(0, other), (other, 0)].repeat(5))
        .collect();
    rng.shuffle(&mut pairs);
    for (base, candidate) in pairs {
        let mut blocks = vec![];
        let mut sequence = vec![];
        for _ in 0..8 {
            let mut orders = ORDERS;
            rng.shuffle(&mut orders);
            for order in orders {
                let mut times = [0.; 3];
                for role in order {
                    let f = funcs[if role == 2 { candidate } else { base }];
                    let start = Instant::now();
                    let result = call(f);
                    times[role] = start.elapsed().as_nanos() as f64;
                    assert_eq!(result, expected);
                }
                blocks.push(times);
                sequence.push(order);
            }
        }
        println!(
            "{}",
            json!({"launch":launch,"base":base,"candidate":candidate,"ns":blocks,"order":sequence,"verdict":verdict(blocks.clone())})
        );
    }
}
