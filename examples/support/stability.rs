//! A matched, interleaved A/A probe. Keep CPU time out of wall-time decisions.
use super::{Case, DELTAS, ORDERS, Random, Study, evaluate, work};
use serde_json::json;
use std::time::Instant;

#[cfg(target_os = "macos")]
fn thread_ns() -> u64 {
    unsafe extern "C" {
        fn clock_gettime_nsec_np(clock: i32) -> u64;
    }
    // SAFETY: CLOCK_THREAD_CPUTIME_ID from the macOS SDK, no pointers.
    unsafe { clock_gettime_nsec_np(16) }
}

#[cfg(not(target_os = "macos"))]
fn thread_ns() -> u64 {
    0
}

pub(super) fn run(launch: usize, inner: usize) {
    assert!(launch < 12 && matches!(inner, 128 | 512 | 2048));
    let seed = 856234 + launch as u64;
    let mut rng = Random(seed);
    #[cfg(target_os = "macos")]
    let qos = {
        unsafe extern "C" {
            fn qos_class_self() -> u32;
        }
        // SAFETY: queries the calling thread without changing its priority.
        unsafe { qos_class_self() }
    };
    #[cfg(not(target_os = "macos"))]
    let qos = 0;
    let expected = work(100, inner);
    for _ in 0..200 {
        assert_eq!(work(100, inner), expected);
    }
    for trial in 0..10 {
        let mut effects = DELTAS;
        rng.shuffle(&mut effects);
        for effect in effects {
            let mut wall = [vec![], vec![]];
            let mut cpu = [vec![], vec![]];
            let mut schedules = vec![];
            for _ in 0..8 {
                let mut orders = [ORDERS; 2];
                rng.shuffle(&mut orders[0]);
                rng.shuffle(&mut orders[1]);
                let mut leads = [0usize, 1, 0, 1, 0, 1];
                rng.shuffle(&mut leads);
                for (i, first) in leads.into_iter().enumerate() {
                    schedules.push((first, orders[0][i], orders[1][i]));
                    for side in [first, 1 - first] {
                        let mut w = [0.; 3];
                        let mut t = [0u64; 3];
                        for role in orders[side][i] {
                            let reps = if side == 1 && role == 2 {
                                100 + effect
                            } else {
                                100
                            };
                            let before = thread_ns();
                            let start = Instant::now();
                            let result = work(reps, inner);
                            w[role] = start.elapsed().as_nanos() as f64;
                            t[role] = thread_ns() - before;
                            assert_eq!(expected, result);
                        }
                        wall[side].push(w);
                        cpu[side].push(t);
                    }
                }
            }
            let cases = ["sentinel", "test"]
                .into_iter()
                .enumerate()
                .map(|(i, name)| Case {
                    name: name.into(),
                    blocks: wall[i].clone(),
                })
                .collect();
            let report = evaluate(Study {
                schema: 2,
                margin: 2.,
                required: vec![],
                faster: vec![],
                ties: vec!["sentinel".into()],
                cases,
            })
            .unwrap();
            println!(
                "{}",
                json!({"qos":qos,"seed":seed,"exit":report.exit,"launch":launch,"trial":trial,"inner":inner,"work_pct":effect,"order":schedules,"wall":wall,"thread":cpu,"verdict":[report.cases[0].verdict,report.cases[1].verdict]})
            );
        }
    }
}
