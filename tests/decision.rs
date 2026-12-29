use jitternaut::{Case, Study, evaluate};

fn study(n: usize, row: [f64; 3]) -> Study {
    Study {
        schema: 2,
        margin: 2.,
        required: vec![],
        faster: vec![],
        ties: vec![],
        cases: vec![Case {
            name: "tile".to_string(),
            blocks: vec![row; n],
        }],
    }
}
#[test]
fn inclusive_thresholds() {
    for row in [
        [100., 100., 98.],
        [100., 100., 102.],
        [0.1, 0.1, 0.102],
        [0.1, 0.1, 0.098],
    ] {
        let mut s = study(24, row);
        s.faster.push("tile".into());
        let r = evaluate(s).unwrap();
        assert_eq!(r.cases[0].verdict, "within margin");
        assert_eq!(r.exit, 2);
    }
}
#[test]
fn baseline_exchange() {
    for row in [[100., 102., 70.], [102., 100., 70.]] {
        let r = evaluate(study(24, row)).unwrap();
        assert_eq!(r.cases[0].verdict, "faster");
        assert_eq!(r.exit, 0);
    }
}
#[test]
fn cancelling_spikes() {
    let mut s = study(24, [100., 100., 20.]);
    for (i, b) in s.cases[0].blocks[..6].iter_mut().enumerate() {
        b[1] = if i % 2 == 0 { 150. } else { 50. };
    }
    let r = evaluate(s).unwrap();
    let x = &r.cases[0];
    assert_eq!(x.control.low, 0.);
    assert_eq!(x.control.high, 0.);
    assert_eq!(x.outside, 6);
    assert_eq!(x.direction, Some("faster"));
    assert_eq!(x.verdict, "faster");
    assert!(x.unstable_spread);
    assert_eq!(r.exit, 0);
}
#[test]
fn exactly_ten_percent() {
    let mut s = study(20, [1., 1., 1.]);
    s.cases[0].blocks[..2].fill([1., 1.5, 1.]);
    let r = evaluate(s).unwrap();
    assert_eq!(r.exit, 0);
    assert_eq!(r.cases[0].p90_disagreement, 0.);
}
#[test]
fn regression_overrides_uncertainty_in_either_order() {
    for rev in [true, false] {
        let mut s = study(24, [100., 110., 105.]);
        s.cases.push(Case {
            name: "fast".into(),
            blocks: vec![[100., 110., 70.]; 24],
        });
        s.cases.push(Case {
            name: "slow".into(),
            blocks: vec![[1., 1., 1.5]; 24],
        });
        if rev {
            s.cases.reverse();
        }
        assert_eq!(evaluate(s).unwrap().exit, 1);
    }
}
#[test]
fn insufficient_coverage() {
    let mut s = study(24, [1.; 3]);
    s.required.push("missing".into());
    assert!(evaluate(s).is_err());
    for (name, n) in [("tile", 24), ("other", 23)] {
        let mut s = study(24, [1.; 3]);
        s.cases.push(Case {
            name: name.into(),
            blocks: vec![[1.; 3]; n],
        });
        assert!(evaluate(s).is_err());
    }
}
#[test]
fn exact_rank_limits() {
    for count in [34, 35] {
        let mut s = study(12, [1.; 3]);
        for i in 1..count {
            s.cases.push(Case {
                name: i.to_string(),
                blocks: vec![[1.; 3]; 12],
            });
        }
        assert_eq!(evaluate(s).is_ok(), count == 34);
    }
    assert_eq!(evaluate(study(1000, [1.; 3])).unwrap().exit, 0);
}
#[test]
fn invalid_timings() {
    for v in [0., -1., f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(evaluate(study(24, [0.1, 0.1, v])).is_err());
    }
}

#[test]
fn opposite_extreme_values_have_a_finite_median() {
    let mut s = study(24, [1e306, 1., 1.]);
    s.cases[0].blocks[12..].fill([1., 1e306, 1.]);
    let r = evaluate(s).unwrap();
    assert_eq!(r.cases[0].control.median, 0.);
    assert_eq!(r.exit, 2);
}

#[test]
fn tail_guard_boundaries_and_targets() {
    for (count, time, expected) in [
        (10, 103., 0),
        (11, 103., 2),
        (11, 102., 0),
        (1, 199., 0),
        (1, 200., 2),
        (100, 110., 1),
    ] {
        let mut s = study(100, [100., 100., 90.]);
        s.faster.push("tile".into());
        s.cases[0].blocks[..count].fill([100., 100., time]);
        let r = evaluate(s).unwrap();
        assert_eq!(r.exit, expected);
        assert_eq!(r.unmet.is_empty(), expected == 0);
        assert_eq!(r.cases[0].slow_blocks, if time > 102. { count } else { 0 });
        if expected == 2 {
            assert_eq!(r.cases[0].verdict, "tail risk");
        }
    }
}

#[test]
fn per_block_extrema_prevent_false_speedup() {
    let mut s = study(100, [100., 100., 90.]);
    s.cases[0].blocks[35..68].fill([90., 100., 90.]);
    s.cases[0].blocks[68..].fill([100., 90., 90.]);
    let r = evaluate(s).unwrap();
    assert_eq!(r.cases[0].direction, None);
    assert_eq!(r.exit, 2);
}

#[test]
fn tail_risk_also_blocks_equivalence() {
    let mut s = study(100, [1., 1., 1.]);
    s.cases[0].blocks[..11].fill([1., 1., 1.1]);
    assert_eq!(evaluate(s).unwrap().exit, 2);
}

#[test]
fn noisy_control_does_not_hide_slowdown() {
    let r = evaluate(study(24, [100., 110., 120.])).unwrap();
    assert!(r.cases[0].unstable_spread && r.cases[0].tail_veto);
    assert_eq!(r.exit, 1);
}
