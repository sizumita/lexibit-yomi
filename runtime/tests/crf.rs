use lexibit_runtime::{
    crf::{decode, inputs, mora_count, moras},
    Arc, Entry,
};

fn arc(start: usize, surface: &str, reading: &str, accent: usize, join: u8) -> Arc {
    Arc {
        start,
        end: start + surface.chars().count(),
        kind: if reading.is_empty() { "pause" } else { "dict" },
        entry: Entry {
            surface: surface.into(),
            reading: reading.into(),
            accent,
            join,
            cost: 0,
            context: 0,
        },
        score: 0.,
    }
}

#[test]
fn normalized_moras_and_feature_order_match_python() {
    assert_eq!(
        moras("キャッシュティーヴァ"),
        ["キャ", "ッ", "シュ", "ティ", "ー", "ヴァ"]
    );
    assert_eq!(
        moras("ヰヶアーァキュョ"),
        ["ヰ", "ヶ", "ア", "ー", "ァ", "キュ", "ョ"]
    );
    assert_eq!(mora_count("コンピューター"), 6);
    let mut items = [
        arc(0, "東京", "トウキョウ", 3, 2),
        arc(2, "、", "", 0, 0),
        arc(3, "3本", "サンボン", 0, 0),
    ];
    items[0].entry.cost = 3;
    items[0].entry.context = 54;
    items[2].kind = "counter";
    let (ids, features) = inputs(&items);
    assert_eq!(
        ids,
        [
            [54, 40, 0],
            [54, 6, 0],
            [54, 13, 71],
            [54, 6, 0],
            [3, 0, 0],
            [1, 21, 0],
            [1, 83, 0],
            [1, 60, 0],
            [1, 83, 0]
        ]
    );
    assert_eq!(
        features[2],
        [
            0.,
            0.,
            0.,
            1.,
            0.375,
            0.125,
            0.4,
            1. / 3.,
            0.,
            1.,
            0.,
            0.,
            0.,
            0.,
            1.,
            0.,
            0.2,
            1.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.
        ]
    );
    assert_eq!(
        features[4],
        [
            1.,
            0.,
            1.,
            1.,
            0.125,
            -0.125,
            0.,
            1. / 6.,
            1.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            1.,
            0.,
            0.,
            0.,
            0.
        ]
    );
    assert_eq!(&features[8][20..], &[1., 1., 0., 0.]);
}

#[test]
fn compound_prior_and_split() {
    let items = [
        arc(0, "東京", "トウキョウ", 0, 0),
        arc(2, "大学", "ダイガク", 0, 2),
        arc(4, "へ", "エ", 0, 1),
    ];
    let out = decode(&items, None, None).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!((out[0].start, out[0].end, out[0].accent), (0, 5, 5));
    assert_eq!(out[0].pitch, [1, 2, 2, 2, 3, 0, 0, 0, 0]);
    let mut rows = [[0.; 6]; 3];
    rows[1][0] = 10.;
    let split = decode(&items, Some(&rows), None).unwrap();
    assert_eq!(
        split.iter().map(|p| (p.end, p.accent)).collect::<Vec<_>>(),
        [(2, 0), (5, 0)]
    );
    let flat = [arc(0, "猫", "ネコ", 1, 0), arc(1, "語", "ゴ", 1, 3)];
    assert_eq!(decode(&flat, None, None).unwrap()[0].accent, 0);
}

#[test]
fn word_shifts_and_deletion() {
    for k in 0..=5 {
        let items = [arc(0, "例", "アカサタナ", 0, 0)];
        let mut rows = [[0.; 6]];
        rows[0][5] = 1.5 * k as f32;
        assert_eq!(decode(&items, Some(&rows), None).unwrap()[0].accent, k);
    }
    let items = [arc(0, "名前", "ナマエ", 2, 0)];
    for (index, target) in [(2, 2), (3, 0), (4, 1), (5, 3)] {
        let mut scores = [[0.; 6]];
        scores[0][index] = 10.;
        assert_eq!(
            decode(&items, Some(&scores), None).unwrap()[0].accent,
            target
        );
    }
}

#[test]
fn flat_head_and_final_mora_have_distinct_pitch() {
    let items = [arc(0, "名前", "ナマエ", 0, 0)];
    for (k, pitch) in [
        (0, [1, 2, 2]),
        (1, [3, 0, 0]),
        (2, [1, 3, 0]),
        (3, [1, 2, 3]),
    ] {
        let mut scores = [[0.; 5]; 3];
        if k > 0 {
            scores[k - 1][2] = 10.;
        }
        let out = decode(&items, None, Some(&scores)).unwrap();
        assert_eq!(out[0].pitch, pitch);
        assert_eq!(out[0].accent, k);
    }
    let one = [arc(0, "図", "ズ", 0, 0)];
    assert_eq!(decode(&one, None, Some(&[[0.; 5]])).unwrap()[0].pitch, [1]);
    let high = [[0., 2., 0., 0., 0.]];
    assert_eq!(decode(&one, None, Some(&high)).unwrap()[0].pitch, [3]);
}

#[test]
fn pauses_cannot_be_bridged_and_specials_cannot_be_nuclei() {
    for mark in ["ン", "ッ", "ー"] {
        let items = [
            arc(0, "本", &format!("ホ{mark}"), 2, 0),
            arc(1, "を", "オ", 0, 1),
            arc(2, "、", "", 0, 0),
            arc(3, "。", "", 0, 0),
            arc(4, "図", "ズ", 0, 2),
        ];
        let mut scores = [[0.; 5]; 6];
        scores[1][2] = f32::MAX;
        scores[2][2] = 10.;
        scores[3][2] = f32::MAX;
        let out = decode(&items, None, Some(&scores)).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].accent, 3);
        assert_eq!(out[0].pitch, [1, 2, 3]);
        assert_eq!((out[0].end, out[1].start), (2, 4));
        let word = [[-900., 900., 100., 0., 0., 0.]; 5];
        let out = decode(&items, Some(&word), None).unwrap();
        assert_eq!(out.len(), 2);
        assert_ne!(out[0].accent, 2);
    }
    assert!(decode(&[], None, None).unwrap().is_empty());
    assert!(decode(&[arc(0, "。", "", 0, 0)], None, Some(&[[0.; 5]]))
        .unwrap()
        .is_empty());
    assert_eq!(
        decode(&[arc(0, "例", "ンッー", 2, 0)], None, None).unwrap()[0].accent,
        0
    );
}

#[test]
fn preserve_arc_local_units_and_tie_order() {
    let items = [arc(0, "キ", "キ", 0, 0), arc(1, "ャ", "ャ", 0, 1)];
    let mut scores = [[0.; 6]; 2];
    // The split path and merged path both have score two. The merged
    // path reaches the final cell first, so a tie keeps it.
    scores[1][0] = 2.;
    let out = decode(&items, Some(&scores), None).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].moras, ["キ", "ャ"]);
    assert_eq!(out[0].reading, "キャ");

    // A first-mora drop and a flat phrase at the same score choose flat.
    let head = [arc(0, "ワ", "ワ", 0, 0)];
    let tied = [[0., 0., 1.5, 0., 0.]];
    assert_eq!(decode(&head, None, Some(&tied)).unwrap()[0].accent, 0);
}

#[test]
fn lbq2_marginalizes_equivalent_labels_before_constrained_selection() {
    // Flat and final drop both give LH. Their combined posterior beats HL,
    // even though the unique MAP label is the initial drop.
    let items = [arc(0, "空", "ソラ", 0, 0)];
    let mut rows = [[0.; 5]; 2];
    rows[0][2] = 2.125;
    rows[1][2] = 2.;
    let out = decode(&items, None, Some(&rows)).unwrap();
    assert_eq!(out[0].accent, 2);
    assert_eq!(out[0].pitch, [1, 3]);
    // With equivalent H/L and equal raw scores, flat precedes final.
    rows[0][2] = 0.;
    rows[1][2] = 1.5;
    assert_eq!(decode(&items, None, Some(&rows)).unwrap()[0].accent, 0);
    // The raw CRF term still has weight: near-balanced mass cannot overrule it.
    rows[0][2] = 2.125;
    assert_eq!(decode(&items, None, Some(&rows)).unwrap()[0].accent, 1);
}

#[test]
fn bounded_word_count_and_unbounded_mora_index() {
    let many: Vec<_> = (0..17).map(|i| arc(i, "の", "ノ", 0, 1)).collect();
    let clauses = decode(&many, None, None).unwrap();
    assert_eq!(clauses.len(), 3);
    assert!(clauses.iter().all(|p| p.moras.len() <= 8));
    let long = [arc(0, "番号", &"キュウ".repeat(5000), 0, 0)];
    let mut scores = vec![[0.; 5]; 10_000];
    scores[9_998][2] = 10.;
    let out = decode(&long, None, Some(&scores)).unwrap();
    assert_eq!(out[0].accent, 9_999);
    assert_eq!(&out[0].pitch[9_998..], &[3, 0]);
}

#[test]
fn reject_inconsistent_inputs_before_decoding() {
    let a = arc(0, "例", "レイ", 1, 0);
    for invalid in [
        arc(0, "例", "ア", 2, 0),
        arc(0, "例", "ア", 0, 4),
        Arc {
            kind: "pause",
            ..a.clone()
        },
        Arc {
            end: 0,
            ..a.clone()
        },
    ] {
        assert!(decode(&[invalid], None, None).is_err());
    }
    assert!(decode(&[a.clone(), a.clone()], None, None).is_err());
    let items = [a];
    assert!(decode(&items, Some(&[]), None).is_err());
    assert!(decode(&items, None, Some(&[[0.; 5]])).is_err());
    assert!(decode(&items, Some(&[[f32::NAN; 6]]), None).is_err());
    assert!(decode(&items, None, Some(&[[f32::INFINITY; 5]; 2])).is_err());
    assert!(decode(&items, Some(&[[0.; 6]]), Some(&[[0.; 5]; 2])).is_err());
}
