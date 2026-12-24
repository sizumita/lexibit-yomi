//! Numerical checks for both LBQ variants, including odd hidden widths.
//! Set LBQ_FIXTURES to the directory produced by scripts.network_fixture to
//! additionally compare every neural output with PyTorch.

use lexibit_runtime::network::Network;
use serde::Deserialize;
use std::{fs, hint::black_box, path::Path, time::Instant};

fn tiny_model() -> Vec<u8> {
    // Zero weights, D=8, one block, rank=4. Each large matrix is int4.
    let mut data = b"LBQ1\x08\0\x01\0\x04\0\x40\0\0\0\0\0".to_vec();
    let sizes: [usize; 33] = [
        8192, 4096, 32, 64, 8, 8, 256, 32, 80, 16, 128, 8, 8, 8, 96, 32, 8, 8, 128, 16, 128, 8, 8,
        8, 4096, 256, 4, 28, 7, 512, 64, 32768, 512,
    ];
    append_tensors(&mut data, &sizes);
    checksum(&mut data);
    data
}

fn append_tensors(data: &mut Vec<u8>, sizes: &[usize]) {
    for &n in sizes {
        for _ in 0..n.div_ceil(64) {
            data.extend_from_slice(&[0, 0x3c]);
        }
        data.resize(data.len() + if n >= 8192 { n / 2 } else { n }, 0);
    }
}

fn checksum(data: &mut [u8]) {
    let mut hash = crc32fast::Hasher::new();
    hash.update(&data[..12]);
    hash.update(&data[16..]);
    data[12..16].copy_from_slice(&hash.finalize().to_le_bytes());
}

#[test]
fn complete_model_and_input_validation() {
    let data = tiny_model();
    let net = Network::load(&data).unwrap();
    assert!(!net.has_prosody());
    let x = net
        .encode(&[0, 1023], &[vec![], vec![1, 1023]], &[[1.; 8]; 2])
        .unwrap();
    assert_eq!(x, [0.; 16]);
    assert_eq!(
        net.score(&x, &[[0, 2]], &[vec![1, 2]], &[[0.; 8]]).unwrap(),
        [[0.; 7]]
    );
    assert_eq!(net.oov(&x, 1).unwrap(), [0.; 512]);
    assert!(net.prosody(&[], &[]).is_err());
    assert!(net.encode(&[], &[], &[]).is_err());
    assert!(net.encode(&[1024], &[vec![]], &[[0.; 8]]).is_err());
    assert!(net.encode(&[0], &[vec![1024]], &[[0.; 8]]).is_err());
    assert!(net.oov(&x, 2).is_err());
    assert!(net.oov(&x[..15], 0).is_err());
    assert!(net.score(&x, &[[1, 1]], &[vec![]], &[[0.; 8]]).is_err());
    assert!(net.score(&x, &[[1, 3]], &[vec![]], &[[0.; 8]]).is_err());
    assert!(net.score(&x, &[[1, 2]], &[vec![128]], &[[0.; 8]]).is_err());
    assert!(net.score(&x, &[], &[], &[]).unwrap().is_empty());
    for n in [0, 15, 16, data.len() - 1] {
        assert!(Network::load(&data[..n]).is_err());
    }
    for (offset, value) in [(3, b'3'), (4, 9), (6, 0), (8, 6), (10, 32)] {
        let mut bad = data.clone();
        bad[offset] = value;
        checksum(&mut bad);
        assert!(Network::load(&bad).is_err());
    }
    let mut bad = data;
    bad[22] ^= 1;
    assert!(Network::load(&bad).is_err());
    bad[16..18].fill(0);
    checksum(&mut bad);
    assert!(Network::load(&bad).is_err());
    bad[17] = 0x3c;
    bad.push(0);
    checksum(&mut bad);
    assert!(Network::load(&bad).is_err());
}

#[test]
fn phrase_head_layout_and_input_validation() {
    let mut data = tiny_model();
    data[3] = b'2';
    append_tensors(&mut data, &[4096, 1536, 4096, 64]);
    for _ in 0..4 {
        append_tensors(&mut data, &[64, 64, 12288, 64]);
    }
    append_tensors(&mut data, &[64, 64, 320, 5]);
    let end = data.len();
    data[end - 5..].copy_from_slice(&[1, 2, 0, 254, 255]);
    checksum(&mut data);
    let net = Network::load(&data).unwrap();
    assert!(net.has_prosody());
    assert_eq!(
        net.prosody(&[[0, 0, 0], [255, 127, 127]], &[[0.; 24]; 2])
            .unwrap(),
        [[1., 2., 0., -2., -1.]; 2]
    );
    assert!(net.prosody(&[[0, 128, 0]], &[[0.; 24]]).is_err());
    assert!(net.prosody(&[[0, 0, 128]], &[[0.; 24]]).is_err());
    assert!(net.prosody(&[], &[[0.; 24]]).is_err());
}

#[derive(Deserialize)]
struct Fixture {
    chars: Vec<u16>,
    parts: Vec<Vec<u16>>,
    features: Vec<[f32; 8]>,
    spans: Vec<[usize; 2]>,
    readings: Vec<Vec<u8>>,
    edge_features: Vec<[f32; 8]>,
    ids: Vec<[u8; 3]>,
    mora_features: Vec<[f32; 24]>,
    encoded: Vec<f32>,
    scores: Vec<f32>,
    oov: Vec<f32>,
    prosody: Vec<[f32; 5]>,
}

fn compare(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let mut max = 0_f32;
    for (i, (x, y)) in actual.iter().zip(expected).enumerate() {
        let diff = (x - y).abs();
        assert!(diff <= 1e-4 + 1e-5 * y.abs(), "index {i}: {x} vs {y}");
        max = max.max(diff);
    }
    max
}

impl Fixture {
    fn forward(&self, net: &Network) -> (Vec<f32>, Vec<[f32; 7]>, Vec<[f32; 5]>) {
        let x = net
            .encode(&self.chars, &self.parts, &self.features)
            .unwrap();
        let scores = net
            .score(&x, &self.spans, &self.readings, &self.edge_features)
            .unwrap();
        let prosody = if net.has_prosody() {
            net.prosody(&self.ids, &self.mora_features).unwrap()
        } else {
            vec![]
        };
        (x, scores, prosody)
    }

    fn verify(&self, net: &Network) {
        let (x, scores, prosody) = self.forward(net);
        let oov: Vec<f32> = [0, self.chars.len() - 1]
            .into_iter()
            .flat_map(|p| net.oov(&x, p).unwrap())
            .collect();
        let errors = [
            compare(&x, &self.encoded),
            compare(scores.as_flattened(), &self.scores),
            compare(&oov, &self.oov),
            compare(prosody.as_flattened(), self.prosody.as_flattened()),
        ];
        println!(
            "chars={} edges={} mora={} max abs [x,edge,oov,phrase]={errors:?}",
            self.chars.len(),
            self.spans.len(),
            self.ids.len()
        );
        if !cfg!(debug_assertions) {
            let mut times = Vec::new();
            for _ in 0..3 {
                black_box(self.forward(net));
            }
            for _ in 0..35 {
                let start = Instant::now();
                black_box(self.forward(net));
                times.push(start.elapsed());
            }
            times.sort();
            println!(
                "   warmed neural forward p50={:?}, p95={:?}",
                times[17], times[33]
            );
        }
    }
}

#[test]
fn compare_pytorch_fixture_when_supplied() {
    let Some(root) = std::env::var_os("LBQ_FIXTURES") else {
        eprintln!(
            "LBQ_FIXTURES not specified. Run python -m scripts.network_fixture to compare PyTorch."
        );
        return;
    };
    for number in 1..=2 {
        let base = Path::new(&root).join(format!("model{number}"));
        let net = Network::load(&fs::read(base.with_extension("lbq")).unwrap()).unwrap();
        assert_eq!(net.has_prosody(), number == 2);
        let frames: Vec<Fixture> =
            serde_json::from_slice(&fs::read(base.with_extension("json")).unwrap()).unwrap();
        assert_eq!(frames.len(), 3);
        for f in frames {
            f.verify(&net);
        }
    }
}
