//! Offline LexiBit-Yomi inference shared by native clients and WebAssembly.
use serde::Serialize;
pub mod crf;
mod engine;
mod lattice;
pub mod lexicon;
pub mod network;
#[cfg(not(target_arch = "wasm32"))]
pub mod pack_training;
mod reading_adjacent;
mod reading_prior;
pub mod wfst;
pub use engine::{Engine, Output};
mod slash;
mod vocabulary;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod wasm;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Entry {
    pub surface: String,
    pub reading: String,
    pub accent: usize,
    pub join: u8,
    pub cost: u8,
    pub context: u8,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Arc {
    pub start: usize,
    pub end: usize,
    #[serde(flatten)]
    pub entry: Entry,
    pub kind: &'static str,
    #[serde(skip)]
    pub score: f64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Phrase {
    pub start: usize,
    pub end: usize,
    pub reading: String,
    pub moras: Vec<String>,
    pub accent: usize,
    pub pitch: Vec<u8>,
}

#[cfg(not(target_arch = "wasm32"))]
pub fn is_nfkc(s: &str) -> bool {
    unicode_normalization::is_nfkc(s)
}

#[cfg(target_arch = "wasm32")]
pub fn is_nfkc(_s: &str) -> bool {
    // Browser entry points normalize input before crossing the JS boundary.
    // Dictionaries are normalized by the LYX compiler.
    true
}

pub fn unxz(input: &[u8], limit: usize) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut decoder = lzma_rust2::XzReader::new_mem_limit(input, false, 32 * 1024);
    let mut decoded = Vec::new();
    decoder
        .by_ref()
        .take(limit as u64 + 1)
        .read_to_end(&mut decoded)
        .map_err(|e| format!("invalid XZ stream: {e}"))?;
    if decoded.len() > limit || !decoder.into_inner().is_empty() {
        return Err("oversized or trailing XZ payload".into());
    }
    Ok(decoded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_bounded_table() {
        let data = include_bytes!("../data/ids-extra.tsv.xz");
        let n = unxz(data, 1 << 20).unwrap().len();
        assert!(n > data.len());
        assert!(unxz(data, n - 1).is_err());
        assert!(unxz(&data[..data.len() - 1], n).is_err());
        let trailing: Vec<_> = data.iter().copied().chain([1, 2, 3, 4]).collect();
        assert!(unxz(&trailing, n).is_err());
    }
}
