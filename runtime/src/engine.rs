//! Inference with an immutable base dictionary, patch layers and one LBQ model.
use crate::{
    crf, lattice, lexicon::Lexicon, network::Network, vocabulary::Vocabulary, Arc, Phrase,
};
use serde::Serialize;

const READING_TABLE: &[u8] = include_bytes!("../data/reading.bin");

#[derive(Debug, Default, Serialize)]
pub struct Output {
    pub text: String,
    pub reading: String,
    pub accents: Vec<usize>,
    pub boundaries: Vec<usize>,
    pub pitch: Vec<u8>,
    pub unknowns: Vec<String>,
    pub phrases: Vec<Phrase>,
    pub tokens: Vec<Arc>,
}

pub struct Engine {
    lexicon: Lexicon,
    vocab: Vocabulary,
    network: Network,
    slash_prior: bool,
    reading_prior: bool,
}

fn flag(b: bool) -> f32 {
    u8::from(b) as f32
}

fn arc_context(a: &Arc) -> u8 {
    match (a.entry.context, a.kind) {
        (0, "pause") => 3,
        (0, "number") => 2,
        (0, _) => 1,
        (c, _) => c,
    }
}

fn edge_features(a: &Arc) -> [f32; 8] {
    let e = &a.entry;
    let n = crf::mora_count(&e.reading);
    [
        (a.end - a.start).min(16) as f32 / 16.,
        n.min(32) as f32 / 32.,
        e.accent as f32 / n.max(1) as f32,
        flag(e.join == 1),
        flag(e.join == 2),
        flag(e.join == 3),
        flag(a.kind == "date"),
        if e.cost > 0 {
            e.cost as f32 / 15.
        } else {
            flag(a.kind == "oov")
        },
    ]
}

fn best_path(arcs: &[Arc], scores: &[f64], n: usize) -> Result<Vec<usize>, String> {
    let mut best = vec![f64::NEG_INFINITY; n + 1];
    let mut back = vec![0; n + 1];
    best[0] = 0.;
    for (i, (arc, score)) in arcs.iter().zip(scores).enumerate() {
        let s = best[arc.start] + score;
        if s > best[arc.end] {
            best[arc.end] = s;
            back[arc.end] = i;
        }
    }
    if !best[n].is_finite() {
        return Err("no finite reading path".into());
    }
    let mut j = n;
    let mut path = Vec::new();
    while j != 0 {
        path.push(back[j]);
        j = arcs[back[j]].start;
    }
    path.reverse();
    Ok(path)
}

fn oov(logits: &[f32]) -> Option<String> {
    let mut out = String::new();
    for row in logits.as_chunks::<128>().0 {
        let mut index = 0;
        for (i, &x) in row.iter().enumerate() {
            if x > row[index] {
                index = i;
            }
        }
        let z: f32 = row.iter().map(|x| (x - row[index]).exp()).sum();
        if !z.is_finite() || z > 2. {
            return None;
        }
        if index == 0 {
            break;
        }
        if index > 90 && index != 92 {
            return None;
        }
        let ch = char::from_u32(0x30a0 + index as u32)?;
        if out.is_empty() && "ァィゥェォャュョッヮンー".contains(ch) {
            return None;
        }
        out.push(ch);
    }
    (!out.is_empty()).then_some(out)
}

fn sync_iteration_marks(t: &[char], selected: &mut [Arc]) {
    for idx in 1..selected.len() {
        let a = &selected[idx];
        if a.end - a.start == 1 && t[a.start] == '々' && a.kind == "kana" {
            let prev = &selected[idx - 1];
            if prev.end == a.start
                && prev.end - prev.start == 1
                && !prev.entry.reading.is_empty()
            {
                selected[idx].entry.reading = prev.entry.reading.clone();
            }
        }
    }
}

impl Engine {
    pub fn load(dictionary: &[u8], model: &[u8]) -> Result<Self, String> {
        let network = Network::load(model)?;
        let reading_prior =
            network.paired() && crate::reading_prior::compatible(dictionary, READING_TABLE);
        Ok(Self {
            lexicon: Lexicon::load(dictionary)?,
            vocab: Vocabulary::load()?,
            network,
            slash_prior: true,
            reading_prior,
        })
    }

    /// Used to reproduce the reading encoder alone in the native ablation.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn disable_slash_prior(&mut self) {
        self.slash_prior = false;
    }

    pub fn patch(&mut self, overlay: &[u8]) -> Result<(), String> {
        self.lexicon.patch(overlay)
    }

    pub fn clear_patches(&mut self) {
        self.lexicon.clear_patches();
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read(&self, input: &str) -> Result<Output, String> {
        use unicode_normalization::UnicodeNormalization;
        self.read_normalized(&input.nfkc().collect::<String>())
    }

    /// NFKC is supplied by the JavaScript caller on the browser path.
    pub fn read_normalized(&self, text: &str) -> Result<Output, String> {
        let t: Vec<_> = text.chars().collect();
        if t.is_empty() {
            return Ok(Output::default());
        }
        let rows = lattice::build(&t, &self.lexicon, &self.vocab);
        // The LBQ2-5 phrase head depends on the selected words alone. If there
        // is nothing to rank or predict (and arch != 2), skip the character model.
        if self.network.has_prosody()
            && !self.network.needs_encoded_for_prosody()
            && rows
                .iter()
                .all(|row| row.len() <= 1 && row.iter().all(|arc| arc.kind != "oov"))
        {
            let mut selected: Vec<_> = rows.into_iter().flatten().collect();
            sync_iteration_marks(&t, &mut selected);
            return self.finish(text, selected, Vec::new(), None, None);
        }
        let v = &self.vocab;
        let chars: Vec<_> = t
            .iter()
            .map(|&ch| {
                v.chars
                    .get(&ch)
                    .or_else(|| v.chars.get(&lattice::normalize_variant(ch)))
                    .copied()
                    .unwrap_or_default()
            })
            .collect();
        let parts: Vec<_> = t
            .iter()
            .map(|&ch| {
                if v.ids.contains_key(&ch) {
                    v.part_ids(ch)
                } else {
                    v.part_ids(lattice::normalize_variant(ch))
                }
            })
            .collect();
        let feats: Vec<_> = t
            .iter()
            .zip(&rows)
            .map(|(&c, row)| {
                let nc = lattice::normalize_variant(c);
                let size = row.iter().map(|a| a.end - a.start).max().unwrap_or(0);
                [
                    row.len().min(8) as f32 / 8.,
                    size.min(16) as f32 / 16.,
                    flag(row.iter().any(|a| matches!(a.kind, "dict" | "patch"))),
                    flag(row.iter().any(|a| a.kind == "oov")),
                    flag(row.iter().any(|a| a.kind == "pause")),
                    flag(v.decimal(c)),
                    flag(('㐀'..='鿿').contains(&c) || ('㐀'..='鿿').contains(&nc)),
                    flag(('ぁ'..='ヺ').contains(&c)),
                ]
            })
            .collect();
        let x = self.network.encode(&chars, &parts, &feats)?;
        let arcs: Vec<_> = rows.into_iter().flatten().collect();
        let spans: Vec<_> = arcs.iter().map(|a| [a.start, a.end]).collect();
        let readings: Vec<_> = arcs
            .iter()
            .map(|a| {
                a.entry
                    .reading
                    .chars()
                    .map(|c| (c as u32 - 0x30a0) as u8)
                    .collect()
            })
            .collect();
        let features: Vec<_> = arcs.iter().map(edge_features).collect();
        let contexts: Vec<u8> = if self.network.arch() == 2 {
            arcs.iter().map(arc_context).collect()
        } else {
            Vec::new()
        };
        let scores = self.network.score_with_context(
            &x,
            &spans,
            &readings,
            (self.network.arch() == 2).then_some(contexts.as_slice()),
            &features,
        )?;
        let mut totals: Vec<_> = arcs
            .iter()
            .zip(&scores)
            .map(|(a, r)| a.score + f64::from(r[0]))
            .collect();
        if self.slash_prior && text.contains('/') {
            crate::slash::adjust(&t, &arcs, &mut totals)?;
        }
        let mut path = best_path(&arcs, &totals, t.len())?;
        if self.reading_prior {
            crate::reading_prior::adjust(&t, &arcs, &mut totals, &mut path, READING_TABLE);
            crate::reading_adjacent::adjust(&t, &arcs, &totals, &mut path);
        }
        let mut selected: Vec<_> = path.iter().map(|&i| arcs[i].clone()).collect();
        let mut unknowns = Vec::new();
        for a in &mut selected {
            if a.kind != "oov" {
                continue;
            }
            unknowns.push(a.entry.surface.clone());
            let ch = t[a.start];
            if v.ids.contains_key(&ch) || v.ids.contains_key(&lattice::normalize_variant(ch)) {
                if let Some(s) = oov(&self.network.oov(&x, a.start)?) {
                    a.entry.reading = s;
                }
            }
            if a.entry.reading.is_empty() {
                a.kind = "pause";
            }
        }
        sync_iteration_marks(&t, &mut selected);
        let residuals = (!self.network.has_prosody()).then(|| {
            path.iter()
                .map(|&i| scores[i][1..].try_into().unwrap())
                .collect()
        });
        // Use both mixed spellings as a prosody hint on secondary noun
        // readings. Preserve the actual dictionary records in output tokens.
        if self.network.has_prosody() {
            for (a, &i) in selected.iter_mut().zip(&path) {
                let e = &a.entry;
                if a.kind == "dict" && e.join == 2 && a.end - a.start == 2 {
                    let mut row_start = i;
                    while row_start > 0 && arcs[row_start - 1].start == a.start {
                        row_start -= 1;
                    }
                    if arcs[row_start..]
                        .iter()
                        .take_while(|b| b.start == a.start)
                        .any(|b| {
                            b.kind == "dict"
                                && b.end == a.end
                                && b.entry.cost < e.cost
                                && b.entry.accent == e.accent
                                && b.entry.reading != e.reading
                        })
                    {
                        a.entry.accent = self.lexicon.mixed_accent(&t[a.start..a.end], e);
                    }
                }
            }
        }
        let encoded = self.network.needs_encoded_for_prosody().then_some(x.as_slice());
        let mut result = self.finish(text, selected, unknowns, residuals, encoded)?;
        for (a, i) in result.tokens.iter_mut().zip(path) {
            a.entry.accent = arcs[i].entry.accent;
        }
        Ok(result)
    }

    fn finish(
        &self,
        text: &str,
        selected: Vec<Arc>,
        unknowns: Vec<String>,
        residuals: Option<Vec<[f32; 6]>>,
        encoded: Option<&[f32]>,
    ) -> Result<Output, String> {
        let phrases = if let Some(rows) = residuals {
            crf::decode(&selected, Some(&rows), None)?
        } else {
            let (ids, feats) = crf::inputs(&selected);
            let scores = if let Some(x) = encoded {
                let d = x.len() / (selected.last().map_or(1, |a| a.end));
                let mut word_x = vec![0_f32; selected.len() * d];
                let mut mora_word = Vec::with_capacity(ids.len());
                for (w_idx, a) in selected.iter().enumerate() {
                    let dst = &mut word_x[w_idx * d..(w_idx + 1) * d];
                    let len = a.end - a.start;
                    for pos in a.start..a.end {
                        for (acc, &val) in dst.iter_mut().zip(&x[pos * d..(pos + 1) * d]) {
                            *acc += val;
                        }
                    }
                    let inv = 1. / len as f32;
                    for val in dst {
                        *val *= inv;
                    }
                    let count = crf::mora_count(&a.entry.reading).max(1);
                    for _ in 0..count {
                        mora_word.push(w_idx);
                    }
                }
                self.network
                    .prosody_with_context(&ids, &feats, Some((&word_x, &mora_word)))?
            } else {
                self.network.prosody(&ids, &feats)?
            };
            crf::decode(&selected, None, Some(&scores))?
        };
        Ok(Output {
            text: text.to_owned(),
            reading: phrases.iter().map(|p| p.reading.as_str()).collect(),
            accents: phrases.iter().map(|p| p.accent).collect(),
            boundaries: phrases.iter().map(|p| p.end).collect(),
            pitch: phrases
                .iter()
                .flat_map(|p| p.pitch.iter().copied())
                .collect(),
            unknowns,
            phrases,
            tokens: selected,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oov_threshold_and_terminal() {
        let mut x = vec![0.; 512];
        assert_eq!(oov(&x), None);
        x['ド' as usize - 0x30a0] = 15.;
        x[128 + 'ウ' as usize - 0x30a0] = 15.;
        x[256] = 15.;
        assert_eq!(oov(&x), Some("ドウ".into()));
        x[127] = 50.;
        assert_eq!(oov(&x), None);
    }
}
