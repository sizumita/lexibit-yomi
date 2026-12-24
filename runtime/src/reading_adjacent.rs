//! Pronunciation agreement between a one-kanji entry and an adjacent compound.
//! Use dictionary contexts only. Never change segmentation or patched lexical arcs.
use crate::{crf, Arc};

const STRENGTH: f64 = 1.25;

fn han(c: char) -> bool {
    matches!(c, '㐀'..='鿿' | '々')
}

fn sound(arc: &Arc, text: &[char]) -> f64 {
    let word = &text[arc.start..arc.end];
    let r = &arc.entry.reading;
    if word.len() == 1 {
        if r.contains(['ャ', 'ュ', 'ョ']) {
            return 1.;
        }
        let mut chars = r.chars();
        let (Some(a), Some(b)) = (chars.next(), chars.next()) else {
            return 0.;
        };
        if chars.next().is_some() {
            return -1.;
        }
        if matches!(b, 'ウ' | 'ン')
            || (b == 'イ' && "アイエカガケゲサザセゼタダテデナネハバヘベマメヤラレワ".contains(a))
        {
            return 1.;
        }
        return if matches!(b, 'キ' | 'ク' | 'チ' | 'ツ') {
            0.45
        } else {
            -0.85
        };
    }
    if !word.iter().all(|&c| han(c)) {
        return if han(word[0]) && word.iter().any(|c| ('ぁ'..='ゖ').contains(c)) {
            -1.
        } else {
            0.
        };
    }
    let n = crf::mora_count(r);
    if n > word.len() * 2 {
        return -1.;
    }
    if r.contains(['ャ', 'ュ', 'ョ', 'ン', 'ッ'])
        || r.chars().zip(r.chars().skip(1)).any(|(a, b)| {
            b == 'ウ' && "オコゴソゾトドノホボポモヨロウクグスズツヌフブプムユルョュ".contains(a)
        })
    {
        return 1.;
    }
    if (word.len()..=word.len() + 1).contains(&n) {
        0.2
    } else {
        0.
    }
}
fn eligible(a: &Arc) -> bool {
    a.kind == "dict"
        && a.end == a.start + 1
        && a.entry.cost <= 11
        && matches!(a.entry.context, 1 | 92 | 160)
}
pub fn adjust(text: &[char], arcs: &[Arc], scores: &[f64], path: &mut [usize]) {
    // Iterate over an immutable snapshot of both neighbors, even when they
    // receive a correction of their own.
    let mut changes = Vec::new();
    for (pos, &i) in path.iter().enumerate() {
        let a = &arcs[i];
        if !eligible(a) || !han(text[a.start]) {
            continue;
        }
        let left = a.start > 0 && han(text[a.start - 1]);
        let right = a.end < text.len() && han(text[a.end]);
        if left == right {
            continue;
        }
        let adjacent = &arcs[path[if left { pos - 1 } else { pos + 1 }]];
        if adjacent.kind != "dict" || matches!(adjacent.entry.context, 2 | 151..=158) {
            continue;
        }
        let companion = sound(adjacent, text);
        let old = sound(a, text) * companion;
        if old >= 0. || (companion > 0. && a.entry.context != 1) {
            continue;
        }
        let mut j = i;
        while j > 0 && arcs[j - 1].start == a.start {
            j -= 1;
        }
        let mut best = scores[i] + STRENGTH * old;
        let mut winner = i;
        while j < arcs.len() && arcs[j].start == a.start {
            if eligible(&arcs[j]) {
                let preference = companion * sound(&arcs[j], text);
                let value = scores[j] + STRENGTH * preference;
                if preference > 0. && value > best {
                    winner = j;
                    best = value;
                }
            }
            j += 1;
        }
        if winner != i {
            changes.push((pos, winner));
        }
    }
    for (pos, i) in changes {
        path[pos] = i;
    }
}
