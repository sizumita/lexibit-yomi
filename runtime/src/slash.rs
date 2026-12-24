//! Additional local log-odds only for a fraction and date sharing both endpoints.
use crate::{unxz, Arc};
use std::sync::OnceLock;

const DATA: &[u8] = include_bytes!("../data/slash.xz");
static TABLE: OnceLock<Result<Vec<u64>, String>> = OnceLock::new();

fn load() -> Result<Vec<u64>, String> {
    let raw = unxz(DATA, 65536)?;
    let (words, rest) = raw.as_chunks::<8>();
    if words.is_empty() || !rest.is_empty() {
        return Err("invalid slash table".into());
    }
    Ok(words.iter().copied().map(u64::from_le_bytes).collect())
}

fn keys(text: &[char], begin: usize, end: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(54);
    for (left, tag) in [(true, b'L'), (false, b'R')] {
        let mut prefix = u64::from(tag) << 48;
        let mut previous = 0;
        let mut n = 0;
        for j in 0..12 {
            let pos = if left {
                begin.wrapping_sub(1 + j)
            } else {
                end + j
            };
            let Some(&ch) = text.get(pos) else {
                break;
            };
            if ch == ' ' {
                continue;
            }
            let kanji = ('㐀'..='鿿').contains(&ch);
            if !kanji && !('ぁ'..='ヺ').contains(&ch) && ch != 'ー' {
                break;
            }
            let c = ch as u64;
            if n < 3 {
                prefix |= c << (32 - 16 * n);
                out.push(prefix);
            }
            n += 1;
            if kanji {
                out.push((u64::from(b'K') << 48) | (c << 32));
            }
            if previous != 0 {
                let (a, b) = if left { (c, previous) } else { (previous, c) };
                out.push((u64::from(b'W') << 48) | (a << 32) | (b << 16));
            }
            previous = c;
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

pub(crate) fn adjust(text: &[char], arcs: &[Arc], scores: &mut [f64]) -> Result<(), String> {
    for (i, pair) in arcs.windows(2).enumerate() {
        let (a, b) = (&pair[0], &pair[1]);
        if a.kind != "fraction" || b.kind != "date" || a.start != b.start || a.end != b.end {
            continue;
        }
        let table = TABLE.get_or_init(load).as_ref().map_err(Clone::clone)?;
        let local: i32 = keys(text, a.start, a.end)
            .into_iter()
            .filter_map(|key| {
                let pos = table.binary_search_by_key(&key, |row| row >> 8).ok()?;
                Some(i32::from(table[pos] as i8))
            })
            .sum();
        if local != 0 {
            let diff = (scores[i + 1] - scores[i]).clamp(-4.0, 4.0);
            let margin = f64::from(local) / 24.0 + 0.15 * diff;
            let peak = scores[i].max(scores[i + 1]);
            scores[i] = peak - margin.max(0.0);
            scores[i + 1] = peak + margin.min(0.0);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_and_context_have_strictly_ordered_keys() {
        let rows = load().unwrap();
        assert!(rows.windows(2).all(|w| w[0] >> 8 < w[1] >> 8));
        let x: Vec<_> = "材料の1/4を加える。".chars().collect();
        let k = keys(&x, 3, 6);
        assert!(k.windows(2).all(|p| p[0] < p[1]));
        assert!(
            k.contains(&((u64::from(b'L') << 48) | (('の' as u64) << 32) | (('料' as u64) << 16)))
        );
        assert!(
            k.contains(&((u64::from(b'W') << 48) | (('材' as u64) << 32) | (('料' as u64) << 16)))
        );
        assert_eq!(keys(&['1', '/', '4'], 0, 3), Vec::<u64>::new());
    }
}
