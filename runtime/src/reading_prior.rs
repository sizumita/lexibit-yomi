// A fixed dictionary grants meaning to the candidate-rank masks.
use crate::Arc;

pub fn compatible(dict: &[u8], data: &[u8]) -> bool {
    dict.len() >= 16 && dict.get(..16) == data.get(..16)
}

fn han(c: char) -> bool {
    matches!(c, '㐀'..='鿿' | '々')
}

pub fn adjust(text: &[char], arcs: &[Arc], scores: &mut [f64], path: &mut [usize], data: &[u8]) {
    let compounds = u16::from_le_bytes([data[18], data[19]]) as usize;
    let (originals, remaining) = data[20..].split_at(2 * usize::from(data[16]));
    let (rivals, groups) = remaining.split_at(3 * usize::from(data[17]));
    let (pairs, singles) = groups.split_at(6 * compounds);
    let words = pairs.as_chunks::<6>().0;
    let rows = singles.as_chunks::<4>().0;
    for chosen in path {
        let index = *chosen;
        let a = &arcs[index];
        if a.kind != "dict" || a.end > a.start + 2 || !han(text[a.start]) {
            continue;
        }
        if a.end == a.start + 1 && !matches!(a.entry.context, 151..=158) {
            let left = a.start > 0 && han(text[a.start - 1]);
            let right = a.end < text.len() && han(text[a.end]);
            if left == right {
                continue;
            }
        }
        let code = text[a.start] as u16;
        let (i, j) = if a.end == a.start + 1 {
            let Ok(p) = rows.binary_search_by_key(&code, |v| u16::from_le_bytes([v[0], v[1]]))
            else {
                continue;
            };
            (rows[p][2], rows[p][3])
        } else {
            let second = text[a.start + 1];
            if !han(second) {
                continue;
            }
            let pair = ((code as u32) << 16) | second as u32;
            let Ok(p) =
                words.binary_search_by_key(&pair, |v| u32::from_le_bytes([v[0], v[1], v[2], v[3]]))
            else {
                continue;
            };
            (words[p][4], words[p][5])
        };
        let [a0, a1] = originals.as_chunks::<2>().0[usize::from(i)];
        let [b0, b1, q] = rivals.as_chunks::<3>().0[usize::from(j)];
        let old = u16::from_le_bytes([a0, a1]);
        let target = u16::from_le_bytes([b0, b1]);
        let mut first = index;
        while first > 0
            && arcs[first - 1].start == a.start
            && arcs[first - 1].end == a.end
            && arcs[first - 1].kind == "dict"
        {
            first -= 1;
        }
        if index - first >= 16 || old & (1 << (index - first)) == 0 {
            continue;
        }
        let bonus = f64::from(q) / 64.;
        let limit = scores[index];
        let mut peak = limit;
        let mut end = first;
        while end < arcs.len() && end - first < 16 {
            let rival = &arcs[end];
            if rival.start != a.start || rival.end != a.end || rival.kind != "dict" {
                break;
            }
            if target & (1 << (end - first)) != 0 && scores[end] + bonus > peak {
                peak = scores[end] + bonus;
                *chosen = end;
            }
            end += 1;
        }
        if *chosen != index {
            for (i, score) in scores[first..end].iter_mut().enumerate() {
                let value = *score + if target & (1 << i) != 0 { bonus } else { 0. };
                *score = limit + (value - peak);
            }
        }
    }
}
