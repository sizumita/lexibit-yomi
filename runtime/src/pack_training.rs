//! Native-only preprocessing for the reading objective. The four raw arrays
//! are little endian and contain only accepted rows, in input order.
use crate::{crf, is_nfkc, lattice, lexicon::Lexicon, vocabulary::Vocabulary, Arc};
use serde::Serialize;
use std::{
    fs::File,
    io::{self, BufRead, BufWriter, Write},
    path::Path,
};

#[derive(Default, Serialize)]
pub struct Counts {
    input: u64,
    accepted: u64,
    characters: u64,
    arcs: u64,
    invalid: u64,
    long_text: u64,
    long_parts: u64,
    long_kana: u64,
    no_path: u64,
    ambiguous: u64,
}

// The normalizer must preserve mora boundaries, including the distinction
// between two single kana and one small-kana combination. NUL means no tail.
#[derive(Default, PartialEq, Eq, Clone, Copy)]
struct Mora(char, char);

impl Mora {
    // The supported phone inventory in scripts.evaluate_jsut._VOWELS. An
    // unsupported syllable has no known vowel, even if its last kana suggests one.
    fn vowel(self) -> char {
        let Self(head, tail) = self;
        match tail {
            '\0' if "アカガサザタダナハバパマヤラワ".contains(head) => 'ア',
            '\0' if "イキギシジチニヒビピミリ".contains(head) => 'イ',
            '\0' if "ウクグスズツヌフブプムユルヴ".contains(head) => 'ウ',
            '\0' if "エケゲセゼテデネヘベペメレ".contains(head) => 'エ',
            '\0' if "オコゴソゾトドノホボポモヨロ".contains(head) => 'オ',
            'ァ' if "クグツフヴ".contains(head) => 'ア',
            'ィ' if "ウクグスズツテデフヴ".contains(head) => 'イ',
            'ゥ' if "トド".contains(head) => 'ウ',
            'ェ' if "イウキギクグシジチツテデニヒビピフミリヴ".contains(head) => {
                'エ'
            }
            'ォ' if "ウクグツフヴ".contains(head) => 'オ',
            'ャ' if "キギシジチテデニヒビピフミリ".contains(head) => 'ア',
            'ュ' if "キギシジチテデニヒビピフミリ".contains(head) => 'ウ',
            'ョ' if "キギシジチテデニヒビピフミリ".contains(head) => 'オ',
            _ => '\0',
        }
    }
}

fn normalized(reading: &str, mut prev: Mora) -> impl Iterator<Item = Mora> + '_ {
    fn alias(c: char) -> char {
        match c {
            'ヰ' => 'イ',
            'ヱ' => 'エ',
            'ヲ' => 'オ',
            'ヂ' => 'ジ',
            'ヅ' => 'ズ',
            'ヮ' => 'ァ',
            _ => c,
        }
    }
    let mut chars = reading.chars().peekable();
    std::iter::from_fn(move || {
        const SMALL: &str = "ァィゥェォャュョヮ";
        let mut head = alias(chars.next()?);
        let tail = if !SMALL.contains(head) && !matches!(head, 'ッ' | 'ン' | 'ー') {
            chars
                .next_if(|&c| SMALL.contains(c))
                .map(alias)
                .unwrap_or_default()
        } else {
            '\0'
        };
        if tail == '\0' && matches!(head, 'ー' | 'ウ' | 'イ') {
            let v = prev.vowel();
            if (head == 'ー' && v != '\0') || matches!((v, head), ('オ', 'ウ') | ('エ', 'イ'))
            {
                head = v;
            }
        }
        prev = Mora(head, tail);
        Some(prev)
    })
}

enum Reject {
    NoPath,
    Ambiguous,
}

// Intersect with the reference on (text offset, mora offset) as in
// scripts.alignment.intersect. Along any matching prefix, the previous
// normalized mora can be recovered from the reference, even after a pause.
fn gold_mask(rows: &[Vec<Arc>], target: &str, num_arcs: usize) -> Result<Vec<bool>, Reject> {
    let reference: Vec<_> = normalized(target, Mora::default()).collect();
    let mut reachable = vec![Vec::new(); rows.len()];
    reachable[0].push(0usize);
    let mut steps = Vec::with_capacity(num_arcs);
    for (e, a) in rows.iter().flatten().enumerate() {
        let (prefix, suffix) = reachable.split_at_mut(a.end);
        for &k in &prefix[a.start] {
            let prev = if k == 0 {
                Mora::default()
            } else {
                reference[k - 1]
            };
            let mut end = k;
            if normalized(&a.entry.reading, prev).all(|m| {
                end += 1;
                reference.get(end - 1) == Some(&m)
            }) {
                if !suffix[0].contains(&end) {
                    suffix[0].push(end);
                }
                steps.push((a.start, a.end, e, k, end));
            }
        }
    }
    if !reachable.last().unwrap().contains(&reference.len()) {
        return Err(Reject::NoPath);
    }
    // Dead prefixes cannot affect the mask. Two *live* mora offsets for one
    // character position would allow spurious paths through a single edge mask.
    let mut live = vec![None; rows.len()];
    *live.last_mut().unwrap() = Some(reference.len());
    let mut gold = vec![false; num_arcs];
    for (i, j, e, k, end) in steps.into_iter().rev() {
        if live[j] == Some(end) {
            if live[i].is_some_and(|old| old != k) {
                return Err(Reject::Ambiguous);
            }
            live[i] = Some(k);
            gold[e] = true;
        }
    }
    debug_assert_eq!(live[0], Some(0));
    Ok(gold)
}

fn character(v: &Vocabulary, c: char, row: &[Arc]) -> Option<[u16; 22]> {
    let parts = v.part_ids(c);
    if parts.len() > 16 {
        return None;
    }
    let mut ch = [0; 22];
    ch[0] = v.chars.get(&c).copied().unwrap_or_default();
    ch[1..1 + parts.len()].copy_from_slice(&parts);
    ch[17] = row.len().min(8) as u16;
    ch[18] = row
        .iter()
        .map(|a| a.end - a.start)
        .max()
        .unwrap_or(0)
        .min(16) as u16;
    let flags = [
        row.iter().any(|a| matches!(a.kind, "dict" | "patch")),
        row.iter().any(|a| a.kind == "oov"),
        row.iter().any(|a| a.kind == "pause"),
        v.decimal(c),
        ('㐀'..='鿿').contains(&c),
        ('ぁ'..='ヺ').contains(&c),
    ];
    for (i, bit) in flags.into_iter().enumerate() {
        ch[19] |= u16::from(bit) << i;
    }
    Some(ch)
}

fn arc_context(a: &Arc) -> u8 {
    match (a.entry.context, a.kind) {
        (0, "pause") => 3,
        (0, "number") => 2,
        (0, _) => 1,
        (c, _) => c,
    }
}

fn edge(a: &Arc) -> Option<[u8; 24]> {
    let mut row = [0; 24];
    let e = &a.entry;
    // All lexical and generated readings are three-byte katakana in UTF-8.
    if e.reading.len() > 16 * 3 {
        return None;
    }
    row[0] = a.start as u8;
    row[1] = a.end as u8;
    row[2] = crf::mora_count(&e.reading) as u8;
    row[3] = e.accent as u8;
    row[4] = e.join;
    row[5] = arc_context(a);
    let cost = if a.kind == "oov" { 15 } else { e.cost & 15 };
    row[6] = cost | (u8::from(a.kind == "date") << 4);
    for (slot, c) in row[8..].iter_mut().zip(e.reading.chars()) {
        *slot = (c as u32 - 0x30a0) as u8;
    }
    Some(row)
}

fn output(prefix: &Path, suffix: &str) -> io::Result<BufWriter<File>> {
    let mut path = prefix.as_os_str().to_owned();
    path.push(suffix);
    Ok(BufWriter::with_capacity(1 << 20, File::create(path)?))
}

/// The idx rows contain [zero-based input line, characters, arcs, reserved].
/// chr, arc and prior use the same order as the reference model's tensor inputs.
pub fn pack(
    dictionary: &[u8],
    input: impl BufRead,
    prefix: &Path,
) -> Result<Counts, Box<dyn std::error::Error>> {
    let lexicon = Lexicon::load(dictionary)?;
    let vocab = Vocabulary::load()?;
    let mut idx = output(prefix, ".idx")?;
    let mut chr = output(prefix, ".chr")?;
    let mut arc = output(prefix, ".arc")?;
    let mut prior = output(prefix, ".prior")?;
    let mut stats = Counts::default();
    let mut chars = Vec::new();
    let mut features = Vec::new();
    let mut edges = Vec::new();
    'lines: for (i, line) in input.lines().enumerate() {
        stats.input += 1;
        let line = line?;
        let (text, target) = line.split_once('\t').unwrap_or_default();
        if text.is_empty()
            || !is_nfkc(text)
            || target.is_empty()
            || !target.chars().all(|c| matches!(c, 'ァ'..='ヺ' | 'ー'))
        {
            stats.invalid += 1;
            continue;
        }
        chars.clear();
        chars.extend(text.chars());
        if chars.len() > u8::MAX as usize {
            stats.long_text += 1;
            continue;
        }
        let rows = lattice::build(&chars, &lexicon, &vocab);
        features.clear();
        edges.clear();
        for (&c, row) in chars.iter().zip(&rows) {
            let Some(ch) = character(&vocab, c, row) else {
                stats.long_parts += 1;
                continue 'lines;
            };
            features.push(ch);
            for a in row {
                let Some(fields) = edge(a) else {
                    stats.long_kana += 1;
                    continue 'lines;
                };
                edges.push(fields);
            }
        }
        let gold = match gold_mask(&rows, target, edges.len()) {
            Ok(mask) => mask,
            Err(Reject::NoPath) => {
                stats.no_path += 1;
                continue;
            }
            Err(Reject::Ambiguous) => {
                stats.ambiguous += 1;
                continue;
            }
        };
        for (fields, bit) in edges.iter_mut().zip(gold) {
            fields[7] = u8::from(bit);
        }
        let header = [
            u32::try_from(i)?,
            chars.len() as u32,
            u32::try_from(edges.len())?,
            0,
        ];
        idx.write_all(header.map(u32::to_le_bytes).as_flattened())?;
        for ch in &features {
            chr.write_all(ch.map(u16::to_le_bytes).as_flattened())?;
        }
        arc.write_all(edges.as_flattened())?;
        for a in rows.iter().flatten() {
            prior.write_all(&(a.score as f32).to_le_bytes())?;
        }
        stats.accepted += 1;
        stats.characters += chars.len() as u64;
        stats.arcs += edges.len() as u64;
    }
    for file in [&mut idx, &mut chr, &mut arc, &mut prior] {
        file.flush()?;
    }
    Ok(stats)
}
