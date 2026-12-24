//! LYX1 dictionary and atomic overlays. Only matched entries allocate UTF-8
//! strings. The resident trie has one child range and one payload range per
//! node, and readings share a pool of 1-byte kana IDs.

use crate::{is_nfkc, unxz, Entry};
use std::collections::HashMap;

const MAX_BODY: usize = 64 << 20;
const MAX_WORD: usize = 256;
const MAX_READING: usize = 1024;
const MATRIX: usize = 256 * 256;

struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (data, rest) = self.0.split_at_checked(n).ok_or("truncated LYX1 section")?;
        self.0 = rest;
        Ok(data)
    }

    fn byte(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn word(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn varint(&mut self) -> Result<u32, String> {
        let mut value = 0;
        for i in 0..5 {
            let b = self.byte()?;
            if (i == 4 && b > 15) || (i != 0 && b == 0) {
                break;
            }
            value |= u32::from(b & 127) << (7 * i);
            if b < 128 {
                return Ok(value);
            }
        }
        Err("invalid LYX1 varint".into())
    }

    fn symbol(&mut self) -> Result<char, String> {
        char::from_u32(self.varint()?).ok_or_else(|| "invalid LYX1 scalar".into())
    }

    fn kana(&mut self, out: &mut Vec<char>) -> Result<(), String> {
        for _ in 0..MAX_READING {
            let b = self.byte()?;
            if !matches!(b & 127, 1..=90 | 92) {
                return Err("invalid LYX1 kana ID".into());
            }
            out.push(kana_char(b & 127));
            if b >= 128 {
                return Ok(());
            }
        }
        Err("overlong LYX1 kana".into())
    }
}

fn kana_char(id: u8) -> char {
    // All stored IDs were range-checked before insertion into the pool.
    char::from_u32(0x30a0 + u32::from(id)).unwrap()
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bits<'a> {
    fn take(bytes: &mut Bytes<'a>, n: usize) -> Result<Self, String> {
        Ok(Self {
            data: bytes.take(n)?,
            pos: 0,
        })
    }

    fn get(&mut self, width: usize) -> Result<usize, String> {
        if self.pos + width > 8 * self.data.len() {
            return Err("truncated LYX1 bit field".into());
        }
        let (i, shift) = (self.pos / 8, self.pos % 8);
        let mut value = usize::from(self.data[i] >> shift);
        if shift + width > 8 {
            value |= usize::from(self.data[i + 1]) << (8 - shift);
        }
        self.pos += width;
        Ok(value & ((1 << width) - 1))
    }

    fn finish(mut self) -> Result<(), String> {
        let n = self.data.len() * 8 - self.pos;
        if n >= 8 || (n > 0 && self.get(n)? != 0) {
            return Err("trailing or nonzero LYX1 padding".into());
        }
        Ok(())
    }
}

type Bases = HashMap<char, Vec<Vec<char>>>;

fn literal(c: char) -> Option<char> {
    match c {
        'ぁ'..='ゖ' => char::from_u32(c as u32 + 96),
        'ァ'..='ヺ' | 'ー' | '・' => Some(c),
        _ => None,
    }
}

fn read_bases(bytes: &mut Bytes, n: usize) -> Result<Bases, String> {
    let mut bases = Bases::new();
    for _ in 0..n {
        let c = bytes.symbol()?;
        let k = bytes.byte()?;
        if literal(c).is_some() || !(1..=16).contains(&k) || bases.contains_key(&c) {
            return Err("invalid LYX1 base".into());
        }
        let mut row = Vec::with_capacity(usize::from(k));
        for _ in 0..k {
            let mut value = Vec::new();
            bytes.kana(&mut value)?;
            if row.contains(&value) {
                return Err("duplicate LYX1 base reading".into());
            }
            row.push(value);
        }
        bases.insert(c, row);
    }
    Ok(bases)
}

fn change(out: &mut Vec<char>, start: usize, op: usize, next: Option<char>) -> Result<(), String> {
    match op {
        0 => (),
        1 | 5 => {
            let (plain, voiced) = if op == 1 {
                (
                    "カキクケコサシスセソタチツテトハヒフヘホ",
                    "ガギグゲゴザジズゼゾダヂヅデドバビブベボ",
                )
            } else {
                ("ハヒフヘホ", "パピプペポ")
            };
            out[start] = plain
                .chars()
                .zip(voiced.chars())
                .find_map(|(from, to)| (from == out[start]).then_some(to))
                .ok_or("invalid LYX1 voicing")?;
        }
        _ => {
            let tail = out.pop().unwrap(); // Base readings are nonempty.
            let marker = match op {
                2 if "クキツチウル".contains(tail) => 'ッ',
                3 if "ムブヌ".contains(tail) => 'ン',
                4 if "クグ".contains(tail) => 'イ',
                _ => return Err("illegal LYX1 phonological operation".into()),
            };
            if next.and_then(literal) != Some(marker) {
                out.push(marker);
            }
        }
    }
    Ok(())
}

fn restore(
    word: &[char],
    mode: u8,
    bits: &mut Bits,
    bases: &Bases,
    out: &mut Vec<char>,
) -> Result<(), String> {
    let mut prev = None;
    for (i, &c) in word.iter().enumerate() {
        let c = if c == '々' { prev.unwrap_or(c) } else { c };
        prev = Some(c);
        if let Some(kana) = literal(c) {
            if kana != '・' {
                out.push(kana);
            }
        } else {
            let options = bases.get(&c).ok_or("missing LYX1 character base")?;
            let width = match options.len() {
                1..=4 => 2,
                5..=8 => 3,
                _ => 4,
            };
            let idx = if mode == 0 { 0 } else { bits.get(width)? };
            let start = out.len();
            out.extend_from_slice(options.get(idx).ok_or("invalid LYX1 base index")?);
            if mode == 2 {
                change(out, start, bits.get(3)?, word.get(i + 1).copied())?;
            }
        }
        if out.len() > MAX_READING {
            return Err("overlong LYX1 reading".into());
        }
    }
    Ok(())
}

fn mora_count(reading: &[char]) -> usize {
    let mut count = 0;
    let mut base = false;
    for &c in reading {
        let small = matches!(
            c,
            'ァ' | 'ィ' | 'ゥ' | 'ェ' | 'ォ' | 'ャ' | 'ュ' | 'ョ' | 'ヮ'
        );
        count += usize::from(!(base && small));
        base = !small && !matches!(c, 'ン' | 'ッ' | 'ー');
    }
    count
}

#[derive(Default)]
struct Node {
    symbol: u32,
    child: u32,
    row: u32,
}

#[derive(Default)]
struct Record {
    offset: u32,
    accent: u16,
    // join: bits 0..1, cost: bits 2..5.
    metadata: u8,
    context: u8,
}

// Independent cursors over the variable-width payload columns. Only the
// header bits determine how far to advance each cursor for one candidate.
struct Columns<'a> {
    heads: &'a [u8],
    costs: Option<Bits<'a>>,
    extras: Bytes<'a>,
    deltas: Bits<'a>,
    exceptions: Bytes<'a>,
    contexts: Option<&'a [u8]>,
}

impl<'a> Columns<'a> {
    fn read(
        mut bytes: Bytes<'a>,
        count: usize,
        flags: u8,
        delta_bytes: usize,
        contexts: Option<&'a [u8]>,
    ) -> Result<Self, String> {
        let heads = bytes.take(count)?;
        let costs = if flags & 4 != 0 {
            Some(Bits::take(&mut bytes, count.div_ceil(2))?)
        } else {
            None
        };
        let extras = Bytes(bytes.0);
        for &head in heads {
            if head & 7 == 7 {
                bytes.varint()?;
            }
        }
        let deltas = Bits::take(&mut bytes, delta_bytes)?;
        Ok(Self {
            heads,
            costs,
            extras,
            deltas,
            exceptions: bytes,
            contexts,
        })
    }

    fn candidate(
        &mut self,
        word: &[char],
        bases: &Bases,
        index: usize,
        reading: &mut Vec<char>,
    ) -> Result<Record, String> {
        let head = *self.heads.get(index).ok_or("missing LYX1 candidate")?;
        let mode = head >> 6;
        let mut accent = usize::from(head & 7);
        if accent == 7 {
            accent = accent
                .checked_add(self.extras.varint()? as usize)
                .ok_or("invalid LYX1 accent")?;
        }
        reading.clear();
        if mode == 3 {
            self.exceptions.kana(reading)?;
        } else {
            restore(word, mode, &mut self.deltas, bases, reading)?;
        }
        if reading.is_empty() || accent > mora_count(reading) {
            return Err("empty LYX1 reading or out-of-range nucleus".into());
        }
        let cost = if let Some(ref mut b) = self.costs {
            b.get(4)? as u8
        } else {
            0
        };

        Ok(Record {
            offset: 0,
            accent: accent as u16,
            metadata: (head >> 3 & 3) | (cost << 2),
            context: self.contexts.map_or(0, |classes| classes[index]),
        })
    }
}

#[derive(Default)]
struct Layer {
    codes: HashMap<char, u32>,
    // A dense root lookup avoids a binary search across thousands of labels
    // at every input offset. Zero is reserved for a missing root child.
    root: Vec<u32>,
    nodes: Vec<Node>,
    records: Vec<Record>,
    pool: Vec<u8>,
}

pub struct Lexicon {
    main: Layer,
    patches: Vec<Layer>,
    bases: HashMap<char, String>,
    connections: Vec<i8>,
}

impl Layer {
    fn read_index(
        &mut self,
        bytes: &mut Bytes,
        n: usize,
        symbols: usize,
        count: usize,
    ) -> Result<(Vec<char>, Vec<u32>), String> {
        let mut alphabet = Vec::new();
        for code in 0..symbols {
            let c = bytes.symbol()?;
            if self.codes.insert(c, code as u32).is_some() {
                return Err("duplicate LYX1 symbol".into());
            }
            alphabet.push(c);
        }

        // Decode LOUDS once. Parents are only needed while reconstructing the
        // surface of each terminal, and are released before returning.
        let mut topology = Bits::take(bytes, (2 * n - 1).div_ceil(8))?;
        let mut terminals = Bits::take(bytes, n.div_ceil(8))?;
        let mut parents = Vec::with_capacity(n);
        parents.push(0_u32);
        self.nodes.reserve_exact(n + 1);
        self.nodes.push(Node::default());
        for i in 0..n {
            if i >= self.nodes.len() {
                return Err("disconnected LYX1 trie".into());
            }
            let first = self.nodes.len();
            self.nodes[i].child = first as u32;
            let mut code = 0_u32;
            while topology.get(1)? != 0 {
                code = code
                    .checked_add(bytes.varint()?)
                    .ok_or("invalid LYX1 symbol delta")?;
                if code as usize >= symbols || self.nodes.len() >= n {
                    return Err("invalid LYX1 child".into());
                }
                self.nodes.push(Node {
                    symbol: code,
                    ..Node::default()
                });
                parents.push(i as u32);
                code += 1;
            }
            let terminal = terminals.get(1)? != 0;
            if (terminal && i == 0) || (!terminal && i != 0 && first == self.nodes.len()) {
                return Err("empty LYX1 word or nonterminal leaf".into());
            }
            self.nodes[i].row = terminal as u32;
        }
        if self.nodes.len() != n {
            return Err("incomplete LYX1 trie".into());
        }
        topology.finish()?;
        terminals.finish()?;
        // A sentinel node and record provide the exclusive ends of the last ranges.
        self.nodes.push(Node {
            child: n as u32,
            row: count as u32,
            symbol: 0,
        });

        self.root.resize(symbols, 0);
        for child in 1..self.nodes[1].child as usize {
            self.root[self.nodes[child].symbol as usize] = child as u32;
        }
        Ok((alphabet, parents))
    }

    fn child(&self, node: usize, c: char) -> Option<usize> {
        let first = self.nodes[node].child as usize;
        let end = self.nodes[node + 1].child as usize;
        if first == end {
            return None;
        }
        let code = *self.codes.get(&c)?;
        if node == 0 {
            let id = self.root[code as usize];
            return (id > 0).then_some(id as usize);
        }
        self.nodes[first..end]
            .binary_search_by_key(&code, |x| x.symbol)
            .ok()
            .map(|i| first + i)
    }

    fn terminal(&self, node: usize) -> bool {
        self.nodes[node].row != self.nodes[node + 1].row
    }

    fn visit(&self, text: &[char], mut f: impl FnMut(usize, usize)) {
        let mut node = 0;
        for (i, &c) in text.iter().enumerate() {
            let Some(next) = self.child(node, c) else {
                break;
            };
            node = next;
            if self.terminal(node) {
                f(i + 1, node);
            }
        }
    }

    fn append(&self, node: usize, word: &[char], out: &mut Vec<Entry>) {
        let begin = self.nodes[node].row as usize;
        let end = self.nodes[node + 1].row as usize;
        for index in begin..end {
            let row = &self.records[index];
            let limit = self.records[index + 1].offset as usize;
            let ids = &self.pool[row.offset as usize..limit];
            let mut reading = String::with_capacity(3 * ids.len());
            reading.extend(ids.iter().copied().map(kana_char));
            let mut surface = String::with_capacity(4 * word.len());
            surface.extend(word);
            out.push(Entry {
                surface,
                reading,
                accent: usize::from(row.accent),
                join: row.metadata & 3,
                cost: row.metadata >> 2,
                context: row.context,
            });
        }
    }
}

impl Lexicon {
    pub fn load(data: &[u8]) -> Result<Self, String> {
        Self::decode(data, false)
    }

    /// Apply only a complete, independently validated LYX1 patch.
    pub fn patch(&mut self, data: &[u8]) -> Result<(), String> {
        self.patches.push(Self::decode(data, true)?.main);
        Ok(())
    }

    pub fn clear_patches(&mut self) {
        self.patches.clear();
    }

    // The two mixed spellings must agree for the same reading and class.
    // Never propagate a user's patch to a different surface.
    pub(crate) fn mixed_accent(&self, word: &[char], e: &Entry) -> usize {
        if word.len() != 2
            || !word.iter().all(|c| ('㐀'..='鿿').contains(c))
            || !(9..=24).contains(&e.reading.len())
        {
            return e.accent;
        }
        let mut kana = [' '; 8];
        let mut ids = [0u8; 8];
        let n = e.reading.len() / 3;
        for (i, c) in e.reading.chars().enumerate() {
            if !('ァ'..='ヶ').contains(&c) {
                return e.accent;
            }
            kana[i] = char::from_u32(c as u32 - 0x60).unwrap();
            ids[i] = (c as u32 - 0x30a0) as u8;
        }
        let layer = &self.main;
        let votes = |form: &[char]| {
            let Some(node) = form.iter().try_fold(0, |node, c| layer.child(node, *c)) else {
                return 0;
            };
            // Compare the stored kana IDs directly, without allocating prefix hits.
            let mut mask = 0u16;
            for idx in layer.nodes[node].row..layer.nodes[node + 1].row {
                let i = idx as usize;
                let other = &layer.records[i];
                let end = layer.records[i + 1].offset as usize;
                if other.metadata & 3 == e.join
                    && other.context == e.context
                    && layer.pool[other.offset as usize..end] == ids[..n]
                {
                    mask |= 1 << other.accent;
                }
            }
            mask
        };
        let mut found = 0u16;
        for i in 1..n {
            let mut form = kana;
            form[i - 1] = word[0];
            let left = votes(&form[i - 1..n]);
            if left != 0 {
                form = kana;
                form[i] = word[1];
                let right = votes(&form[..=i]);
                if right != 0 {
                    found |= left | right;
                }
            }
        }
        if found.is_power_of_two() {
            found.trailing_zeros() as usize
        } else {
            e.accent
        }
    }

    pub fn matches(&self, text: &[char], start: usize) -> Vec<Entry> {
        let mut out = Vec::new();
        let Some(tail) = text.get(start..) else {
            return out;
        };
        if self.patches.is_empty() {
            self.main
                .visit(tail, |n, node| self.main.append(node, &tail[..n], &mut out));
        } else {
            // For a given prefix length there is just one possible key.
            // Overwrite the whole group, preserving the order of its alternatives.
            let mut groups = Vec::new();
            for layer in std::iter::once(&self.main).chain(&self.patches) {
                layer.visit(tail, |n, node| {
                    if groups.len() < n {
                        groups.resize(n, None);
                    }
                    groups[n - 1] = Some((layer, node));
                });
            }
            for (i, hit) in groups.into_iter().enumerate() {
                if let Some((layer, node)) = hit {
                    layer.append(node, &tail[..=i], &mut out);
                }
            }
        }
        out
    }

    pub fn is_patched(&self, surface: &str) -> bool {
        self.patches.iter().rev().any(|layer| {
            surface
                .chars()
                .try_fold(0, |node, c| layer.child(node, c))
                .is_some_and(|node| layer.terminal(node))
        })
    }

    pub fn base(&self, ch: char) -> Option<&str> {
        self.bases.get(&ch).map(String::as_str)
    }

    pub fn connections(&self) -> &[i8] {
        &self.connections
    }

    fn decode(data: &[u8], patch: bool) -> Result<Self, String> {
        let mut bytes = Bytes(data);
        let magic = bytes.take(4)?;
        let flags = bytes.byte()?;
        let layout = bytes.take(3)?;
        let size = bytes.word()? as usize;
        let checksum = bytes.word()?;
        if magic != b"LYX1"
            || layout != [0, 16, 0]
            || flags & !15 != 0
            || (flags & 2 != 0) != patch
            || (patch && flags & 8 != 0)
            || !(20..=MAX_BODY).contains(&size)
        {
            return Err("invalid LYX1 header or dictionary kind".into());
        }
        let decoded;
        let raw = if flags & 1 != 0 {
            decoded = unxz(bytes.0, size)?;
            &decoded[..]
        } else {
            bytes.0
        };
        let mut crc = crc32fast::Hasher::new();
        crc.update(&data[..12]);
        crc.update(raw);
        if raw.len() != size || crc.finalize() != checksum {
            return Err("LYX1 size or checksum mismatch".into());
        }
        Self::read_body(raw, flags)
    }

    fn read_body(raw: &[u8], flags: u8) -> Result<Self, String> {
        let mut bytes = Bytes(raw);
        let n = bytes.word()? as usize;
        let count = bytes.word()? as usize;
        let symbols = bytes.word()? as usize;
        let nbases = bytes.word()? as usize;
        let delta_bytes = bytes.word()? as usize;
        if !(1..=2_000_000).contains(&n) || count > raw.len() || symbols >= n || nbases > 0x110000 {
            return Err("invalid LYX1 section counts".into());
        }
        let (contexts, connections) = if flags & 8 != 0 {
            let cut = bytes
                .0
                .len()
                .checked_sub(MATRIX + count)
                .ok_or("truncated LYX1 matrix")?;
            let (head, tail) = bytes.0.split_at(cut);
            bytes = Bytes(head);
            let (ctx, matrix) = tail.split_at(count);
            (Some(ctx), matrix.iter().map(|&c| c as i8).collect())
        } else {
            (None, Vec::new())
        };
        let bases = read_bases(&mut bytes, nbases)?;
        let mut main = Layer::default();
        let (alphabet, parents) = main.read_index(&mut bytes, n, symbols, count)?;
        let mut columns = Columns::read(bytes, count, flags, delta_bytes, contexts)?;
        let mut word = Vec::new();
        let mut key = String::new();
        let mut reading = Vec::new();
        main.records
            .try_reserve_exact(count + 1)
            .map_err(|_| "LYX1 record allocation failed")?;
        for i in 0..n {
            let terminal = main.nodes[i].row != 0;
            main.nodes[i].row = main.records.len() as u32;
            if !terminal {
                continue;
            }

            word.clear();
            let mut node = i;
            while node != 0 {
                if word.len() == MAX_WORD {
                    return Err("overlong LYX1 surface".into());
                }
                word.push(alphabet[main.nodes[node].symbol as usize]);
                node = parents[node] as usize;
            }
            word.reverse();
            key.clear();
            key.extend(&word);
            if !is_nfkc(&key) {
                return Err("noncanonical LYX1 surface".into());
            }
            loop {
                let index = main.records.len();
                let record = columns.candidate(&word, &bases, index, &mut reading)?;
                if main.pool.len() > u32::MAX as usize - reading.len() {
                    return Err("LYX1 kana pool exceeds 32-bit offsets".into());
                }
                main.records.push(Record {
                    offset: main.pool.len() as u32,
                    ..record
                });
                main.pool
                    .try_reserve(reading.len())
                    .map_err(|_| "LYX1 pool allocation failed")?;
                main.pool
                    .extend(reading.iter().map(|&c| (c as u32 - 0x30a0) as u8));
                if columns.heads[index] & 32 == 0 {
                    break;
                }
            }
        }
        if !columns.exceptions.0.is_empty() || main.records.len() != count {
            return Err("trailing LYX1 candidates or data".into());
        }
        if let Some(costs) = columns.costs {
            costs.finish()?;
        }
        columns.deltas.finish()?;
        main.records.push(Record {
            offset: main.pool.len() as u32,
            ..Record::default()
        });
        main.pool.shrink_to_fit();
        let bases = bases
            .into_iter()
            .map(|(c, row)| (c, row[0].iter().collect()))
            .collect();
        Ok(Self {
            main,
            patches: Vec::new(),
            bases,
            connections,
        })
    }
}
