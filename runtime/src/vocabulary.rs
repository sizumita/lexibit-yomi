//! The embedding indices and category ranges are a single build-time snapshot.
//! scripts/runtime_table.py creates it from the same vocabulary as the trainer.
use std::collections::BTreeMap;

struct Bytes<'a>(&'a [u8]);
impl Bytes<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let (field, rest) = self.0.split_at(N);
        self.0 = rest;
        field.try_into().unwrap()
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take())
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take())
    }
    fn letter(&mut self) -> char {
        char::from_u32(self.u32()).unwrap()
    }
    fn bank(&mut self) -> BTreeMap<char, u16> {
        (1..=self.u16()).map(|i| (self.letter(), i)).collect()
    }
    fn ranges(&mut self) -> Vec<(char, char)> {
        (0..self.u16())
            .map(|_| (self.letter(), self.letter()))
            .collect()
    }
}

pub struct Vocabulary {
    pub chars: BTreeMap<char, u16>,
    parts: BTreeMap<char, u16>,
    pub ids: BTreeMap<char, Vec<u16>>,
    pub phonetics: BTreeMap<char, char>,
    decimal: Vec<(char, char)>,
    pauses: Vec<(char, char)>,
}

fn contains(blocks: &[(char, char)], c: char) -> bool {
    let index = blocks.partition_point(|&(_, end)| end < c);
    blocks.get(index).is_some_and(|&(start, _)| c >= start)
}

impl Vocabulary {
    pub fn load() -> Result<Self, String> {
        // Only this compile-time constant is parsed, never caller-supplied data.
        let data = crate::unxz(include_bytes!("../data/vocab.xz"), 1 << 20)?;
        let mut b = Bytes(&data);
        assert_eq!(&b.take::<4>(), b"LYT2");
        let chars = b.bank();
        let parts = b.bank();
        let count = b.u32() as usize;
        let (deltas, rest) = b.0.split_at(4 * count);
        let (lengths, rest) = rest.split_at(count);
        b.0 = rest;
        let mut deltas = Bytes(deltas);
        let mut code = 0;
        let ids = lengths
            .iter()
            .map(|&n| {
                code += deltas.u32();
                let ch = char::from_u32(code).unwrap();
                (ch, (0..n).map(|_| b.u16()).collect())
            })
            .collect();
        let phonetics = (0..b.u16()).map(|_| (b.letter(), b.letter())).collect();
        let decimal = b.ranges();
        let pauses = b.ranges();
        assert!(b.0.is_empty());
        Ok(Self {
            chars,
            parts,
            ids,
            phonetics,
            decimal,
            pauses,
        })
    }

    pub fn part_ids(&self, c: char) -> Vec<u16> {
        self.ids
            .get(&c)
            .cloned()
            .unwrap_or_else(|| vec![self.parts.get(&c).copied().unwrap_or_default()])
    }
    pub fn decimal(&self, c: char) -> bool {
        contains(&self.decimal, c)
    }
    pub fn pause(&self, c: char) -> bool {
        contains(&self.pauses, c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn indices_match_python() {
        let v = Vocabulary::load().unwrap();
        assert_eq!(v.chars[&'日'], 254);
        assert_eq!(v.chars[&'語'], 304);
        assert_eq!(v.part_ids('清'), [9, 469, 664]);
        assert_eq!(v.part_ids('貝'), [10, 532, 207]);
        assert_eq!(v.part_ids('龘'), [0]);
        assert_eq!(v.phonetics[&'清'], '青');
        assert_eq!(
            (v.chars.len(), v.parts.len(), v.ids.len()),
            (1023, 1023, 12264)
        );
        assert!(v.decimal('１') && v.decimal('7') && !v.decimal('三'));
        assert!(v.pause('。') && v.pause('\n') && !v.pause('あ'));
    }
}
