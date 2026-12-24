use lexibit_runtime::{lexicon::Lexicon, Entry};
use std::path::Path;
use std::time::Instant;

// Golden outputs of lexibit_yomi.encode, including a compressed connection table.
fn blob(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

const ALL: &str = concat!(
    "4c5958310400100009010000f9c37aa81c0000000f0000001b0000000b00000007000000809c010104a1ac9d",
    "01010d4786ba9d010132a8e6b601010c8ff8cd01010b8facce01013bd3f1ce01022886320c97a1d001011386",
    "ebe00101b2b18502012faaad95020148c06162638560c460df60e0609361a261a461fb61809c01ac9d01ba9d",
    "01e6b601e5cb018ecc01f8cd01acce01f1ce01a1d001ebe001b18502f18502ad9502cea302b79708ffafaa2a",
    "5510010095b70f000702010001000102000001010a1203140f040c150719020905066201c0c1818280c30081",
    "c1df0081810000000000f000000e210a080280400608dc489702179f4817ae020406080a0b0d0f1113020406",
    "080a0b0d0f1113020406080a0b0d0f1193",
);
const PATCH1: &str = concat!(
    "4c5958310200100023000000d67ca49d0300000001000000020000000000000000000000ac9d01f1ce010504",
    "0100c128061184",
);
const PATCH2: &str = concat!(
    "4c59583102001000240000008ffd08bb0300000001000000020000000000000000000000ac9d01f1ce010504",
    "0100c228060d47dc",
);
const PATCH3: &str = concat!(
    "4c5958310200100022000000cad14dca0200000002000000010000000000000000000000f1ce01010200e2c2",
    "021abe0225be",
);
const SMALL: &str =
    "4c595831000010001a000000787b3fd90200000001000000010000000000000000000000ab6101020011";
const EMPTY: &str = "4c59583100001000160000003d7a171d01000000000000000000000000000000000000000000";
const WIDTH3: &str = concat!(
    "4c5958310000100033000000552c51b40a00000001000000010000000100000004000000f3af020582848688",
    "8af3af0255550100020000000000000000004024499204",
);
const WIDTH4: &str = concat!(
    "4c595831000010003f0000000aabc3970a00000001000000010000000100000005000000f3af021082848688",
    "8a8b8d8f91939597999b9dbff3af02555501000200000000000000000040ffffffff0f",
);
const MATRIX: &str = concat!(
    "4c5958310d0010002d000100c761b467fd377a585a0000016922de360200210116000000742fe5a3e1002c00",
    "735d00018038be6f91ea68245ced63be17260fa68c2416c1cd7caee6d6538def172b47d2c9c7a3c6a54bacf1",
    "6ddd69f97b1864b1a5475e2543f00b8459cfa076deca444cde8a11ab47069973944643d9ec3be79c9e5aab2f",
    "19471037a7530e98a481e277fe735687d784936b1512c7aa79284e8500000000406194c400018b01ad800400",
    "2a061ab03e300d8b020000000001595a",
);
const COST: &str = concat!(
    "4c5958310400100024000000949cca6f02000000030000000100000000000000000000009fea01010200e0e0",
    "c0f3001b842abe8d",
);
const SMALL_KANA: &str = concat!(
    "4c595831000010001d00000058f2be620200000001000000010000000000000000000000b2ea01010200c10d",
    "c3",
);

fn search(d: &Lexicon, text: &str) -> Vec<Entry> {
    let input: Vec<_> = "前".chars().chain(text.chars()).collect();
    d.matches(&input, 1)
}

fn readings(d: &Lexicon, text: &str) -> Vec<String> {
    search(d, text).into_iter().map(|e| e.reading).collect()
}

#[test]
fn python_golden_readings_and_prefix_order() {
    let d = Lexicon::load(&blob(ALL)).unwrap();
    assert_eq!(d.base('東'), Some("トウ"));
    assert_eq!(d.base('空'), None);
    assert!(d.connections().is_empty());
    assert_eq!(readings(&d, "東京駅"), ["ヒガシ", "トウ", "トウキョウ"]);
    assert_eq!(readings(&d, "𠮷野"), ["ヨシ", "ヨシノ"]);
    assert_eq!(readings(&d, "都"), Vec::<String>::new());
    for (word, reading) in [
        ("学校", "ガッコウ"),
        ("一本", "イッポン"),
        ("花火", "ハナビ"),
        ("人々", "ヒトビト"),
        ("読んだ", "ヨンダ"),
        ("書いた", "カイタ"),
        ("明日", "アシタ"),
        ("英", "エー"),
        ("ア・イ", "アイ"),
    ] {
        assert_eq!(readings(&d, word), [reading]);
    }
    let abc = &search(&d, "abc")[0];
    assert_eq!((abc.accent, abc.join, abc.cost), (21, 3, 15));
    assert_eq!(abc.reading, "アイウエオカキクケコ".repeat(3));
    let empty = Lexicon::load(&blob(EMPTY)).unwrap();
    assert!(search(&empty, "東京").is_empty());
    assert!(empty.matches(&[], 1).is_empty());
    for (source, kana) in [(WIDTH3, "オ"), (WIDTH4, "ミ")] {
        let d = Lexicon::load(&blob(source)).unwrap();
        assert_eq!(readings(&d, &"音".repeat(9)), [kana.repeat(9)]);
    }
}

#[test]
fn overlay_replaces_all_variants_without_hiding_other_prefixes() {
    let mut d = Lexicon::load(&blob(ALL)).unwrap();
    let original = search(&d, "東京駅");
    assert!(!d.is_patched("東京"));
    assert!(Lexicon::load(&blob(PATCH1)).is_err());
    d.patch(&blob(PATCH1)).unwrap();
    assert!(d.is_patched("東京"));
    assert!(!d.is_patched("東京駅"));
    assert!(!d.is_patched("東"));
    assert_eq!(readings(&d, "東京駅"), ["ヒガシ", "トウ", "トウケイ"]);
    d.patch(&blob(PATCH2)).unwrap();
    d.patch(&blob(PATCH3)).unwrap();
    assert!(d.patch(&blob(SMALL)).is_err());
    assert!(d.patch(&blob(PATCH1)[..40]).is_err());
    assert_eq!(readings(&d, "東京駅"), ["アズマ", "アヅマ", "トウキョー"]);
    assert_eq!(d.base('東'), Some("トウ"));
    d.clear_patches();
    assert!(!d.is_patched("東京"));
    assert_eq!(search(&d, "東京駅"), original);
}

#[test]
fn xz_signed_connections_and_cost_nibbles() {
    let bytes = blob(MATRIX);
    let d = Lexicon::load(&bytes).unwrap();
    assert_eq!(d.connections().len(), 65536);
    assert_eq!(d.connections()[256 * 5 + 6], -10);
    let hits = search(&d, "生卵");
    assert_eq!(
        hits.iter().map(|e| (e.context, e.cost)).collect::<Vec<_>>(),
        [(4, 3), (5, 15)]
    );
    assert_eq!(search(&d, "卵")[0].context, 6);
    assert!(Lexicon::load(&bytes[..bytes.len() - 1]).is_err());
    let mut trailing = bytes;
    trailing.push(0);
    assert!(Lexicon::load(&trailing).is_err());
}

fn recalculate_crc(data: &mut [u8]) {
    let mut hash = crc32fast::Hasher::new();
    hash.update(&data[..12]);
    hash.update(&data[16..]);
    data[12..16].copy_from_slice(&hash.finalize().to_le_bytes());
}

#[test]
fn reject_corrupt_or_noncanonical_payloads_even_with_valid_crc() {
    let good = blob(ALL);
    for i in 0..good.len() {
        assert!(Lexicon::load(&good[..i]).is_err());
        let mut corrupted = good.clone();
        corrupted[i] ^= 0x80;
        assert!(Lexicon::load(&corrupted).is_err());
    }
    for (source, offset, byte) in [
        (SMALL, 0, 0),          // no root
        (SMALL, 21, 0),         // non-canonical varint
        (SMALL, 22, 0),         // disconnected LOUDS
        (SMALL, 22, 9),         // nonzero LOUDS padding
        (SMALL, 23, 3),         // root terminal
        (SMALL, 23, 0),         // non-terminal leaf
        (SMALL, 24, 1),         // invalid edge label
        (SMALL, 25, 0x31),      // absent next reading
        (COST, 30, 0xf0),       // nonzero cost padding
        (WIDTH3, 47, 0xff),     // out-of-range base index
        (WIDTH3, 50, 0xf4),     // nonzero delta padding
        (SMALL_KANA, 26, 0xc2), // キャ is a single mora
        (SMALL_KANA, 28, 0x80), // zero kana ID
    ] {
        let mut stream = blob(source);
        stream[16 + offset] = byte;
        recalculate_crc(&mut stream);
        assert!(Lexicon::load(&stream).is_err(), "bad field at {offset}");
    }
}

// Full comparison with the optional local corpus. No test data or network
// access is required for the portable tests above.
#[test]
fn expanded_dictionary_when_available() {
    for (name, expected) in [("expanded", 387_352), ("spoken", 393_840)] {
        verify_profile(name, expected);
    }
}

fn verify_profile(name: &str, expected: usize) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let path = root.join(format!("build/{name}.lyx"));
    let ja = root.join(format!(".local/corpus/{name}.tsv"));
    let en = root.join(".local/english/en.tsv");
    let matrix = root.join(format!(".local/corpus/{name}.i8"));
    if ![&path, &ja, &en, &matrix].iter().all(|p| p.is_file()) {
        return;
    }
    let raw = std::fs::read(path).unwrap();
    let start = Instant::now();
    let d = Lexicon::load(&raw).unwrap();
    let loaded = start.elapsed();
    assert!(d
        .connections()
        .iter()
        .map(|&x| x as u8)
        .eq(std::fs::read(matrix).unwrap()));
    let ja = std::fs::read_to_string(ja).unwrap();
    let en = std::fs::read_to_string(en).unwrap();
    let mut words = Vec::new();
    let mut lines = ja.lines().chain(en.lines()).peekable();
    let mut verified = 0;
    let mut chars = Vec::new();
    while let Some(line) = lines.peek() {
        let (surface, _) = line.split_once('\t').unwrap();
        words.push(surface);
        chars.clear();
        chars.extend(surface.chars());
        let mut group = Vec::new();
        while let Some(line) = lines.next_if(|s| s.split_once('\t').unwrap().0 == surface) {
            let mut fields = line.split('\t');
            let entry = Entry {
                surface: fields.next().unwrap().to_owned(),
                reading: fields.next().unwrap().to_owned(),
                accent: fields.next().unwrap().parse().unwrap(),
                join: fields.next().unwrap().parse().unwrap(),
                cost: fields.next().unwrap_or("0").parse().unwrap(),
                context: fields.next().unwrap_or("0").parse().unwrap(),
            };
            if !group.contains(&entry) {
                group.push(entry);
            }
        }
        let actual = d
            .matches(&chars, 0)
            .into_iter()
            .filter(|e| e.surface == surface)
            .collect::<Vec<_>>();
        assert_eq!(actual, group);
        verified += group.len();
    }
    assert_eq!((words.len(), verified), (350_000, expected));
    let start = Instant::now();
    let mut hits = 0;
    for text in &words {
        chars.clear();
        chars.extend(text.chars());
        hits += std::hint::black_box(d.matches(&chars, 0)).len();
    }
    eprintln!("{} B, loaded in {:?}, {} surfaces with {verified} readings verified, {hits} prefix candidates in {:?}",
              raw.len(), loaded, words.len(), start.elapsed());
}
