//! Character-indexed DAG construction. All offsets are Unicode scalars after NFKC.
use crate::{lexicon::Lexicon, vocabulary::Vocabulary, wfst, Arc, Entry};

const SMALL: &str = "ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ";
const LETTERS: [&str; 26] = [
    "エー",
    "ビー",
    "シー",
    "ディー",
    "イー",
    "エフ",
    "ジー",
    "エイチ",
    "アイ",
    "ジェー",
    "ケー",
    "エル",
    "エム",
    "エヌ",
    "オー",
    "ピー",
    "キュー",
    "アール",
    "エス",
    "ティー",
    "ユー",
    "ブイ",
    "ダブリュー",
    "エックス",
    "ワイ",
    "ゼット",
];

fn entry(surface: &[char], reading: String) -> Entry {
    entry_with_accent(surface, reading, 0)
}

fn entry_with_accent(surface: &[char], reading: String, accent: usize) -> Entry {
    Entry {
        surface: surface.iter().collect(),
        reading,
        accent,
        join: 0,
        cost: 0,
        context: 0,
    }
}

pub(crate) fn normalize_variant(c: char) -> char {
    match c {
        // CJK Extension B & non-decomposing CJK Compatibility Ideographs (JIS X 0213 / Joyo)
        '𠮷' => '吉',
        '𠮟' => '叱',
        '﨑' | '﨓' => '崎',
        '﨎' => '精',
        '﨏' => '宣',
        '﨔' => '欅',
        '𠀋' => '丈',
        '𡈽' => '土',
        '𣘺' => '橋',
        // Common Japanese Jinmeiyo / Kyujitai -> Shinjitai variants (non-destructive fallback)
        '凜' => '凛',
        '堯' => '尭',
        '槇' => '槙',
        '遙' => '遥',
        '瑤' => '瑶',
        '剝' => '剥',
        '塡' => '填',
        '頰' => '頬',
        '麵' => '麺',
        '噓' => '嘘',
        '俱' => '倶',
        '吞' => '呑',
        '繫' => '繋',
        '嚙' => '噛',
        '醬' => '醤',
        '蠟' => '蝋',
        '鷗' => '鴎',
        '禱' => '祷',
        '螢' => '蛍',
        '髙' => '高',
        '邊' | '邉' => '辺',
        '齋' => '斎',
        '齊' => '斉',
        '澤' => '沢',
        '濱' => '浜',
        '櫻' => '桜',
        '廣' => '広',
        '德' => '徳',
        '惠' => '恵',
        '榮' => '栄',
        '眞' => '真',
        '國' => '国',
        '學' => '学',
        '亞' => '亜',
        '萬' => '万',
        '圓' => '円',
        '關' => '関',
        '實' => '実',
        '寫' => '写',
        '寶' => '宝',
        '舊' => '旧',
        '條' => '条',
        '來' => '来',
        '會' => '会',
        '體' => '体',
        '黨' => '党',
        '灣' => '湾',
        '鐵' => '鉄',
        '鑛' => '鉱',
        '驛' => '駅',
        '鹽' => '塩',
        '麥' => '麦',
        '黑' => '黒',
        '齒' => '歯',
        '龜' => '亀',
        // Latin diacritics & romaji macrons (e.g. café, Pokémon, Tōkyō)
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'Ā' => 'A',
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' => 'a',
        'Ç' => 'C',
        'ç' => 'c',
        'È' | 'É' | 'Ê' | 'Ë' | 'Ē' => 'E',
        'è' | 'é' | 'ê' | 'ë' | 'ē' => 'e',
        'Ì' | 'Í' | 'Î' | 'Ï' | 'Ī' => 'I',
        'ì' | 'í' | 'î' | 'ï' | 'ī' => 'i',
        'Ñ' => 'N',
        'ñ' => 'n',
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' | 'Ō' => 'O',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' => 'o',
        'Ù' | 'Ú' | 'Û' | 'Ü' | 'Ū' => 'U',
        'ù' | 'ú' | 'û' | 'ü' | 'ū' => 'u',
        'Ý' | 'Ÿ' => 'Y',
        'ý' | 'ÿ' => 'y',
        _ => c,
    }
}

pub(crate) fn is_ignorable_symbol(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{200B}'..='\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2060}'..='\u{206F}'
                | '\u{20E3}'
                | '\u{2190}'..='\u{21FF}'
                | '\u{2300}'..='\u{23FF}'
                | '\u{2460}'..='\u{27BF}'
                | '\u{2900}'..='\u{2BFF}'
                | '\u{FE00}'..='\u{FE0F}'
                | '\u{FEFF}'
                | '\u{1F000}'..='\u{1FFFF}'
                | '\u{E0100}'..='\u{E01EF}'
        )
}

fn to_katakana(c: char) -> char {
    if ('ぁ'..='ゖ').contains(&c) {
        char::from_u32(c as u32 + 96).unwrap()
    } else {
        c
    }
}

fn voice_kana(c: char) -> char {
    match c {
        'カ' | 'キ' | 'ク' | 'ケ' | 'コ' | 'サ' | 'シ' | 'ス' | 'セ' | 'ソ' | 'タ' | 'チ'
        | 'ツ' | 'テ' | 'ト' => char::from_u32(c as u32 + 1).unwrap(),
        'ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ' => char::from_u32(c as u32 + 1).unwrap(),
        'ウ' => 'ヴ',
        _ => c,
    }
}

fn unvoice_kana(c: char) -> char {
    match c {
        'ガ' | 'ギ' | 'グ' | 'ゲ' | 'ゴ' | 'ザ' | 'ジ' | 'ズ' | 'ゼ' | 'ゾ' | 'ダ' | 'ヂ'
        | 'ヅ' | 'デ' | 'ド' => char::from_u32(c as u32 - 1).unwrap(),
        'バ' | 'ビ' | 'ブ' | 'ベ' | 'ボ' => char::from_u32(c as u32 - 1).unwrap(),
        'パ' | 'ピ' | 'プ' | 'ペ' | 'ポ' => char::from_u32(c as u32 - 2).unwrap(),
        'ヴ' => 'ウ',
        _ => c,
    }
}

pub(crate) fn kana(c: char) -> bool {
    matches!(c, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | 'ー')
}

fn fallback(c: char, lex: &Lexicon, v: &Vocabulary) -> String {
    let nc = normalize_variant(c);
    if let Some(k) = lex
        .base(c)
        .or_else(|| (nc != c).then(|| lex.base(nc)).flatten())
        .or_else(|| v.phonetics.get(&c).and_then(|p| lex.base(*p)))
        .or_else(|| {
            (nc != c)
                .then(|| v.phonetics.get(&nc).and_then(|p| lex.base(*p)))
                .flatten()
        })
    {
        k.to_owned()
    } else if nc.is_ascii_alphabetic() {
        LETTERS[(nc.to_ascii_lowercase() as u8 - b'a') as usize].to_owned()
    } else {
        String::new()
    }
}

// The shared syllable table contains no prefixes of other syllables.
fn romaji(word: &[char]) -> Option<String> {
    if !(5..=64).contains(&word.len())
        || !(word[1..].iter().all(char::is_ascii_lowercase)
            || word.iter().all(char::is_ascii_uppercase))
    {
        return None;
    }
    const SYLLABLES: &str = include_str!("../data/romaji.tsv");
    let lower: String = word.iter().map(char::to_ascii_lowercase).collect();
    let mut tail = lower.as_str();
    let mut kana = String::new();
    let (mut onsets, mut vowels) = (0, 0);
    while !tail.is_empty() {
        let c = tail.as_bytes()[0];
        let next = tail.as_bytes().get(1).copied().unwrap_or_default();
        let special =
            if (c == b'n' && !b"aiueoy".contains(&next)) || (c == b'm' && b"bmp".contains(&next)) {
                'ン'
            } else if (c == next && b"kstpch".contains(&c)) || tail.starts_with("tch") {
                'ッ'
            } else {
                let (key, part) = SYLLABLES
                    .lines()
                    .filter_map(|line| line.split_once('\t'))
                    .find(|(key, _)| tail.starts_with(key))?;
                kana.push_str(part);
                if key.len() == 1 {
                    vowels += 1;
                    if vowels > 2 {
                        return None;
                    }
                } else {
                    vowels = 0;
                    onsets += 1;
                }
                tail = &tail[key.len()..];
                continue;
            };
        if kana.is_empty() || kana.ends_with(['ン', 'ッ']) {
            return None;
        }
        kana.push(special);
        tail = &tail[1..];
    }
    (onsets >= 2).then_some(kana)
}

// Find a full cover with fewest parts, preferring longer left parts on ties.
// A change of case marks a required boundary, including the end of an acronym.
fn latin_parts(word: &[char], rows: &mut [Vec<Entry>], lex: &Lexicon) -> bool {
    let n = word.len();
    if !(5..=256).contains(&n) {
        return false;
    }
    let lower: Vec<_> = word.iter().map(char::to_ascii_lowercase).collect();
    let fold = lower != word;
    let caps = word.iter().all(char::is_ascii_uppercase);
    let mut limit = n;
    let mut lengths = vec![n + 1; n + 1];
    lengths[n] = 0;
    let mut choices = vec![Vec::new(); n];
    for i in (0..n).rev() {
        let boundary = i == 0
            || (word[i].is_ascii_uppercase()
                && (word[i - 1].is_ascii_lowercase()
                    || word.get(i + 1).is_some_and(char::is_ascii_lowercase)));
        let folded = if fold {
            lex.matches(&lower, i)
        } else {
            Vec::new()
        };
        let mut best = (n + 1, 0, false);
        for (is_folded, group) in [(false, &rows[i]), (true, &folded)] {
            for e in group {
                let size = e.surface.chars().count();
                let j = i + size;
                if j > limit || size < 2 || lengths[j] > n {
                    continue;
                }
                if size == 2
                    && !((boundary && j == limit)
                        || (caps && n >= 6 && (j == n || (i == 0 && lengths[j] == 1))))
                {
                    continue;
                }
                let rank = (lengths[j] + 1, n - size, is_folded);
                if rank < best {
                    best = rank;
                    choices[i].clear();
                }
                if rank == best {
                    let mut chosen = e.clone();
                    if is_folded {
                        chosen.surface = word[i..j].iter().collect();
                    }
                    choices[i].push(chosen);
                }
            }
        }
        lengths[i] = best.0;
        if boundary {
            limit = i;
        }
    }
    if lengths[0] > n {
        return false;
    }
    let mut i = 0;
    while i < n {
        rows[i] = std::mem::take(&mut choices[i]);
        i += rows[i][0].surface.len(); // ASCII
    }
    true
}

fn en_cv(onset: &str) -> [&'static str; 6] {
    match onset {
        "" => ["ア", "イ", "ウ", "エ", "オ", ""],
        "b" => ["バ", "ビ", "ブ", "ベ", "ボ", "ブ"],
        "c" => ["カ", "シ", "ク", "セ", "コ", "ク"],
        "ch" => ["チャ", "チ", "チュ", "チェ", "チョ", "チ"],
        "d" => ["ダ", "ディ", "ドゥ", "デ", "ド", "ド"],
        "f" => ["ファ", "フィ", "フ", "フェ", "フォ", "フ"],
        "g" => ["ガ", "ジ", "グ", "ゲ", "ゴ", "グ"],
        "h" => ["ハ", "ヒ", "フ", "ヘ", "ホ", ""],
        "j" => ["ジャ", "ジ", "ジュ", "ジェ", "ジョ", "ジ"],
        "k" => ["カ", "キ", "ク", "ケ", "コ", "ク"],
        "l" => ["ラ", "リ", "ル", "レ", "ロ", "ル"],
        "m" => ["マ", "ミ", "ム", "メ", "モ", "ム"],
        "n" => ["ナ", "ニ", "ヌ", "ネ", "ノ", "ン"],
        "p" => ["パ", "ピ", "プ", "ペ", "ポ", "プ"],
        "qu" => ["クァ", "クィ", "ク", "クェ", "クォ", "ク"],
        "r" => ["ラ", "リ", "ル", "レ", "ロ", "ル"],
        "s" => ["サ", "シ", "ス", "セ", "ソ", "ス"],
        "sh" => ["シャ", "シ", "シュ", "シェ", "ショ", "シュ"],
        "t" => ["タ", "ティ", "トゥ", "テ", "ト", "ト"],
        "th" => ["サ", "シ", "ス", "セ", "ソ", "ス"],
        "v" => ["バ", "ビ", "ブ", "ベ", "ボ", "ブ"],
        "w" => ["ワ", "ウィ", "ウ", "ウェ", "ウォ", "ウ"],
        "y" => ["ヤ", "イ", "ユ", "イェ", "ヨ", "イ"],
        "z" => ["ザ", "ジ", "ズ", "ゼ", "ゾ", "ズ"],
        _ => ["", "", "", "", "", ""],
    }
}

fn loanword_accent(reading: &str) -> usize {
    let mut units: Vec<String> = Vec::new();
    for ch in reading.chars() {
        let small = matches!(ch, 'ァ' | 'ィ' | 'ゥ' | 'ェ' | 'ォ' | 'ャ' | 'ュ' | 'ョ' | 'ヮ');
        if small {
            if let Some(prev) = units.last_mut() {
                if !matches!(prev.as_str(), "ン" | "ッ" | "ー") && prev.chars().count() == 1 {
                    prev.push(ch);
                    continue;
                }
            }
        }
        units.push(ch.to_string());
    }
    let n = units.len();
    if n < 2 {
        return 0;
    }
    let is_special = |u: &str| matches!(u, "ン" | "ッ" | "ー");
    let mut k = if n == 2 { 1 } else { n - 2 };
    while k > 1 && (is_special(&units[k - 1]) || matches!(units[k - 1].as_str(), "イ" | "ウ")) {
        k -= 1;
    }
    if is_special(&units[k - 1]) || k > 6 {
        return 0;
    }
    k
}

fn english_g2p(word: &[char]) -> Option<String> {
    let n = word.len();
    if !(4..=40).contains(&n) {
        return None;
    }
    let lower_ok = word.iter().all(char::is_ascii_lowercase);
    let title_ok =
        word[0].is_ascii_uppercase() && word[1..].iter().all(char::is_ascii_lowercase);
    if !lower_ok && !title_ok {
        return None;
    }
    let s: Vec<u8> = word.iter().map(|c| c.to_ascii_lowercase() as u8).collect();
    let is_v = |b: u8| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y');
    if !s.iter().any(|&b| is_v(b)) || !s.iter().any(|&b| !is_v(b)) {
        return None;
    }
    if s[0] == s[1] && !is_v(s[0]) {
        return None;
    }
    let mut con = 0usize;
    for (idx, &b) in s.iter().enumerate() {
        if idx >= 2 && s[idx] == s[idx - 1] && s[idx] == s[idx - 2] {
            return None;
        }
        if b == b'q' && (idx + 1 >= n || s[idx + 1] != b'u') {
            return None;
        }
        if is_v(b) {
            con = 0;
        } else {
            con += 1;
            if con >= 5 {
                return None;
            }
        }
    }

    const SUFFIXES: &[(&[u8], &str)] = &[
        (b"ization", "アイゼーション"),
        (b"ation", "エイション"),
        (b"ition", "イション"),
        (b"otion", "ーション"),
        (b"ution", "ューション"),
        (b"tion", "ション"),
        (b"sion", "ジョン"),
        (b"ture", "チャー"),
        (b"cious", "シャス"),
        (b"tious", "シャス"),
        (b"ment", "メント"),
        (b"ness", "ネス"),
        (b"less", "レス"),
        (b"able", "アブル"),
        (b"ible", "イブル"),
        (b"ology", "オロジー"),
        (b"graphy", "グラフィー"),
        (b"phone", "フォン"),
        (b"scope", "スコープ"),
        (b"ware", "ウェア"),
        (b"ize", "アイズ"),
        (b"ise", "アイズ"),
        (b"ism", "イズム"),
        (b"ist", "イスト"),
        (b"ity", "イティ"),
        (b"ive", "イブ"),
        (b"ous", "アス"),
        (b"ful", "フル"),
        (b"ing", "イング"),
        (b"ght", "イト"),
    ];

    let mut out = String::new();
    let mut i = 0usize;
    let ends_special = |buf: &str| buf.ends_with(['ー', 'ン', 'ッ']);

    while i < n {
        let rem = &s[i..];
        if i >= 2 {
            let mut matched = false;
            for &(suf, kana) in SUFFIXES {
                if rem == suf {
                    out.push_str(kana);
                    i += suf.len();
                    matched = true;
                    break;
                }
                if rem.len() == suf.len() + 1
                    && rem.starts_with(suf)
                    && rem[suf.len()] == b's'
                    && !suf.ends_with(b"s")
                {
                    out.push_str(kana);
                    out.push('ズ');
                    i += suf.len() + 1;
                    matched = true;
                    break;
                }
                if rem.len() == suf.len() + 1
                    && rem.starts_with(suf)
                    && rem[suf.len()] == b'd'
                    && suf.ends_with(b"e")
                {
                    out.push_str(kana);
                    out.push('ド');
                    i += suf.len() + 1;
                    matched = true;
                    break;
                }
            }
            if matched {
                continue;
            }
        }

        let mut onset: &str = "";
        if !is_v(s[i])
            || (s[i] == b'y' && i + 1 < n && matches!(s[i + 1], b'a' | b'e' | b'i' | b'o' | b'u'))
        {
            if rem.starts_with(b"tch") {
                out.push_str("ッチ");
                i += 3;
                continue;
            }
            if rem.starts_with(b"ck") {
                if !out.is_empty() && !ends_special(&out) {
                    out.push('ッ');
                }
                if i + 2 < n && is_v(s[i + 2]) {
                    onset = "k";
                    i += 2;
                } else {
                    out.push('ク');
                    i += 2;
                    continue;
                }
            } else if rem.starts_with(b"ng") {
                if i + 2 < n && matches!(s[i + 2], b'k' | b'g') {
                    out.push('ン');
                    i += 2;
                    continue;
                }
                if i + 2 < n && is_v(s[i + 2]) {
                    out.push('ン');
                    onset = "g";
                    i += 2;
                } else {
                    out.push_str("ング");
                    i += 2;
                    continue;
                }
            } else if rem.starts_with(b"ts") && (i + 2 == n || !is_v(s[i + 2])) {
                out.push('ツ');
                i += 2;
                continue;
            } else if rem.starts_with(b"gh") {
                if i == 0 {
                    onset = "g";
                    i += 2;
                } else {
                    i += 2;
                    continue;
                }
            } else if i == 0 && rem.starts_with(b"kn") {
                onset = "n";
                i += 2;
            } else if i == 0 && rem.starts_with(b"wr") {
                onset = "r";
                i += 2;
            } else if rem.starts_with(b"ph") {
                onset = "f";
                i += 2;
            } else if rem.starts_with(b"wh") {
                onset = "w";
                i += 2;
            } else if rem.starts_with(b"qu") {
                onset = "qu";
                i += 2;
            } else if rem.starts_with(b"ch") {
                onset = "ch";
                i += 2;
            } else if rem.starts_with(b"sh") {
                onset = "sh";
                i += 2;
            } else if rem.starts_with(b"th") {
                onset = "th";
                i += 2;
            } else if s[i] == b'x' {
                out.push_str("クス");
                i += 1;
                continue;
            } else {
                let ch = s[i];
                let step = if i + 1 < n && s[i + 1] == ch {
                    if matches!(ch, b'p' | b't' | b'k') && !out.is_empty() && !ends_special(&out) {
                        out.push('ッ');
                    }
                    2
                } else {
                    1
                };
                onset = match ch {
                    b'b' => "b",
                    b'c' => "c",
                    b'd' => "d",
                    b'f' => "f",
                    b'g' => "g",
                    b'h' => "h",
                    b'j' => "j",
                    b'k' => "k",
                    b'l' => "l",
                    b'm' => "m",
                    b'n' => "n",
                    b'p' => "p",
                    b'r' => "r",
                    b's' => "s",
                    b't' => "t",
                    b'v' => "v",
                    b'w' => "w",
                    b'y' => "y",
                    b'z' => "z",
                    _ => "",
                };
                i += step;
            }

            if i >= n || !is_v(s[i]) {
                if (onset == "n" && i < n && matches!(s[i], b'b' | b'm' | b'p'))
                    || (onset == "m" && i < n && matches!(s[i], b'b' | b'p'))
                {
                    out.push('ン');
                } else if onset == "r" && !out.is_empty() && !ends_special(&out) {
                    out.push('ー');
                } else if onset == "c" {
                    out.push('ク');
                } else {
                    out.push_str(en_cv(onset)[5]);
                }
                continue;
            }

            if i == n - 1 && s[i] == b'e' {
                match onset {
                    "c" => out.push('ス'),
                    "g" => out.push('ジ'),
                    "s" => out.push('ズ'),
                    _ => out.push_str(en_cv(onset)[5]),
                }
                i += 1;
                continue;
            }
        }

        let rem = &s[i..];
        let (vi, tail, step) = if rem.starts_with(b"ee") || rem.starts_with(b"ea") {
            (1, "ー", 2)
        } else if rem.starts_with(b"oo") {
            (2, "ー", 2)
        } else if rem.starts_with(b"ai") || rem.starts_with(b"ay") {
            (3, "イ", 2)
        } else if rem.starts_with(b"au") || rem.starts_with(b"aw") {
            (4, "ー", 2)
        } else if rem.starts_with(b"oi") || rem.starts_with(b"oy") {
            (4, "イ", 2)
        } else if rem.starts_with(b"ou") {
            (0, "ウ", 2)
        } else if rem.starts_with(b"ow") {
            if i + 2 == n { (4, "ー", 2) } else { (0, "ウ", 2) }
        } else if (rem.starts_with(b"ey") && i + 2 == n) || rem.starts_with(b"ie") {
            (1, "ー", 2)
        } else if (rem.starts_with(b"ar")
            || rem.starts_with(b"er")
            || rem.starts_with(b"ir")
            || rem.starts_with(b"ur"))
            && (i + 2 == n || !is_v(s[i + 2]))
        {
            (0, "ー", 2)
        } else if rem.starts_with(b"or") && (i + 2 == n || !is_v(s[i + 2])) {
            (4, "ー", 2)
        } else if rem.starts_with(b"al")
            && (i + 2 == n || (!is_v(s[i + 2]) && !(s[i + 2] == b'l' && i + 3 < n && is_v(s[i + 3]))))
        {
            (4, "ール", 2)
        } else {
            let magic_e = i + 2 == n - 1 && !is_v(s[i + 1]) && s[i + 2] == b'e';
            match s[i] {
                b'a' => if magic_e { (3, "イ", 1) } else { (0, "", 1) },
                b'e' => if magic_e { (1, "ー", 1) } else { (3, "", 1) },
                b'i' => if magic_e { (0, "イ", 1) } else { (1, "", 1) },
                b'o' => if magic_e { (4, "ー", 1) } else { (4, "", 1) },
                b'u' => {
                    let open_u = i + 2 < n && !is_v(s[i + 1]) && is_v(s[i + 2]);
                    if magic_e {
                        (2, "ー", 1)
                    } else if open_u {
                        (2, "", 1)
                    } else {
                        (0, "", 1)
                    }
                }
                b'y' => if i == n - 1 { (1, "ー", 1) } else { (1, "", 1) },
                _ => (0, "", 1),
            }
        };

        let row = if onset == "c" && matches!(s[i], b'e' | b'i' | b'y') {
            en_cv("s")
        } else if onset == "c" {
            en_cv("k")
        } else if onset == "g" && matches!(s[i], b'e' | b'i' | b'y') {
            en_cv("j")
        } else {
            en_cv(onset)
        };

        let before_len = out.len();
        out.push_str(row[vi]);
        out.push_str(tail);
        let chunk = &out[before_len..];
        let ends_sp = ends_special(chunk);
        i += step;

        if step == 1 && tail.is_empty() && i == n - 1 && matches!(s[i], b'p' | b't' | b'k') && !ends_sp {
            out.push('ッ');
        }
    }

    let mut res = String::with_capacity(out.len());
    let mut prev = '\0';
    for ch in out.chars() {
        if matches!(ch, 'ー' | 'ッ') && ch == prev {
            continue;
        }
        res.push(ch);
        prev = ch;
    }
    (!res.is_empty()).then_some(res)
}

fn latin_words(text: &[char], hits: &mut [Vec<Entry>], lex: &Lexicon) {
    let mut start = 0;
    while start < text.len() {
        if !text[start].is_ascii_alphabetic() {
            start += 1;
            continue;
        }
        let mut end = start;
        let mut patch = 0;
        while end < text.len() && text[end].is_ascii_alphabetic() {
            patch = hits[end]
                .iter()
                .filter(|e| lex.is_patched(&e.surface))
                .map(|e| e.surface.chars().count())
                .max()
                .unwrap_or(0);
            if patch != 0 {
                break;
            }
            end += 1;
        }
        if start == end {
            start += patch;
            continue;
        }
        let word = &text[start..end];
        // Match case-folded multi-word English phrases (e.g. "Thank you" -> "サンキュー")
        // without crossing explicit user patches.
        if patch == 0 && end < text.len() && text[end] == ' ' {
            let mut mend = end;
            while mend < text.len() && (text[mend].is_ascii_alphabetic() || text[mend] == ' ') {
                if hits[mend].iter().any(|e| lex.is_patched(&e.surface)) {
                    break;
                }
                mend += 1;
            }
            if mend > end + 1 {
                let span_lower: Vec<char> = text[start..mend]
                    .iter()
                    .map(char::to_ascii_lowercase)
                    .collect();
                let mut multi: Vec<Entry> = lex
                    .matches(&span_lower, 0)
                    .into_iter()
                    .filter(|e| {
                        let sz = e.surface.chars().count();
                        sz > word.len()
                            && e.surface.contains(' ')
                            && (start + sz == text.len()
                                || !text[start + sz].is_ascii_alphabetic())
                    })
                    .collect();
                if let Some(best_len) = multi.iter().map(|e| e.surface.chars().count()).max() {
                    multi.retain(|e| e.surface.chars().count() == best_len);
                    let surf: String = text[start..start + best_len].iter().collect();
                    for e in &mut multi {
                        e.surface = surf.clone();
                    }
                    hits[start] = multi;
                    start += best_len;
                    continue;
                }
            }
        }
        let mut group: Vec<_> = hits[start]
            .iter()
            .filter(|e| {
                let size = e.surface.chars().count();
                size == word.len() || (patch == 0 && size > word.len())
            })
            .cloned()
            .collect();
        if group.is_empty() && start > 0 && ('ァ'..='ー').contains(&text[start - 1]) {
            let roman = match word {
                ['I', 'I'] => 2,
                ['I', 'I', 'I'] => 3,
                ['I', 'V'] => 4,
                ['V', 'I'] => 6,
                ['V', 'I', 'I'] => 7,
                ['V', 'I', 'I', 'I'] => 8,
                ['I', 'X'] => 9,
                _ => 0,
            };
            if roman != 0 {
                group.push(entry(word, wfst::ENGLISH_NUMBERS[roman].into()));
            }
        }
        if group.is_empty() && word.iter().any(char::is_ascii_uppercase) {
            let lower: Vec<_> = word.iter().map(char::to_ascii_lowercase).collect();
            group = lex.matches(&lower, 0);
            group.retain(|e| e.surface.len() == word.len());
            for e in &mut group {
                e.surface = word.iter().collect();
            }
        }
        if !group.is_empty() {
            hits[start] = group;
        } else if !latin_parts(word, &mut hits[start..end], lex) {
            if let Some(reading) = romaji(word) {
                hits[start] = vec![entry(word, reading)];
            } else if let Some(reading) = english_g2p(word) {
                let acc = loanword_accent(&reading);
                hits[start] = vec![entry_with_accent(word, reading, acc)];
            } else {
                // A partial hit inside an unknown abbreviation is unreliable.
                for (i, row) in hits[start..end].iter_mut().enumerate() {
                    row.retain(|e| {
                        let size = e.surface.chars().count();
                        size == 1 || i + size > word.len()
                    });
                }
            }
        }
        start = end + patch;
    }
}

pub fn build(text: &[char], lex: &Lexicon, vocab: &Vocabulary) -> Vec<Vec<Arc>> {
    let n = text.len();
    let norm: Vec<char> = text.iter().map(|&c| normalize_variant(c)).collect();
    let has_variant = norm != text;
    let mut hits: Vec<_> = (0..n).map(|i| lex.matches(text, i)).collect();
    latin_words(text, &mut hits, lex);
    if has_variant {
        let mut norm_hits: Vec<_> = (0..n).map(|i| lex.matches(&norm, i)).collect();
        latin_words(&norm, &mut norm_hits, lex);
        for (i, extra) in norm_hits.into_iter().enumerate() {
            for mut e in extra {
                let len = e.surface.chars().count();
                let stop = i + len;
                if stop > n || text[i..stop] == norm[i..stop] {
                    continue;
                }
                if hits[i]
                    .iter()
                    .any(|h| h.surface.chars().count() == len && h.reading == e.reading)
                {
                    continue;
                }
                e.surface = text[i..stop].iter().collect();
                hits[i].push(e);
            }
        }
    }
    let mut patched = vec![false; n];
    let mut limit = n;
    for i in (0..n).rev() {
        let row = &mut hits[i];
        let longest = row
            .iter()
            .filter(|e| lex.is_patched(&e.surface))
            .map(|e| e.surface.chars().count())
            .max();
        if let Some(count) = longest {
            row.retain(|e| lex.is_patched(&e.surface) && e.surface.chars().count() == count);
            patched[i] = true;
            limit = i;
        } else if text[i].is_ascii_digit() {
            row.clear();
            limit = i;
        } else {
            row.retain(|e| {
                let end = i + e.surface.chars().count();
                end <= limit && (end == n || !SMALL.contains(text[end]))
            });
        }
    }
    let has_hit: Vec<_> = hits.iter().map(|row| !row.is_empty()).collect();
    let mut costs = vec![n + 1; n + 1];
    costs[0] = 0;
    let mut rows = vec![Vec::new(); n + 1];
    let mut missing = Vec::new();
    for (i, entries) in hits.into_iter().enumerate() {
        if costs[i] > n {
            continue;
        }
        let c = text[i];
        let (end, outputs) = wfst::transduce(text, i);
        let row = &mut rows[i];
        for e in entries {
            let stop = i + e.surface.chars().count();
            if wfst::is_kanji_number(c) && !patched[i] && stop < end {
                continue;
            }
            let score = if e.cost == 0 {
                -1.
            } else {
                -0.25 * f64::from(e.cost)
            };
            let (kind, score) = if patched[i] {
                ("patch", 0.)
            } else {
                ("dict", score)
            };
            row.push(Arc {
                start: i,
                end: stop,
                entry: e,
                kind,
                score,
            });
        }
        // Keep whole lexical forms while filling missing WFST date/counter
        // (or rare-entry kanji numeral) alternatives so surname/place collisions
        // such as 三本 (ミモト) or 四月一日 (ワタヌキ) do not hide canonical readings.
        let extra_wfst = if !patched[i] && !outputs.is_empty() && row.iter().any(|a| a.end == end)
        {
            let min_cost = row
                .iter()
                .filter(|a| a.end == end)
                .map(|a| if a.entry.cost == 0 { 4 } else { a.entry.cost })
                .min()
                .unwrap_or(4);
            let day_pair =
                outputs.len() == 2 && outputs[0].kind == "date" && outputs[1].kind == "counter";
            let counter_or_date = outputs
                .iter()
                .any(|r| r.kind == "counter" || r.kind == "date");
            let rare_unit_num = min_cost >= 10
                && text[i..end]
                    .iter()
                    .any(|&ch| matches!(ch, '十' | '百' | '千' | '万' | '億' | '兆'))
                && outputs.iter().all(|r| r.kind == "number");
            day_pair || (counter_or_date && min_cost >= 5) || rare_unit_num
        } else {
            false
        };
        if row.is_empty() || extra_wfst {
            for r in outputs {
                if extra_wfst
                    && row
                        .iter()
                        .any(|a| a.end == end && a.entry.reading == r.kana)
                {
                    continue;
                }
                row.push(Arc {
                    start: i,
                    end,
                    entry: entry_with_accent(&text[i..end], r.kana, r.accent),
                    kind: r.kind,
                    score: r.weight,
                });
            }
        }
        if row.is_empty() {
            if vocab.pause(c) || is_ignorable_symbol(c) {
                row.push(Arc {
                    start: i,
                    end: i + 1,
                    entry: entry(&text[i..=i], String::new()),
                    kind: "pause",
                    score: 0.,
                });
            } else if c == '々' {
                let prev = (0..i).rev().map(|j| text[j]).find(|&ch| ch != '々');
                let repeated = prev
                    .filter(|&ch| !vocab.pause(ch) && !is_ignorable_symbol(ch))
                    .map(|ch| fallback(ch, lex, vocab))
                    .filter(|s| !s.is_empty());
                if let Some(reading) = repeated {
                    row.push(Arc {
                        start: i,
                        end: i + 1,
                        entry: entry(&text[i..=i], reading),
                        kind: "kana",
                        score: -1.5,
                    });
                } else {
                    row.push(Arc {
                        start: i,
                        end: i + 1,
                        entry: entry(&text[i..=i], String::new()),
                        kind: "pause",
                        score: 0.,
                    });
                }
            } else if matches!(c, 'ゝ' | 'ゞ' | 'ヽ' | 'ヾ') {
                let prev = i.checked_sub(1).map(|j| to_katakana(text[j]));
                if let Some(ch) = prev.filter(|&ch| ('ァ'..='ヺ').contains(&ch)) {
                    let rep = if matches!(c, 'ゞ' | 'ヾ') {
                        voice_kana(ch)
                    } else {
                        unvoice_kana(ch)
                    };
                    row.push(Arc {
                        start: i,
                        end: i + 1,
                        entry: entry(&text[i..=i], rep.to_string()),
                        kind: "kana",
                        score: -1.25,
                    });
                } else {
                    row.push(Arc {
                        start: i,
                        end: i + 1,
                        entry: entry(&text[i..=i], String::new()),
                        kind: "pause",
                        score: 0.,
                    });
                }
            } else if kana(c) {
                let mut stop = i + 1;
                // All remaining lexical starts have already been filtered above.
                while stop < n && kana(text[stop]) && !patched[stop] {
                    if !SMALL.contains(text[stop]) && has_hit[stop] {
                        break;
                    }
                    stop += 1;
                }
                let reading = text[i..stop]
                    .iter()
                    .map(|&ch| {
                        if ('ぁ'..='ゖ').contains(&ch) {
                            char::from_u32(ch as u32 + 96).unwrap()
                        } else {
                            ch
                        }
                    })
                    .collect();
                row.push(Arc {
                    start: i,
                    end: stop,
                    entry: entry(&text[i..stop], reading),
                    kind: "kana",
                    score: -1.25,
                });
            } else {
                missing.push(i);
                row.push(Arc {
                    start: i,
                    end: i + 1,
                    entry: entry(&text[i..=i], String::new()),
                    kind: "oov",
                    score: -8.,
                });
            }
        }
        for a in row {
            costs[a.end] = costs[a.end].min(costs[i] + usize::from(a.kind == "oov"));
        }
    }
    if !missing.is_empty() {
        let mut live = vec![false; n + 1];
        live[n] = true;
        for i in (0..n).rev() {
            rows[i]
                .retain(|a| live[a.end] && costs[a.end] == costs[i] + usize::from(a.kind == "oov"));
            live[i] = !rows[i].is_empty();
        }
        for i in missing {
            if let Some(arc) = rows[i].first_mut() {
                arc.entry.reading = fallback(text[i], lex, vocab);
            }
        }
    }
    if !lex.connections().is_empty() {
        apply_connections(&mut rows, lex.connections());
    }
    rows
}

fn class(a: &Arc) -> usize {
    match (a.entry.context, a.kind) {
        (0, "pause") => 3,
        (0, "number") => 2,
        (0, _) => 1,
        (c, _) => c as usize,
    }
}

fn insert(states: &mut Vec<(usize, i64)>, key: usize, value: i64) {
    if let Some((_, old)) = states.iter_mut().find(|s| s.0 == key) {
        *old = (*old).min(value);
    } else {
        states.push((key, value));
    }
}

fn apply_connections(rows: &mut [Vec<Arc>], matrix: &[i8]) {
    let n = rows.len() - 1;
    let cost = |i: usize, j: usize| i64::from(matrix[i * 256 + j]) * 128;
    let mut states = vec![Vec::new(); n + 1];
    states[0].push((0, 0));
    let mut prefix = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        for a in row {
            let c = class(a);
            let best = states[i]
                .iter()
                .map(|&(prev, v)| v + cost(prev, c))
                .min()
                .unwrap()
                + 800 * i64::from(a.entry.cost);
            prefix.push(best);
            insert(&mut states[a.end], c, best);
        }
    }
    let optimum = states[n]
        .iter()
        .map(|&(c, v)| v + cost(c, 0))
        .min()
        .unwrap();
    for row in &mut states {
        row.clear();
    }
    states[n].push((0, 0));
    for (i, row) in rows.iter_mut().enumerate().rev() {
        for a in row.iter_mut().rev() {
            let c = class(a);
            let tail = states[a.end]
                .iter()
                .map(|&(next, v)| v + cost(c, next))
                .min()
                .unwrap();
            let gap = prefix.pop().unwrap() + tail - optimum;
            if gap > 0 && a.kind == "dict" {
                a.score -= 0.25 * (gap as f64 / 1000.).min(8.);
            }
            insert(&mut states[i], c, 800 * i64::from(a.entry.cost) + tail);
        }
    }
}

#[cfg(test)]
mod latin_tests {
    use super::*;

    fn bytes(hex: &str) -> Vec<u8> {
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    }

    fn dictionary() -> Lexicon {
        // Python encode(tests.test_latin.WORDS, {}).
        Lexicon::load(&bytes(concat!(
            "4c59583100001000aa000000d0f40e89300000000d000000130000000000000000000000616e6769",
            "6f686c7464656d707962636b7273757fab2a552b95aa5a51a9aa10000199c808b800010301010401",
            "03091003000400120e09020c01020b01090506010b0a010703060100040203000405020c01070507",
            "c0c0c0c0c0c1c2c0c0c0c0c0c0085c0284085c335c17dc278408400a5c08ac15d3405cd3104a5cd3",
            "4904a84a2649cb122448860b152acb27044904a8405c534904a8",
        )))
        .unwrap()
    }

    fn arcs(raw: &str, lex: &Lexicon, v: &Vocabulary) -> Vec<Arc> {
        build(&raw.chars().collect::<Vec<_>>(), lex, v)
            .into_iter()
            .flatten()
            .collect()
    }

    #[test]
    fn whole_and_patch_matches_have_priority() {
        let mut lex = dictionary();
        let v = Vocabulary::load().unwrap();
        assert_eq!(arcs("SunMoon", &lex, &v)[0].entry.reading, "カサナル");
        assert_eq!(arcs("Kappa", &lex, &v)[0].entry.reading, "リテラル");
        // Python encode([Entry("Moon", "ツキ")], patch=True).
        lex.patch(&bytes(concat!(
            "4c59583102001000210000006c1d5e0b05000000010000000300000000000000000000006f4d6e55",
            "001001000002c0248d"
        )))
        .unwrap();
        let result = arcs("MoonSunMoon", &lex, &v);
        assert_eq!(
            result
                .iter()
                .map(|a| (a.kind, a.entry.reading.as_str()))
                .collect::<Vec<_>>(),
            [("patch", "ツキ"), ("dict", "サン"), ("patch", "ツキ")]
        );
    }

    #[test]
    fn complete_cover_preserves_boundaries_and_dictionary_metadata() {
        let lex = dictionary();
        let v = Vocabulary::load().unwrap();
        for parts in [
            "green moonlight",
            "GREEN MOONLIGHT",
            "MOONDAY LIGHT",
            "Green Moon Light",
            "Moon Day Light",
            "AI GREEN",
            "Moon AI Moon Day",
        ] {
            let result = arcs(&parts.replace(' ', ""), &lex, &v);
            let words: Vec<_> = result.iter().map(|a| a.entry.surface.as_str()).collect();
            assert_eq!(words.join(" "), parts);
            assert!(result.iter().all(|a| a.kind == "dict"));
        }
        let result = arcs("のGreenMoon3本", &lex, &v);
        let spans: Vec<_> = result
            .iter()
            .map(|a| (a.start, a.end, a.entry.accent))
            .collect();
        assert_eq!(spans, [(0, 1, 0), (1, 6, 2), (6, 10, 1), (10, 12, 0)]);
        assert_eq!(result[3].entry.reading, "サンボン");
    }

    #[test]
    fn strict_romaji_and_abbreviations() {
        let lex = dictionary();
        let v = Vocabulary::load().unwrap();
        for (word, kana) in [
            ("Konnichiwa", "コンニチワ"),
            ("gakkou", "ガッコウ"),
            ("maccha", "マッチャ"),
            ("matcha", "マッチャ"),
            ("SHIMBUN", "シンブン"),
            ("shinkansen", "シンカンセン"),
            ("SUSHI", "スシ"),
            ("nyanko", "ニャンコ"),
            ("syasin", "シャシン"),
            ("shashin", "シャシン"),
        ] {
            let result = arcs(word, &lex, &v);
            assert_eq!(result.len(), 1, "{word}");
            assert_eq!(result[0].entry.reading, kana);
            assert_eq!(result[0].entry.surface, word);
        }
        for word in [
            "ABCX",
            "abcD",
            "JAL",
            "KATA",
            "qwerty",
            "KonnichiWa",
            "kiiiooku",
            "nnyanko",
            "gakkkou",
            "kkkkk",
            "aeiou",
            &"kama".repeat(17),
            &"greenday".repeat(33),
        ] {
            let result = arcs(word, &lex, &v);
            assert_eq!(result.len(), word.len(), "{word}");
            assert!(result.iter().all(|a| a.kind == "oov"), "{word}");
        }
        for (word, expected) in [
            ("monkey", "モンキー"),
            ("sunny", "サニー"),
            ("hallucinate", "ハルシネイト"),
            ("backprop", "バックプロップ"),
            ("dequantize", "デクァンタイズ"),
        ] {
            let result = arcs(word, &lex, &v);
            assert_eq!(result.len(), 1, "{word}");
            assert_eq!(result[0].entry.reading, expected, "{word}");
            assert_eq!(result[0].entry.surface, word, "{word}");
        }
    }

    #[test]
    fn emoji_symbols_iteration_and_variants_never_emit_fumei() {
        let lex = dictionary();
        let v = Vocabulary::load().unwrap();

        // Emoji and ZWJ sequences become silent pause tokens, never OOV "フメイ".
        for text in ["😀", "👨‍👩‍👧‍👦", "あ😀い", "あ\u{E0101}い"] {
            let result = arcs(text, &lex, &v);
            for a in &result {
                assert_ne!(a.entry.reading, "フメイ", "{text}");
            }
        }
        let smile = arcs("😀", &lex, &v);
        assert_eq!(smile.len(), 1);
        assert_eq!(smile[0].kind, "pause");
        assert!(smile[0].entry.reading.is_empty());

        // Bare iteration marks are skipped silently; kana repeaters repeat/voice preceding kana.
        for bare in ["々", "ゝ", "ゞ", "ヽ", "ヾ"] {
            let result = arcs(bare, &lex, &v);
            assert_eq!(result.len(), 1, "{bare}");
            assert_eq!(result[0].kind, "pause", "{bare}");
            assert!(result[0].entry.reading.is_empty(), "{bare}");
        }
        let kana_rep = arcs("すゞ", &lex, &v);
        assert_eq!(
            kana_rep
                .iter()
                .map(|a| a.entry.reading.as_str())
                .collect::<String>(),
            "スズ"
        );
        let unvoiced = arcs("こゝ", &lex, &v);
        assert_eq!(
            unvoiced
                .iter()
                .map(|a| a.entry.reading.as_str())
                .collect::<String>(),
            "ココ"
        );

        // Variant normalization maps JIS/Ext-B variants and Latin diacritics without losing spans.
        assert_eq!(normalize_variant('𠮷'), '吉');
        assert_eq!(normalize_variant('𠮟'), '叱');
        assert_eq!(normalize_variant('﨑'), '崎');
        assert_eq!(normalize_variant('凜'), '凛');
        assert_eq!(normalize_variant('é'), 'e');
        let diacritic = arcs("mönkey", &lex, &v);
        assert_eq!(diacritic.len(), 1);
        assert_eq!(diacritic[0].entry.reading, "モンキー");
        assert_eq!(diacritic[0].entry.surface, "mönkey");

        // Truly unknown non-Japanese scripts fall back to empty string, never "フメイ".
        let hangul = arcs("안녕", &lex, &v);
        assert!(hangul.iter().all(|a| a.entry.reading.is_empty()));
    }
}
