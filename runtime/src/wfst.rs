//! Deterministic transducer over NFKC character positions. Numeric fields are
//! atomic transitions. Only complete readings from the longest valid final
//! are returned, including both fraction and date when the spelling admits it.

use std::sync::OnceLock;

#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    pub kind: &'static str,
    pub kana: String,
    pub weight: f64,
    pub accent: usize,
}

// Numeric scans often emit one complete reading. Share allocation code in Wasm.
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn singleton(item: Reading) -> Vec<Reading> {
    vec![item]
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn reading(kind: &'static str, kana: impl Into<String>) -> Reading {
    Reading {
        kind,
        kana: kana.into(),
        weight: -1.0,
        accent: 0,
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn reading_with_accent(kind: &'static str, kana: impl Into<String>, accent: usize) -> Reading {
    Reading {
        kind,
        kana: kana.into(),
        weight: -1.0,
        accent,
    }
}

fn date_accent(full: &str, day_num: u64) -> usize {
    let units = crate::crf::moras(full);
    let n = units.len();
    if n == 0 {
        return 0;
    }
    if matches!(day_num, 1..=10 | 14 | 20 | 24) {
        return if !matches!(units[n - 1].as_str(), "ン" | "ッ" | "ー") {
            n
        } else {
            0
        };
    }
    let mut k = n.saturating_sub(2);
    while k > 1 && matches!(units[k - 1].as_str(), "ン" | "ッ" | "ー") {
        k -= 1;
    }
    if k >= 1 && k <= n && !matches!(units[k - 1].as_str(), "ン" | "ッ" | "ー") {
        k
    } else {
        0
    }
}

fn fraction_accent(prefix: &str, full: &str) -> usize {
    let units = crate::crf::moras(full);
    let k = crate::crf::mora_count(prefix) + 1;
    if k >= 1 && k <= units.len() && !matches!(units[k - 1].as_str(), "ン" | "ッ" | "ー") {
        k
    } else {
        0
    }
}

const DIGITS: [&str; 10] = [
    "ゼロ",
    "イチ",
    "ニ",
    "サン",
    "ヨン",
    "ゴ",
    "ロク",
    "ナナ",
    "ハチ",
    "キュウ",
];
const OBJECTS: [&str; 10] = [
    "ヒトツ",
    "フタツ",
    "ミッツ",
    "ヨッツ",
    "イツツ",
    "ムッツ",
    "ナナツ",
    "ヤッツ",
    "ココノツ",
    "トオ",
];
const SOKUON: &[&str] = &["イチ", "ハチ", "ジュウ"];
const GEMINATE: &[&str] = &[
    "イチ",
    "ロク",
    "ハチ",
    "ジュウ",
    "ヒャク",
    "ビャク",
    "ピャク",
    "オク",
];
type Suffix = (&'static str, &'static str);

// Store the suffix table in one UTF-8 string instead of a pair of Wasm
// pointers and lengths for every entry. Only the initial trie build parses it.
macro_rules! suffix_table {
    ($(($surface:literal, $kana:literal)),* $(,)?) => {
        concat!($($surface, ":", $kana, " ",)*)
    };
}

fn suffixes(mut table: &'static str) -> impl Iterator<Item = Suffix> {
    std::iter::from_fn(move || {
        let colon = table.as_bytes().iter().position(|&b| b == b':')?;
        let end = table.as_bytes().iter().position(|&b| b == b' ')?;
        let pair = (&table[..colon], &table[colon + 1..end]);
        table = &table[end + 1..];
        Some(pair)
    })
}

const COUNTERS: &str = suffix_table![
    ("本", "ホン"),
    ("匹", "ヒキ"),
    ("杯", "ハイ"),
    ("分", "フン"),
    ("泊", "ハク"),
    ("敗", "ハイ"),
    ("発", "ハツ"),
    ("冊", "サツ"),
    ("歳", "サイ"),
    ("個", "コ"),
    ("回", "カイ"),
    ("階", "カイ"),
    ("件", "ケン"),
    ("か月", "カゲツ"),
    ("か所", "カショ"),
    ("か国", "カコク"),
    ("カ月", "カゲツ"),
    ("カ所", "カショ"),
    ("カ国", "カコク"),
    ("ヶ月", "カゲツ"),
    ("ヶ所", "カショ"),
    ("ヶ国", "カコク"),
    ("ヵ月", "カゲツ"),
    ("ヵ所", "カショ"),
    ("ヵ国", "カコク"),
    ("ケ月", "カゲツ"),
    ("ケ所", "カショ"),
    ("ケ国", "カコク"),
    ("箇月", "カゲツ"),
    ("箇所", "カショ"),
    ("箇国", "カコク"),
    ("軒", "ケン"),
    ("曲", "キョク"),
    ("級", "キュウ"),
    ("項", "コウ"),
    ("校", "コウ"),
    ("脚", "キャク"),
    ("気圧", "キアツ"),
    ("人", "ニン"),
    ("人前", "ニンマエ"),
    ("人組", "グミ"),
    ("人掛け", "ガケ"),
    ("本塁打", "ホンルイダ"),
    ("組", "クミ"),
    ("口", "クチ"),
    ("品", "シナ"),
    ("塗り", "ヌリ"),
    ("年", "ネン"),
    ("時", "ジ"),
    ("時間", "ジカン"),
    ("秒", "ビョウ"),
    ("台", "ダイ"),
    ("枚", "マイ"),
    ("円", "エン"),
    ("番", "バン"),
    ("倍", "バイ"),
    ("度", "ド"),
    ("名", "メイ"),
    ("日", "ニチ"),
    ("日間", "カン"),
    ("日目", "メ"),
    ("日中", "ジュウ"),
    ("月", "ガツ"),
    ("つ", ""),
    ("丁目", "チョウメ"),
    ("週間", "シュウカン"),
    ("週", "シュウ"),
    ("周年", "シュウネン"),
    ("年生", "ネンセイ"),
    ("点", "テン"),
    ("章", "ショウ"),
    ("巻", "カン"),
    ("号", "ゴウ"),
    ("次", "ジ"),
    ("条", "ジョウ"),
    ("位", "イ"),
    ("才", "サイ"),
    ("周", "シュウ"),
    ("種", "シュ"),
    ("種類", "シュルイ"),
    ("勝", "ショウ"),
    ("戦", "セン"),
    ("社", "シャ"),
    ("世", "セイ"),
    ("世紀", "セイキ"),
    ("席", "セキ"),
    ("隻", "セキ"),
    ("通", "ツウ"),
    ("通り", "トオリ"),
    ("頭", "トウ"),
    ("着", "チャク"),
    ("食", "ショク"),
    ("体", "タイ"),
    ("試合", "シアイ"),
    ("話", "ワ"),
    ("割", "ワリ"),
    ("クラス", "クラス"),
    ("キロ", "キロ"),
    ("センチ", "センチ"),
    ("パーセント", "パーセント"),
    ("ページ", "ページ"),
];
const UNITS: &str = suffix_table![
    ("kg", "キログラム"),
    ("g", "グラム"),
    ("mg", "ミリグラム"),
    ("km", "キロメートル"),
    ("km2", "ヘイホウキロメートル"),
    ("km3", "リッポウキロメートル"),
    ("ha", "ヘクタール"),
    ("nm", "ナノメートル"),
    ("m", "メートル"),
    ("cm", "センチメートル"),
    ("mm", "ミリメートル"),
    ("m2", "ヘイホウメートル"),
    ("m3", "リッポウメートル"),
    ("L", "リットル"),
    ("l", "リットル"),
    ("mL", "ミリリットル"),
    ("ml", "ミリリットル"),
    ("Hz", "ヘルツ"),
    ("kHz", "キロヘルツ"),
    ("MHz", "メガヘルツ"),
    ("W", "ワット"),
    ("kW", "キロワット"),
    ("V", "ボルト"),
    ("°C", "ド"),
    ("°", "ド"),
    ("%", "パーセント"),
    ("GB", "ギガバイト"),
    ("MB", "メガバイト"),
    ("KB", "キロバイト"),
    ("万円", "マンエン"),
    ("億円", "オクエン"),
    ("兆円", "チョウエン"),
    ("km/h", "キロメートル"),
    ("m/s", "メートル"),
];
const CODES: &str = suffix_table![
    ("D", "ディー"),
    ("DCG", "ディーシージー"),
    ("WD", "ダブリューディー"),
    ("WAY", "ウェイ"),
];
pub(crate) const ENGLISH_NUMBERS: [&str; 10] = [
    "ゼロ",
    "ワン",
    "ツー",
    "スリー",
    "フォー",
    "ファイブ",
    "シックス",
    "セブン",
    "エイト",
    "ナイン",
];

fn symbol(c: char) -> Option<&'static str> {
    Some(match c {
        '+' => "プラス",
        '-' | '−' | '▲' | '△' => "マイナス",
        '±' => "プラスマイナス",
        '×' | '*' => "カケル",
        '÷' => "ワル",
        '=' => "イコール",
        '/' | '⁄' => "スラッシュ",
        '%' => "パーセント",
        '°' => "ド",
        '#' => "シャープ",
        '@' => "アットマーク",
        '&' => "アンド",
        '~' | '〜' => "カラ",
        '¥' => "エン",
        '$' => "ドル",
        '〒' => "ユウビンバンゴウ",
        '○' => "マル",
        '<' => "ショウナリ",
        '>' => "ダイナリ",
        'α' => "アルファ",
        'β' => "ベータ",
        'γ' => "ガンマ",
        'Δ' | 'δ' => "デルタ",
        'λ' => "ラムダ",
        'μ' => "ミュー",
        'π' => "パイ",
        'Σ' | 'σ' => "シグマ",
        'Ω' | 'ω' => "オメガ",
        _ => return None,
    })
}

fn kanji_digit(c: char) -> Option<char> {
    Some(match c {
        '零' | '〇' => '0',
        '一' => '1',
        '二' => '2',
        '三' => '3',
        '四' => '4',
        '五' => '5',
        '六' => '6',
        '七' => '7',
        '八' => '8',
        '九' => '9',
        _ => return None,
    })
}

pub fn is_kanji_number(c: char) -> bool {
    matches!(c, '十' | '百' | '千' | '万' | '億' | '兆') || kanji_digit(c).is_some()
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn numeric(c: char) -> bool {
    c.is_ascii_digit() || is_kanji_number(c)
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn ends(word: &str, options: &[&str]) -> bool {
    options.iter().any(|s| word.ends_with(s))
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn geminate(word: &mut String) {
    word.pop();
    word.push('ッ');
}

fn number(n: u64) -> String {
    if n == 0 {
        return DIGITS[0].into();
    }
    let mut out = String::new();
    for (scale, tail) in [
        (1_000_000_000_000, "チョウ"),
        (100_000_000, "オク"),
        (10_000, "マン"),
        (1, ""),
    ] {
        let mut group = n / scale % 10_000;
        if group == 0 {
            continue;
        }
        for (place, suffix) in [(1000, "セン"), (100, "ヒャク"), (10, "ジュウ")] {
            let digit = group / place;
            group %= place;
            match (place, digit) {
                (_, 0) => (),
                (1000, 1) if scale > 1 || !out.is_empty() => out.push_str("イッセン"),
                (1000, 3) => out.push_str("サンゼン"),
                (1000, 8) => out.push_str("ハッセン"),
                (100, 3) => out.push_str("サンビャク"),
                (100, 6) => out.push_str("ロッピャク"),
                (100, 8) => out.push_str("ハッピャク"),
                _ => {
                    if digit > 1 {
                        out.push_str(DIGITS[digit as usize]);
                    }
                    out.push_str(suffix);
                }
            }
        }
        if group > 0 {
            out.push_str(DIGITS[group as usize]);
        }
        if tail == "チョウ" && ends(&out, SOKUON) {
            geminate(&mut out);
        }
        out.push_str(tail);
    }
    out
}

fn digits(raw: &str) -> String {
    raw.bytes().map(|b| DIGITS[usize::from(b - b'0')]).collect()
}

fn serial_digits(raw: &[char], long: bool) -> String {
    debug_assert!(raw.iter().all(char::is_ascii_digit));
    let mut out = String::new();
    for &c in raw {
        out.push_str(DIGITS[(c as u8 - b'0') as usize]);
        if long && matches!(c, '2' | '5') {
            out.push('ー');
        }
    }
    out
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn pause(start: usize) -> (usize, Vec<Reading>) {
    (
        start + 1,
        singleton(Reading {
            kind: "pause",
            kana: String::new(),
            weight: 0.,
            accent: 0,
        }),
    )
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn dash(c: char) -> bool {
    matches!(c, '-' | '−' | 'ー' | '‐' | '―')
}

// Keep phone groups separate for phrase boundaries and the short reading slots.
fn phone_part(text: &[char], start: usize) -> Option<(usize, Vec<Reading>)> {
    let mut first = start;
    while first > 0
        && (text[first - 1].is_ascii_digit()
            || (first > 1 && dash(text[first - 1]) && text[first - 2].is_ascii_digit()))
    {
        first -= 1;
        if start - first >= 13 {
            return None;
        }
    }
    let mut lengths = [0; 3];
    let mut group = 0;
    let mut delimiter = None;
    for &c in &text[first..] {
        if c.is_ascii_digit() {
            lengths[group] += 1;
            if lengths[group] > 5 {
                return None;
            }
        } else if dash(c) {
            if group == 2 || delimiter.is_some_and(|sep| sep != c) {
                return None;
            }
            delimiter = Some(c);
            group += 1;
        } else {
            break;
        }
    }
    let sep = delimiter?;
    let cue = &text[first.saturating_sub(8)..first];
    let valid = match lengths {
        // Local numbers and postcodes need a cue to disambiguate subtraction.
        [3 | 4, 4, 0] if group == 1 => (0..cue.len()).any(|i| {
            matches!(
                &cue[i..],
                ['〒', ..]
                    | ['電', '話', ..]
                    | ['番', '号', ..]
                    | ['局', '番', ..]
                    | ['T', 'E', 'L', ..]
                    | ['t', 'e', 'l', ..]
            )
        }),
        [2..=5, 1..=4, 3..=4] => {
            text[first] == '0' && matches!(lengths.iter().sum::<usize>(), 10 | 11)
        }
        _ => false,
    };
    if !valid {
        return None;
    }
    if text[start] == sep {
        return Some(pause(start));
    }
    let mut end = start;
    while text.get(end).is_some_and(char::is_ascii_digit) {
        end += 1;
    }
    Some((
        end,
        singleton(reading(
            "number",
            serial_digits(&text[start..end], sep == 'ー'),
        )),
    ))
}

fn replace_last(n: u64, four: &str, short_seven_nine: bool) -> String {
    let last = n % 10;
    let suffix = match last {
        4 => four,
        7 if short_seven_nine => "シチ",
        9 if short_seven_nine => "ク",
        _ => return number(n),
    };
    if n == last {
        suffix.into()
    } else {
        number(n - last) + suffix
    }
}

fn day(n: u64) -> String {
    match n {
        1 => "ツイタチ",
        2 => "フツカ",
        3 => "ミッカ",
        4 => "ヨッカ",
        5 => "イツカ",
        6 => "ムイカ",
        7 => "ナノカ",
        8 => "ヨウカ",
        9 => "ココノカ",
        10 => "トオカ",
        14 => "ジュウヨッカ",
        20 => "ハツカ",
        24 => "ニジュウヨッカ",
        _ => return replace_last(n, "ヨン", true) + "ニチ",
    }
    .into()
}

fn month(n: u64) -> String {
    replace_last(n, "シ", true) + "ガツ"
}

fn count(n: u64, (suffix, ending): Suffix) -> String {
    match suffix {
        "人" if n == 1 => return "ヒトリ".into(),
        "人" if n == 2 => return "フタリ".into(),
        "人" | "年" | "年生" | "人前" => return replace_last(n, "ヨ", false) + ending,
        "人組" | "人掛け" => return count(n, ("人", "ニン")) + ending,
        "組" | "口" | "塗り" | "品" | "通り" => {
            return match n {
                1 => String::from("ヒト") + ending,
                2 => String::from("フタ") + ending,
                _ if suffix == "塗り" => String::new(),
                _ => number(n) + ending,
            }
        }
        "日間" | "日中" | "日目" => {
            if suffix == "日中" && n != 1 {
                return String::new();
            }
            let stem = if (2..=31).contains(&n) && n != 20 {
                day(n)
            } else {
                number(n) + "ニチ"
            };
            return stem + ending;
        }
        "時" | "時間" => {
            let hour = if n == 0 {
                "レイ".into()
            } else {
                replace_last(n, "ヨ", true)
            };
            return hour + ending;
        }
        "つ" => {
            return if (1..=10).contains(&n) {
                OBJECTS[(n - 1) as usize].into()
            } else {
                String::new()
            }
        }
        "歳" | "才" if n == 20 => return "ハタチ".into(),
        _ => (),
    }
    let mut word = if n == 0 && matches!(suffix, "分" | "秒") {
        "レイ".into()
    } else {
        number(n)
    };
    let h_row = match suffix {
        "本" => Some(("ポン", "ボン")),
        "匹" => Some(("ピキ", "ビキ")),
        "杯" => Some(("パイ", "バイ")),
        "分" => Some(("プン", "プン")),
        "泊" => Some(("パク", "パク")),
        "敗" => Some(("パイ", "パイ")),
        "発" => Some(("パツ", "パツ")),
        _ => None,
    };
    if let Some((semi, voiced)) = h_row {
        if ends(&word, GEMINATE) {
            geminate(&mut word);
            return word + semi;
        }
        if ends(&word, &["サン", "セン", "ゼン", "マン"]) || (suffix == "分" && n % 10 == 4)
        {
            return word + voiced;
        }
        return word + ending;
    }
    let ending = if suffix == "階" && n % 10 == 3 {
        "ガイ"
    } else {
        ending
    };
    // Metric prefixes, loanwords and native counts have narrower alternations.
    let contract = match suffix {
        "キロ" => ends(&word, &["ロク", "ジュウ", "ャク"]),
        "クラス" | "パーセント" => word.ends_with("ジュウ"),
        _ if ending.starts_with(['カ', 'キ', 'ク', 'ケ', 'コ']) => ends(&word, GEMINATE),
        _ => {
            ending.starts_with(['サ', 'シ', 'ス', 'セ', 'ソ', 'タ', 'チ', 'ツ', 'テ', 'ト'])
                && ends(&word, SOKUON)
        }
    };
    if contract {
        geminate(&mut word);
    }
    word + ending
}

struct Field {
    raw: String,
    value: u64,
}

fn calendar(fields: &[Field]) -> Option<String> {
    let (year, m, d) = match fields {
        [m, d] => (None, m, d),
        [y, m, d] if y.raw.len() <= 4 && y.value != 0 => (Some(y.value), m, d),
        _ => return None,
    };
    if m.raw.len() > 2 || d.raw.len() > 2 || d.value == 0 {
        return None;
    }
    let y = year.unwrap_or(2000);
    let leap = y.is_multiple_of(4) && (!y.is_multiple_of(100) || y.is_multiple_of(400));
    let days = match m.value {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return None,
    };
    if d.value > days {
        return None;
    }
    let prefix = year.map(|n| count(n, ("年", "ネン"))).unwrap_or_default();
    Some(prefix + &month(m.value) + &day(d.value))
}

fn clock(fields: &[Field], colon: bool) -> Option<String> {
    if fields.iter().any(|f| f.raw.len() > 2)
        || (colon && fields[1..].iter().any(|f| f.raw.len() != 2))
    {
        return None;
    }
    let h = fields[0].value;
    let m = fields[1].value;
    let s = fields.get(2).map(|f| f.value);
    if h > 24 || m > 59 || s.unwrap_or(0) > 59 || (h == 24 && (m != 0 || s.unwrap_or(0) != 0)) {
        return None;
    }
    let mut out = count(h, ("時", "ジ"));
    if m != 0 || s.is_some() || !colon {
        out += &count(m, ("分", "フン"));
    }
    if let Some(s) = s {
        out += &count(s, ("秒", "ビョウ"));
    }
    Some(out)
}

fn cardinal(fields: &[Field], unit: Option<Suffix>) -> String {
    let first = &fields[0];
    let (suffix, tail) = unit.unwrap_or(("", ""));
    let mut word = number(first.value);
    if let Some(decimals) = fields.get(1) {
        if first.value == 0 {
            word = "レイ".into();
        } else if ends(&word, SOKUON) {
            geminate(&mut word);
        }
        word += "テン";
        word += &digits(&decimals.raw);
    } else if unit.is_none() && first.raw.len() > 1 && first.raw.starts_with('0') {
        word = digits(&first.raw);
    } else if (matches!(suffix, "kg" | "km" | "km/h" | "kW" | "kHz")
        && ends(&word, &["ロク", "ジュウ", "ャク"]))
        || (suffix == "cm" && ends(&word, SOKUON))
        || (suffix == "%" && word.ends_with("ジュウ"))
    {
        geminate(&mut word);
    }
    match suffix {
        "km/h" => word.insert_str(0, "ジソク"),
        "m/s" => word.insert_str(0, "ビョウソク"),
        _ => (),
    }
    word + tail
}

#[derive(Clone, Copy)]
enum Final {
    Number,
    Unit(Suffix),
    Code(Suffix),
    Counter(Suffix),
    Fraction(&'static str),
    Measured(Suffix, bool),
    Date { slash_or_dash: bool },
    YearMonth,
    Time { colon: bool },
    HalfHour,
}

impl Final {
    fn emit(self, fields: &[Field]) -> Vec<Reading> {
        use Final::*;
        let n = fields[0].value;
        let result = match self {
            Number => reading("number", cardinal(fields, None)),
            Unit(suffix) => reading("unit", cardinal(fields, Some(suffix))),
            Code((_, tail)) if fields[0].raw.len() == 1 && n != 0 => {
                reading("unit", String::from(ENGLISH_NUMBERS[n as usize]) + tail)
            }
            Code(_) => return vec![],
            Fraction(sep) => {
                let m = fields[1].value;
                let (top, bottom) = if sep == "分の" { (m, n) } else { (n, m) };
                if bottom == 0 {
                    return vec![];
                }
                let prefix = number(bottom) + "ブンノ";
                let full = prefix.clone() + &number(top);
                let acc = fraction_accent(&prefix, &full);
                let mut out = singleton(reading_with_accent("fraction", full, acc));
                if sep == "/" {
                    if let Some(date) = calendar(fields) {
                        let d_acc = date_accent(&date, fields.last().unwrap().value);
                        out.push(reading_with_accent("date", date, d_acc));
                    }
                }
                return out;
            }
            Measured(suffix, is_unit) => {
                let denominator = fields[1].value;
                if denominator == 0 {
                    return vec![];
                }
                let value = if is_unit {
                    cardinal(&fields[..1], Some(suffix))
                } else {
                    count(n, suffix)
                };
                let prefix = number(denominator) + "ブンノ";
                let full = prefix.clone() + &value;
                let acc = fraction_accent(&prefix, &full);
                reading_with_accent("fraction", full, acc)
            }
            Date { slash_or_dash } => {
                if slash_or_dash && fields[0].raw.len() != 4 {
                    return vec![];
                }
                let Some(out) = calendar(fields) else {
                    return vec![];
                };
                let d = fields.last().unwrap().value;
                let d_acc = date_accent(&out, d);
                if matches!(d, 17 | 27) {
                    let mut alt = out.clone();
                    alt.truncate(alt.len() - "シチニチ".len());
                    alt += "ナナニチ";
                    let alt_acc = date_accent(&alt, d);
                    return vec![
                        reading_with_accent("date", out, d_acc),
                        reading_with_accent("date", alt, alt_acc),
                    ];
                }
                reading_with_accent("date", out, d_acc)
            }
            YearMonth => {
                let m = fields[1].value;
                if !(1..=9999).contains(&n) || !(1..=12).contains(&m) {
                    return vec![];
                }
                reading("date", count(n, ("年", "ネン")) + &month(m))
            }
            Time { colon } => {
                let Some(out) = clock(fields, colon) else {
                    return vec![];
                };
                reading("time", out)
            }
            HalfHour if n < 24 => reading("time", count(n, ("時", "ジ")) + "ハン"),
            HalfHour => return vec![],
            Counter(("日", s)) if (1..=31).contains(&n) => {
                let day_kana = day(n);
                let d_acc = date_accent(&day_kana, n);
                let mut out = singleton(reading_with_accent("date", day_kana, d_acc));
                if matches!(n, 1 | 20) {
                    out.push(reading("counter", count(n, ("日", s))));
                }
                return out;
            }
            Counter(("月", _)) if (1..=12).contains(&n) => reading("date", month(n)),
            Counter(("月", _)) => return vec![],
            Counter(("時", _)) if n > 24 => return vec![],
            Counter(suffix) => reading("counter", count(n, suffix)),
        };
        if result.kana.is_empty() {
            vec![]
        } else {
            singleton(result)
        }
    }
}

#[derive(Default)]
struct State {
    edges: Vec<(char, usize)>,
    output: Option<Final>,
}

impl State {
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn next(&self, c: char) -> Option<usize> {
        self.edges.iter().find(|e| e.0 == c).map(|e| e.1)
    }
}

// A literal NUL in the input can never match this field transition.
const FIELD: char = '\0';
fn machine() -> &'static [State] {
    static TABLE: OnceLock<Vec<State>> = OnceLock::new();
    TABLE.get_or_init(|| {
        use Final::*;
        let mut states = vec![State::default()];
        let mut add = |pattern: &str, suffix: &str, output: Final| {
            let mut state = 0;
            for c in pattern.chars().chain(suffix.chars()) {
                state = match states[state].next(c) {
                    Some(id) => id,
                    None => {
                        let id = states.len();
                        states[state].edges.push((c, id));
                        states.push(State::default());
                        id
                    }
                };
            }
            debug_assert!(states[state].output.is_none());
            states[state].output = Some(output);
        };
        add("\0", "", Number);
        add("\0.\0", "", Number);
        add("\0/\0", "", Fraction("/"));
        add("\0⁄\0", "", Fraction("⁄"));
        add("\0分の\0", "", Fraction("分の"));
        for pattern in ["\0/\0/\0", "\0-\0-\0"] {
            add(
                pattern,
                "",
                Date {
                    slash_or_dash: true,
                },
            );
        }
        add(
            "\0月\0日",
            "",
            Date {
                slash_or_dash: false,
            },
        );
        add("\0年\0月", "", YearMonth);
        add(
            "\0年\0月\0日",
            "",
            Date {
                slash_or_dash: false,
            },
        );
        for pattern in ["\0:\0", "\0:\0:\0"] {
            add(pattern, "", Time { colon: true });
        }
        for pattern in ["\0時\0分", "\0時\0分\0秒"] {
            add(pattern, "", Time { colon: false });
        }
        add("\0時半", "", HalfHour);
        for s in suffixes(COUNTERS) {
            add("\0", s.0, Counter(s));
            if matches!(s.0, "個" | "本" | "杯") {
                add("\0/\0", s.0, Measured(s, false));
            }
        }
        for s in suffixes(CODES) {
            add("\0", s.0, Code(s));
        }
        for s in suffixes(UNITS) {
            add("\0", s.0, Unit(s));
            add("\0.\0", s.0, Unit(s));
            add("\0/\0", s.0, Measured(s, true));
        }
        states
    })
}

/// Accept positional digits (二〇二六), Japanese place notation and mixtures
/// such as 2万3000. Invalid descending groups never become an integer.
fn kanji_number(raw: &[char]) -> Option<String> {
    let mapped: String = raw.iter().map(|&c| kanji_digit(c).unwrap_or(c)).collect();
    if mapped.is_ascii() {
        return Some(mapped);
    }
    let (mut value, mut group) = (0_u64, 0);
    let (mut place, mut scale) = (10_000, 10_000_000_000_000_000_u64);
    let mut pending = 0_u64;
    let mut len = 0;
    for c in mapped.chars() {
        if let Some(d) = c.to_digit(10) {
            pending = pending.checked_mul(10)?.checked_add(u64::from(d))?;
            len += 1;
            continue;
        }
        let unit = match c {
            '十' => 10,
            '百' => 100,
            '千' => 1000,
            '万' => 10_000,
            '億' => 100_000_000,
            '兆' => 1_000_000_000_000,
            _ => return None,
        };
        if unit < 10_000 {
            if unit >= place || len > 1 || (len == 1 && pending == 0) {
                return None;
            }
            place = unit;
            group += pending.max(1) * place;
        } else {
            if unit >= scale || pending >= place || group + pending == 0 {
                return None;
            }
            scale = unit;
            value += (group + pending) * scale;
            group = 0;
            place = 10_000;
        }
        pending = 0;
        len = 0;
    }
    (pending < place).then(|| (value + group + pending).to_string())
}

fn field(text: &[char], start: usize, grouped: bool) -> Option<(usize, String)> {
    let mut end = start;
    while text.get(end).is_some_and(char::is_ascii_digit) {
        end += 1;
    }
    if (grouped || end == start) && text.get(end).is_some_and(|&c| is_kanji_number(c)) {
        let mut stop = end;
        let limit = text.len().min(start.saturating_add(32));
        while stop < limit && numeric(text[stop]) {
            stop += 1;
        }
        if stop > end {
            if let Some(digits) = kanji_number(&text[start..stop]) {
                return Some((stop, digits));
            }
            if start == end {
                return None;
            }
        }
    }
    if grouped && end - start <= 3 {
        while text.get(end) == Some(&',') {
            let Some(block) = text.get(end + 1..end + 4) else {
                break;
            };
            if !block.iter().all(char::is_ascii_digit)
                || text.get(end + 4).is_some_and(char::is_ascii_digit)
            {
                break;
            }
            end += 4;
        }
    }
    Some((
        end,
        text[start..end].iter().filter(|&&c| c != ',').collect(),
    ))
}

fn scan(text: &[char], start: usize) -> (usize, Vec<Reading>) {
    let states = machine();
    let mut cursor = start;
    let mut state = 0;
    let mut fields = Vec::with_capacity(3);
    let mut best = (start, Vec::new());
    while let Some(&c) = text.get(cursor) {
        if c == FIELD {
            break;
        }
        let input = numeric(c) && states[state].next(FIELD).is_some();
        let Some(next) = states[state].next(if input { FIELD } else { c }) else {
            break;
        };
        state = next;
        if input {
            let Some((stop, raw)) = field(text, cursor, fields.is_empty()) else {
                break;
            };
            cursor = stop;
            if raw.len() > 16 {
                return if fields.is_empty() {
                    (cursor, singleton(reading("number", digits(&raw))))
                } else {
                    best
                };
            }
            let Ok(value) = raw.parse::<u64>() else {
                break;
            };
            fields.push(Field { raw, value });
        } else {
            cursor += 1;
        }
        if let Some(output) = states[state].output {
            if matches!(
                output,
                Final::Unit(_) | Final::Measured(_, _) | Final::Code(_)
            ) && text.get(cursor).is_some_and(char::is_ascii_alphabetic)
            {
                continue;
            }
            let previous = start.checked_sub(1).map(|i| text[i]);
            let next = text.get(cursor).copied();
            let prefix = &text[..start];
            let readings = match (output, previous, next) {
                // Never take the first part of an unrelated noun as a counter.
                (Final::Counter(("年生", _)), _, Some('ま' | 'れ'))
                | (Final::Counter(("世", _)), _, Some('代' | '帯' | '界'))
                | (Final::Counter(("時", _)), _, Some('代'))
                | (Final::Counter(("分", _)), _, Some('野' | '類' | '割'))
                | (Final::Counter(("日", _)), _, Some('曜'))
                | (Final::Counter(("発", _)), _, Some('表' | '売')) => continue,
                (Final::Counter(("分", _)), Some('勝' | '敗'), _) => {
                    singleton(reading("counter", number(fields[0].value) + "ワケ"))
                }
                (Final::Counter(("組", _)), Some('年'), _) => {
                    singleton(reading("counter", number(fields[0].value) + "クミ"))
                }
                (Final::Counter(("番", _)), _, _)
                    if fields[0].raw == "110" && next != Some('目') =>
                {
                    singleton(reading("counter", "ヒャクトオバン"))
                }
                (Final::Number, _, _)
                    if (3..=6).contains(&(cursor - start))
                        && text[start..cursor].iter().all(char::is_ascii_digit)
                        && (matches!(
                            prefix,
                            [.., '局', '番']
                                | [.., '内', '線']
                                | [.., '番', '号']
                                | [.., '請', '求', '書']
                                | [.., '図', '録']
                                | [.., 'コ', 'ー', 'ド']
                                | [.., '型', '番']
                        ) || text[cursor..].starts_with(&['編', '成'])) =>
                {
                    let long = matches!(prefix, [.., '局', '番'] | [.., '内', '線']);
                    singleton(reading("number", serial_digits(&text[start..cursor], long)))
                }
                (Final::Counter(("号", _)), _, Some('室'))
                    if (4..=5).contains(&(cursor - start))
                        && text[start..cursor - 1].iter().all(char::is_ascii_digit) =>
                {
                    let mut choices = singleton(reading(
                        "counter",
                        serial_digits(&text[start..cursor - 1], false) + "ゴウ",
                    ));
                    if text[start] != '0' {
                        choices.extend(output.emit(&fields));
                    }
                    choices
                }
                (Final::Number, _, _)
                    if cursor == start + 1
                        && matches!(text[start], '1'..='9')
                        && start >= 2
                        && text[start - 2..start].iter().all(char::is_ascii_alphabetic) =>
                {
                    singleton(reading("number", ENGLISH_NUMBERS[fields[0].value as usize]))
                }
                _ => output.emit(&fields),
            };
            if !readings.is_empty() {
                best = (cursor, readings);
            }
        }
    }
    // In 何百回 and 何千人, 何 voices the following numeral.
    if start > 0 && text[start - 1] == '何' && matches!(text[start], '百' | '千') {
        let (initial, voiced) = if text[start] == '百' {
            ("ヒ", "ビ")
        } else {
            ("セ", "ゼ")
        };
        for r in &mut best.1 {
            if r.kana.starts_with(initial) {
                r.kana.replace_range(..initial.len(), voiced);
            }
        }
    }
    best
}

fn separator(text: &[char], start: usize) -> bool {
    use crate::lattice::kana;
    let left = start.checked_sub(1).map(|i| text[i]).unwrap_or_default();
    let right = text.get(start + 1).copied().unwrap_or_default();
    let japanese = |c| kana(c) || ('㐀'..='鿿').contains(&c);
    match text[start] {
        '●' | '■' | '□' | '◆' | '◇' | '★' | '☆' | '◎' | '▼' | '▽' | '▶' | '▷' | '•' | '♪' => {
            true
        }
        '▲' | '△' => !right.is_ascii_digit(),
        '<' => (japanese(right) && !numeric(right)) || right == '<',
        '>' => {
            (japanese(left) && !numeric(left))
                || left == '>'
                || right == '>'
                || (start == 0 && (right == ' ' || japanese(right)))
        }
        // 二、三人, but keep カラ for bare ranges and time spans.
        '~' | '〜' => {
            (matches!(left, '2'..='8')
                && (start < 2 || !text[start - 2].is_ascii_digit())
                && right as u32 == left as u32 + 1
                && text
                    .get(start + 2)
                    .is_some_and(|&c| "cmkg人社店回箱個匹件冊台本枚種曲カキクヶ箇".contains(c)))
                || (japanese(right) && (start == 0 || "「『(".contains(left)))
                || (japanese(left)
                    && !"秒分時日月年円".contains(left)
                    && (start + 1 == text.len() || "。!?、,」』)~〜".contains(right)))
        }
        '/' if start >= 2
            && text[start - 2..start].iter().all(char::is_ascii_alphabetic)
            && right.is_ascii_alphabetic() =>
        {
            true
        }
        '&' | '/' => japanese(left) && japanese(right),
        '=' | '-' | '−' => {
            // A lifespan or term of office uses a pause between dates.
            // Do not rewrite an explicit wave dash or an arithmetic equation.
            if text[start] != '=' && start > 0 {
                let before = if left == ' ' && start >= 2 {
                    text[start - 2]
                } else {
                    left
                };
                if matches!(before, '年' | '日') {
                    let rest = &text[start + 1 + usize::from(right == ' ')..];
                    if rest.starts_with(&['現', '在']) {
                        return true;
                    }
                    let rest = rest.strip_prefix(&['前']).unwrap_or(rest);
                    let count = rest
                        .iter()
                        .take(4)
                        .take_while(|c| c.is_ascii_digit())
                        .count();
                    if count > 0 && rest.get(count) == Some(&'年') {
                        return !matches!(&rest[count + 1..], ['=', ..] | [' ', '=', ..]);
                    }
                }
            }
            (('ァ'..='ー').contains(&left) && ('ァ'..='ー').contains(&right))
                || (text[start] != '=' && left == '日' && kana(right))
        }
        '→' | '⇒' | '↔' => start > 0 && start + 1 < text.len(),
        _ => false,
    }
}

/// Return the exclusive character end and all final outputs at that end.
/// An out-of-range start or a non-matching prefix has no outgoing edge.
pub fn transduce(text: &[char], start: usize) -> (usize, Vec<Reading>) {
    let Some(&c) = text.get(start) else {
        return (start, vec![]);
    };
    if c.is_ascii_digit() || (dash(c) && start > 0 && text[start - 1].is_ascii_digit()) {
        if let Some(part) = phone_part(text, start) {
            return part;
        }
    }
    if numeric(c) {
        return scan(text, start);
    }
    if separator(text, start) {
        return pause(start);
    }
    let Some(pronunciation) = symbol(c) else {
        return (start, vec![]);
    };
    if matches!(c, '+' | '-' | '−' | '±' | '¥' | '$' | '▲' | '△')
        && text.get(start + 1).is_some_and(char::is_ascii_digit)
    {
        let (end, mut out) = scan(text, start + 1);
        if matches!(c, '¥' | '$') {
            if let Some(first) = out.first().filter(|r| r.kind == "number") {
                return (
                    end,
                    singleton(reading("unit", first.kana.clone() + pronunciation)),
                );
            }
        } else {
            out.retain(|r| matches!(r.kind, "number" | "unit" | "fraction"));
            if !out.is_empty() {
                let shift = crate::crf::mora_count(pronunciation);
                for r in &mut out {
                    r.kana.insert_str(0, pronunciation);
                    if r.accent > 0 {
                        r.accent += shift;
                    }
                }
                return (end, out);
            }
        }
    }
    (start + 1, singleton(reading("symbol", pronunciation)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn machine_is_a_deterministic_pattern_trie() {
        let states = machine();
        assert_eq!(states.len(), 311);
        assert_eq!(states.iter().map(|s| s.edges.len()).sum::<usize>(), 310);
        assert_eq!(states.iter().filter(|s| s.output.is_some()).count(), 225);
        for state in states {
            for (i, (c, j)) in state.edges.iter().enumerate() {
                assert!(*j < states.len());
                assert!(state.edges[..i].iter().all(|(p, _)| p != c));
            }
        }
    }
}
