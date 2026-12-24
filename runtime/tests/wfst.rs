use lexibit_runtime::wfst::{is_kanji_number, transduce, Reading};

fn token(surface: &str) -> Vec<Reading> {
    let text: Vec<_> = surface.chars().collect();
    let (end, rows) = transduce(&text, 0);
    assert_eq!(end, text.len(), "{surface}");
    assert!(rows.iter().all(|r| r.weight == -1.0 && !r.kana.is_empty()));
    rows
}

fn only(surface: &str, kind: &str, kana: &str) {
    let rows = token(surface);
    assert_eq!(rows.len(), 1, "{surface}");
    assert_eq!(
        (rows[0].kind, rows[0].kana.as_str()),
        (kind, kana),
        "{surface}"
    );
}

#[test]
fn ambiguity_is_preserved_only_at_the_winning_final() {
    for (source, a, b) in [
        (
            "1/4",
            ("fraction", "ヨンブンノイチ"),
            ("date", "イチガツヨッカ"),
        ),
        ("1日", ("date", "ツイタチ"), ("counter", "イチニチ")),
        ("20日", ("date", "ハツカ"), ("counter", "ニジュウニチ")),
    ] {
        let rows = token(source);
        let labels: Vec<_> = rows.iter().map(|r| (r.kind, r.kana.as_str())).collect();
        assert_eq!(labels, [a, b], "{source}");
    }
    for (surface, kana) in [
        ("1⁄4", "ヨンブンノイチ"),
        ("四分の一", "ヨンブンノイチ"),
        ("1/4個", "ヨンブンノイッコ"),
        ("1/4kg", "ヨンブンノイチキログラム"),
        ("−1/4", "マイナスヨンブンノイチ"),
    ] {
        only(surface, "fraction", kana);
    }
    let text: Vec<_> = "🍎用に3本。".chars().collect();
    let (end, rows) = transduce(&text, 3);
    assert_eq!(end, 5);
    assert_eq!(rows, token("3本"));
    assert_eq!(transduce(&text, 0), (0, vec![]));
    assert_eq!(transduce(&text, usize::MAX), (usize::MAX, vec![]));
}

#[test]
fn all_slash_pairs_obey_calendar_limits() {
    let lengths = [0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31, 0];
    for (month, &days) in lengths.iter().enumerate() {
        for day in 1..=32 {
            let rows = token(&format!("{month}/{day}"));
            assert_eq!(rows.len(), 1 + usize::from(day <= days));
            assert_eq!(rows[0].kind, "fraction");
            if day <= days {
                assert_eq!(rows[1].kind, "date");
            }
        }
    }
    for source in [
        "2000/2/29",
        "2024-02-29",
        "2024年2月29日",
        "二〇二四年二月二十九日",
    ] {
        let rows = token(source);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].kind, "date");
        assert!(rows[0].kana.ends_with("ニガツニジュウクニチ"));
    }
    for (source, kana) in [
        ("9時半", "クジハン"),
        ("7:08:10", "シチジハップンジュウビョウ"),
        ("9時31分01秒", "クジサンジュウイップンイチビョウ"),
        ("24:00", "ニジュウヨジ"),
        ("0:01", "レイジイップン"),
    ] {
        only(source, "time", kana);
    }
}

#[test]
fn invalid_fields_cannot_replace_a_valid_shorter_prefix() {
    for (source, prefix) in [
        ("1900/2/29", "1900/2"),
        ("2023-2-29", "2023"),
        ("2024年4月31日", "2024年4月"),
        ("1/0", "1"),
        ("24:01", "24"),
        ("12:60", "12"),
        ("11:02:60", "11:02"),
        ("1.2kgX", "1.2"),
        ("1,00", "1"),
        ("1.2.3", "1.2"),
        ("一万一億", ""),
        ("十百", ""),
        ("\0", ""),
    ] {
        let chars: Vec<_> = source.chars().collect();
        let (end, rows) = transduce(&chars, 0);
        assert_eq!(end, prefix.chars().count(), "{source}");
        assert_eq!(rows, token(prefix), "{source}");
    }
}

#[test]
fn phonological_context_uses_the_last_numeric_group() {
    for (source, kana) in [
        ("1本", "イッポン"),
        ("三本", "サンボン"),
        ("300本", "サンビャッポン"),
        ("3匹", "サンビキ"),
        ("1杯", "イッパイ"),
        ("4分", "ヨンプン"),
        ("1人", "ヒトリ"),
        ("二人", "フタリ"),
        ("14人", "ジュウヨニン"),
        ("3階", "サンガイ"),
        ("2万3000人", "ニマンサンゼンニン"),
        ("三千六百円", "サンゼンロッピャクエン"),
        ("1週間", "イッシュウカン"),
        ("20歳", "ハタチ"),
        ("六つ", "ムッツ"),
    ] {
        only(source, "counter", kana);
    }
    for (source, kana) in [
        ("120km/h", "ジソクヒャクニジュッキロメートル"),
        ("1mL", "イチミリリットル"),
        ("1.2万円", "イッテンニマンエン"),
        ("0.5kg", "レイテンゴキログラム"),
        ("−3.5°C", "マイナスサンテンゴド"),
        ("¥1,200", "センニヒャクエン"),
    ] {
        only(source, "unit", kana);
    }
    for (source, kana) in [
        ("×", "カケル"),
        ("÷", "ワル"),
        ("°", "ド"),
        ("±", "プラスマイナス"),
    ] {
        only(source, "symbol", kana);
    }
}

#[test]
fn digit_registers_never_overflow_or_silently_truncate() {
    assert!("〇一二三四五六七八九零十百千万億兆"
        .chars()
        .all(is_kanji_number));
    assert!(!is_kanji_number('0'));
    only("001", "number", "ゼロゼロイチ");
    only("一兆一億一万一", "number", "イッチョウイチオクイチマンイチ");
    only("10,006", "number", "イチマンロク");
    let huge = "9".repeat(5000);
    only(&huge, "number", &"キュウ".repeat(5000));
    let max = "9".repeat(16);
    assert!(token(&max)[0].kana.contains("チョウ"));
    let mixed: Vec<_> = format!("九{}万", "9".repeat(30)).chars().collect();
    assert_eq!(transduce(&mixed, 0), (0, vec![]));
    let chars: Vec<_> = format!("1/{huge}").chars().collect();
    assert_eq!(transduce(&chars, 0), (1, token("1")));
}
