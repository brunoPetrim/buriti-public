//! Tests of the Japanese front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of Japanese phonology and of the
//! rules documented in `ja_rules.rs`. NO reference tool (espeak-ng, MeCab, a dictionary, a model) was
//! used or run, and these tests were written WITHOUT being run (the project compiles once per round).
//! A native speaker must read the tables: a failure may be a wrong expectation as well as a wrong rule.
//!
//! In the tables the expected phones are written with ASCII stand-ins (see `x`) so that no file
//! depends on how an editor shows IPA: U = ɯ, G = ɡ, S = ɕ, C = ç, F = ɸ, R = ɾ, Y = ɲ, T = ʨ, Q = ʦ,
//! J = ʥ, Z = ʣ, X = ʑ, N = ɴ, H = ŋ, L = ː, ~ = the combining tilde, ' = ʲ. Every other character is itself.
//!
//! Plants (`BURITI_PLANT_A41_JA=1..6`, read by `ja_rules::plant`): 1 = the prolonged sound mark is
//! ignored (caught by `kana_long_vowels`), 2 = ん always n (caught by `kana_moraic_n`), 3 = devoicing
//! between any consonants (caught by `devoicing_off_cases`), 4 = は is never a particle (caught by
//! `particles_and_breaks`), 5 = a repeated vowel is not long (caught by `kana_long_vowels`),
//! 6 = っ does not double the consonant (caught by `kana_geminates`).

use super::ja::{g2p, g2p_text, normalize, try_normalize};
use super::ja_lex::{lex_errors, lex_len, longest, lookup, single_char_len};
use super::ja_numbers::{self as num, Counter, KNum};
use super::ja_rules::{kana_phones, kana_phones_with, latin_word_to_kana, segment_run, spell_letters, Tok, DEVOICE_DROP};
use super::ja_symbols::to_model_symbols_ja;
use super::{PauseKind, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// ASCII stand-ins to the symbols of the model.
fn x(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'U' => '\u{026F}',
            'G' => '\u{0261}',
            'S' => '\u{0255}',
            'C' => '\u{00E7}',
            'F' => '\u{0278}',
            'R' => '\u{027E}',
            'Y' => '\u{0272}',
            'T' => '\u{02A8}',
            'Q' => '\u{02A6}',
            'J' => '\u{02A5}',
            'Z' => '\u{02A3}',
            'X' => '\u{0291}',
            'N' => '\u{0274}',
            'H' => '\u{014B}',
            'L' => '\u{02D0}',
            '~' => '\u{0303}',
            '\'' => '\u{02B2}',
            other => other,
        })
        .collect()
}

/// Phones of a reading without devoicing.
fn k(reading: &str) -> String {
    kana_phones_with(reading, false).concat()
}

/// Phones of a reading with devoicing (vowels dropped).
fn kd(reading: &str) -> String {
    kana_phones_with(reading, true).concat()
}

fn sym(text: &str) -> String {
    to_model_symbols_ja(&g2p(text))
}

fn norm(text: &str) -> String {
    normalize(text)
}

fn seg(text: &str) -> String {
    let cs: Vec<char> = text.chars().collect();
    let mut o = String::new();
    for t in segment_run(&cs) {
        match t {
            Tok::Kana(s) => o.push_str(&s),
            Tok::Break => o.push('|'),
            Tok::Unknown => o.push('?'),
        }
    }
    o
}

fn kinds(text: &str) -> String {
    let mut o = String::new();
    for s in g2p(text) {
        match s {
            Seg::Word { .. } => o.push('w'),
            Seg::Pause(PauseKind::Comma) => o.push(','),
            Seg::Pause(PauseKind::Period) => o.push('.'),
            Seg::Pause(PauseKind::Question) => o.push('?'),
            Seg::Pause(PauseKind::Exclamation) => o.push('!'),
            Seg::Pause(PauseKind::Dash) => o.push('-'),
            Seg::Pause(PauseKind::Paragraph) => o.push('P'),
        }
    }
    o
}

fn run_k(name: &str, cases: &[(&str, &str)], f: fn(&str) -> String) {
    let mut fails: Vec<String> = Vec::new();
    for (inp, want) in cases {
        let got = f(inp);
        let w = x(want);
        if got != w {
            fails.push(format!("{}: got [{}] want [{}]", inp, got, w));
        }
    }
    assert!(fails.is_empty(), "{} ({} of {} wrong):\n{}", name, fails.len(), cases.len(), fails.join("\n"));
}

fn run_plain(name: &str, cases: &[(&str, &str)], f: fn(&str) -> String) {
    let mut fails: Vec<String> = Vec::new();
    for (inp, want) in cases {
        let got = f(inp);
        if got != *want {
            fails.push(format!("{}: got [{}] want [{}]", inp, got, want));
        }
    }
    assert!(fails.is_empty(), "{} ({} of {} wrong):\n{}", name, fails.len(), cases.len(), fails.join("\n"));
}

// ----------------------------------------------------------------------------------------------- tables

const KANA_BASIC: &[(&str, &str)] = &[
    ("あいうえお", "aiUeo"),
    ("かきくけこ", "kakikUkeko"),
    ("がぎぐげご", "GaGiGUGeGo"),
    ("さしすせそ", "saSisUseso"),
    ("たちつてと", "taTiQUteto"),
    ("なにぬねの", "naYinUneno"),
    ("はひふへほ", "haCiFUheho"),
    ("まみむめも", "mamimUmemo"),
    ("やゆよ", "jajUjo"),
    ("らりるれろ", "RaRiRUReRo"),
    ("わをん", "waoN"),
    ("ばびぶべぼ", "babibUbebo"),
    ("ぱぴぷぺぽ", "papipUpepo"),
    ("だぢづでど", "daXizUdedo"),
    ("ざじずぜぞ", "ZaXizUzezo"),
    ("じしん", "JiSiN"),
    ("きゃきゅきょ", "k'ak'Uk'o"),
    ("しゃしゅしょ", "SaSUSo"),
    ("ちゃちゅちょ", "TaTUTo"),
    ("じゃじゅじょ", "JaXUXo"),
    ("にゃにゅにょ", "YaYUYo"),
    ("ひゃひゅひょ", "CaCUCo"),
    ("みゃみゅみょ", "m'am'Um'o"),
    ("りゃりゅりょ", "R'aR'UR'o"),
    ("ぎゃぎゅぎょ", "G'aG'UG'o"),
    ("びゃびゅびょ", "b'ab'Ub'o"),
    ("ぴゃぴゅぴょ", "p'ap'Up'o"),
    ("カタカナ", "katakana"),
    ("ニホン", "YihoN"),
    ("ワイン", "waiN"),
    ("ペン", "peN"),
    ("ドア", "doa"),
    ("ホテル", "hoteRU"),
    ("ミルク", "miRUkU"),
    ("アメリカ", "ameRika"),
    ("パソコン", "pasokoN"),
    ("ヲ", "o"),
    ("ヰヱ", "ie"),
    ("ぁ", "a"),
    ("ぃぅぇぉ", "iUeo"),
    ("ゃゅょ", "jajUjo"),
    ("ゎ", "wa"),
    ("ー", ""),
    ("", ""),
];

const KANA_LONG: &[(&str, &str)] = &[
    ("おかあさん", "okaLsaN"),
    ("おにいさん", "oYiLsaN"),
    ("おとうさん", "otoLsaN"),
    ("おねえさん", "oneLsaN"),
    ("おおきい", "oLkiL"),
    ("せんせい", "se~seL"),
    ("ありがとう", "aRiGatoL"),
    ("コーヒー", "koLCiL"),
    ("ラーメン", "RaLmeN"),
    ("スーパー", "sULpaL"),
    ("ケーキ", "keLki"),
    ("ゆうびん", "jULbiN"),
    ("とうきょう", "toLk'oL"),
    ("えいが", "eLGa"),
    ("ええ", "eL"),
    ("いいえ", "iLe"),
    ("おう", "oL"),
    ("チーズ", "TiLzU"),
    ("ジュース", "JULsU"),
    ("ビール", "biLRU"),
    ("ニュース", "YULsU"),
    ("ホームページ", "hoLmUpeLXi"),
    ("ゼロ", "ZeRo"),
];

const KANA_GEMINATE: &[(&str, &str)] = &[
    ("あっ", "a"),
    ("きって", "kitLe"),
    ("がっこう", "GakLoL"),
    ("ざっし", "ZaSLi"),
    ("ちょっと", "TotLo"),
    ("いっぱい", "ipLai"),
    ("ずっと", "ZUtLo"),
    ("ベッド", "bedLo"),
    ("サッカー", "sakLaL"),
];

const KANA_MORAIC: &[(&str, &str)] = &[
    ("しんぶん", "SimbUN"),
    ("さんぽ", "sampo"),
    ("まんが", "maHGa"),
    ("かんじ", "kanJi"),
    ("さんま", "samma"),
    ("こんにちわ", "koYYiTiwa"),
    ("でんわ", "de~wa"),
    ("ほん", "hoN"),
    ("ほんや", "ho~ja"),
    ("あんない", "annai"),
    ("れんあい", "Re~ai"),
    ("みんな", "minna"),
    ("だんご", "daHGo"),
    ("てんき", "teHki"),
    ("ぱん", "paN"),
    ("うんどう", "UndoL"),
    ("しんかんせん", "SiHka~seN"),
    ("ンア", "Na"),
    ("あんん", "aNN"),
];

const KANA_FOREIGN: &[(&str, &str)] = &[
    ("ファイル", "FaiRU"),
    ("ティー", "tiL"),
    ("ディスク", "disUkU"),
    ("ウィ", "wi"),
    ("ウェ", "we"),
    ("ウォ", "wo"),
    ("チェ", "Te"),
    ("シェ", "Se"),
    ("ジェ", "Je"),
    ("ヴァ", "va"),
    ("ヴ", "vU"),
    ("トゥ", "tU"),
    ("ツァ", "Qa"),
    ("クァ", "kwa"),
    ("フィ", "Fi"),
    ("フェ", "Fe"),
    ("フォ", "Fo"),
    ("イェ", "je"),
    ("デュ", "d'U"),
    ("テュ", "t'U"),
];

const DEVOICED: &[(&str, &str)] = &[
    ("です", "des"),
    ("ます", "mas"),
    ("すき", "ski"),
    ("きく", "kkU"),
    ("した", "Sta"),
    ("ひと", "Cto"),
    ("あした", "aSta"),
    ("くるま", "kURUma"),
    ("きっと", "ktLo"),
    ("ちかく", "TkakU"),
    ("すし", "sSi"),
    ("ふく", "FkU"),
    ("きし", "kSi"),
    ("いきます", "ikimas"),
    ("しかし", "SkaSi"),
    ("すきです", "skides"),
    ("つくえ", "QkUe"),
];

const SEGMENTS: &[(&str, &str)] = &[
    ("私は学生です", "わたしわ|がくせいです"),
    ("本を読む", "ほんお|よむ"),
    ("東京へ行く", "とうきょうえ|いく"),
    ("ここは", "ここわ|"),
    ("これは新しい", "これわ|あたらしい"),
    ("それはいい", "それわ|いい"),
    ("はは", "はは"),
    ("はい", "はい"),
    ("へや", "へや"),
    ("おはよう", "おはよう"),
    ("私の本", "わたしの|ほん"),
    ("日本に行く", "にほんに|いく"),
    ("彼が来た", "かれが|きた"),
    ("学校で", "がっこうで|"),
    ("コーヒーは", "コーヒーわ|"),
    ("ジョンさんと", "ジョンさんと"),
    ("今日は", "きょうわ|"),
    ("彼女は", "かのじょわ|"),
    ("あ彧い", "あ?い"),
    ("人々", "ひとびと"),
    ("時々", "ときどき"),
    ("佐々木", "ささき"),
    ("食べます", "たべます"),
    ("書いて", "かいて"),
    ("行って", "いって"),
    ("読んだ", "よんだ"),
    ("高かった", "たかかった"),
    ("美しい花", "うつくしいはな"),
    ("大学生", "だいがくせい"),
    ("日本語", "にほんご"),
    ("東京都", "とうきょうと"),
    ("買い物", "かいもの"),
    ("来ます", "きます"),
    ("見る", "みる"),
    ("出る", "でる"),
    ("こんにちは", "こんにちわ"),
    ("こんばんは", "こんばんわ"),
];

const NORMALIZED: &[(&str, &str)] = &[
    ("2026年12月23日", "にせんにじゅうろくねんじゅうにがつにじゅうさんにち"),
    ("1日", "ついたち"),
    ("2日", "ふつか"),
    ("3日", "みっか"),
    ("4日", "よっか"),
    ("5日", "いつか"),
    ("6日", "むいか"),
    ("7日", "なのか"),
    ("8日", "ようか"),
    ("9日", "ここのか"),
    ("10日", "とおか"),
    ("14日", "じゅうよっか"),
    ("20日", "はつか"),
    ("24日", "にじゅうよっか"),
    ("31日", "さんじゅういちにち"),
    ("11日", "じゅういちにち"),
    ("4月", "しがつ"),
    ("7月", "しちがつ"),
    ("9月", "くがつ"),
    ("12月", "じゅうにがつ"),
    ("1年", "いちねん"),
    ("4年", "よねん"),
    ("2026年", "にせんにじゅうろくねん"),
    ("1人", "ひとり"),
    ("2人", "ふたり"),
    ("3人", "さんにん"),
    ("4人", "よにん"),
    ("5人", "ごにん"),
    ("10人", "じゅうにん"),
    ("11人", "じゅういちにん"),
    ("14人", "じゅうよにん"),
    ("一人", "ひとり"),
    ("二人", "ふたり"),
    ("三人", "さんにん"),
    ("三本", "さんぼん"),
    ("1本", "いっぽん"),
    ("2本", "にほん"),
    ("3本", "さんぼん"),
    ("4本", "よんほん"),
    ("6本", "ろっぽん"),
    ("8本", "はっぽん"),
    ("10本", "じゅっぽん"),
    ("100本", "ひゃっぽん"),
    ("1分", "いっぷん"),
    ("2分", "にふん"),
    ("3分", "さんぷん"),
    ("4分", "よんぷん"),
    ("5分", "ごふん"),
    ("6分", "ろっぷん"),
    ("8分", "はっぷん"),
    ("9分", "きゅうふん"),
    ("10分", "じゅっぷん"),
    ("15分", "じゅうごふん"),
    ("20分", "にじゅっぷん"),
    ("1階", "いっかい"),
    ("3階", "さんがい"),
    ("5階", "ごかい"),
    ("1回", "いっかい"),
    ("1匹", "いっぴき"),
    ("3匹", "さんびき"),
    ("3杯", "さんばい"),
    ("1つ", "ひとつ"),
    ("3つ", "みっつ"),
    ("1個", "いっこ"),
    ("5個", "ごこ"),
    ("6個", "ろっこ"),
    ("1歳", "いっさい"),
    ("5歳", "ごさい"),
    ("8歳", "はっさい"),
    ("10歳", "じゅっさい"),
    ("20歳", "はたち"),
    ("1時", "いちじ"),
    ("4時", "よじ"),
    ("7時", "しちじ"),
    ("9時", "くじ"),
    ("12時", "じゅうにじ"),
    ("17時", "じゅうしちじ"),
    ("0時", "れいじ"),
    ("2時間", "にじかん"),
    ("4時間", "よじかん"),
    ("100円", "ひゃくえん"),
    ("4円", "よえん"),
    ("14円", "じゅうよえん"),
    ("3か月", "さんかげつ"),
    ("6か月", "ろっかげつ"),
    ("100%", "ひゃっぱーせんと"),
    ("50%", "ごじゅっぱーせんと"),
    ("3%", "さんぱーせんと"),
    ("2%", "にぱーせんと"),
    ("3.14", "さんてんいちよん"),
    ("0.5", "ぜろてんご"),
    ("1,234", "せんにひゃくさんじゅうよん"),
    ("007", "ぜろぜろなな"),
    ("1000000000000", "いちちょう"),
    ("10:30", "じゅうじさんじゅっぷん"),
    ("9:05", "くじごふん"),
    ("10:00", "じゅうじ"),
    ("¥500", "ごひゃくえん"),
    ("$5", "ごどる"),
    ("€10", "じゅうゆーろ"),
    ("-5", "まいなすご"),
    ("10~20", "じゅうからにじゅう"),
    ("10-20", "じゅうからにじゅう"),
    ("2026/12/23", "にせんにじゅうろくねんじゅうにがつにじゅうさんにち"),
    ("31/12/2026", "にせんにじゅうろくねんじゅうにがつさんじゅういちにち"),
    ("03-1234-5678", "ぜろさんのいちにさんよんのごろくななはち"),
    ("1-2-3", "いちのにのさん"),
    ("12/25", "じゅうに にじゅうご"),
    ("3rd", "だいさん"),
    ("1st", "だいいち"),
    ("5km", "ごきろめーとる"),
    ("10kg", "じゅうきろぐらむ"),
    ("3m", "さんめーとる"),
    ("20℃", "にじゅうど"),
    ("二千二十六年", "にせんにじゅうろくねん"),
    ("二〇二六年", "にせんにじゅうろくねん"),
    ("三百", "さんびゃく"),
    ("一万", "いちまん"),
    ("十", "じゅう"),
    ("百二十三", "ひゃくにじゅうさん"),
    ("一番", "いちばん"),
    ("三日", "みっか"),
    ("一緒に", "一緒に"),
    ("三日月", "三日月"),
    ("１２３", "ひゃくにじゅうさん"),
    ("A", "えー"),
    ("A4", "えーよん"),
    ("NHK", "えぬえいちけー"),
    ("USB", "ゆーえすびー"),
    ("OK", "おーけー"),
    ("kg", "けーじー"),
    ("banana", "ばなな"),
    ("taxi", "たくし"),
    ("buriti", "ぶりてぃ"),
    ("hello", "はろー"),
    ("&", "あんど"),
    ("#", "しゃーぷ"),
    ("+", "ぷらす"),
    ("=", "いこーる"),
    ("％", "ぱーせんと"),
    ("ｱｲｳ", "アイウ"),
    ("ｶﾞ", "ガ"),
    ("ﾊﾟ", "パ"),
    ("か\u{3099}", "が"),
    ("あ　　い", "あ い"),
    ("あ、い。", "あ,い."),
    ("「あ」", ",あ,"),
    ("あ！？", "あ!?"),
    ("あ…", "あ,"),
    ("あ：い", "あ,い"),
];

// ----------------------------------------------------------------------------------------------- the tests

#[test]
fn at_least_150_hand_checked_cases() {
    let total = KANA_BASIC.len() + KANA_LONG.len() + KANA_GEMINATE.len() + KANA_MORAIC.len() + KANA_FOREIGN.len() + DEVOICED.len() + SEGMENTS.len() + NORMALIZED.len();
    assert!(total >= 150, "only {} cases", total);
}

#[test]
fn dictionary_is_well_formed_and_large() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    assert!(lex_len() >= 3500, "{} entries", lex_len());
    assert!(single_char_len() >= 1000, "{} single characters", single_char_len());
}

#[test]
fn kana_basic_table() {
    run_k("kana basic", KANA_BASIC, k);
}

#[test]
fn kana_long_vowels() {
    run_k("long vowels", KANA_LONG, k);
}

#[test]
fn kana_geminates() {
    run_k("geminates", KANA_GEMINATE, k);
}

#[test]
fn kana_moraic_n() {
    run_k("moraic n", KANA_MORAIC, k);
}

#[test]
fn kana_foreign_sounds() {
    run_k("foreign sounds", KANA_FOREIGN, k);
}

#[test]
fn devoicing_off_cases() {
    run_k("devoiced vowels", DEVOICED, kd);
    // with the switch off the vowel is written
    assert_eq!(k("です"), x("desU"));
    assert_eq!(k("ひと"), x("Cito"));
    assert_eq!(k("すき"), x("sUki"));
}

#[test]
fn default_switch_matches_the_constant() {
    let a = kana_phones("です").concat();
    let b = kana_phones_with("です", DEVOICE_DROP).concat();
    assert_eq!(a, b);
}

#[test]
fn particles_and_breaks() {
    run_plain("segments", SEGMENTS, seg);
}

#[test]
fn normalization_table() {
    run_plain("normalization", NORMALIZED, norm);
}

#[test]
fn sentences_to_model_symbols() {
    assert_eq!(sym("私は学生です。"), x("wataSiwa GakseLdes."));
    assert_eq!(sym("今日はいい天気ですね。"), x("k'oLwa iLteHkidesUne."));
    assert_eq!(sym("ありがとうございます。"), x("aRiGatoLGozaimas."));
    assert_eq!(sym("こんにちは。"), x("koYYiTiwa."));
    assert_eq!(sym("あ、い"), "a, i");
}

#[test]
fn pauses_and_structure() {
    assert_eq!(kinds("あ。い"), "w.w");
    assert_eq!(kinds("あ、、い"), "w,w");
    assert_eq!(kinds("。あ"), "w");
    assert_eq!(kinds("あ？"), "w?");
    assert_eq!(kinds("あ！"), "w!");
    assert_eq!(kinds("あ\nい"), "wPw");
    assert_eq!(kinds("あ\u{2014}い"), "w-w");
    assert_eq!(kinds("「あ」"), "w,");
    assert_eq!(kinds("あ彧い"), "w,w");
    assert_eq!(kinds(""), "");
    assert_eq!(kinds("   "), "");
    assert_eq!(kinds("。。。"), "");
    assert_eq!(kinds("あいう えお"), "ww");
}

#[test]
fn dictionary_lookups() {
    assert_eq!(lookup("今日"), Some("きょう"));
    assert_eq!(lookup("日本"), Some("にほん"));
    assert_eq!(lookup("食べ"), Some("たべ"));
    assert_eq!(lookup("食べる"), Some("たべる"));
    assert_eq!(lookup("書い"), Some("かい"));
    assert_eq!(lookup("行っ"), Some("いっ"));
    assert_eq!(lookup("高かっ"), Some("たかかっ"));
    assert_eq!(lookup("高さ"), Some("たかさ"));
    assert_eq!(lookup("読ん"), Some("よん"));
    assert_eq!(lookup("泳い"), Some("およい"));
    assert_eq!(lookup("待っ"), Some("まっ"));
    assert_eq!(lookup("死ん"), Some("しん"));
    assert_eq!(lookup("遊ん"), Some("あそん"));
    assert_eq!(lookup("買っ"), Some("かっ"));
    assert_eq!(lookup("話し"), Some("はなし"));
    assert_eq!(lookup("来ます"), Some("きます"));
    assert_eq!(lookup("私"), Some("わたし"));
    assert_eq!(lookup("山"), Some("やま"));
    assert_eq!(lookup("見"), Some("み"));
    assert_eq!(lookup("出"), Some("で"));
    assert_eq!(lookup("着"), Some("き"));
    assert_eq!(lookup("zzzz"), None);
    assert_eq!(lookup(""), None);
}

#[test]
fn longest_match_is_maximum_munch() {
    let a: Vec<char> = "日本語を".chars().collect();
    assert_eq!(longest(&a, 0), Some((3, "にほんご")));
    let b: Vec<char> = "東京タワー".chars().collect();
    assert_eq!(longest(&b, 0), Some((2, "とうきょう")));
    let c: Vec<char> = "東京都".chars().collect();
    assert_eq!(longest(&c, 0), Some((3, "とうきょうと")));
    let d: Vec<char> = "あ".chars().collect();
    assert_eq!(longest(&d, 0), None);
    assert_eq!(longest(&d, 5), None);
    let e: Vec<char> = Vec::new();
    assert_eq!(longest(&e, 0), None);
}

#[test]
fn cardinals() {
    let c = |n: u128| num::cardinal(n, &num::PLAIN);
    assert_eq!(c(0), "ぜろ");
    assert_eq!(c(1), "いち");
    assert_eq!(c(10), "じゅう");
    assert_eq!(c(11), "じゅういち");
    assert_eq!(c(20), "にじゅう");
    assert_eq!(c(100), "ひゃく");
    assert_eq!(c(300), "さんびゃく");
    assert_eq!(c(600), "ろっぴゃく");
    assert_eq!(c(800), "はっぴゃく");
    assert_eq!(c(1000), "せん");
    assert_eq!(c(3000), "さんぜん");
    assert_eq!(c(8000), "はっせん");
    assert_eq!(c(2026), "にせんにじゅうろく");
    assert_eq!(c(10000), "いちまん");
    assert_eq!(c(20000), "にまん");
    assert_eq!(c(123456), "じゅうにまんさんぜんよんひゃくごじゅうろく");
    assert_eq!(c(100_000_000), "いちおく");
    assert_eq!(c(1_000_000_000_000), "いちちょう");
    assert!(c(9_999_999_999_999_999).ends_with("きゅう"));
    assert!(c(10_000_000_000_000_000).starts_with("いちぜろぜろ"));
    assert!(c(u128::MAX).starts_with("さん"));
}

#[test]
fn kanji_numbers() {
    let p = |s: &str| num::parse_kanji_number(&s.chars().collect::<Vec<char>>());
    assert_eq!(p("三百"), KNum::Value(300));
    assert_eq!(p("二〇二六"), KNum::Digits("2026".to_string()));
    assert_eq!(p("一"), KNum::Value(1));
    assert_eq!(p("十五"), KNum::Value(15));
    assert_eq!(p("千"), KNum::Value(1000));
    assert_eq!(p("百万"), KNum::Value(1_000_000));
    assert_eq!(p("一億二千万"), KNum::Value(120_000_000));
    assert_eq!(p("二千二十六"), KNum::Value(2026));
}

#[test]
fn counters_are_found_by_the_longest_surface() {
    let m = |s: &str| num::match_counter(&s.chars().collect::<Vec<char>>(), 0);
    assert_eq!(m("年"), Some((Counter::Nen, 1)));
    assert_eq!(m("時間"), Some((Counter::Jikan, 2)));
    assert_eq!(m("時"), Some((Counter::Ji, 1)));
    assert_eq!(m("km"), Some((Counter::Plain("きろめーとる"), 2)));
    assert_eq!(m("KM"), Some((Counter::Plain("きろめーとる"), 2)));
    assert_eq!(m("kmh"), None);
    assert_eq!(m("犬"), None);
    assert_eq!(m(""), None);
}

#[test]
fn latin_words_and_letters() {
    assert_eq!(spell_letters("abc"), "えーびーしー");
    assert_eq!(spell_letters("1?"), "");
    assert_eq!(latin_word_to_kana("banana"), "ばなな");
    assert_eq!(latin_word_to_kana("taxi"), "たくし");
    assert_eq!(latin_word_to_kana("water"), "わたー");
    assert_eq!(latin_word_to_kana("name"), "ねいむ");
    assert_eq!(latin_word_to_kana("rock"), "ろっく");
    assert_eq!(latin_word_to_kana("kyoto"), "きょと");
    assert_eq!(latin_word_to_kana(""), "");
}

#[test]
fn urls_and_mail_addresses() {
    assert!(norm("www.example.invalid").starts_with("だぶりゅーだぶりゅーだぶりゅー"));
    assert!(norm("www.example.invalid").contains("どっと"));
    assert!(norm("user\u{40}example.invalid").contains("あっと"));
    assert!(norm("https://example.invalid/a").starts_with("えいちてぃーてぃーぴーえす"));
    assert!(!norm("https://example.invalid/a").contains(':'));
}

#[test]
fn normalize_is_idempotent() {
    let texts = [
        "2026年12月23日に1人で3本の映画を見ました。",
        "こんにちは、世界！ NHKのニュースは10:30から。",
        "価格は¥1,500（税込）で、50%引きです。",
        "03-1234-5678に電話してください",
        "一緒に二人で三日月を見た",
        "ｱｲｳｴｵ ﾊﾟｿｺﾝ",
        "https://example.invalid/page?x=1 にアクセス",
        "A4用紙を5枚",
        "-5℃から-10℃",
    ];
    for t in texts {
        let once = norm(t);
        let twice = norm(&once);
        assert_eq!(once, twice, "not idempotent for {}", t);
    }
}

/// The symbols the shared vocabulary of the model accepts (copied from the model's list; letters only
/// where the list has them: there is no ASCII g, the model has U+0261).
fn in_vocab(c: char) -> bool {
    const ASCII: &str = ";:,.!?\"() AIOQSTWYabcdefhijklmnopqrstuvwxyz";
    if ASCII.contains(c) {
        return true;
    }
    const OTHER: &[u32] = &[
        0x2014, 0x2026, 0x201C, 0x201D, 0x0303, 0x02A3, 0x02A5, 0x02A6, 0x02A8, 0x1D5D, 0xAB67, 0x1D4A, 0x0251, 0x0250, 0x0252, 0x00E6, 0x03B2, 0x0254, 0x0255, 0x00E7, 0x0256, 0x00F0, 0x02A4,
        0x0259, 0x025A, 0x025B, 0x025C, 0x025F, 0x0261, 0x0265, 0x0268, 0x026A, 0x029D, 0x026F, 0x0270, 0x014B, 0x0273, 0x0272, 0x0274, 0x00F8, 0x0278, 0x03B8, 0x0153, 0x0279, 0x027E, 0x027B,
        0x0281, 0x027D, 0x0282, 0x0283, 0x0288, 0x02A7, 0x028A, 0x028B, 0x028C, 0x0263, 0x0264, 0x03C7, 0x028E, 0x0292, 0x0294, 0x02C8, 0x02CC, 0x02D0, 0x02B0, 0x02B2, 0x2193, 0x2192, 0x2197,
        0x2198, 0x1D7B, 0x0295, 0x0127, 0x02E4, 0x0291, 0x028F, 0x0289,
    ];
    OTHER.contains(&(c as u32))
}

const SAMPLE_TEXTS: &[&str] = &[
    "私は学生です。",
    "今日はいい天気ですね。",
    "ありがとうございます！",
    "コーヒーを飲みましょうか？",
    "2026年12月23日、午後3時15分に東京駅で会いましょう。",
    "ファイルを保存しました。ウェブサイトへのアクセスが増えています。",
    "がっこうでべんきょうします。しゃしん、ちゃいろ、じゅうにんぎょう、ぴゃく",
    "ジャズとビールとティーとヴァイオリン",
    "NHKのニュースを10:30に見ます。USBメモリは500円です。",
    "鼓を打つ。彧は読めない。",
    "お元気ですか。はい、元気です。",
    "彼女は先生ではありません。",
    "ぎゃぎゅぎょ きゃきゅきょ みゃみゅみょ",
];

#[test]
fn every_output_symbol_is_in_the_vocabulary() {
    for t in SAMPLE_TEXTS {
        let out = sym(t);
        for c in out.chars() {
            assert!(in_vocab(c), "symbol U+{:04X} of {} is not in the vocabulary (text {})", c as u32, out, t);
        }
        assert!(!out.contains('g'), "ASCII g in {}", out);
    }
    // all the kana tables too
    for table in [KANA_BASIC, KANA_LONG, KANA_GEMINATE, KANA_MORAIC, KANA_FOREIGN] {
        for (r, _) in table {
            for c in k(r).chars() {
                assert!(in_vocab(c), "symbol U+{:04X} of {}", c as u32, r);
            }
            for c in kd(r).chars() {
                assert!(in_vocab(c), "symbol U+{:04X} of {}", c as u32, r);
            }
        }
    }
}

#[test]
fn the_front_end_writes_no_stress_mark() {
    for t in SAMPLE_TEXTS {
        let out = sym(t);
        assert!(!out.contains('\u{02C8}') && !out.contains('\u{02CC}'), "{}", out);
    }
}

#[test]
fn words_are_separated_by_one_space() {
    for t in SAMPLE_TEXTS {
        let out = sym(t);
        assert!(!out.contains("  "), "{}", out);
        assert!(!out.starts_with(' ') && !out.ends_with(' '), "{}", out);
    }
}

#[test]
fn nasty_inputs_do_not_panic() {
    let long_digits = "9".repeat(5000);
    let wide_digits = "１".repeat(100);
    let big_kanji = "十百千万億兆".repeat(40);
    let many_n = "ん".repeat(300);
    let many_dots = "a.".repeat(3000);
    let mixed = "😀あ😀ｱ\u{3099}\u{FF9E}a\u{0301}٣٤٥①②㎞㎏\u{FFFF}\u{10FFFF}";
    let nasty: Vec<String> = vec![
        String::new(),
        " ".to_string(),
        "\u{0}".to_string(),
        "\r\n\t".to_string(),
        "。。。".to_string(),
        "😀".to_string(),
        "ｱｲｳ".to_string(),
        "か\u{3099}".to_string(),
        "\u{3099}".to_string(),
        "a\u{3099}".to_string(),
        long_digits,
        wide_digits,
        "99999999999999999999999999999999".to_string(),
        "三".repeat(100),
        big_kanji,
        "https://".to_string(),
        "@@@".to_string(),
        "..".to_string(),
        "-".to_string(),
        "--5".to_string(),
        "5-".to_string(),
        "1/2/3".to_string(),
        "99/99/9999".to_string(),
        "25:99".to_string(),
        "123456789012345678901234567890-1-1".to_string(),
        "ー".to_string(),
        "ゃ".to_string(),
        many_n,
        "っっっ".to_string(),
        "ぁぃぅ".to_string(),
        "々々".to_string(),
        "ヶ月".to_string(),
        "\u{FFFF}".to_string(),
        "\u{10FFFF}".to_string(),
        "٣٤٥".to_string(),
        "①②".to_string(),
        "㎞".to_string(),
        "x".repeat(1000),
        many_dots,
        mixed.to_string(),
        "1,".to_string(),
        ",1".to_string(),
        "1,2,3,4,5".to_string(),
        "1.2.3.4".to_string(),
        "1,234,567,890,123".to_string(),
        "$".to_string(),
        "¥¥¥1".to_string(),
        "10~".to_string(),
        "~10".to_string(),
        "〜".to_string(),
        "は".to_string(),
        "へへへ".to_string(),
        "をを".to_string(),
        "ヴヴヴ".to_string(),
        "うぁうぃうぅうぇうぉ".to_string(),
    ];
    for t in &nasty {
        let n = normalize(t);
        let _ = normalize(&n);
        let segs = g2p(t);
        let s = to_model_symbols_ja(&segs);
        for c in s.chars() {
            assert!(in_vocab(c), "symbol U+{:04X} for input of {} chars", c as u32, t.chars().count());
        }
    }
}

#[test]
fn text_over_the_limit_is_refused_with_the_coded_error() {
    let big = "あ".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize(&big), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(g2p_text(&big), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(normalize(&big), "");
    assert!(g2p(&big).is_empty());
    let ok = "あ".repeat(MAX_TEXT_CHARS);
    assert!(try_normalize(&ok).is_ok());
}

#[test]
fn a_long_text_of_words_is_fast_and_complete() {
    let t = "私は学生です。".repeat(2000);
    let segs = g2p(&t);
    let words = segs.iter().filter(|s| matches!(s, Seg::Word { .. })).count();
    assert_eq!(words, 4000);
}
