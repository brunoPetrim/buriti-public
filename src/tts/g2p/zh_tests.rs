//! Tests of the Mandarin front end (a72), with small dictionaries in the form of the three real files.
//!
//! Where the expected values come from:
//! - numbers: the table of `zh_normalization/README.md` of PaddleSpeech (raw text and result); the phone and code rows from `phonecode.py` and `num.py`,
//!   which say 幺 for 1 (the table shows 一);
//! - tone changes: the examples in the comments of `misaki/tone_sandhi.py` (看不懂, 不怕, 看一看, 一段, 一天, 奶奶, 蒙古/包, 纸/老虎, 所有/人, 好/喜欢), with the tones
//!   worked out from the rule next to each;
//! - symbols: `ZH_MAP` of `misaki/zh_frontend.py`; the vocabulary: `config.json` of hexgrad/Kokoro-82M-v1.1-zh (revision
//!   01e7505bd6a7a2ac4975463114c3a7650a9f7218);
//! - the character readings are rows of pinyin-data (revision 5294a278fbb187bd8fe966b7e83151e0416f22b3, MIT). The FREQUENCIES of the words are invented.
//!
//! Planted defects of `BURITI_PLANT_A72_KZH`: 1 to 12, 15, 16 and 18 are caught here, 13, 14 and 17 in `audiogen/kokoro_zh_tests.rs`.

use super::zh::ZhFront;
use super::zh_dict::ZhDict;
use super::zh_norm::{cardinal, normalize, punctuation};
use super::zh_symbols::{parse_pinyin, symbols, UNKNOWN};
use super::EnDict;

/// `word frequency tag` (`jieba_dict.txt`).
pub(crate) const WORDS: &str = "\
你 900 r
好 2000 a
你好 3000 l
世界 3000 n
我们 10000 r
是 9000 v
中国 3000 ns
中国人 500 n
人 5000 n
银行 800 n
行 900 v
长 600 a
长大 300 v
大 5000 a
不 9000 d
怕 300 v
一 8000 m
段 300 q
天 900 q
个 5000 q
三 2000 m
第一 800 m
看 3000 v
懂 200 v
看不懂 50 v
听 800 v
蒙古 200 ns
蒙古包 20 n
纸 300 n
老虎 200 n
纸老虎 10 n
所有 900 b
所有人 300 n
喜欢 2000 v
展览 300 vn
展览馆 50 n
奶奶 500 n
花 300 n
花儿 20 n
玩 500 v
儿 200 n
玩儿 30 v
歌 300 n
小 1000 a
小孩儿 20 n
地 2000 uv
地方 800 n
各地 300 r
研究 2000 vn
研究生 100 n
生命 1000 vn
命 100 n
起源 200 n
去 900 v
百 500 m
美国 1500 ns
女性 300 n
小时 600 n
的 9000 uj
";

/// `phrase: readings` (`pinyin_phrases.txt`).
pub(crate) const PHRASES: &str = "\
# a comment
蒙古包: měng gǔ bāo
蒙古: měng gǔ
银行: yín háng
长大: zhǎng dà
地方: dì fāng
我们: wǒ men
百尺竿头，更进一步: bǎi chǐ gān tóu gèng jìn yī bù
";

/// Rows of `pinyin_chars.txt`.
pub(crate) const CHARS: &str = "\
# version: a few rows
U+4F60: nǐ  # 你
U+597D: hǎo,hào  # 好
U+4E16: shì  # 世
U+754C: jiè  # 界
U+6211: wǒ  # 我
U+4EEC: men,mén  # 们
U+662F: shì,tí  # 是
U+4E2D: zhōng,zhòng  # 中
U+56FD: guó  # 国
U+4EBA: rén  # 人
U+670B: péng  # 朋
U+53CB: yǒu  # 友
U+94F6: yín  # 银
U+884C: xíng,háng,héng,xìng,hàng  # 行
U+957F: zhǎng,cháng  # 长
U+5927: dà,dài,tài  # 大
U+4E0D: bù,fǒu,fōu,fū,bú  # 不
U+6015: pà,bó  # 怕
U+4E00: yī,yí,yì  # 一
U+6BB5: duàn  # 段
U+5929: tiān  # 天
U+4E2A: gè,gě,gàn  # 个
U+4E09: sān  # 三
U+7B2C: dì  # 第
U+770B: kàn,kān  # 看
U+61C2: dǒng  # 懂
U+542C: tīng,yǐn,yí  # 听
U+8499: méng,mēng,měng  # 蒙
U+53E4: gǔ,gù,kū  # 古
U+5305: bāo,páo,fú  # 包
U+7EB8: zhǐ  # 纸
U+8001: lǎo  # 老
U+864E: hǔ,hù  # 虎
U+6240: suǒ  # 所
U+6709: yǒu,yòu,wěi  # 有
U+559C: xǐ,xī,chì  # 喜
U+6B22: huān  # 欢
U+5C55: zhǎn  # 展
U+89C8: lǎn  # 览
U+9986: guǎn  # 馆
U+5976: nǎi  # 奶
U+82B1: huā  # 花
U+513F: ér,er,rén  # 儿
U+73A9: wán  # 玩
U+6B4C: gē  # 歌
U+5C0F: xiǎo  # 小
U+5B69: hái  # 孩
U+5730: dì,de  # 地
U+65B9: fāng,fáng,fǎng,páng,wǎng,fēng  # 方
U+7814: yán,yàn,xíng  # 研
U+7A76: jiū,jiù  # 究
U+751F: shēng  # 生
U+547D: mìng  # 命
U+8D77: qǐ  # 起
U+6E90: yuán  # 源
U+53BB: qù,qū  # 去
U+767E: bǎi,bó,mò  # 百
U+7F8E: měi  # 美
U+5973: nǚ,nǜ,rǔ  # 女
U+6027: xìng  # 性
U+7684: de,dī,dí,dì  # 的
U+65F6: shí  # 时
";

pub(crate) const ENGLISH: &str = "{\"maple\":\"mˈApᵊl\"}";

/// The symbols of the vocabulary of the model.
pub(crate) const VOCAB: &str = "12345;:,.!?/—…\"()“” ̃ʣʥʦʨᵝㄓAIㄅOㄆQRSTㄇㄈWㄉYᵊabcdefㄊhijklmnopqrstuvwxyzɑɐɒæㄋㄌβɔɕçㄍɖðʤəㄎㄦɛɜㄏㄐɟㄑɡㄒㄔㄕㄗㄘㄙ月ㄚɨɪʝㄛㄝㄞㄟㄠㄡɯɰŋɳɲɴøㄢɸθœㄣㄤɹㄥɾㄖㄧʁɽʂʃʈʧㄨʊʋㄩʌɣㄜㄭχʎ十压言ʒʔ阳要阴应用又中ˈˌː穵外万ʰ王ʲ为文瓮我元云ᵻ";

fn front() -> ZhFront {
    ZhFront::from_parts(ZhDict::from_texts(WORDS.to_string(), PHRASES.to_string(), CHARS).unwrap(), EnDict::from_json(ENGLISH).unwrap())
}

#[track_caller]
fn check(f: &ZhFront, rows: &[(&str, &str)]) {
    let bad: Vec<String> = rows.iter().filter_map(|(t, want)| Some(f.phonemes(t).unwrap()).filter(|got| got != want).map(|got| format!("{t}: {got} instead of {want}"))).collect();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Fails with plants 1, 7, 8 and 11.
#[test]
fn a72_kokorozh_a_sentence_becomes_words_tones_and_symbols() {
    check(
        &front(),
        &[
            ("你好，世界。", "ㄋㄧ2ㄏㄠ3, ㄕ十4ㄐㄝ4."),
            ("我们是中国人。", "我3ㄇㄣ5/ㄕ十4/ㄓ中1ㄍ我2ㄖㄣ2."),
            ("研究生命起源", "言2ㄐ又1/ㄕㄥ1ㄇ应4/ㄑㄧ3元2"),
            // a character without a reading and a sign without a sound are said to be unknown, never guessed
            ("你好☃", "ㄋㄧ2ㄏㄠ3❓"),
            ("", ""),
            ("。", "."),
        ],
    );
}

/// Fails with plants 1, 2, 3 and 12.
#[test]
fn a72_kokorozh_the_tones_change_as_in_the_examples_of_the_source() {
    check(
        &front(),
        &[
            // 不
            ("看不懂", "ㄎㄢ4ㄅㄨ5ㄉ中3"),
            ("不怕", "ㄅㄨ2ㄆㄚ4"),
            ("不好", "ㄅㄨ4ㄏㄠ3"),
            // 一
            ("看一看", "ㄎㄢ4ㄧ5ㄎㄢ4"),
            ("一段", "ㄧ2ㄉ万4"),
            ("一天", "ㄧ4ㄊ言1"),
            ("第一", "ㄉㄧ4ㄧ1"),
            ("一百", "ㄧ1ㄅㄞ3"), // a number: the source leaves it
            // the neutral tone
            ("一个", "ㄧ2ㄍㄜ5"),
            ("奶奶", "ㄋㄞ3ㄋㄞ5"),
            ("地方", "ㄉㄧ4ㄈㄤ5"),
            // 3 3
            ("蒙古包", "ㄇㄥ2ㄍㄨ3ㄅㄠ1"),
            ("展览馆", "ㄓㄢ2ㄌㄢ2ㄍ万3"),
            ("纸老虎", "ㄓ十3ㄌㄠ2ㄏㄨ3"),
            ("所有人", "ㄙ我2又3ㄖㄣ2"),
            ("好喜欢", "ㄏㄠ2ㄒㄧ3ㄏ万5"),
        ],
    );
}

/// Fails with plants 4, 5 and 18.
#[test]
fn a72_kokorozh_readings_of_the_phrase_and_erhua() {
    check(
        &front(),
        &[
            // 行 alone is xing2 and 蒙 alone is meng2
            ("银行", "阴2ㄏㄤ2"),
            ("行", "ㄒ应2"),
            // 地 alone is de, as the maker sets it
            ("地", "ㄉㄜ5"),
            ("各地", "ㄍㄜ4ㄉㄧ5"), // the reading is di4; the source gives every word that ends in 地 the neutral tone
            ("玩儿", "万R2"),
            ("小孩儿", "ㄒ要3ㄏㄞR2"),
            ("歌儿", "ㄍㄦ1"),
            ("花儿", "ㄏ穵1ㄦ2"), // in the list of words that keep the syllable
        ],
    );
}

/// Fails with plants 6 and 7.
#[test]
fn a72_kokorozh_every_kind_of_syllable_has_its_symbols() {
    let rows = [
        ("女", "nǚ", "ㄋㄩ3"), ("去", "qù", "ㄑㄩ4"), ("学", "xué", "ㄒ月2"), ("云", "yún", "云2"), ("军", "jūn", "ㄐ云1"), ("元", "yuán", "元2"), ("月", "yuè", "月4"), ("鱼", "yú", "ㄩ2"), ("五", "wǔ", "ㄨ3"),
        ("一", "yī", "ㄧ1"), ("也", "yě", "ㄝ3"), ("亚", "yà", "压4"), ("样", "yàng", "阳4"), ("应", "yīng", "应1"), ("穷", "qióng", "ㄑ用2"), ("用", "yòng", "用4"), ("有", "yǒu", "又3"), ("六", "liù", "ㄌ又4"),
        ("对", "duì", "ㄉ为4"), ("为", "wèi", "为4"), ("春", "chūn", "ㄔ文1"), ("问", "wèn", "文4"), ("翁", "wēng", "瓮1"), ("外", "wài", "外4"), ("王", "wáng", "王2"), ("我", "wǒ", "我3"), ("波", "bō", "ㄅㄛ1"),
        ("四", "sì", "ㄙㄭ4"), ("日", "rì", "ㄖ十4"), ("吃", "chī", "ㄔ十1"), ("西", "xī", "ㄒㄧ1"), ("二", "èr", "ㄦ4"), ("了", "le", "ㄌㄜ5"), ("嗯", "ń", "ㄋㄋ2"), ("呣", "ḿ", "ㄇ2"), ("掠", "lüè", "ㄌ月4"),
        ("安", "ān", "ㄢ1"), ("昂", "áng", "ㄤ2"), ("红", "hóng", "ㄏ中2"), ("想", "xiǎng", "ㄒ阳3"), ("哟", "yō", "又1"),
    ];
    for (c, reading, want) in rows {
        let got = symbols(&[parse_pinyin(c.chars().next().unwrap(), reading)]);
        assert_eq!(got, want, "{c} {reading}");
        assert!(got.chars().all(|x| VOCAB.contains(x)), "{c}: {got}");
    }
    // no reading, or one that is not pinyin
    for bad in ["", "xyz", "qq"] {
        assert_eq!(symbols(&[parse_pinyin('㐀', bad)]), UNKNOWN.to_string(), "{bad}");
    }
    assert!(!VOCAB.contains(UNKNOWN), "the engine drops and counts it");
}

/// Fails with plants 9, 10 and 15.
#[test]
fn a72_kokorozh_numbers_of_the_table_of_paddlespeech() {
    for (raw, want) in [
        ("电影中梁朝伟扮演的陈永仁的编号27149", "电影中梁朝伟扮演的陈永仁的编号二七幺四九"),
        ("这块黄金重达324.75克", "这块黄金重达三百二十四点七五克"),
        ("我们班的最高总分为583分", "我们班的最高总分为五百八十三分"),
        ("12~23", "十二到二十三"),
        ("-1.5~2", "负一点五到二"),
        ("她出生于86年8月18日，她弟弟出生于1995年3月1日", "她出生于八六年八月十八日，她弟弟出生于一九九五年三月一日"),
        ("等会请在12:05请通知我", "等会请在十二点零五分请通知我"),
        ("今天的最低气温达到-10°C", "今天的最低气温达到零下十度"),
        ("现场有7/12的观众投出了赞成票", "现场有十二分之七的观众投出了赞成票"),
        ("明天有62％的概率降雨", "明天有百分之六十二的概率降雨"),
        ("随便来几个价格12块5，34.5元，20.1万", "随便来几个价格十二块五，三十四点五元，二十点一万"),
        ("这是固话0421-33441122", "这是固话零四二幺，三三四四幺幺二二"),
        ("这是手机+86 18544139121", "这是手机八六，幺八五四四幺三九幺二幺"),
    ] {
        assert_eq!(normalize(raw), want, "{raw}");
    }
}

#[test]
fn a72_kokorozh_numbers_of_every_day() {
    for (raw, want) in [
        ("¥34.5", "三十四点五元"),
        ("$2亿", "两亿美元"),
        ("¥100-200", "一百元到二百"),
        ("¥5元", "五元"),
        ("1,234,567", "一百二十三万四千五百六十七"),
        ("2个苹果", "两个苹果"),
        ("2 个苹果", "两 个苹果"),
        ("第2个", "第二个"),
        ("2月2日", "二月二日"),
        ("2kg", "两千克"),
        ("5 kg", "五千克"),
        ("60km/h", "六十千米每小时"),
        ("10%-20%", "百分之十到百分之二十"),
        ("10~20%", "百分之十到二十"),
        ("-5~3°C", "零下五到三度"),
        ("2026-12-29", "二零二六年十二月二十九日"),
        ("2026/1/5", "二零二六年一月五日"),
        ("10年", "十年"),
        ("1990-2000年", "一九九零到二零零零年"),
        ("3月-5月", "三月到五月"),
        ("16:9", "十六比九"),
        ("8:30-12:30", "八点半至十二点半"),
        ("2:00", "两点"),
        ("3.0", "三点零"),
        ("3.20", "三点二"),
        ("1.2.3", "一点二点三"),
        ("0.5", "零点五"),
        ("007", "零零七"),
        ("3+5=8", "三加五等于八"),
        ("5-3=2", "五减三等于二"),
        ("400-123-4567", "四零零，幺二三，四五六七"),
        ("COVID-19", "COVID 十九"),
        ("和/或", "和 或"),
        ("１２３", "一百二十三"),
        ("①π", "一派"),
        ("没有数字。", "没有数字。"),
    ] {
        assert_eq!(normalize(raw), want, "{raw}");
    }
    for (n, want) in [("0", "零"), ("10", "十"), ("1010", "一千零一十"), ("110000", "十一万"), ("100200", "十万零二百"), ("10010000", "一千零一万"), ("1000000001", "十亿零一"), ("12345678901234567", "一二三四五六七八九零一二三四五六七")] {
        assert_eq!(cardinal(n), want, "{n}");
    }
    // the last characters of a text are a sign or half of a number: nothing is read past the end
    for t in ["-", "+", "1.", "1:", "1/", "1-", "1~", "¥", "$ ", "2026-", "12:3", "+86", "1,", "5 ", "3%-", "１：", "~", "'", "’"] {
        let _ = punctuation(&normalize(t));
    }
}

#[test]
fn a72_kokorozh_punctuation_becomes_the_one_of_the_model() {
    for (raw, want) in [
        ("你好，世界。「好」", "你好, 世界. “好”"),
        ("真的吗？！……好——", "真的吗? ! …好—"),
        ("《红楼梦》（上）：好；", "“红楼梦” (上) : 好;"),
        ("让 雅克", "让雅克"),
        ("it’s ‘好’", "it's 好"),
    ] {
        assert_eq!(punctuation(raw), want, "{raw}");
    }
}

/// The second row is a sentence of the maker's sample (`make_zh.py`). Fails with plant 16.
#[test]
fn a72_kokorozh_english_words_use_the_english_front_end() {
    check(
        &front(),
        &[("Maple", "mˈApᵊl"), ("1小时的 Maple，美国女性。", "ㄧ4ㄒ要3ㄕ十2/ㄉㄜ5 mˈApᵊl , ㄇㄟ3ㄍ我2/ㄋㄩ3ㄒ应4.")],
    );
}

#[test]
fn a72_kokorozh_a_damaged_dictionary_is_refused_and_never_a_panic() {
    let load = |w: &str, p: &str, c: &str| ZhDict::from_texts(w.to_string(), p.to_string(), c);
    assert!(load(WORDS, PHRASES, CHARS).is_ok());
    for (w, p, c) in [("", PHRASES, CHARS), (WORDS, "", CHARS), (WORDS, PHRASES, ""), ("你好\n", PHRASES, CHARS), ("你好 many l\n", PHRASES, CHARS), (WORDS, PHRASES, "4E2D: zhōng\n"), (WORDS, PHRASES, "U+ZZ: zhōng\n")] {
        assert!(load(w, p, c).is_err(), "{w:.10} {p:.10} {c:.10}");
    }
    // a word without a tag, a frequency of zero, Windows line ends
    let d = load("你好 0 l\r\n你 5\r\n好 5 a\r\n", PHRASES, &CHARS.replace('\n', "\r\n")).unwrap();
    assert_eq!(d.cut("你好"), [("你".to_string(), "x".to_string()), ("好".to_string(), "a".to_string())]);
    // a long text of the same character, and characters of every kind
    let f = front();
    let _ = f.phonemes(&"不".repeat(2000)).unwrap();
    let _ = f.phonemes("㐀龥龿𠀀\u{0}é я ا 한 か 😀 “”''--/\\ ۳").unwrap();
    assert!(f.phonemes(&"好".repeat(super::MAX_TEXT_CHARS + 1)).is_err());
}

/// Sentences of the maker's sample (`samples/make_zh.py` of hexgrad/Kokoro-82M-v1.1-zh) without their English words, and a few of the hard cases above.
const REAL: &[&str] = &[
    "该模型是经过短期训练的结果，从专业数据集中添加了100名中文使用者。",
    "中文数据由专业数据集公司「龙猫数据」免费且无偿地提供给我们。感谢你们让这个模型成为可能。",
    "1小时的 Maple，美国女性。",
    "由于该模型删除了许多声音，因此它并不是对其前身的严格升级，但它提前发布以收集有关新声音和标记化的反馈。",
    "他在银行工作，每天早上8:30去上班，一个月才休息2天。",
    "小孩儿看不懂，老虎不怕纸老虎。",
];

/// `BURITI_TEST_KOKORO_ZH_DIR` = the folder of `kokoro-82m-zh` (only the three `.txt` files and `cmu_misaki_us.json` are read here).
#[test]
#[ignore = "needs the real Chinese dictionaries: set BURITI_TEST_KOKORO_ZH_DIR"]
fn a72_kokorozh_real_dictionary() {
    let Ok(dir) = std::env::var("BURITI_TEST_KOKORO_ZH_DIR") else {
        return;
    };
    let t = std::time::Instant::now();
    let f = ZhFront::load(std::path::Path::new(&dir)).unwrap();
    println!("dictionaries read in {:.2} s", t.elapsed().as_secs_f64());
    let t = std::time::Instant::now();
    for s in REAL {
        let p = f.phonemes(s).unwrap();
        println!("{s}\n  {p}");
        assert!(p.chars().all(|c| VOCAB.contains(c)), "{s}: a symbol the model does not know in {p}");
    }
    println!("{} sentences in {:.3} s", REAL.len(), t.elapsed().as_secs_f64());
    check(&f, &[("你好，世界。", "ㄋㄧ2ㄏㄠ3, ㄕ十4ㄐㄝ4."), ("银行", "阴2ㄏㄤ2"), ("蒙古包", "ㄇㄥ2ㄍㄨ3ㄅㄠ1"), ("研究生命起源", "言2ㄐ又1/ㄕㄥ1ㄇ应4/ㄑㄧ3元2")]);
}
