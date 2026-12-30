//! Tone changes and erhua of Mandarin (a72).
//!
//! Rewritten in Rust from `misaki/tone_sandhi.py` and `misaki/zh_frontend.py` (`_merge_erhua`), revision fba1236595f2d2bf21d414ba6e57d25256afada3,
//! which adapt PaddleSpeech (`paddlespeech/t2s/frontend/tone_sandhi.py`, `zh_frontend.py`). Apache License 2.0, Copyright (c) 2021 PaddlePaddle
//! Authors. The order of the steps, the word lists and the odd corners are the source's: the model learned from what this code writes, so a rule
//! that a grammar would write differently (一百 stays yi1 bai3) is kept.

use super::zh::plant_kzh;
use super::zh_dict::ZhDict;
use super::zh_symbols::Syl;

/// `must_neural_tone_words`: the last syllable has the neutral tone.
const NEUTRAL: &[&str] = &[
    "麻烦", "麻利", "鸳鸯", "高粱", "骨头", "骆驼", "马虎", "首饰", "馒头", "馄饨", "风筝", "难为", "队伍", "阔气", "闺女", "门道", "锄头", "铺盖",
    "铃铛", "铁匠", "钥匙", "里脊", "里头", "部分", "那么", "道士", "造化", "迷糊", "连累", "这么", "这个", "运气", "过去", "软和", "转悠", "踏实",
    "跳蚤", "跟头", "趔趄", "财主", "豆腐", "讲究", "记性", "记号", "认识", "规矩", "见识", "裁缝", "补丁", "衣裳", "衣服", "衙门", "街坊", "行李",
    "行当", "蛤蟆", "蘑菇", "薄荷", "葫芦", "葡萄", "萝卜", "荸荠", "苗条", "苗头", "苍蝇", "芝麻", "舒服", "舒坦", "舌头", "自在", "膏药", "脾气",
    "脑袋", "脊梁", "能耐", "胳膊", "胭脂", "胡萝", "胡琴", "胡同", "聪明", "耽误", "耽搁", "耷拉", "耳朵", "老爷", "老实", "老婆", "戏弄", "将军",
    "翻腾", "罗嗦", "罐头", "编辑", "结实", "红火", "累赘", "糨糊", "糊涂", "精神", "粮食", "簸箕", "篱笆", "算计", "算盘", "答应", "笤帚", "笑语",
    "笑话", "窟窿", "窝囊", "窗户", "稳当", "稀罕", "称呼", "秧歌", "秀气", "秀才", "福气", "祖宗", "砚台", "码头", "石榴", "石头", "石匠", "知识",
    "眼睛", "眯缝", "眨巴", "眉毛", "相声", "盘算", "白净", "痢疾", "痛快", "疟疾", "疙瘩", "疏忽", "畜生", "生意", "甘蔗", "琵琶", "琢磨", "琉璃",
    "玻璃", "玫瑰", "玄乎", "狐狸", "状元", "特务", "牲口", "牙碜", "牌楼", "爽快", "爱人", "热闹", "烧饼", "烟筒", "烂糊", "点心", "炊帚", "灯笼",
    "火候", "漂亮", "滑溜", "溜达", "温和", "清楚", "消息", "浪头", "活泼", "比方", "正经", "欺负", "模糊", "槟榔", "棺材", "棒槌", "棉花", "核桃",
    "栅栏", "柴火", "架势", "枕头", "枇杷", "机灵", "本事", "木头", "木匠", "朋友", "月饼", "月亮", "暖和", "明白", "时候", "新鲜", "故事", "收拾",
    "收成", "提防", "挖苦", "挑剔", "指甲", "指头", "拾掇", "拳头", "拨弄", "招牌", "招呼", "抬举", "护士", "折腾", "扫帚", "打量", "打算", "打扮",
    "打听", "打发", "扎实", "扁担", "戒指", "懒得", "意识", "意思", "悟性", "怪物", "思量", "怎么", "念头", "念叨", "别人", "快活", "忙活", "志气",
    "心思", "得罪", "张罗", "弟兄", "开通", "应酬", "庄稼", "干事", "帮手", "帐篷", "希罕", "师父", "师傅", "巴结", "巴掌", "差事", "工夫", "岁数",
    "屁股", "尾巴", "少爷", "小气", "小伙", "将就", "对头", "对付", "寡妇", "家伙", "客气", "实在", "官司", "学问", "字号", "嫁妆", "媳妇", "媒人",
    "婆家", "娘家", "委屈", "姑娘", "姐夫", "妯娌", "妥当", "妖精", "奴才", "女婿", "头发", "太阳", "大爷", "大方", "大意", "大夫", "多少", "多么",
    "外甥", "壮实", "地道", "地方", "在乎", "困难", "嘴巴", "嘱咐", "嘟囔", "嘀咕", "喜欢", "喇嘛", "喇叭", "商量", "唾沫", "哑巴", "哈欠", "哆嗦",
    "咳嗽", "和尚", "告诉", "告示", "含糊", "吓唬", "后头", "名字", "名堂", "合同", "吆喝", "叫唤", "口袋", "厚道", "厉害", "千斤", "包袱", "包涵",
    "匀称", "勤快", "动静", "动弹", "功夫", "力气", "前头", "刺猬", "刺激", "别扭", "利落", "利索", "利害", "分析", "出息", "凑合", "凉快", "冷战",
    "冤枉", "冒失", "养活", "关系", "先生", "兄弟", "便宜", "使唤", "佩服", "作坊", "体面", "位置", "似的", "伙计", "休息", "什么", "人家", "亲戚",
    "亲家", "交情", "云彩", "事情", "买卖", "主意", "丫头", "丧气", "两口", "东西", "东家", "世故", "不由", "下水", "下巴", "上头", "上司", "丈夫",
    "丈人", "一辈", "那个", "菩萨", "父亲", "母亲", "咕噜", "邋遢", "费用", "冤家", "甜头", "介绍", "荒唐", "大人", "泥鳅", "幸福", "熟悉", "计划",
    "扑腾", "蜡烛", "姥爷", "照顾", "喉咙", "吉他", "弄堂", "蚂蚱", "凤凰", "拖沓", "寒碜", "糟蹋", "倒腾", "报复", "逻辑", "盘缠", "喽啰", "牢骚",
    "咖喱", "扫把", "惦记",
];

/// `must_not_neural_tone_words`.
const NOT_NEUTRAL: &[&str] = &[
    "男子", "女子", "分子", "原子", "量子", "莲子", "石子", "瓜子", "电子", "人人", "虎虎", "幺幺", "干嘛", "学子", "哈哈", "数数", "袅袅", "局地",
    "以下", "娃哈哈", "花花草草", "留得", "耕地", "想想", "熙熙", "攘攘", "卵子", "死死", "冉冉", "恳恳", "佼佼", "吵吵", "打打", "考考", "整整",
    "莘莘", "落地", "算子", "家家户户", "青青",
];

/// `must_erhua`.
const ERHUA: &[&str] = &[
    "小院儿", "胡同儿", "范儿", "老汉儿", "撒欢儿", "寻老礼儿", "妥妥儿", "媳妇儿",
];

/// `not_erhua`: the 儿 is a syllable of its own.
const NOT_ERHUA: &[&str] = &[
    "虐儿", "为儿", "护儿", "瞒儿", "救儿", "替儿", "有儿", "一儿", "我儿", "俺儿", "妻儿", "拐儿", "聋儿", "乞儿", "患儿", "幼儿", "孤儿", "婴儿",
    "婴幼儿", "连体儿", "脑瘫儿", "流浪儿", "体弱儿", "混血儿", "蜜雪儿", "舫儿", "祖儿", "美儿", "应采儿", "可儿", "侄儿", "孙儿", "侄孙儿", "女儿",
    "男儿", "红孩儿", "花儿", "虫儿", "马儿", "鸟儿", "猪儿", "猫儿", "狗儿", "少儿",
];

/// A word with its part of speech (the tags of jieba; `x` = punctuation or a word the dictionary does not have).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Tok {
    pub word: String,
    pub pos: String,
}

impl Tok {
    pub(crate) fn new(word: impl Into<String>, pos: impl Into<String>) -> Tok {
        Tok { word: word.into(), pos: pos.into() }
    }
    fn is_x(&self) -> bool {
        is_x(&self.pos)
    }
}

pub(crate) fn is_x(pos: &str) -> bool {
    pos == "x" || pos == "eng"
}

fn len(w: &str) -> usize {
    w.chars().count()
}

/// `str.isnumeric` for the characters that occur here.
fn is_numeric(c: char) -> bool {
    c.is_ascii_digit() || "零〇一二三四五六七八九十百千万亿兆两幺廿卅壹贰叁肆伍陆柒捌玖拾佰仟萬億".contains(c)
}

fn is_reduplication(w: &str) -> bool {
    let c: Vec<char> = w.chars().collect();
    c.len() == 2 && c[0] == c[1]
}

/// `_merge_bu`: 不 is joined to the word after it.
fn merge_bu(seg: Vec<Tok>) -> Vec<Tok> {
    let mut out = Vec::with_capacity(seg.len());
    for (i, t) in seg.iter().enumerate() {
        let mut word = t.word.clone();
        if !t.is_x() && i > 0 && seg[i - 1].word == "不" {
            word = format!("不{word}");
        }
        if word != "不" || seg.get(i + 1).map_or(true, Tok::is_x) {
            out.push(Tok { word, pos: t.pos.clone() });
        }
    }
    out
}

/// `_merge_yi`: 听 一 听 -> 听一听, then 一 with the word after it.
fn merge_yi(seg: Vec<Tok>) -> Vec<Tok> {
    let mut a: Vec<Tok> = Vec::with_capacity(seg.len());
    let mut skip = false;
    for (i, t) in seg.iter().enumerate() {
        if std::mem::take(&mut skip) {
            continue;
        }
        if t.word == "一" && i > 0 {
            if let Some(next) = seg.get(i + 1).filter(|n| n.word == seg[i - 1].word && seg[i - 1].pos == "v" && !n.is_x()) {
                if let Some(last) = a.last_mut() {
                    last.word.push('一');
                    last.word.push_str(&next.word);
                    skip = true;
                    continue;
                }
            }
        }
        a.push(t.clone());
    }
    let mut out: Vec<Tok> = Vec::with_capacity(a.len());
    for t in a {
        match out.last_mut() {
            Some(last) if last.word == "一" && !t.is_x() => last.word.push_str(&t.word),
            _ => out.push(t),
        }
    }
    out
}

fn merge_reduplication(seg: Vec<Tok>) -> Vec<Tok> {
    let mut out: Vec<Tok> = Vec::with_capacity(seg.len());
    for t in seg {
        match out.last_mut() {
            Some(last) if last.word == t.word && !t.is_x() => last.word.push_str(&t.word),
            _ => out.push(t),
        }
    }
    out
}

/// `_merge_continuous_three_tones` (`whole`: both words are all third tones) and `_merge_continuous_three_tones_2` (the last syllable of one and the
/// first of the next). At most three characters are joined.
fn merge_third(d: &ZhDict, seg: Vec<Tok>, whole: bool) -> Vec<Tok> {
    let tones: Vec<Vec<u8>> = seg.iter().map(|t| if t.is_x() { vec![0] } else { d.pinyin(&t.word).iter().map(|s| s.tone).collect() }).collect();
    let mut out: Vec<Tok> = Vec::with_capacity(seg.len());
    let mut merged = false; // the word before this one was joined to the one before it
    for (i, t) in seg.iter().enumerate() {
        let mut join = false;
        if i > 0 && !t.is_x() && !merged {
            let (a, b) = (&tones[i - 1], &tones[i]);
            let third = if whole { a.iter().chain(b).all(|&x| x == 3) } else { a.last() == Some(&3) && b.first() == Some(&3) };
            join = third && !is_reduplication(&seg[i - 1].word) && len(&seg[i - 1].word) + len(&t.word) <= 3;
        }
        match out.last_mut() {
            Some(last) if join => last.word.push_str(&t.word),
            _ => out.push(t.clone()),
        }
        merged = join;
    }
    out
}

/// `_merge_er`: 儿 is joined to the word before it.
fn merge_er(seg: Vec<Tok>) -> Vec<Tok> {
    let mut out: Vec<Tok> = Vec::with_capacity(seg.len());
    for t in seg {
        match out.last_mut() {
            Some(last) if t.word == "儿" && !last.is_x() => last.word.push('儿'),
            _ => out.push(t),
        }
    }
    out
}

/// `pre_merge_for_modify`.
pub(crate) fn merge(d: &ZhDict, seg: Vec<Tok>) -> Vec<Tok> {
    let seg = merge_reduplication(merge_yi(merge_bu(seg)));
    let seg = merge_third(d, seg, true);
    merge_er(merge_third(d, seg, false))
}

fn bu(w: &[char], s: &mut [Syl]) {
    if w.len() == 3 && w[1] == '不' {
        s[1].tone = 5; // 看不懂
        return;
    }
    for i in 0..w.len().saturating_sub(1) {
        if w[i] == '不' && s[i + 1].tone == 4 && !plant_kzh(3) {
            s[i].tone = 2; // 不怕; planted: stays bu4
        }
    }
}

fn yi(w: &[char], s: &mut [Syl]) {
    if !w.contains(&'一') || w.iter().all(|&c| is_numeric(c)) {
        return; // 二一零, 一百
    }
    if w.len() == 3 && w[1] == '一' && w[0] == w[2] {
        s[1].tone = 5; // 看一看
    } else if w.starts_with(&['第', '一']) {
        s[1].tone = 1;
    } else {
        for i in 0..w.len() - 1 {
            if w[i] == '一' && !plant_kzh(2) {
                // 一段, 一个 / 一天; planted: always yi1
                s[i].tone = if matches!(s[i + 1].tone, 4 | 5) { 2 } else { 4 };
            }
        }
    }
}

fn ends_neutral(w: &str) -> bool {
    let c: Vec<char> = w.chars().collect();
    let tail: String = c[c.len().saturating_sub(2)..].iter().collect();
    NEUTRAL.contains(&w) || NEUTRAL.contains(&tail.as_str())
}

/// `_neural_sandhi`.
fn neutral(d: &ZhDict, word: &str, w: &[char], pos: &str, s: &mut [Syl]) {
    if NOT_NEUTRAL.contains(&word) || plant_kzh(12) {
        return; // planted: no neutral tone at all
    }
    let n = w.len();
    let is = |list: &[&str]| list.contains(&pos);
    if pos.starts_with(['n', 'v', 'a']) {
        for j in 1..n {
            if w[j] == w[j - 1] {
                s[j].tone = 5; // 奶奶, 试试
            }
        }
    }
    let last = w[n - 1];
    let ge = w.iter().position(|&c| c == '个');
    if "吧呢啊呐噻嘛吖嗨呐哦哒滴哩哟喽啰耶喔诶的地得".contains(last)
        || (n == 1 && "了着过".contains(last) && is(&["ul", "uz", "ug"]))
        || (n > 1 && "们子".contains(last) && is(&["r", "n"]))
        || (n > 1 && "上下".contains(last) && is(&["s", "l", "f"]))
        || (n > 1 && "来去".contains(last) && "上下进出回过起开".contains(w[n - 2]))
    {
        s[n - 1].tone = 5;
    } else if let Some(g) = ge.filter(|&g| word == "个" || (g >= 1 && (is_numeric(w[g - 1]) || "几有两半多各整每做是".contains(w[g - 1])))) {
        s[g].tone = 5; // 三个
    } else if ends_neutral(word) {
        s[n - 1].tone = 5;
    }
    let (a, b) = d.split_word(word);
    let cut = len(&a);
    for (part, end) in [(&a, cut), (&b, n)] {
        if !part.is_empty() && ends_neutral(part) {
            s[end - 1].tone = 5;
        }
    }
}

/// `_three_sandhi`: 3 3 -> 2 3 inside a word.
fn third(d: &ZhDict, word: &str, s: &mut [Syl]) {
    if plant_kzh(1) {
        return; // planted: 你好 stays ni3 hao3
    }
    let all3 = |s: &[Syl]| s.iter().all(|x| x.tone == 3);
    match s.len() {
        2 if all3(s) => s[0].tone = 2,
        3 => {
            let cut = len(&d.split_word(word).0);
            if all3(s) {
                if cut == 2 {
                    s[0].tone = 2; // 蒙古/包
                    s[1].tone = 2;
                } else if cut == 1 {
                    s[1].tone = 2; // 纸/老虎
                }
                return;
            }
            let (a, b) = s.split_at_mut(cut);
            if a.len() == 2 && all3(a) {
                a[0].tone = 2; // 所有/人
            }
            if b.len() == 2 && all3(b) {
                b[0].tone = 2;
            } else if !all3(b) && b[0].tone == 3 {
                if let Some(x) = a.last_mut().filter(|x| x.tone == 3) {
                    x.tone = 2; // 好/喜欢
                }
            }
        }
        4 => {
            for half in s.chunks_mut(2) {
                if all3(half) {
                    half[0].tone = 2;
                }
            }
        }
        _ => {}
    }
}

/// `modified_tone`. `s` has one syllable for each character of `word`.
pub(crate) fn tones(d: &ZhDict, word: &str, pos: &str, s: &mut [Syl]) {
    let w: Vec<char> = word.chars().collect();
    if w.is_empty() || w.len() != s.len() {
        return;
    }
    bu(&w, s);
    yi(&w, s);
    neutral(d, word, &w, pos, s);
    third(d, word, s);
}

/// `_merge_erhua`: a final 儿 becomes the r of the syllable before it (花儿 in the lists of the maker stays two syllables).
pub(crate) fn erhua(word: &str, pos: &str, s: &mut Vec<Syl>) {
    let w: Vec<char> = word.chars().collect();
    let n = w.len();
    if n == 0 || n != s.len() || w[n - 1] != '儿' || s[n - 1].fin != "er" {
        return;
    }
    if s[n - 1].tone == 1 {
        s[n - 1].tone = 2;
    }
    if !ERHUA.contains(&word) && (NOT_ERHUA.contains(&word) || matches!(pos, "a" | "j" | "nr")) {
        return;
    }
    let tail: String = w[n.saturating_sub(2)..].iter().collect();
    if n >= 2 && matches!(s[n - 1].tone, 2 | 5) && !NOT_ERHUA.contains(&tail.as_str()) && !plant_kzh(4) {
        // planted: 儿 is always a syllable
        s.pop();
        s[n - 2].r = true;
    }
}
