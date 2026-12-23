//! Text normalisation for Russian: lowercase Cyrillic words, the pause marks, and everything else written
//! out as words: numbers (cardinals with gender and case, ordinals, decimals, fractions), percentages,
//! money, units, times, dates and years, abbreviations, acronyms and initials by the names of the letters,
//! Latin words (a short English-like respelling) and Latin acronyms (the names of the English letters),
//! URLs and e-mail addresses.
//!
//! The output uses only: lowercase Cyrillic letters, the combining acute accent U+0301 (the stress mark, right
//! after the stressed vowel; it comes from the number words, the respellings and explicit marks in the input),
//! spaces, hyphens inside words, the pause marks `, ; : . ? !`, the dash `\u{2014}` as a token of its own and
//! `\n` for a paragraph break. Everything else (other scripts, emoji) is dropped.
//!
//! Decisions (hand-written, need a native speaker's read):
//! - the case of a number is guessed from the PREVIOUS word only (до, от, из ... genitive; к dative;
//!   о, об, при prepositional; над, перед, между instrumental; otherwise nominative); the gender of 1 and 2
//!   from a short list of feminine nouns after the number;
//! - "1 января" is read "первого января" (the genitive that answers "when"), nominative after
//!   сегодня, завтра, вчера, дата, число; 2026 alone is a cardinal, "2026 год", "в 2026 г." are ordinals;
//! - two-digit years: up to 49 is 20yy, 50 and above 19yy;
//! - a URL or e-mail address is read symbol by symbol ("точка", "собака", "слэш");
//! - an all-capital Cyrillic word of two letters or more is spelled when it is in a list of known acronyms or
//!   has no vowel, otherwise it is read as a word (ВНИМАНИЕ); all-capital Latin words are spelled by the names
//!   of the English letters unless in a short list of acronyms read as words (NASA).

use super::ru_numbers::{self as num, Case, Gender};
use super::ru_rules::cyr_letter_name;
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

// ------------------------------------------------------------------------------------ tables

/// Abbreviations (lowercase, with their dots) and their expansion.
const ABBR: &[(&str, &str)] = &[
    ("т.е.", "то е'сть"),
    ("т.д.", "так дале'е"),
    ("т.п.", "тому' подо'бное"),
    ("т.к.", "так как"),
    ("т.н.", "так называ'емый"),
    ("т.о.", "таки'м обра'зом"),
    ("т.ч.", "том числе'"),
    ("и.о.", "исполня'ющий обя'занности"),
    ("и др.", "и други'е"),
    ("и пр.", "и про'чее"),
    ("др.", "други'е"),
    ("пр.", "про'чее"),
    ("напр.", "наприме'р"),
    ("см.", "смотри'"),
    ("ср.", "сравни'"),
    ("н.э.", "на'шей э'ры"),
    ("г.", "го'род"),
    ("гг.", "годо'в"),
    ("ул.", "у'лица"),
    ("пр-т", "проспе'кт"),
    ("пр-кт", "проспе'кт"),
    ("пл.", "пло'щадь"),
    ("д.", "дом"),
    ("кв.", "кварти'ра"),
    ("корп.", "ко'рпус"),
    ("стр.", "страни'ца"),
    ("обл.", "о'бласть"),
    ("р-н", "райо'н"),
    ("п.", "пункт"),
    ("пп.", "пу'нкты"),
    ("рис.", "рису'нок"),
    ("табл.", "табли'ца"),
    ("им.", "и'мени"),
    ("тыс.", "ты'сяч"),
    ("тыс", "ты'сяч"),
    ("млн", "миллио'нов"),
    ("млн.", "миллио'нов"),
    ("млрд", "миллиа'рдов"),
    ("млрд.", "миллиа'рдов"),
    ("трлн", "триллио'нов"),
    ("руб.", "рубле'й"),
    ("коп.", "копе'ек"),
    ("тел.", "телефо'н"),
    ("доц.", "доце'нт"),
    ("проф.", "профе'ссор"),
    ("акад.", "акаде'мик"),
    ("г-н", "господи'н"),
    ("г-жа", "госпожа'"),
    ("ок.", "о'коло"),
    ("прим.", "примеча'ние"),
    ("англ.", "англи'йский"),
    ("лат.", "лати'нский"),
    ("рус.", "ру'сский"),
    ("нем.", "неме'цкий"),
    ("франц.", "францу'зский"),
    ("ред.", "реда'ктор"),
    ("т.", "том"),
    ("к.т.н.", "кандида'т техни'ческих нау'к"),
    ("д.т.н.", "до'ктор техни'ческих нау'к"),
    ("ген.", "генера'л"),
    ("лит.", "литерату'ра"),
    ("им.", "и'мени"),
    ("etc.", "и так дале'е"),
    ("etc", "и так дале'е"),
    ("e.g.", "наприме'р"),
    ("i.e.", "то е'сть"),
    ("mr.", "ми'стер"),
    ("mrs.", "ми'ссис"),
    ("dr.", "до'ктор"),
];

/// Abbreviations that may end a sentence (the dot is kept when a capital letter or nothing follows).
const ENDERS: &[&str] = &["т.д.", "т.п.", "др.", "пр.", "н.э.", "etc."];

/// (keys, forms [one, few, many], gender of the count)
type UnitRow = (&'static [&'static str], [&'static str; 3], Gender);

const UNIT_TBL: &[UnitRow] = &[
    (&["км", "km"], ["киломе'тр", "киломе'тра", "киломе'тров"], Gender::M),
    (&["м", "метр"], ["ме'тр", "ме'тра", "ме'тров"], Gender::M),
    (&["см", "cm"], ["сантиме'тр", "сантиме'тра", "сантиме'тров"], Gender::M),
    (&["мм", "mm"], ["миллиме'тр", "миллиме'тра", "миллиме'тров"], Gender::M),
    (&["м2", "м\u{b2}", "m2", "m\u{b2}"], ["квадра'тный ме'тр", "квадра'тных ме'тра", "квадра'тных ме'тров"], Gender::M),
    (&["км2", "км\u{b2}"], ["квадра'тный киломе'тр", "квадра'тных киломе'тра", "квадра'тных киломе'тров"], Gender::M),
    (&["кг", "kg"], ["килогра'мм", "килогра'мма", "килогра'ммов"], Gender::M),
    (&["г", "гр"], ["гра'мм", "гра'мма", "гра'ммов"], Gender::M),
    (&["мг", "mg"], ["миллигра'мм", "миллигра'мма", "миллигра'ммов"], Gender::M),
    (&["т"], ["то'нна", "то'нны", "то'нн"], Gender::F),
    (&["л"], ["ли'тр", "ли'тра", "ли'тров"], Gender::M),
    (&["мл", "ml"], ["миллили'тр", "миллили'тра", "миллили'тров"], Gender::M),
    (&["ч"], ["ча'с", "часа'", "часо'в"], Gender::M),
    (&["мин", "min"], ["мину'та", "мину'ты", "мину'т"], Gender::F),
    (&["сек", "sec"], ["секу'нда", "секу'нды", "секу'нд"], Gender::F),
    (&["га", "ga"], ["гекта'р", "гекта'ра", "гекта'ров"], Gender::M),
    (&["шт"], ["шту'ка", "шту'ки", "шту'к"], Gender::F),
    (&["км/ч", "km/h"], ["киломе'тр в час", "киломе'тра в час", "киломе'тров в час"], Gender::M),
    (&["м/с", "m/s"], ["ме'тр в секу'нду", "ме'тра в секу'нду", "ме'тров в секу'нду"], Gender::M),
    (&["\u{b0}c", "\u{b0}\u{441}", "\u{2103}"], ["гра'дус це'льсия", "гра'дуса це'льсия", "гра'дусов це'льсия"], Gender::M),
    (&["\u{b0}"], ["гра'дус", "гра'дуса", "гра'дусов"], Gender::M),
    (&["кб", "kb"], ["килоба'йт", "килоба'йта", "килоба'йтов"], Gender::M),
    (&["мб", "mb"], ["мегаба'йт", "мегаба'йта", "мегаба'йтов"], Gender::M),
    (&["гб", "gb"], ["гигаба'йт", "гигаба'йта", "гигаба'йтов"], Gender::M),
    (&["тб", "tb"], ["терраба'йт", "терраба'йта", "терраба'йтов"], Gender::M),
    (&["вт"], ["ват", "ва'тта", "ва'ттов"], Gender::M),
    (&["квт", "kw"], ["киловатт", "киловатта", "киловатт"], Gender::M),
    (&["гц", "hz"], ["ге'рц", "ге'рц", "ге'рц"], Gender::M),
    (&["мгц", "mhz"], ["мегаге'рц", "мегаге'рц", "мегаге'рц"], Gender::M),
    (&["ггц", "ghz"], ["гигаге'рц", "гигаге'рц", "гигаге'рц"], Gender::M),
    (&["ккал", "kcal"], ["килокало'рия", "килокало'рии", "килокало'рий"], Gender::F),
];

struct Cur {
    keys: &'static [&'static str],
    main: [&'static str; 3],
    mg: Gender,
    sub: [&'static str; 3],
    sg: Gender,
}

const CURS: &[Cur] = &[
    Cur { keys: &["\u{20bd}", "руб", "р", "рубль", "рубля", "рублей", "rub"], main: ["рубль'", "рубля'", "рубле'й"], mg: Gender::M, sub: ["копе'йка", "копе'йки", "копе'ек"], sg: Gender::F },
    Cur { keys: &["$", "долл", "usd", "доллар", "доллара", "долларов"], main: ["до'ллар", "до'ллара", "до'лларов"], mg: Gender::M, sub: ["цент", "це'нта", "це'нтов"], sg: Gender::M },
    Cur { keys: &["\u{20ac}", "eur", "евро"], main: ["е'вро", "е'вро", "е'вро"], mg: Gender::M, sub: ["цент", "це'нта", "це'нтов"], sg: Gender::M },
    Cur { keys: &["\u{a3}", "gbp", "фунт", "фунта", "фунтов"], main: ["фунт сте'рлингов", "фу'нта сте'рлингов", "фу'нтов сте'рлингов"], mg: Gender::M, sub: ["пенс", "пе'нса", "пе'нсов"], sg: Gender::M },
    Cur { keys: &["\u{a5}", "jpy", "иена", "иены", "иен"], main: ["ие'на", "ие'ны", "ие'н"], mg: Gender::F, sub: ["", "", ""], sg: Gender::F },
    Cur { keys: &["\u{20b4}", "грн", "uah", "гривна", "гривны", "гривен"], main: ["гри'вна", "гри'вны", "гри'вен"], mg: Gender::F, sub: ["копе'йка", "копе'йки", "копе'ек"], sg: Gender::F },
];

/// (keys, forms, gender of the count)
const SCALES: &[(&[&str], [&str; 3], Gender)] = &[
    (&["тыс", "тысяч", "тысячи", "тысяча"], ["ты'сяча", "ты'сячи", "ты'сяч"], Gender::F),
    (&["млн", "миллион", "миллиона", "миллионов"], ["миллио'н", "миллио'на", "миллио'нов"], Gender::M),
    (&["млрд", "миллиард", "миллиарда", "миллиардов"], ["миллиа'рд", "миллиа'рда", "миллиа'рдов"], Gender::M),
    (&["трлн", "триллион", "триллиона", "триллионов"], ["триллио'н", "триллио'на", "триллио'нов"], Gender::M),
];

const LATIN_NAMES: [&str; 26] = [
    "э'й", "би'", "си'", "ди'", "и'", "э'ф", "джи'", "э'йч", "а'й", "джэ'й", "кэ'й", "э'ль", "э'м", "э'н", "о'у", "пи'", "кью'", "а'р", "э'с", "ти'", "ю'", "ви'", "да'бл-ю'", "э'кс", "уа'й", "зэ'д",
];

const LATIN_EXC: &[(&str, &str)] = &[
    ("google", "гу'гл"),
    ("youtube", "ютью'б"),
    ("iphone", "а'йфо'н"),
    ("ipad", "а'йпэ'д"),
    ("wifi", "ва'й-фа'й"),
    ("wi", "ва'й"),
    ("fi", "фа'й"),
    ("email", "имэ'йл"),
    ("mail", "мэ'йл"),
    ("online", "онла'йн"),
    ("offline", "офла'йн"),
    ("windows", "ви'ндоус"),
    ("linux", "ли'нукс"),
    ("android", "андро'йд"),
    ("facebook", "фэ'йсбук"),
    ("twitter", "тви'ттер"),
    ("python", "па'йтон"),
    ("java", "джа'ва"),
    ("javascript", "джава'скрипт"),
    ("microsoft", "ма'йкрософт"),
    ("apple", "э'пл"),
    ("amazon", "а'мазон"),
    ("telegram", "телегра'мм"),
    ("whatsapp", "вотса'п"),
    ("ok", "окэ'й"),
    ("okay", "окэ'й"),
    ("vs", "ве'рсус"),
    ("com", "ком"),
    ("org", "орг"),
    ("net", "нет"),
    ("ru", "ру"),
    ("the", "зэ"),
    ("and", "энд"),
    ("internet", "интерне'т"),
    ("nasa", "на'са"),
    ("nato", "на'то"),
    ("unesco", "юнэ'ско"),
    ("laser", "ле'йзер"),
    ("opec", "о'пек"),
    ("fifa", "фи'фа"),
    ("uefa", "уэ'фа"),
    ("aids", "э'йдс"),
    ("vip", "ви'п"),
    ("ikea", "ике'а"),
    ("sim", "си'м"),
    ("hello", "хэло'у"),
    ("world", "во'рлд"),
    ("test", "тэ'ст"),
    ("site", "са'йт"),
    ("web", "вэ'б"),
    ("app", "э'пп"),
];

/// Latin all-capital words read as words, not spelled.
const LATIN_WORD_ACR: &[&str] = &["NASA", "NATO", "UNESCO", "LASER", "OPEC", "FIFA", "UEFA", "AIDS", "OK", "VIP", "WIFI", "GOOGLE", "LINUX", "IKEA", "SIM"];

/// Cyrillic acronyms read letter by letter.
const SPELLED: &[&str] = &[
    "РФ", "МГУ", "ФСБ", "ВВП", "СМИ", "ЕГЭ", "ЖКХ", "ЦСКА", "РЖД", "ЦРУ", "ФБР", "ООО", "ОАО", "ЗАО", "ИП", "КГБ", "СНГ", "ЕС", "НДС", "ИНН", "ДТП", "ТЦ", "ПК", "ОС", "ИИ", "ВК", "МВД", "МЧС", "УК", "ГИБДД", "ФИО", "ЧП", "ТВ", "ЦБ", "ВТБ", "РАО", "ПДД", "ГТО", "ОГЭ", "ВОЗ", "МФЦ", "ЗОЖ", "БАД", "НИИ", "ЦК", "КПСС", "СССР", "РСФСР", "ООН", "ЮАР", "ОАЭ", "РПЦ", "ВДНХ", "МКАД", "ГМО", "ПВО", "ВВС", "ВМФ", "ДНК", "РНК", "МРТ", "КТ", "ЭКГ", "ВИЧ",
];

const MONTH_WORDS: [&str; 12] = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"];

/// Feminine nouns (nominative and genitive singular) that make "1" and "2" feminine.
const FEM: &[&str] = &[
    "книга", "книги", "ручка", "ручки", "минута", "минуты", "секунда", "секунды", "неделя", "недели", "страница", "страницы", "тысяча", "тысячи", "копейка", "копейки", "рука", "руки", "нога", "ноги", "женщина", "женщины", "девушка", "девушки", "девочка", "девочки", "кошка", "кошки", "собака", "собаки", "машина", "машины", "комната", "комнаты", "квартира", "квартиры", "улица", "улицы", "школа", "школы", "работа", "работы", "семья", "семьи", "ночь", "ночи", "дверь", "двери", "вещь", "вещи", "проблема", "проблемы", "страна", "страны", "река", "реки", "гора", "горы", "лодка", "лодки", "чашка", "чашки", "ложка", "ложки", "вилка", "вилки", "тарелка", "тарелки", "бутылка", "бутылки", "банка", "банки", "коробка", "коробки", "сумка", "сумки", "лампа", "лампы", "точка", "точки", "строка", "строки", "задача", "задачи", "причина", "причины", "версия", "версии", "станция", "станции", "остановка", "остановки", "ошибка", "ошибки", "команда", "команды", "группа", "группы", "песня", "песни", "статья", "статьи", "глава", "главы", "часть", "части", "доля", "доли", "порция", "порции", "таблетка", "таблетки", "ступенька", "ступеньки", "картинка", "картинки", "фотография", "фотографии", "модель", "модели", "функция", "функции", "запись", "записи", "сессия", "сессии", "палка", "палки", "клетка", "клетки", "буква", "буквы", "цифра", "цифры", "цена", "цены", "стена", "стены", "ветка", "ветки", "дорога", "дороги", "вода", "воды", "сестра", "сестры", "мама", "мамы", "бабушка", "бабушки", "подруга", "подруги", "учительница", "учительницы", "таблица", "таблицы", "ячейка", "ячейки", "кнопка", "кнопки", "папка", "папки", "вкладка", "вкладки", "ссылка", "ссылки", "сторона", "стороны", "очередь", "очереди", "позиция", "позиции", "полоса", "полосы", "тонна", "тонны", "штука", "штуки", "пара", "пары", "капля", "капли", "ложь", "лжи",
];

const NEUT: &[&str] = &["окно", "слово", "яблоко", "место", "дело", "время", "имя", "море", "поле", "здание", "письмо", "число", "лето", "утро", "платье", "кресло", "зеркало", "молоко", "масло", "сердце", "солнце", "облако", "озеро", "ухо", "яйцо", "колесо", "ведро", "пятно", "кольцо", "лицо", "тело", "мясо", "пианино", "кино", "метро", "такси", "кафе", "пальто", "радио", "видео", "фото", "интервью", "меню"];

const ORD_CTX_PREV: &[&str] = &["глава", "часть", "том", "раздел", "пункт", "этап", "акт", "съезд", "класс", "курс", "уровень", "тип", "категория", "группа", "формула", "формуле", "олимпиада", "олимпиаде", "сезон", "сезоне"];

// ------------------------------------------------------------------------------------ cleaning and tokens

fn is_cyr(c: char) -> bool {
    ('а'..='я').contains(&c) || c == 'ё' || ('А'..='Я').contains(&c) || c == 'Ё'
}

fn is_cyr_vowel(c: char) -> bool {
    matches!(c, 'а' | 'е' | 'ё' | 'и' | 'о' | 'у' | 'ы' | 'э' | 'ю' | 'я' | 'А' | 'Е' | 'Ё' | 'И' | 'О' | 'У' | 'Ы' | 'Э' | 'Ю' | 'Я')
}

fn push_composed(out: &mut Vec<char>, c: char) {
    if c == '\u{306}' {
        if let Some(&b) = out.last() {
            if b == 'и' || b == 'И' {
                let l = out.len();
                out[l - 1] = if b == 'и' { 'й' } else { 'Й' };
            }
        }
        return;
    }
    if c == '\u{308}' {
        if let Some(&b) = out.last() {
            if b == 'е' || b == 'Е' {
                let l = out.len();
                out[l - 1] = if b == 'е' { 'ё' } else { 'Ё' };
            }
        }
        return;
    }
    if c == '\u{301}' {
        if let Some(&b) = out.last() {
            if is_cyr_vowel(b) {
                out.push(c);
            }
        }
        return;
    }
    if ('\u{300}'..='\u{36f}').contains(&c) {
        return;
    }
    out.push(c);
}

/// The characters of the text (the case is kept: acronyms need it); refuses a text above `MAX_TEXT_CHARS`.
pub(crate) fn clean(text: &str) -> Result<Vec<char>, String> {
    let mut count = 0usize;
    let mut out: Vec<char> = Vec::new();
    for c in text.chars() {
        count += 1;
        if count > MAX_TEXT_CHARS {
            return Err(ERR_TEXT_TOO_LONG.to_string());
        }
        push_composed(&mut out, c);
    }
    Ok(out)
}

fn finish_token(toks: &mut Vec<String>, cur: &mut String) {
    if cur.is_empty() {
        return;
    }
    if cur.chars().all(|c| c == '-') {
        toks.push("\u{2014}".to_string());
        cur.clear();
    } else {
        toks.push(std::mem::take(cur));
    }
}

/// Whitespace separated chunks; quotes vanish, brackets and dashes become tokens of their own, two or more
/// line breaks become the paragraph token "\n". An apostrophe right after a Cyrillic vowel and before a Cyrillic
/// letter is a stress mark.
fn tokens(chars: &[char]) -> Vec<String> {
    let mut toks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut nl = 0usize;
    let mut in_ws = false;
    let n = chars.len();
    let mut idx = 0usize;
    while idx < n {
        let c = chars[idx];
        idx += 1;
        match c {
            '\'' => {
                let prev_vowel = cur.chars().last().map_or(false, is_cyr_vowel);
                let next_cyr = idx < n && is_cyr(chars[idx]);
                if prev_vowel && next_cyr {
                    cur.push('\u{301}');
                }
                continue;
            }
            '\u{2018}' | '\u{2019}' | '\u{201c}' | '\u{201d}' | '"' | '`' | '\u{ab}' | '\u{bb}' | '\u{201e}' => continue,
            '(' | ')' | '[' | ']' | '{' | '}' => {
                if in_ws && nl >= 2 {
                    toks.push("\n".to_string());
                }
                finish_token(&mut toks, &mut cur);
                toks.push(",".to_string());
                in_ws = false;
                continue;
            }
            '\u{2212}' => {
                cur.push('-');
                if in_ws {
                    in_ws = false;
                }
                continue;
            }
            '\u{2013}' | '\u{2014}' => {
                let between_digits = cur.chars().last().map_or(false, |l| l.is_ascii_digit()) && idx < n && chars[idx].is_ascii_digit();
                if between_digits {
                    cur.push('-');
                    continue;
                }
                if in_ws && nl >= 2 {
                    toks.push("\n".to_string());
                }
                finish_token(&mut toks, &mut cur);
                toks.push("\u{2014}".to_string());
                in_ws = false;
                continue;
            }
            '\u{2026}' => {
                cur.push('.');
                continue;
            }
            _ => {}
        }
        if c.is_whitespace() {
            if !in_ws {
                finish_token(&mut toks, &mut cur);
                in_ws = true;
                nl = 0;
            }
            if c == '\n' {
                nl += 1;
            }
        } else {
            if in_ws {
                if nl >= 2 {
                    toks.push("\n".to_string());
                }
                in_ws = false;
            }
            if c.is_control() {
                finish_token(&mut toks, &mut cur);
                continue;
            }
            cur.push(c);
        }
    }
    finish_token(&mut toks, &mut cur);
    toks
}

fn is_pause_char(c: char) -> bool {
    matches!(c, '.' | ',' | ';' | ':' | '?' | '!' | '\u{2014}')
}

/// (core, trailing pause marks without repeats). A sign right before a digit stays in the core.
fn split_token(t: &str) -> (String, String) {
    let ch: Vec<char> = t.chars().collect();
    let mut a = 0;
    while a < ch.len() {
        let c = ch[a];
        let sign = matches!(c, '-' | '+') && a + 1 < ch.len() && ch[a + 1].is_ascii_digit();
        if sign {
            break;
        }
        if matches!(c, '-' | '*' | '#' | '_' | '.' | ',' | ';' | ':' | '?' | '!' | '~' | '^' | '|' | '\\' | '<' | '>' | '+' | '\u{bf}' | '\u{a1}') {
            a += 1;
        } else {
            break;
        }
    }
    let mut b = ch.len();
    while b > a && (is_pause_char(ch[b - 1]) || matches!(ch[b - 1], '-' | '*' | '#' | '_' | '~' | '^' | '|' | '\\')) {
        b -= 1;
    }
    let core: String = ch[a..b].iter().collect();
    let mut trail = String::new();
    let marks: Vec<char> = if a >= b { ch.iter().copied().filter(|c| is_pause_char(*c)).collect() } else { ch[b..].iter().copied().filter(|c| is_pause_char(*c)).collect() };
    for c in marks {
        if !trail.ends_with(c) {
            trail.push(c);
        }
    }
    (core, trail)
}

fn add(res: &mut String, w: &str) {
    if w.is_empty() {
        return;
    }
    if !res.is_empty() && !res.ends_with(' ') && !res.ends_with('\n') {
        res.push(' ');
    }
    for c in w.chars() {
        if c == '\'' {
            res.push('\u{301}');
        } else {
            res.push(c);
        }
    }
}

fn punct(res: &mut String, c: char) {
    if res.is_empty() || res.ends_with(c) || res.ends_with('\n') {
        return;
    }
    res.push(c);
}

/// The word of a token for the lookahead: lowercase, no trailing marks, no stress marks, and whether a dot followed.
fn word_of(raw: &str) -> (String, bool) {
    let t = raw.trim_end_matches(|c: char| matches!(c, ',' | ';' | ':' | '?' | '!'));
    let dot = t.ends_with('.');
    let t = t.trim_end_matches('.');
    let w: String = t.to_lowercase().chars().filter(|c| *c != '\u{301}').collect();
    (w, dot)
}

// ------------------------------------------------------------------------------------ context helpers

fn case_for_number(prev: &str) -> Case {
    match prev {
        "до" | "от" | "из" | "у" | "без" | "для" | "около" | "после" | "вместо" | "кроме" | "возле" | "против" | "свыше" | "менее" | "более" | "с" | "со" | "среди" | "порядка" | "из-за" => Case::Gen,
        "к" | "ко" | "благодаря" | "согласно" => Case::Dat,
        "над" | "перед" | "между" => Case::Ins,
        "о" | "об" | "обо" | "при" => Case::Prep,
        _ => Case::Nom,
    }
}

fn date_case(prev: &str) -> Case {
    match prev {
        "сегодня" | "завтра" | "вчера" | "дата" | "число" | "числа" | "на" | "в" | "за" => Case::Nom,
        "к" | "ко" => Case::Dat,
        _ => Case::Gen,
    }
}

fn year_case_abbr(prev: &str) -> Case {
    match prev {
        "в" | "во" | "на" | "о" | "об" | "при" => Case::Prep,
        "с" | "со" | "до" | "от" | "из" | "после" | "около" | "для" | "без" | "у" | "до-" => Case::Gen,
        "к" | "ко" => Case::Dat,
        _ => Case::Nom,
    }
}

fn guess_gender(word: &str) -> Gender {
    if FEM.contains(&word) {
        Gender::F
    } else if NEUT.contains(&word) {
        Gender::N
    } else {
        Gender::M
    }
}

fn ordinal_suffix(suf: &str, prev: &str) -> Option<(Gender, Case)> {
    let prepish = matches!(prev, "в" | "во" | "на" | "о" | "об" | "при");
    Some(match suf {
        "й" | "ый" | "ий" | "ой" => (Gender::M, Case::Nom),
        "я" | "ая" | "яя" => (Gender::F, Case::Nom),
        "е" | "ое" | "ее" => (Gender::N, Case::Nom),
        "го" | "ого" | "его" => (Gender::M, Case::Gen),
        "му" | "ому" | "ему" => (Gender::M, Case::Dat),
        "м" | "ым" | "им" => {
            if prepish {
                (Gender::M, Case::Prep)
            } else {
                (Gender::M, Case::Ins)
            }
        }
        "ом" | "ем" => (Gender::M, Case::Prep),
        "ую" | "юю" => (Gender::F, Case::Acc),
        "ей" => (Gender::F, Case::Gen),
        "х" | "ых" | "их" => (Gender::P, Case::Gen),
        "ые" | "ие" => (Gender::P, Case::Nom),
        "ыми" | "ими" => (Gender::P, Case::Ins),
        _ => return None,
    })
}

// ------------------------------------------------------------------------------------ Latin

fn latin_spell(w: &str) -> String {
    let mut v: Vec<&str> = Vec::new();
    for c in w.chars() {
        if c.is_ascii_alphabetic() {
            v.push(LATIN_NAMES[(c.to_ascii_lowercase() as u8 - b'a') as usize]);
        }
    }
    v.join(" ")
}

fn is_lat_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

/// A simple English-like respelling of a lowercase Latin word into Cyrillic, with one stress mark; an empty string
/// for a word without a vowel (the caller spells it).
pub(crate) fn latin_word(w: &str) -> String {
    if let Some((_, r)) = LATIN_EXC.iter().find(|(k, _)| *k == w) {
        return r.to_string();
    }
    let c: Vec<char> = w.chars().filter(|x| x.is_ascii_lowercase()).collect();
    let n = c.len();
    if n == 0 || n > 40 || !c.iter().any(|&x| is_lat_vowel(x)) {
        return String::new();
    }
    let drop_e = n >= 3 && c[n - 1] == 'e' && !is_lat_vowel(c[n - 2]) && c[..n - 1].iter().any(|&x| is_lat_vowel(x));
    let limit = if drop_e { n - 1 } else { n };
    let mut pieces: Vec<(String, bool)> = Vec::new();
    let mut i = 0usize;
    while i < limit {
        let end = (i + 4).min(limit);
        let w4: String = c[i..end].iter().collect();
        let ch = c[i];
        let (txt, vowel, adv): (&str, bool, usize) = if w4.starts_with("tion") {
            ("шн", false, 4)
        } else if w4.starts_with("sion") {
            ("жн", false, 4)
        } else if w4.starts_with("igh") {
            ("ай", true, 3)
        } else if w4.starts_with("tch") {
            ("ч", false, 3)
        } else if w4.starts_with("dge") {
            ("дж", false, 3)
        } else if w4.starts_with("sch") {
            ("ск", false, 3)
        } else if w4.starts_with("th") {
            ("с", false, 2)
        } else if w4.starts_with("sh") {
            ("ш", false, 2)
        } else if w4.starts_with("ch") {
            ("ч", false, 2)
        } else if w4.starts_with("ph") {
            ("ф", false, 2)
        } else if w4.starts_with("ck") {
            ("к", false, 2)
        } else if w4.starts_with("qu") {
            ("кв", false, 2)
        } else if w4.starts_with("wh") {
            ("в", false, 2)
        } else if w4.starts_with("wr") {
            ("р", false, 2)
        } else if w4.starts_with("kn") && i == 0 {
            ("н", false, 2)
        } else if w4.starts_with("gh") {
            if i == 0 {
                ("г", false, 2)
            } else {
                ("", false, 2)
            }
        } else if w4.starts_with("ng") {
            ("нг", false, 2)
        } else if w4.starts_with("oo") {
            ("у", true, 2)
        } else if w4.starts_with("ee") || w4.starts_with("ea") || w4.starts_with("ie") {
            ("и", true, 2)
        } else if w4.starts_with("ai") || w4.starts_with("ay") || w4.starts_with("ei") || w4.starts_with("ey") {
            ("эй", true, 2)
        } else if w4.starts_with("oa") {
            ("оу", true, 2)
        } else if w4.starts_with("ou") || w4.starts_with("ow") {
            ("ау", true, 2)
        } else if w4.starts_with("oi") || w4.starts_with("oy") {
            ("ой", true, 2)
        } else if w4.starts_with("au") || w4.starts_with("aw") {
            ("о", true, 2)
        } else if w4.starts_with("ue") || w4.starts_with("ew") {
            ("ю", true, 2)
        } else if i + 1 < limit && c[i + 1] == ch && !is_lat_vowel(ch) {
            ("", false, 1) // a doubled consonant: the second copy gives the sound
        } else if drop_e && i + 3 == n && is_lat_vowel(ch) && !is_lat_vowel(c[i + 1]) {
            // vowel + consonant + silent e: the long vowel
            match ch {
                'a' => ("эй", true, 1),
                'e' => ("и", true, 1),
                'i' | 'y' => ("ай", true, 1),
                'o' => ("оу", true, 1),
                _ => ("ю", true, 1),
            }
        } else {
            match ch {
                'a' => ("а", true, 1),
                'e' => ("э", true, 1),
                'i' => ("и", true, 1),
                'o' => ("о", true, 1),
                'u' => ("а", true, 1),
                'y' => {
                    if i == 0 && i + 1 < limit && is_lat_vowel(c[i + 1]) {
                        ("й", false, 1)
                    } else {
                        ("и", true, 1)
                    }
                }
                'b' => ("б", false, 1),
                'c' => {
                    if i + 1 < limit && matches!(c[i + 1], 'e' | 'i' | 'y') {
                        ("с", false, 1)
                    } else {
                        ("к", false, 1)
                    }
                }
                'd' => ("д", false, 1),
                'f' => ("ф", false, 1),
                'g' => {
                    if i + 1 < limit && matches!(c[i + 1], 'e' | 'i' | 'y') {
                        ("дж", false, 1)
                    } else {
                        ("г", false, 1)
                    }
                }
                'h' => ("х", false, 1),
                'j' => ("дж", false, 1),
                'k' => ("к", false, 1),
                'l' => ("л", false, 1),
                'm' => ("м", false, 1),
                'n' => ("н", false, 1),
                'p' => ("п", false, 1),
                'q' => ("к", false, 1),
                'r' => ("р", false, 1),
                's' => {
                    if i > 0 && is_lat_vowel(c[i - 1]) && i + 1 < limit && is_lat_vowel(c[i + 1]) {
                        ("з", false, 1)
                    } else {
                        ("с", false, 1)
                    }
                }
                't' => ("т", false, 1),
                'v' => ("в", false, 1),
                'w' => ("в", false, 1),
                'x' => ("кс", false, 1),
                'z' => ("з", false, 1),
                _ => ("", false, 1),
            }
        };
        if !txt.is_empty() {
            pieces.push((txt.to_string(), vowel));
        }
        i += adv.max(1);
    }
    let nv = pieces.iter().filter(|p| p.1).count();
    if nv == 0 {
        return String::new();
    }
    let target = if nv <= 2 { 0 } else { nv - 2 };
    let mut out = String::new();
    let mut seen = 0usize;
    for (t, v) in &pieces {
        if *v && seen == target {
            let mut first = true;
            for ch in t.chars() {
                out.push(ch);
                if first {
                    out.push('\'');
                    first = false;
                }
            }
        } else {
            out.push_str(t);
        }
        if *v {
            seen += 1;
        }
    }
    out
}

/// A run of Latin letters inside a token: an all-capital run of 2+ letters is spelled (or read as a word when it
/// is in the short list), any other run is respelled; a run without vowels is spelled.
fn latin_run(run: &str) -> String {
    let upper = run.len() >= 2 && run.chars().all(|c| c.is_ascii_uppercase());
    if upper {
        if LATIN_WORD_ACR.contains(&run) {
            let w = latin_word(&run.to_lowercase());
            if !w.is_empty() {
                return w;
            }
        }
        return latin_spell(run);
    }
    if run.chars().count() == 1 {
        return latin_spell(run);
    }
    let w = latin_word(&run.to_lowercase());
    if w.is_empty() {
        latin_spell(run)
    } else {
        w
    }
}

// ------------------------------------------------------------------------------------ symbols, URLs

fn symbol_word(c: char) -> Option<&'static str> {
    Some(match c {
        '&' => "и",
        '+' => "плюс",
        '=' => "ра'вно",
        '%' => "проце'нт",
        '@' => "соба'ка",
        '#' => "решётка",
        '/' => "слэш",
        '\\' => "обра'тный слэш",
        '*' => "звёздочка",
        '\u{b0}' => "гра'дус",
        '\u{2116}' => "но'мер",
        '\u{a7}' => "параграф",
        '<' => "ме'ньше",
        '>' => "бо'льше",
        '\u{d7}' => "умно'жить на",
        '\u{f7}' => "раздели'ть на",
        '~' => "приме'рно",
        '$' => "до'ллар",
        '\u{20ac}' => "е'вро",
        '\u{20bd}' => "рубль'",
        '\u{a3}' => "фунт",
        '\u{a5}' => "ие'на",
        '\u{20b4}' => "гри'вна",
        '_' => "ни'жнее подчёркивание",
        '\u{a9}' => "копира'йт",
        _ => return None,
    })
}

fn read_symbolic(core: &str) -> String {
    let mut s: &str = core;
    for pre in ["https://", "http://", "ftp://", "mailto:"] {
        let head_ok = s.get(..pre.len()).map_or(false, |h| h.eq_ignore_ascii_case(pre));
        if head_ok {
            s = &s[pre.len()..];
            break;
        }
    }
    let ch: Vec<char> = s.chars().collect();
    let mut words: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < ch.len() {
        let c = ch[i];
        if c.is_ascii_alphabetic() {
            let st = i;
            while i < ch.len() && ch[i].is_ascii_alphabetic() {
                i += 1;
            }
            let run: String = ch[st..i].iter().collect();
            let low = run.to_lowercase();
            if low == "www" {
                words.push("три да'бл-ю'".to_string());
            } else if low.len() >= 3 || LATIN_EXC.iter().any(|(k, _)| *k == low) {
                let w = latin_word(&low);
                if w.is_empty() {
                    words.push(latin_spell(&low));
                } else {
                    words.push(w);
                }
            } else {
                words.push(latin_spell(&low));
            }
        } else if c.is_ascii_digit() {
            let st = i;
            while i < ch.len() && ch[i].is_ascii_digit() {
                i += 1;
            }
            let run: String = ch[st..i].iter().collect();
            words.push(num::digits_words(&run));
        } else if is_cyr(c) {
            let st = i;
            while i < ch.len() && (is_cyr(ch[i]) || ch[i] == '\u{301}') {
                i += 1;
            }
            let run: String = ch[st..i].iter().collect();
            words.push(run.to_lowercase());
        } else {
            i += 1;
            let w = match c {
                '.' => "то'чка",
                '/' => "слэш",
                '-' => "дефи'с",
                '_' => "ни'жнее подчёркивание",
                '@' => "соба'ка",
                ':' => "двоето'чие",
                '?' => "знак вопро'са",
                '=' => "ра'вно",
                '&' => "амперса'нд",
                '#' => "решётка",
                '%' => "проце'нт",
                '+' => "плюс",
                _ => "",
            };
            if !w.is_empty() {
                words.push(w.to_string());
            }
        }
    }
    words.join(" ")
}

fn is_email(core: &str) -> bool {
    match core.find('@') {
        Some(at) => at > 0 && at + 1 < core.len() && core[at + 1..].contains('.') && !core[at + 1..].starts_with('.') && !core.contains(' '),
        None => false,
    }
}

fn is_url(core: &str) -> bool {
    let low = core.to_lowercase();
    if low.contains("://") || low.starts_with("www.") {
        return true;
    }
    const TLDS: &[&str] = &["ru", "com", "org", "net", "su", "io", "info", "ua", "by", "kz", "de", "uk", "us", "edu", "gov", "ai", "dev", "app", "me", "tv", "cc", "biz", "pt", "br", "fr", "es", "it"];
    if let Some(dot) = low.rfind('.') {
        let label = &low[dot + 1..];
        let head = &low[..dot];
        if head.len() >= 2 && TLDS.contains(&label) && head.chars().all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '/' || c == '_') && head.chars().any(|c| c.is_ascii_alphabetic()) {
            return true;
        }
    }
    false
}

// ------------------------------------------------------------------------------------ numbers

fn plain_words(digits: &str, g: Gender, c: Case) -> String {
    if digits.len() > 1 && digits.starts_with('0') {
        return num::digits_words(digits);
    }
    num::number_words_gc(digits, g, c).unwrap_or_else(|| num::digits_words(digits))
}

/// (integer digits, fraction digits) of a numeric text with one separator; a dot with exactly three digits after
/// it (and at most three before) and several dots with groups of three are thousands separators.
fn split_decimal(numeric: &str) -> Option<(String, Option<String>)> {
    if numeric.chars().all(|c| c.is_ascii_digit()) {
        return Some((numeric.to_string(), None));
    }
    let comma = numeric.matches(',').count();
    let dots = numeric.matches('.').count();
    if comma == 0 && dots == 0 {
        return None;
    }
    if comma == 1 && dots == 0 {
        let (a, b) = numeric.split_once(',')?;
        if a.chars().all(|c| c.is_ascii_digit()) && b.chars().all(|c| c.is_ascii_digit()) && !a.is_empty() && !b.is_empty() {
            return Some((a.to_string(), Some(b.to_string())));
        }
        return None;
    }
    if comma == 0 && dots >= 1 {
        let parts: Vec<&str> = numeric.split('.').collect();
        if !parts.iter().all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit())) {
            return None;
        }
        let thousands = parts.len() >= 2 && parts[0].len() <= 3 && !parts[0].starts_with('0') && parts[1..].iter().all(|p| p.len() == 3);
        if thousands {
            return Some((parts.concat(), None));
        }
        if parts.len() == 2 {
            return Some((parts[0].to_string(), Some(parts[1].to_string())));
        }
    }
    None
}

fn parse_date(numeric: &str) -> Option<(u64, u64, Option<u64>)> {
    let sep = if numeric.contains('.') {
        '.'
    } else if numeric.contains('/') {
        '/'
    } else if numeric.contains('-') {
        '-'
    } else {
        return None;
    };
    let parts: Vec<&str> = numeric.split(sep).collect();
    if parts.len() != 3 || !parts.iter().all(|p| !p.is_empty() && p.len() <= 4 && p.chars().all(|c| c.is_ascii_digit())) {
        return None;
    }
    let v: Vec<u64> = parts.iter().map(|p| p.parse::<u64>().unwrap_or(0)).collect();
    let (d, m, y, ylen) = if parts[0].len() == 4 { (v[2], v[1], v[0], 4) } else { (v[0], v[1], v[2], parts[2].len()) };
    if !(1..=31).contains(&d) || !(1..=12).contains(&m) {
        return None;
    }
    if sep == '-' && parts[0].len() != 4 && ylen != 4 {
        return None;
    }
    let year = match ylen {
        4 => {
            if !(1000..=2999).contains(&y) {
                return None;
            }
            y
        }
        2 => {
            if y <= 49 {
                2000 + y
            } else {
                1900 + y
            }
        }
        _ => return None,
    };
    Some((d, m, Some(year)))
}

fn find_unit(key: &str) -> Option<&'static UnitRow> {
    UNIT_TBL.iter().find(|(keys, _, _)| keys.contains(&key))
}

fn find_cur(key: &str) -> Option<&'static Cur> {
    CURS.iter().find(|c| c.keys.contains(&key))
}

fn find_scale(key: &str) -> Option<&'static (&'static [&'static str], [&'static str; 3], Gender)> {
    SCALES.iter().find(|s| s.0.contains(&key))
}

/// An amount of money in words. `int` and `frac` are digit strings; the scale (тыс, млн ...) comes before the currency.
fn money_words(cur: &Cur, int: &str, frac: Option<&str>, scale: Option<&(&'static [&'static str], [&'static str; 3], Gender)>) -> Option<String> {
    let n = num::parse_digits(int)?;
    if let Some((_, forms, g)) = scale {
        let head = match frac {
            Some(f) => num::decimal_words(int, f)?,
            None => num::cardinal_words(n, *g, Case::Nom),
        };
        let form = if frac.is_some() { forms[1] } else { forms[num::plural_class(n)] };
        return Some(format!("{} {} {}", head, form, cur.main[2]));
    }
    let fr = match frac {
        None => None,
        Some(f) => {
            if f.len() > 2 {
                return None;
            }
            let v = num::parse_digits(f)?;
            Some(if f.len() == 1 { v * 10 } else { v })
        }
    };
    let mut s = format!("{} {}", num::cardinal_words(n, cur.mg, Case::Nom), cur.main[num::plural_class(n)]);
    if let Some(v) = fr {
        if v > 0 && !cur.sub[0].is_empty() {
            s.push_str(&format!(" {} {}", num::cardinal_words(v, cur.sg, Case::Nom), cur.sub[num::plural_class(v)]));
        }
    }
    Some(s)
}

fn year_like(int: &str) -> Option<u64> {
    if int.len() == 4 {
        let y = int.parse::<u64>().ok()?;
        if (1000..=2999).contains(&y) {
            return Some(y);
        }
    }
    None
}

/// The number at the start of a token, with what follows it. Returns the words and how many following tokens were used.
fn number_token(core: &str, rest: &[String], prev: &str) -> Option<(String, usize)> {
    let ch: Vec<char> = core.chars().collect();
    if ch.is_empty() {
        return None;
    }
    let mut i = 0usize;
    let mut cur_prefix: Option<char> = None;
    if matches!(ch[0], '$' | '\u{20ac}' | '\u{a3}' | '\u{a5}' | '\u{20bd}' | '\u{20b4}') && ch.len() > 1 && ch[1].is_ascii_digit() {
        cur_prefix = Some(ch[0]);
        i = 1;
    }
    let mut neg = false;
    let mut plus = false;
    if i + 1 < ch.len() && matches!(ch[i], '-' | '+') && ch[i + 1].is_ascii_digit() {
        neg = ch[i] == '-';
        plus = ch[i] == '+';
        i += 1;
    }
    if i >= ch.len() || !ch[i].is_ascii_digit() {
        return None;
    }
    let start = i;
    let mut j = i;
    while j < ch.len() {
        if ch[j].is_ascii_digit() {
            j += 1;
        } else if matches!(ch[j], '.' | ',' | ':' | '/' | '-') && j > start && j + 1 < ch.len() && ch[j + 1].is_ascii_digit() && ch[j - 1].is_ascii_digit() {
            j += 1;
        } else {
            break;
        }
    }
    let numeric: String = ch[start..j].iter().collect();
    let suffix: String = ch[j..].iter().collect();
    let sign = if neg {
        "минус "
    } else if plus {
        "плюс "
    } else {
        ""
    };
    let digits_only: String = numeric.chars().filter(|c| c.is_ascii_digit()).collect();

    // the longest digit strings and phone numbers: digit by digit
    if numeric.chars().all(|c| c.is_ascii_digit()) && (plus && digits_only.len() >= 7 || digits_only.len() > 19) {
        return Some((format!("{}{}", sign, num::digits_words(&digits_only)), 0));
    }
    // a date 31.12.2026, 31/12/2026, 31-12-2026, 2026-12-31
    if numeric.matches(|c: char| c == '.' || c == '/' || c == '-').count() == 2 && suffix.is_empty() {
        if let Some((d, m, y)) = parse_date(&numeric) {
            let cs = date_case(prev);
            if let Some(w) = num::date_words(d, m, y, cs) {
                return Some((w, 0));
            }
        }
    }
    // a phone number with hyphens
    if numeric.contains('-') && numeric.matches('-').count() >= 2 && digits_only.len() >= 7 && digits_only.len() <= 15 {
        let parts: Vec<&str> = numeric.split('-').collect();
        if parts.iter().all(|p| p.len() <= 4) {
            let mut v: Vec<String> = Vec::new();
            for p in parts {
                if p.starts_with('0') || p.len() == 1 {
                    v.push(num::digits_words(p));
                } else {
                    v.push(plain_words(p, Gender::M, Case::Nom));
                }
            }
            return Some((format!("{}{}", sign, v.join(" ")), 0));
        }
    }
    // a time 10:30, 10:30:15
    if numeric.contains(':') {
        let parts: Vec<&str> = numeric.split(':').collect();
        if (parts.len() == 2 || parts.len() == 3) && parts.iter().all(|p| p.len() <= 2 && !p.is_empty()) {
            let h: u64 = parts[0].parse().ok()?;
            let m: u64 = parts[1].parse().ok()?;
            let s: Option<u64> = if parts.len() == 3 { Some(parts[2].parse().ok()?) } else { None };
            if let Some(w) = num::time_words(h, m, s) {
                return Some((w, 0));
            }
        }
        return None;
    }
    // a simple fraction 3/4
    if numeric.contains('/') {
        let parts: Vec<&str> = numeric.split('/').collect();
        if parts.len() == 2 && parts[0].len() <= 3 && parts[1].len() <= 2 && suffix.is_empty() {
            let a: u64 = parts[0].parse().ok()?;
            let b: u64 = parts[1].parse().ok()?;
            if let Some(w) = num::fraction_words(a, b) {
                return Some((format!("{}{}", sign, w), 0));
            }
        }
        return None;
    }
    // a range 10-20
    if numeric.contains('-') {
        let parts: Vec<&str> = numeric.split('-').collect();
        if parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty() {
            let a = num::parse_digits(parts[0])?;
            let b = num::parse_digits(parts[1])?;
            let years = year_like(parts[0]).is_some() && year_like(parts[1]).is_some();
            let (ga, gb) = if years {
                (num::ordinal_words(a, Gender::M, Case::Gen), num::ordinal_words(b, Gender::M, Case::Gen))
            } else {
                (num::cardinal_words(a, Gender::M, Case::Gen), num::cardinal_words(b, Gender::M, Case::Gen))
            };
            let mut s = format!("от {} до {}", ga, gb);
            let mut used = 0usize;
            let utok = if !suffix.is_empty() {
                suffix.to_lowercase()
            } else if let Some(r) = rest.first() {
                used = 1;
                word_of(r).0
            } else {
                String::new()
            };
            if years && (utok == "гг" || utok == "г") {
                s.push_str(" годо'в");
            } else if utok == "%" {
                s.push_str(" проце'нтов");
            } else if let Some((_, f, _)) = find_unit(&utok) {
                s.push(' ');
                s.push_str(f[2]);
            } else if let Some(cur) = find_cur(&utok) {
                s.push(' ');
                s.push_str(cur.main[2]);
            } else {
                used = 0;
            }
            return Some((s, used));
        }
        return None;
    }
    // from here on a single number, with a decimal part or without
    let (int, frac) = split_decimal(&numeric)?;
    let n_opt = if frac.is_none() { num::parse_digits(&int) } else { None };
    let base_case = case_for_number(prev);

    // an ordinal suffix 5-й, 2026-го, or a compound adjective 5-летний
    if suffix.starts_with('-') && frac.is_none() {
        let suf: String = suffix.chars().skip(1).collect::<String>().to_lowercase();
        if let Some(n) = n_opt {
            if let Some((g, c)) = ordinal_suffix(&suf, prev) {
                return Some((format!("{}{}", sign, num::ordinal_words(n, g, c)), 0));
            }
            if suf.chars().count() >= 3 && suf.chars().all(|c| is_cyr(c)) && n < 1000 {
                return Some((format!("{}{}{}", sign, num::compound_prefix(n), suf), 0));
            }
        }
        return Some((format!("{}{}", sign, plain_words(&int, Gender::M, Case::Nom)), 0));
    }

    // what follows the number: a glued suffix or the next word
    let mut used = 0usize;
    let (utok, udot) = if !suffix.is_empty() {
        (suffix.to_lowercase(), false)
    } else if let Some(r) = rest.first() {
        used = 1;
        word_of(r)
    } else {
        (String::new(), false)
    };
    let _ = udot;
    let utok_s: &str = &utok;
    let has_decimal = frac.is_some();
    let num_words = |g: Gender, c: Case| -> String {
        match &frac {
            Some(f) => num::decimal_words(&int, f).unwrap_or_else(|| format!("{} запята'я {}", plain_words(&int, Gender::M, Case::Nom), num::digits_words(f))),
            None => plain_words(&int, g, c),
        }
    };

    // percent
    if utok_s == "%" || utok_s == "проц" {
        let form = match (&frac, n_opt) {
            (Some(_), _) => "проце'нта".to_string(),
            (None, Some(n)) => num::plural_form(n, ["проце'нт", "проце'нта", "проце'нтов"]),
            _ => "проце'нтов".to_string(),
        };
        return Some((format!("{}{} {}", sign, num_words(Gender::M, Case::Nom), form), used));
    }

    // money: a currency before the number, or after it (with a scale between)
    if let Some(sym) = cur_prefix {
        let key = sym.to_string();
        if let Some(cur) = find_cur(&key) {
            let mut u2 = 0usize;
            let mut scale: Option<&(&[&str], [&str; 3], Gender)> = None;
            if let Some(s) = find_scale(utok_s) {
                scale = Some(s);
                u2 = used;
            }
            if let Some(w) = money_words(cur, &int, frac.as_deref(), scale) {
                return Some((format!("{}{}", sign, w), u2));
            }
        }
    }
    if let Some(sc) = find_scale(utok_s) {
        // a scale word, then maybe a currency
        let cur_tok = rest.get(used).map(|r| word_of(r).0);
        if let Some(ct) = cur_tok {
            if let Some(cur) = find_cur(&ct) {
                if let Some(w) = money_words(cur, &int, frac.as_deref(), Some(sc)) {
                    return Some((format!("{}{}", sign, w), used + 1));
                }
            }
        }
        // no currency: the number and the scale word
        let (_, forms, g) = sc;
        let head = match &frac {
            Some(f) => num::decimal_words(&int, f).unwrap_or_default(),
            None => plain_words(&int, *g, Case::Nom),
        };
        let form = match (&frac, n_opt) {
            (Some(_), _) => forms[1].to_string(),
            (None, Some(n)) => forms[num::plural_class(n)].to_string(),
            _ => forms[2].to_string(),
        };
        return Some((format!("{}{} {}", sign, head, form), used));
    }
    if let Some(cur) = find_cur(utok_s) {
        if let Some(w) = money_words(cur, &int, frac.as_deref(), None) {
            return Some((format!("{}{}", sign, w), used));
        }
        let head = num_words(Gender::M, Case::Nom);
        return Some((format!("{}{} {}", sign, head, cur.main[1]), used));
    }

    // a day before a month: 31 декабря [2026 года]
    if let (Some(n), false) = (n_opt, suffix.starts_with('-')) {
        if (1..=31).contains(&n) && used == 1 && int.len() <= 2 {
            if let Some(m) = num::month_from_word(utok_s) {
                let cs = date_case(prev);
                let mut s = format!("{} {}", num::ordinal_words(n, Gender::N, cs), num::month_gen(m).unwrap_or(""));
                let mut consumed = 1usize;
                if let Some(yr) = rest.get(1) {
                    let yc = split_token(yr).0;
                    if let Some(y) = year_like(&yc) {
                        s.push(' ');
                        s.push_str(&num::ordinal_words(y, Gender::M, Case::Gen));
                        s.push_str(" го'да");
                        consumed = 2;
                        if let Some(nx) = rest.get(2) {
                            let w = word_of(nx).0;
                            if w == "года" || w == "г" {
                                consumed = 3;
                            }
                        }
                    }
                }
                return Some((s, consumed));
            }
        }
    }

    // a year with the word год or the abbreviation г.
    if let (Some(n), true) = (n_opt, int.len() == 4) {
        if year_like(&int).is_some() && !has_decimal {
            let yc: Option<Case> = match utok_s {
                "год" => Some(Case::Nom),
                "года" => Some(Case::Gen),
                "году" => Some(if matches!(prev, "в" | "во" | "на" | "о" | "об" | "при") { Case::Prep } else { Case::Dat }),
                "годом" => Some(Case::Ins),
                "годе" => Some(Case::Prep),
                "г" | "гг" if used == 1 || !suffix.is_empty() => Some(year_case_abbr(prev)),
                _ => None,
            };
            if let Some(c) = yc {
                return Some((format!("{}{}", sign, num::year_words(n, c)), used));
            }
        }
    }

    // units
    if let Some((_, forms, g)) = find_unit(utok_s) {
        let form = match (&frac, n_opt) {
            (Some(_), _) => forms[1].to_string(),
            (None, Some(n)) => {
                if base_case == Case::Gen {
                    if num::plural_class(n) == 0 {
                        forms[1].to_string()
                    } else {
                        forms[2].to_string()
                    }
                } else {
                    forms[num::plural_class(n)].to_string()
                }
            }
            _ => forms[2].to_string(),
        };
        let c = if base_case == Case::Gen { Case::Gen } else { Case::Nom };
        return Some((format!("{}{} {}", sign, num_words(*g, c), form), used));
    }

    // a plain number: the gender from the next word, the case from the previous one
    let next_word = rest.first().map(|r| word_of(r).0).unwrap_or_default();
    let g = guess_gender(&next_word);
    let c = base_case;
    // letters glued to the number that are not a unit (5G) are read after it
    let mut words = format!("{}{}", sign, num_words(g, c));
    if !suffix.is_empty() && !suffix.starts_with('-') {
        let tail_chars: Vec<char> = suffix.chars().collect();
        let tail = general(&tail_chars);
        if !tail.is_empty() {
            words.push(' ');
            words.push_str(&tail);
        }
    }
    Some((words, 0))
}

// ------------------------------------------------------------------------------------ words

fn is_all_upper_cyr(s: &str) -> bool {
    let letters: Vec<char> = s.chars().filter(|c| is_cyr(*c)).collect();
    letters.len() >= 2 && letters.iter().all(|c| c.is_uppercase()) && s.chars().all(|c| is_cyr(c) || c == '\u{301}' || c == '-')
}

fn cyr_spell(s: &str) -> String {
    let mut v: Vec<String> = Vec::new();
    for c in s.chars() {
        let l = c.to_lowercase().next().unwrap_or(c);
        if let Some(n) = cyr_letter_name(l) {
            v.push(n.to_string());
        }
    }
    v.join(" ")
}

fn acronym_words(s: &str) -> String {
    let up: String = s.chars().filter(|c| is_cyr(*c)).collect();
    if SPELLED.contains(&up.as_str()) {
        return cyr_spell(&up);
    }
    if !up.chars().any(|c| is_cyr_vowel(c)) {
        return cyr_spell(&up);
    }
    up.to_lowercase()
}

/// A token of letters (and hyphens); `None` when it has other characters.
fn word_token(core: &str, rest: &[String], prev: &str) -> Option<String> {
    let ch: Vec<char> = core.chars().collect();
    let all_cyr = ch.iter().all(|c| is_cyr(*c) || *c == '\u{301}' || *c == '-');
    if all_cyr {
        // Roman numerals are Latin, so not here; an acronym, or a plain word
        if is_all_upper_cyr(core) {
            let parts: Vec<String> = core.split('-').filter(|p| !p.is_empty()).map(|p| if is_all_upper_cyr(p) { acronym_words(p) } else { p.to_lowercase() }).collect();
            return Some(parts.join("-"));
        }
        let _ = (rest, prev);
        return Some(core.to_lowercase());
    }
    None
}

/// Roman numerals before "век" or in a numbering context.
fn roman_token(core: &str, rest: &[String], prev: &str) -> Option<(String, usize)> {
    if core.is_empty() || !core.chars().all(|c| matches!(c, 'I' | 'V' | 'X' | 'L' | 'C' | 'D' | 'M')) {
        return None;
    }
    let v = num::roman_value(core)?;
    let next = rest.first().map(|r| word_of(r)).unwrap_or_default();
    let century = next.0.starts_with("век") || next.0 == "в" && next.1 || next.0 == "вв" && next.1;
    let ivx = core.chars().all(|c| matches!(c, 'I' | 'V' | 'X'));
    let ctx = ORD_CTX_PREV.contains(&prev);
    if !(century || ctx || (ivx && core.len() >= 2)) {
        return None;
    }
    let mut c = Case::Nom;
    let mut used = 0usize;
    let mut tail = String::new();
    if century {
        used = 1;
        match next.0.as_str() {
            "века" => c = Case::Gen,
            "веке" => c = Case::Prep,
            "веку" => c = Case::Dat,
            "веком" => c = Case::Ins,
            "в" => {
                c = match prev {
                    "в" | "во" | "на" | "о" | "об" => Case::Prep,
                    "до" | "от" | "с" | "из" | "после" => Case::Gen,
                    _ => Case::Nom,
                }
            }
            "вв" => c = Case::Nom,
            _ => {}
        }
        // "век" itself stays in the text; the abbreviation is written out
        if next.0 == "в" {
            tail = match c {
                Case::Prep => " ве'ке".to_string(),
                Case::Gen => " ве'ка".to_string(),
                _ => " век".to_string(),
            };
        } else if next.0 == "вв" {
            tail = " века'".to_string();
        } else {
            used = 0;
        }
    }
    let g = if next.0 == "вв" { Gender::P } else { Gender::M };
    Some((format!("{}{}", num::ordinal_words(v, g, c), tail), used))
}

/// Anything else: Cyrillic words, Latin words, digit runs, a few symbols.
fn general(ch: &[char]) -> String {
    let mut res = String::new();
    let n = ch.len();
    let mut i = 0usize;
    while i < n {
        let c = ch[i];
        if is_cyr(c) || c == '\u{301}' {
            let st = i;
            while i < n && (is_cyr(ch[i]) || ch[i] == '\u{301}') {
                i += 1;
            }
            let w: String = ch[st..i].iter().collect();
            let up = is_all_upper_cyr(&w);
            add(&mut res, &if up { acronym_words(&w) } else { w.to_lowercase() });
        } else if c.is_ascii_alphabetic() {
            let st = i;
            while i < n && ch[i].is_ascii_alphabetic() {
                i += 1;
            }
            let run: String = ch[st..i].iter().collect();
            add(&mut res, &latin_run(&run));
        } else if c.is_ascii_digit() {
            let st = i;
            while i < n && (ch[i].is_ascii_digit() || ((ch[i] == ',' || ch[i] == '.') && i + 1 < n && ch[i + 1].is_ascii_digit() && i > st)) {
                i += 1;
            }
            let run: String = ch[st..i].iter().collect();
            match split_decimal(&run) {
                Some((int, Some(f))) => add(&mut res, &num::decimal_words(&int, &f).unwrap_or_else(|| num::digits_words(&run))),
                Some((int, None)) => add(&mut res, &plain_words(&int, Gender::M, Case::Nom)),
                None => add(&mut res, &num::digits_words(&run)),
            }
        } else {
            i += 1;
            if let Some(w) = symbol_word(c) {
                add(&mut res, w);
            }
        }
    }
    res
}

fn abbr_lookup(key: &str) -> Option<&'static str> {
    ABBR.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

/// An abbreviation at token `i` (possibly spread over two or three tokens: "т. д."): the words, the tokens used.
fn abbr_match(toks: &[String], i: usize) -> Option<(String, usize, String)> {
    let raw = &toks[i];
    let strip = |s: &str| -> (String, String) {
        let t = s.trim_end_matches(|c: char| matches!(c, ',' | ';' | ':' | '?' | '!'));
        let marks: String = s[t.len()..].chars().collect();
        (t.to_string(), marks)
    };
    let (t1, m1) = strip(raw);
    let low1 = t1.to_lowercase();
    // an abbreviation in capitals is an ordinary acronym, not an abbreviation; single letters only in lowercase
    let single = low1.chars().count() == 2 && low1.ends_with('.');
    let cased_ok = !single || t1 == low1;
    // spread over tokens
    if low1.ends_with('.') && low1.chars().count() <= 3 && cased_ok {
        if let Some(r2) = toks.get(i + 1) {
            let (t2, m2) = strip(r2);
            let low2 = t2.to_lowercase();
            if low2.ends_with('.') && low2.chars().count() <= 4 && m1.is_empty() {
                let cat2 = format!("{}{}", low1, low2);
                if let Some(w) = abbr_lookup(&cat2) {
                    return Some((w.to_string(), 2, m2));
                }
                if let Some(r3) = toks.get(i + 2) {
                    let (t3, m3) = strip(r3);
                    let low3 = t3.to_lowercase();
                    if low3.ends_with('.') && low3.chars().count() <= 3 && m2.is_empty() {
                        let cat3 = format!("{}{}", cat2, low3);
                        if let Some(w) = abbr_lookup(&cat3) {
                            return Some((w.to_string(), 3, m3));
                        }
                    }
                }
            }
        }
    }
    if cased_ok {
        if let Some(w) = abbr_lookup(&low1) {
            // lowercase words without a dot ("млн", "etc") need the whole token to be the key
            return Some((w.to_string(), 1, m1));
        }
    }
    None
}

/// Initials such as "А." or "А.С." followed by a capitalised word: the names of the letters.
fn initials(raw: &str, next: Option<&String>) -> Option<String> {
    let ch: Vec<char> = raw.chars().collect();
    if ch.len() < 2 || ch.len() % 2 != 0 {
        return None;
    }
    let mut names: Vec<String> = Vec::new();
    for k in 0..ch.len() / 2 {
        let l = ch[2 * k];
        let d = ch[2 * k + 1];
        if d != '.' || !is_cyr(l) || !l.is_uppercase() {
            return None;
        }
        let low = l.to_lowercase().next().unwrap_or(l);
        names.push(cyr_letter_name(low)?.to_string());
    }
    // a lone capital letter with a dot at the end of the text or before a capitalised word is an initial
    if let Some(nx) = next {
        let first = nx.chars().next()?;
        if !(is_cyr(first) && first.is_uppercase()) {
            return None;
        }
    }
    Some(names.join(" "))
}

/// One token as words. `rest` are the tokens after it (up to the next paragraph or dash); the second value is how many
/// of them were used.
fn handle(core: &str, rest: &[String], prev: &str) -> (String, usize) {
    if core.is_empty() {
        return (String::new(), 0);
    }
    let ch: Vec<char> = core.chars().collect();
    if ch.len() == 1 {
        if let Some(w) = symbol_word(ch[0]) {
            return (w.to_string(), 0);
        }
    }
    if ch[0] == '\u{2116}' {
        let mut k = 0usize;
        while k < ch.len() && ch[k] == '\u{2116}' {
            k += 1;
        }
        let tail: String = ch[k..].iter().collect();
        if tail.is_empty() {
            return ("но'мер".to_string(), 0);
        }
        // the tail starts with something that is not the sign, so this call recurses at most once
        let (w, u) = handle(&tail, rest, "");
        return (format!("но'мер {}", w), u);
    }
    if is_email(core) || is_url(core) {
        return (read_symbolic(core), 0);
    }
    if let Some(r) = number_token(core, rest, prev) {
        return r;
    }
    if let Some(r) = roman_token(core, rest, prev) {
        return r;
    }
    if let Some(w) = word_token(core, rest, prev) {
        return (w, 0);
    }
    // a Latin word with hyphens ("e-mail"): each piece by itself
    if ch.iter().all(|c| c.is_ascii_alphabetic() || *c == '-') {
        let parts: Vec<String> = core.split('-').filter(|p| !p.is_empty()).map(latin_run).collect();
        return (parts.join(" "), 0);
    }
    (general(&ch), 0)
}

/// The text as words and pause marks (see the module comment). Idempotent.
pub(crate) fn normalize_chars(chars: &[char]) -> String {
    let toks = merge_groups(tokens(chars));
    let mut out = String::new();
    let mut i = 0usize;
    let mut prev = String::new();
    while i < toks.len() {
        if toks[i] == "\n" {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push_str("\n\n");
            }
            i += 1;
            continue;
        }
        if toks[i] == "\u{2014}" {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push(' ');
                out.push('\u{2014}');
            }
            i += 1;
            continue;
        }
        // the tokens after this one, up to the next paragraph or dash
        let mut end = i + 1;
        while end < toks.len() && toks[end] != "\n" && toks[end] != "\u{2014}" {
            end += 1;
        }
        let view = &toks[i..end];
        // a symbol on its own ("+", "&", "=")
        {
            let rc: Vec<char> = toks[i].chars().collect();
            if rc.len() == 1 {
                if let Some(w) = symbol_word(rc[0]) {
                    add(&mut out, w);
                    prev = String::new();
                    i += 1;
                    continue;
                }
            }
        }
        // initials, then abbreviations
        if let Some(w) = initials(&strip_marks(&toks[i]), view.get(1)) {
            add(&mut out, &w);
            i += 1;
            continue;
        }
        if let Some((words, used, trail)) = abbr_match(view, 0) {
            add(&mut out, &words);
            let last_key: String = {
                let mut k = String::new();
                for t in view.iter().take(used) {
                    k.push_str(&strip_marks(t).to_lowercase());
                }
                k
            };
            let next_raw = view.get(used);
            let keep_dot = ENDERS.contains(&last_key.as_str()) && next_raw.map_or(true, |t| t.chars().next().map_or(true, |c| !c.is_lowercase() && !c.is_ascii_digit()));
            let mut tr: String = trail.chars().filter(|c| *c != '.').collect();
            if keep_dot || (trail.contains('.') && last_key.ends_with('.') && next_raw.is_none()) {
                tr.insert(0, '.');
            }
            for c in tr.chars() {
                punct(&mut out, c);
            }
            prev = last_key.trim_end_matches('.').to_string();
            i += used;
            continue;
        }
        let (core, _) = split_token(&toks[i]);
        let rest_view: &[String] = &view[1..];
        let (words, used) = handle(&core, rest_view, &prev);
        let last = &toks[i + used];
        let (last_core, mut trail) = split_token(last);
        // the dot of a unit abbreviation glued to a number ("5 км.") is not a sentence end when a lowercase word follows
        if used > 0 && trail.starts_with('.') && last_core.chars().count() <= 4 {
            let nxt = toks.get(i + used + 1);
            if nxt.map_or(false, |t| t.chars().next().map_or(false, |c| c.is_lowercase() || c.is_ascii_digit())) {
                trail.remove(0);
            }
        }
        add(&mut out, &words);
        for c in trail.chars() {
            if !words.is_empty() || !out.is_empty() {
                punct(&mut out, c);
            }
        }
        let lw: String = core.to_lowercase().chars().filter(|c| *c != '\u{301}').collect();
        prev = if used == 0 && lw.chars().all(|c| is_cyr(c) || c == '-') { lw } else { String::new() };
        i += 1 + used;
    }
    out.trim().to_string()
}

fn strip_marks(t: &str) -> String {
    t.trim_end_matches(|c: char| matches!(c, ',' | ';' | ':' | '?' | '!')).to_string()
}

/// "1 000 000" (groups of three digits separated by spaces) becomes the one token "1000000".
fn merge_groups(toks: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(toks.len());
    let n = toks.len();
    let mut i = 0usize;
    while i < n {
        let t = &toks[i];
        let lead_ok = !t.is_empty() && t.len() <= 3 && t.chars().all(|c| c.is_ascii_digit()) && !t.starts_with('0');
        if lead_ok {
            let mut merged = t.clone();
            let mut j = i + 1;
            while j < n && toks[j].len() == 3 && toks[j].chars().all(|c| c.is_ascii_digit()) {
                merged.push_str(&toks[j]);
                j += 1;
            }
            if j > i + 1 {
                out.push(merged);
                i = j;
                continue;
            }
        }
        out.push(toks[i].clone());
        i += 1;
    }
    out
}
