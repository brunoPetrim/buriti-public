//! Word tables of the Korean tests: (Hangul word, expected phones in the ASCII names of
//! `ko_rules::KO_ASCII`, the stress mark `'` first for a word of two syllables or more). They are
//! checked against `rule_phones` (the rules alone, no lexicon). WRITTEN BY HAND from the author's own
//! knowledge of the language, never run: a failure may be a wrong expectation as well as a wrong rule.

pub(crate) type Cases = &'static [(&'static str, &'static str)];

pub(crate) const GROUPS: &[(&str, Cases)] = &[
    ("initials", INITIALS),
    ("vowels", VOWELS),
    ("codas", CODAS),
    ("liaison", LIAISON),
    ("neutralisation_before_consonants", NEUTRALISATION),
    ("double_finals", DOUBLE_FINALS),
    ("nasalisation", NASALISATION),
    ("lateralisation", LATERALISATION),
    ("tensification", TENSIFICATION),
    ("aspiration", ASPIRATION),
    ("palatalisation", PALATALISATION),
    ("voicing", VOICING),
    ("vowels_in_words", VOWELS_IN_WORDS),
    ("n_insertion", N_INSERTION),
];

const INITIALS: Cases = &[
    ("가", "k a"),
    ("까", "k: a"),
    ("카", "kh a"),
    ("나", "n a"),
    ("다", "t a"),
    ("따", "t: a"),
    ("타", "th a"),
    ("라", "r a"),
    ("마", "m a"),
    ("바", "p a"),
    ("빠", "p: a"),
    ("파", "ph a"),
    ("사", "s a"),
    ("싸", "s: a"),
    ("아", "a"),
    ("자", "c a"),
    ("짜", "c: a"),
    ("차", "ch a"),
    ("하", "h a"),
];

const VOWELS: Cases = &[
    ("아", "a"),
    ("애", "e"),
    ("야", "j a"),
    ("얘", "j e"),
    ("어", "V"),
    ("에", "e"),
    ("여", "j V"),
    ("예", "j e"),
    ("오", "o"),
    ("와", "w a"),
    ("왜", "w e"),
    ("외", "w e"),
    ("요", "j o"),
    ("우", "u"),
    ("워", "w V"),
    ("웨", "w e"),
    ("위", "w i"),
    ("유", "j u"),
    ("으", "M"),
    ("의", "M i"),
    ("이", "i"),
];

const CODAS: Cases = &[
    ("박", "p a k"),
    ("밖", "p a k"),
    ("낮", "n a t"),
    ("밭", "p a t"),
    ("앞", "a p"),
    ("옷", "o t"),
    ("있", "i t"),
    ("집", "c i p"),
    ("강", "k a N"),
    ("달", "t a l"),
    ("밤", "p a m"),
    ("꽃", "k: o t"),
    ("닭", "t a k"),
    ("읽", "i k"),
    ("삶", "s a m"),
    ("값", "k a p"),
    ("넋", "n V k"),
    ("앉", "a n"),
    ("많", "m a n"),
    ("젊", "c V m"),
    ("넓", "n V l"),
    ("읊", "M p"),
    ("없", "V p"),
    ("앓", "a l"),
    ("낳", "n a t"),
    ("좋", "c o t"),
];

const LIAISON: Cases = &[
    ("한국어", "' h a n g u g V"),
    ("음악", "' M m a k"),
    ("먹어요", "' m V g V j o"),
    ("읽어요", "' i l g V j o"),
    ("닭이", "' t a l g i"),
    ("값이", "' k a p S: i"),
    ("앉아요", "' a n dz a j o"),
    ("없어요", "' V p s: V j o"),
    ("읊어요", "' M l ph V j o"),
    ("삶이", "' s a l m i"),
    ("넋이", "' n V k S: i"),
    ("좋아요", "' c o a j o"),
    ("좋은", "' c o M n"),
    ("많아요", "' m a n a j o"),
    ("싫어요", "' S i r V j o"),
    ("있어요", "' i s: V j o"),
    ("옷이", "' o S i"),
    ("꽃이", "' k: o ch i"),
    ("부엌에", "' p u V kh e"),
    ("앞에", "' a ph e"),
    ("낮에", "' n a dz e"),
    ("밖에", "' p a k: e"),
    ("강아지", "' k a N a dz i"),
];

const NEUTRALISATION: Cases = &[
    ("옷도", "' o t t: o"),
    ("부엌문", "' p u V N m u n"),
    ("꽃다발", "' k: o t t: a b a l"),
    ("앞마당", "' a m m a d a N"),
    ("낮잠", "' n a t c: a m"),
];

const DOUBLE_FINALS: Cases = &[
    ("읽다", "' i k t: a"),
    ("읽고", "' i l k: o"),
    ("맑다", "' m a k t: a"),
    ("앉다", "' a n t: a"),
    ("앉지", "' a n c: i"),
    ("넓다", "' n V l t: a"),
    ("읊다", "' M p t: a"),
    ("없다", "' V p t: a"),
    ("젊다", "' c V m t: a"),
    ("삶고", "' s a m k: o"),
    ("핥다", "' h a l t: a"),
    ("값도", "' k a p t: o"),
    ("많고", "' m a n kh o"),
    ("않다", "' a n th a"),
    ("괜찮다", "' k w e n ch a n th a"),
    ("싫다", "' S i l th a"),
    ("앓고", "' a l kh o"),
    ("많네", "' m a n n e"),
    ("놓는", "' n o n n M n"),
];

const NASALISATION: Cases = &[
    ("국물", "' k u N m u l"),
    ("밥물", "' p a m m u l"),
    ("낱말", "' n a n m a l"),
    ("독립", "' t o N n i p"),
    ("십리", "' S i m n i"),
    ("심리", "' S i m n i"),
    ("종로", "' c o N n o"),
    ("막내", "' m a N n e"),
    ("꽃물", "' k: o n m u l"),
    ("입니다", "' i m n i d a"),
    ("합니다", "' h a m n i d a"),
];

const LATERALISATION: Cases = &[("신라", "' S i l l a"), ("설날", "' s V l l a l"), ("칼날", "' kh a l l a l"), ("난로", "' n a l l o")];

const TENSIFICATION: Cases = &[
    ("학교", "' h a k k: j o"),
    ("먹다", "' m V k t: a"),
    ("국밥", "' k u k p: a p"),
    ("잡지", "' c a p c: i"),
    ("옷장", "' o t c: a N"),
    ("입고", "' i p k: o"),
    ("책상", "' ch e k s: a N"),
    ("식당", "' S i k t: a N"),
];

const ASPIRATION: Cases = &[
    ("좋다", "' c o th a"),
    ("놓고", "' n o kh o"),
    ("좋고", "' c o kh o"),
    ("놓지", "' n o ch i"),
    ("닿소", "' t a s: o"),
    ("먹히다", "' m V kh i d a"),
    ("입학", "' i ph a k"),
    ("닫히다", "' t a ch i d a"),
    ("앉히다", "' a n ch i d a"),
    ("읽히다", "' i l kh i d a"),
    ("넓히다", "' n V l ph i d a"),
];

const PALATALISATION: Cases = &[
    ("같이", "' k a ch i"),
    ("굳이", "' k u dz i"),
    ("해돋이", "' h e d o dz i"),
    ("밭이", "' p a ch i"),
    ("맏이", "' m a dz i"),
    ("붙이다", "' p u ch i d a"),
];

const VOICING: Cases = &[
    ("아기", "' a g i"),
    ("가구", "' k a g u"),
    ("바다", "' p a d a"),
    ("자주", "' c a dz u"),
    ("사과", "' s a g w a"),
    ("안경", "' a n g j V N"),
    ("강가", "' k a N g a"),
    ("물고기", "' m u l g o g i"),
    ("감기", "' k a m g i"),
];

const VOWELS_IN_WORDS: Cases = &[
    ("어머니", "' V m V n i"),
    ("처음", "' ch V M m"),
    ("가져", "' k a dz V"),
    ("시계", "' S i g e"),
    ("희망", "' h i m a N"),
    ("의사", "' M i s a"),
    ("예쁘다", "' j e p: M d a"),
    ("회사", "' h w e s a"),
    ("뭐", "m w V"),
    ("쉬워요", "' S w i w V j o"),
    ("안녕하세요", "' a n n j V N h a s e j o"),
    ("감사합니다", "' k a m s a h a m n i d a"),
    ("사랑", "' s a r a N"),
    ("고양이", "' k o j a N i"),
    ("어디", "' V d i"),
];

const N_INSERTION: Cases = &[("십육", "' S i m n j u k"), ("이십육", "' i S i m n j u k"), ("육십육", "' j u k S: i m n j u k")];
