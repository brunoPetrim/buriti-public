//! D129: how well each language is supported by a translation model, from the model's PUBLISHED evaluation, never from our own
//! numbers. Keyed by model (`tiers_for`), so another translation model can bring its own table later; a model without a table
//! gets `None` (the page then says "no accuracy information for this model").
//!
//! TranslateGemma 4B: the authors evaluated 55 languages and dialects (WMT24++, English to X, MetricX, lower is better;
//! `translate_tiers_data.rs`). Tiers: `well` = evaluated and MetricX at or below 5.32 (the 4B average on the same benchmark, from
//! the model card); `less` = evaluated and above it; `none` = not evaluated by the authors (the model may still answer, with no
//! published evidence); `reference` = English, the source of the benchmark (X to English is not in the table that was read).
//! Where the dialog's code is generic (es, ar, sw, zh-Hans...) it uses the closest evaluated dialect: es_MX, ar_SA, sw_KE,
//! zh_CN. Swahili is `less` in both of its evaluated dialects.

use crate::translate_tiers_data::WMT24_4B;

pub const CUTOFF_4B: f32 = 5.32;

/// The dialog's language code -> the code of the evaluation (`None` = not in the 55).
const UI_TO_WMT: &[(&str, Option<&str>)] = &[
    ("en", None), ("en-GB", None), ("pt-BR", Some("pt_BR")), ("pt-PT", Some("pt_PT")), ("es", Some("es_MX")), ("es-MX", Some("es_MX")),
    ("zh-Hans", Some("zh_CN")), ("zh-Hant", Some("zh_TW")), ("ru", Some("ru_RU")), ("ja", Some("ja_JP")), ("ko", Some("ko_KR")),
    ("ar", Some("ar_SA")), ("de", Some("de_DE")), ("fr", Some("fr_FR")), ("fr-CA", Some("fr_CA")), ("sw", Some("sw_KE")),
    ("it", Some("it_IT")), ("id", Some("id_ID")), ("fil-PH", Some("fil_PH")), ("hi", Some("hi_IN")), ("th", Some("th_TH")),
    ("vi", Some("vi_VN")), ("km", None), ("yo", None), ("am", None), ("om", None), ("ha", None), ("zu", Some("zu_ZA")), ("ig", None),
    ("sn", None), ("bn", Some("bn_IN")), ("ms", None), ("ur", Some("ur_PK")), ("pa", Some("pa_IN")), ("ht", None), ("pl", Some("pl_PL")),
    ("ro", Some("ro_RO")), ("nl", Some("nl_NL")), ("tr", Some("tr_TR")), ("uk", Some("uk_UA")), ("cs", Some("cs_CZ")), ("el", Some("el_GR")),
    ("he", Some("he_IL")), ("fa", Some("fa_IR")), ("sv", Some("sv_SE")), ("da", Some("da_DK")), ("fi", Some("fi_FI")), ("hu", Some("hu_HU")),
    ("ta", Some("ta_IN")), ("te", Some("te_IN")), ("mr", Some("mr_IN")),
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tier {
    /// `well`, `less`, `none` or `reference`
    pub name: &'static str,
    pub metricx: Option<f32>,
    pub wmt_code: Option<&'static str>,
}

pub fn dialog_codes() -> impl Iterator<Item = &'static str> {
    UI_TO_WMT.iter().map(|(c, _)| *c)
}

/// The published accuracy tier of a dialog language for a model. `None` = no table for this model (or an unknown code).
pub fn tier(model_key: &str, ui_code: &str) -> Option<Tier> {
    if model_key != "translategemma-4b" {
        return None;
    }
    let (_, wmt) = UI_TO_WMT.iter().find(|(c, _)| *c == ui_code)?;
    if ui_code == "en" || ui_code == "en-GB" {
        return Some(Tier { name: "reference", metricx: None, wmt_code: None });
    }
    let Some(w) = wmt else { return Some(Tier { name: "none", metricx: None, wmt_code: None }) };
    let (code, v) = WMT24_4B.iter().find(|(c, _)| c == w)?;
    Some(Tier { name: if *v <= CUTOFF_4B { "well" } else { "less" }, metricx: Some(*v), wmt_code: Some(code) })
}

/// The whole table of a model as JSON (`{code: {tier, metricx}}`), `null` when it has none.
pub fn table_json(model_key: &str) -> serde_json::Value {
    if model_key != "translategemma-4b" {
        return serde_json::Value::Null;
    }
    let mut m = serde_json::Map::new();
    for c in dialog_codes() {
        if let Some(t) = tier(model_key, c) {
            m.insert(c.to_string(), serde_json::json!({ "tier": t.name, "metricx": t.metricx.map(|v| (f64::from(v) * 100.0).round() / 100.0) }));
        }
    }
    serde_json::Value::Object(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_is_the_published_table() {
        assert_eq!(WMT24_4B.len(), 55);
        let v = |c: &str| WMT24_4B.iter().find(|(k, _)| *k == c).unwrap().1;
        // spot checks against Table 4 (4B TranslateGemma column)
        assert_eq!((v("de_DE"), v("pt_BR"), v("zu_ZA"), v("fi_FI"), v("fil_PH"), v("is_IS")), (1.93, 2.93, 18.29, 5.68, 4.20, 15.54));
    }

    #[test]
    fn tiers_follow_the_cutoff_and_the_missing_languages() {
        let t = |c| tier("translategemma-4b", c).unwrap();
        assert_eq!(t("pt-BR").name, "well");
        assert_eq!(t("de").name, "well");
        assert_eq!(t("zu").name, "less");
        assert_eq!(t("sw").name, "less");
        assert_eq!(t("fil-PH").name, "well");
        assert_eq!(t("pl").name, "less");
        for c in ["km", "yo", "am", "om", "ha", "ig", "sn", "ms", "ht"] {
            assert_eq!(t(c).name, "none", "{c} is not in the 55 evaluated languages");
        }
        assert_eq!(t("en").name, "reference");
        assert!(tier("translategemma-4b", "xx").is_none(), "unknown code");
        assert!(tier("translategemma-4b", "pap").is_none(), "Papiamento is not a dialog language of this model");
        assert!(tier("some-other-model", "pt-BR").is_none(), "a model without a table");
        assert!(table_json("some-other-model").is_null());
        assert_eq!(table_json("translategemma-4b").as_object().unwrap().len(), dialog_codes().count());
    }

    #[test]
    fn every_dialog_code_is_known_to_the_template() {
        for c in dialog_codes() {
            assert!(crate::translate_typed::lang_name(c).is_some(), "{c} is not in the TranslateGemma template table");
        }
    }
}
