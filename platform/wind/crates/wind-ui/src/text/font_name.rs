//! Pure font-name normalization helpers (GDI weight-suffix splitting & localized family selection).

const WEIGHT_WORDS: &[(&str, i32)] = &[
    ("thin", 100),
    ("hairline", 100),
    ("extralight", 200),
    ("ultralight", 200),
    ("light", 300),
    ("semilight", 350),
    ("demilight", 350),
    ("regular", 400),
    ("normal", 400),
    ("book", 400),
    ("medium", 500),
    ("semibold", 600),
    ("demibold", 600),
    ("bold", 700),
    ("extrabold", 800),
    ("ultrabold", 800),
    ("black", 900),
    ("heavy", 900),
    ("extrablack", 950),
    ("ultrablack", 950),
    ("极细", 200),
    ("纤细", 200),
    ("细体", 300),
    ("常规", 400),
    ("中等", 500),
    ("半粗", 600),
    ("粗体", 700),
    ("特粗", 800),
    ("超粗", 900),
];

fn weight_of_word(word: &str) -> Option<i32> {
    let norm: String = word
        .chars()
        .filter(|c| !matches!(c, ' ' | '-' | '_'))
        .flat_map(char::to_lowercase)
        .collect();
    WEIGHT_WORDS
        .iter()
        .find(|(w, _)| *w == norm)
        .map(|(_, v)| *v)
}

pub fn split_weight_suffix(name: &str) -> Option<(&str, i32)> {
    let name = name.trim();
    let words: Vec<(usize, &str)> = name
        .char_indices()
        .filter(|(i, c)| {
            !c.is_whitespace() && (*i == 0 || name[..*i].ends_with(char::is_whitespace))
        })
        .map(|(i, _)| (i, &name[i..]))
        .collect();
    for take in [2usize, 1] {
        if words.len() <= take {
            continue;
        }
        let (start, tail) = words[words.len() - take];
        if let Some(w) = weight_of_word(tail) {
            let family = name[..start].trim_end();
            if !family.is_empty() {
                return Some((family, w));
            }
        }
    }
    None
}

#[cfg_attr(not(windows), allow(dead_code))]
pub fn pick_localized_name(names: &[(String, String)]) -> Option<String> {
    let by = |loc: &str| {
        names
            .iter()
            .find(|(l, n)| l.eq_ignore_ascii_case(loc) && !n.trim().is_empty())
            .map(|(_, n)| n.clone())
    };
    by("zh-cn").or_else(|| by("en-us")).or_else(|| {
        names
            .iter()
            .find(|(_, n)| !n.trim().is_empty())
            .map(|(_, n)| n.clone())
    })
}

pub fn font_name_eq(a: &str, b: &str) -> bool {
    a.trim().eq_ignore_ascii_case(b.trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_the_gdi_face_names_from_the_report() {
        assert_eq!(
            split_weight_suffix("思源宋体 SemiBold"),
            Some(("思源宋体", 600))
        );
        assert_eq!(
            split_weight_suffix("霞鹜文楷 Medium"),
            Some(("霞鹜文楷", 500))
        );
        assert_eq!(
            split_weight_suffix("Source Han Serif SC ExtraLight"),
            Some(("Source Han Serif SC", 200))
        );
    }

    #[test]
    fn two_word_weights_and_separators_are_recognised() {
        assert_eq!(split_weight_suffix("Foo Semi Bold"), Some(("Foo", 600)));
        assert_eq!(split_weight_suffix("Foo Extra-Light"), Some(("Foo", 200)));
        assert_eq!(split_weight_suffix("  Foo   light  "), Some(("Foo", 300)));
        assert_eq!(split_weight_suffix("方正书宋 粗体"), Some(("方正书宋", 700)));
    }

    #[test]
    fn names_without_a_weight_suffix_are_left_alone() {
        assert_eq!(split_weight_suffix("霞鹜文楷"), None);
        assert_eq!(split_weight_suffix("Microsoft YaHei UI"), None);
        assert_eq!(split_weight_suffix("Bold"), None);
        assert_eq!(split_weight_suffix(""), None);
        assert_eq!(split_weight_suffix("Foo Bold Serif"), None);
        assert_eq!(split_weight_suffix("Foo SemiBoldX"), None);
    }

    #[test]
    fn localized_name_prefers_zh_cn_then_en_us() {
        let n = |v: &[(&str, &str)]| -> Vec<(String, String)> {
            v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
        };
        assert_eq!(
            pick_localized_name(&n(&[("en-us", "Source Han Serif SC"), ("zh-CN", "思源宋体")])),
            Some("思源宋体".into())
        );
        assert_eq!(
            pick_localized_name(&n(&[("ja-jp", "源ノ明朝"), ("en-us", "Source Han Serif")])),
            Some("Source Han Serif".into())
        );
        assert_eq!(
            pick_localized_name(&n(&[("ja-jp", "源ノ明朝")])),
            Some("源ノ明朝".into())
        );
        assert_eq!(pick_localized_name(&[]), None);
    }

    #[test]
    fn name_comparison_ignores_ascii_case_and_padding() {
        assert!(font_name_eq(" Consolas ", "consolas"));
        assert!(!font_name_eq("Consolas", "Consola"));
    }
}
