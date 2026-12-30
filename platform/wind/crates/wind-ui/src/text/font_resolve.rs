//! 配置字体名 → 系统渲染端 family 名（+ 名字自带字重）。

use super::font_name::split_weight_suffix;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FontNameSource {
    Exact,
    WeightSuffix,
    FaceName,
    Missing,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedFont {
    pub family: String,
    pub weight: i32,
    pub source: FontNameSource,
}

pub fn resolve_font_name(
    name: &str,
    exists: impl Fn(&str) -> Option<bool>,
    find_face: impl FnOnce(&str) -> Option<(String, i32)>,
) -> ResolvedFont {
    let name = name.trim();
    let keep = |source| ResolvedFont { family: name.to_string(), weight: 0, source };
    match exists(name) {
        None => return keep(FontNameSource::Unknown),
        Some(true) => return keep(FontNameSource::Exact),
        Some(false) => {}
    }
    if let Some((family, weight)) = split_weight_suffix(name)
        && exists(family) == Some(true)
    {
        return ResolvedFont { family: family.to_string(), weight, source: FontNameSource::WeightSuffix };
    }
    if let Some((family, weight)) = find_face(name) {
        return ResolvedFont { family, weight, source: FontNameSource::FaceName };
    }
    keep(FontNameSource::Missing)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sys(fs: &'static [&'static str]) -> impl Fn(&str) -> Option<bool> {
        move |n| Some(fs.iter().any(|f| f.eq_ignore_ascii_case(n)))
    }

    #[test]
    fn resolves_exact_suffix_face_missing_and_unknown() {
        let r = resolve_font_name("Arial Black", sys(&["Arial", "Arial Black"]), |_| None);
        assert_eq!(r, ResolvedFont { family: "Arial Black".into(), weight: 0, source: FontNameSource::Exact });

        let r = resolve_font_name("思源宋体 SemiBold", sys(&["思源宋体"]), |_| None);
        assert_eq!(r, ResolvedFont { family: "思源宋体".into(), weight: 600, source: FontNameSource::WeightSuffix });

        let r = resolve_font_name("文渊宋体 Bold", sys(&["WenYuan Serif SC"]), |n| {
            (n == "文渊宋体 Bold").then(|| ("WenYuan Serif SC".into(), 700))
        });
        assert_eq!(r, ResolvedFont { family: "WenYuan Serif SC".into(), weight: 700, source: FontNameSource::FaceName });

        let r = resolve_font_name(" 不存在 Medium ", sys(&["其它"]), |_| None);
        assert_eq!(r, ResolvedFont { family: "不存在 Medium".into(), weight: 0, source: FontNameSource::Missing });

        let r = resolve_font_name("思源宋体 SemiBold", |_| None, |_| panic!("should not probe"));
        assert_eq!(r, ResolvedFont { family: "思源宋体 SemiBold".into(), weight: 0, source: FontNameSource::Unknown });
    }
}
