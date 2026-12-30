//! 候选窗生效主题：原始主题叠上外观覆盖（横竖变体、用户字体/字重/字号、方案级字体、阴影开关）。

#[derive(Clone, Copy, Debug, Default)]
pub struct ThemeOverrides<'a> {
    pub vertical: bool,
    pub user_font_family: &'a str,
    pub user_font_weight: i32,
    pub scheme_text_family: &'a str,
    pub shadow: bool,
    pub font_size: f32,
}

pub struct EffectiveTheme {
    pub theme: wind_theme::Resolved,
    pub base_font_logical: f32,
    /// 叠上用户字体之后、方案级字体之前各节点声明的字族（供存在性告警）。
    pub declared_families: Vec<(String, String)>,
}

/// 原始主题 + 外观覆盖 → 生效主题与生效字号。
pub fn effective_theme(
    src: &wind_theme::Resolved,
    o: &ThemeOverrides,
    resolve_font: impl Fn(&str) -> (String, i32),
) -> EffectiveTheme {
    let mut t = src.clone();
    if o.vertical
        && let Some(v) = t.views_vertical.take()
    {
        t.views = v;
    }
    if !o.user_font_family.trim().is_empty() {
        t.views.clear_font_families();
    }
    if !o.shadow {
        t.views.shadow_offset_x = None;
        t.views.shadow_offset_y = None;
        t.views.shadow_blur = None;
        t.views.shadow_spread = None;
        t.views.shadow_spread_offset_x = None;
        t.views.shadow_spread_offset_y = None;
        t.views.shadow_color = None;
    }
    let declared_families = t.views.declared_font_families();
    let sf = o.scheme_text_family.trim();
    if !sf.is_empty() {
        t.views.text.font_family = Some(sf.to_string());
    }
    let uw = o.user_font_weight;
    t.views.apply_user_font_weight(uw);
    t.views.resolve_font_families(|f| {
        let (family, weight) = resolve_font(f);
        (family, if uw > 0 { 0 } else { weight })
    });
    let base_font_logical = effective_base_font_size(o.font_size, t.behavior.font_size);
    EffectiveTheme { theme: t, base_font_logical, declared_families }
}

pub fn effective_base_font_size(user: f32, theme: i32) -> f32 {
    if user > 0.0 { user } else { theme as f32 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wind_theme::schema::Dim;

    #[test]
    fn overrides_compose_and_horizontal_keeps_main_views() {
        let mut src = wind_theme::Resolved::default();
        src.views.shadow_blur = Some(Dim::Dp(8.0));
        let mut vv = src.views.clone();
        vv.text.font_family = Some("Vert".into());
        src.views_vertical = Some(vv);

        let eff = effective_theme(
            &src,
            &ThemeOverrides { vertical: true, scheme_text_family: " Scheme ", shadow: false, font_size: 18.0, ..Default::default() },
            |f| (format!("R:{f}"), 0),
        );
        assert_eq!(eff.theme.views.text.font_family.as_deref(), Some("R:Scheme"));
        assert!(eff.theme.views.shadow_blur.is_none());
        assert!(eff.theme.views_vertical.is_none());
        assert_eq!(eff.base_font_logical, 18.0);
        let declared: Vec<&str> = eff.declared_families.iter().map(|(_, f)| f.as_str()).collect();
        assert!(declared.contains(&"Vert") && !declared.iter().any(|f| f.contains("Scheme")));
        assert_eq!(src.views.shadow_blur, Some(Dim::Dp(8.0)));

        let horiz = effective_theme(&src, &ThemeOverrides { shadow: true, ..Default::default() }, |f| (f.to_string(), 0));
        assert_ne!(horiz.theme.views.text.font_family.as_deref(), Some("Vert"));
        assert_eq!(horiz.base_font_logical, src.behavior.font_size as f32);
    }
}
