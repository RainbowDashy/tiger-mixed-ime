use super::*;

#[test]
fn output_length_matches_every_declared_size() {
    let r = IconRenderer::new().expect("renderer");
    for &size in &wind_ipc::protocol::ICON_SIZES {
        let buf = r.render(size, false, &IconSpec::default());
        assert_eq!(
            buf.len(),
            wind_ipc::protocol::icon_variant_bytes(size),
            "尺寸档 {size} 输出长度不符"
        );
    }
}

#[test]
fn text_colors_pick_all_four_slots() {
    let colors = TextColors {
        cn_light: [1, 2, 3, 255],
        cn_dark: [4, 5, 6, 255],
        en_light: [7, 8, 9, 255],
        en_dark: [10, 11, 12, 255],
    };
    assert_eq!(colors.pick(false, false), [1, 2, 3, 255]);
    assert_eq!(colors.pick(false, true), [4, 5, 6, 255]);
    assert_eq!(colors.pick(true, false), [7, 8, 9, 255]);
    assert_eq!(colors.pick(true, true), [10, 11, 12, 255]);
}

#[test]
fn cjk_detection_splits_latin_from_han() {
    assert!(IconRenderer::has_cjk("虎"));
    assert!(IconRenderer::has_cjk("符号"));
    assert!(!IconRenderer::has_cjk("En"));
    assert!(!IconRenderer::has_cjk("A"));
    assert!(
        !IconRenderer::has_cjk("Ｅｎ"),
        "全角字母仍是字母，判据不能用 is_ascii"
    );
}

#[test]
fn weight_compensation_only_for_shrunk_latin() {
    let w = |label: &str, base: f32, target: f32| IconRenderer::label_weight(label, base, target);
    assert_eq!(
        w("En", 15.65, 14.1),
        IconRenderer::FONT_WEIGHT_LATIN,
        "被缩小的字母要补偿"
    );
    assert_eq!(w("A", 8.0, 14.1), IconRenderer::FONT_WEIGHT);
    assert_eq!(w("中文", 28.0, 13.0), IconRenderer::FONT_WEIGHT);
}

#[cfg(windows)]
#[test]
fn theme_flips_foreground_channels() {
    let r = IconRenderer::new().expect("renderer");
    let light = r.render(24, false, &IconSpec::default());
    let dark = r.render(24, true, &IconSpec::default());
    let mut inked = 0;
    for i in (0..light.len()).step_by(4) {
        assert_eq!(light[i + 3], dark[i + 3], "主题不应改变覆盖度");
        if light[i + 3] == 0 {
            continue;
        }
        inked += 1;
        assert_eq!(light[i], 0, "亮色主题应画深色前景");
        assert_eq!(dark[i], 255, "暗色主题应画浅色前景");
    }
    assert!(inked > 0, "整张图都是透明的，断言等于没跑");
}

#[cfg(windows)]
#[test]
fn glyph_ink_is_centered() {
    let r = IconRenderer::new().expect("renderer");
    for label in ["虎", "繁", "英", "A"] {
        for &size in &wind_ipc::protocol::ICON_SIZES {
            let s = size as f32;
            let mask = r.render_glyph_mask(
                size,
                &IconSpec {
                    label: label.to_string(),
                    ..IconSpec::default()
                },
            );
            let (dx, dy) =
                IconRenderer::ink_center_delta(&mask, s).expect("主字没画出来，无法量墨迹");
            assert!(
                dx.abs() <= 0.75 && dy.abs() <= 0.75,
                "「{label}」在 {size}px 下未居中：残余位移 ({dx:.2}, {dy:.2})"
            );
        }
    }
}
