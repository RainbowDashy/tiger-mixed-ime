use super::*;
use crate::candidate::CandidateSceneOptions;
use crate::text::MockText;
use wind_ui_types::CandidateItem;

fn cand(text: &str) -> CandidateItem {
    CandidateItem {
        text: text.to_string(),
        ..Default::default()
    }
}

#[test]
fn renders_default_theme_frame_with_mock_text() {
    let mut theme = wind_theme::Resolved::default();
    theme.views.shadow_blur = Some(wind_theme::schema::Dim::Dp(8.0));
    theme.views.shadow_color = Some([0, 0, 0, 64]);
    let text = MockText::new("", 99.0).unwrap();
    let opts = CandidateSceneOptions::default();
    let cands = [cand("你好"), cand("世界")];
    let inp = CandidateSceneInput {
        candidates: &cands,
        preedit: "nihao",
        preedit_caret: 5,
        preedit_view: None,
        mode_label: "",
        selected: 0,
        hover: -1,
        page: 1,
        total_pages: 1,
        grid: None,
        vertical: false,
        rotated: false,
        upright: false,
        preedit_embedded: false,
        above: false,
        theme: &theme,
        base_font_logical: 16.0,
        scale: 1.0,
        screen_extent_px: Some((1920, 1080)),
        text_renderer: &text,
        opts: &opts,
    };
    let clock = AnimClock {
        t: std::time::Duration::ZERO,
        showing: true,
        allowed: false,
    };
    let mut scene = CandidateScene::default();
    let f = render_candidate(&mut scene, &inp, clock, true);
    assert!(f.width >= 40 && f.height >= 24, "{}x{}", f.width, f.height);
    assert_eq!(f.bgra.len(), (f.width * f.height * 4) as usize);
    assert!(
        f.bgra.as_chunks::<4>().0.iter().any(|p| p[3] == 255),
        "窗口底色应画出"
    );
    // 候选文字按场景字号（16 × 1.0）画，而不是后端自带的 99。
    let log = text.take_draw_log();
    assert!(log.iter().any(|l| l.contains("\"你好\"")), "{log:?}");
    assert!(!log.iter().any(|l| l.contains("size=99.0")), "{log:?}");
    // 同输入出同一帧。
    assert_eq!(render_candidate(&mut scene, &inp, clock, true).bgra, f.bgra);
    assert_eq!(f.to_rgba().len(), f.bgra.len());
    // 不画软件阴影（ext_presenter 形态）：没有扩边，缓冲恰为内容盒，严格更小。
    let bare = render_candidate(&mut scene, &inp, clock, false);
    assert!(bare.width < f.width && bare.height < f.height);
}

/// 节点矩形：键名齐、先序、子节点落在父节点里，坐标与缓冲同一套（含阴影扩边）。
#[test]
fn frame_lists_node_rects_in_buffer_coords() {
    let theme = wind_theme::Resolved::default();
    let text = MockText::new("", 16.0).unwrap();
    let opts = CandidateSceneOptions::default();
    let cands = [cand("你好"), cand("世界")];
    let inp = CandidateSceneInput {
        candidates: &cands,
        preedit: "nihao",
        preedit_caret: 5,
        preedit_view: None,
        mode_label: "",
        selected: 0,
        hover: -1,
        page: 1,
        total_pages: 2,
        grid: None,
        vertical: false,
        rotated: false,
        upright: false,
        preedit_embedded: false,
        above: false,
        theme: &theme,
        base_font_logical: 16.0,
        scale: 2.0,
        screen_extent_px: Some((1920, 1080)),
        text_renderer: &text,
        opts: &opts,
    };
    let clock = AnimClock {
        t: std::time::Duration::ZERO,
        showing: true,
        allowed: false,
    };
    let mut scene = CandidateScene::default();
    let f = render_candidate(&mut scene, &inp, clock, false);
    let names: Vec<&str> = f.nodes.iter().map(|(k, _)| k.name()).collect();
    assert_eq!(
        names,
        [
            "window",
            "preedit_bar",
            "candidate_list",
            "item",
            "index",
            "item",
            "index",
            "footer_bar"
        ]
    );
    let rect = |name: &str| f.nodes.iter().find(|(k, _)| k.name() == name).unwrap().1;
    let inside = |a: Rect, b: Rect| {
        a.x >= b.x && a.y >= b.y && a.x + a.w <= b.x + b.w && a.y + a.h <= b.y + b.h
    };
    let win = rect("window");
    assert_eq!((win.x, win.y), (0.0, 0.0), "无阴影时窗口贴缓冲左上");
    assert!(win.w <= f.width as f32 && win.h <= f.height as f32);
    assert!(inside(rect("item"), rect("candidate_list")));
    assert!(inside(rect("index"), rect("item")));
    assert!(inside(rect("candidate_list"), win));
    // 软件阴影把内容平移到扩边之内，节点矩形跟着平移。
    let shadowed = {
        let mut t = theme.clone();
        t.views.shadow_blur = Some(wind_theme::schema::Dim::Dp(8.0));
        t.views.shadow_color = Some([0, 0, 0, 64]);
        render_candidate(
            &mut scene,
            &CandidateSceneInput { theme: &t, ..inp },
            clock,
            true,
        )
    };
    let w2 = shadowed.nodes[0].1;
    assert!(w2.x > 0.0 && w2.y > 0.0, "{w2:?}");
    // 屏幕安全宽把窗口钳窄：报 safety_clamped，节点矩形都钳在缓冲里。
    let many: Vec<CandidateItem> = (0..9).map(|_| cand("候选候选")).collect();
    let narrow = render_candidate(
        &mut scene,
        &CandidateSceneInput {
            candidates: &many,
            screen_extent_px: Some((200, 1080)),
            ..inp
        },
        clock,
        false,
    );
    assert!(narrow.safety_clamped);
    assert!(!f.safety_clamped);
    for (k, r) in &narrow.nodes {
        assert!(
            r.x >= 0.0 && r.x + r.w <= narrow.width as f32 && r.y + r.h <= narrow.height as f32,
            "{k:?} {r:?} 出了 {}x{}",
            narrow.width,
            narrow.height
        );
    }
    for id in 0..=9 {
        if let Some(k) = NodeKey::from_id(id) {
            assert_eq!(k as u8, id);
        }
    }
    assert_eq!(NodeKey::from_id(0), None);
}

/// 带皮肤的临时主题：16×16 窗体 + 一块装饰（`decor` 是装饰表的额外字段）。
fn skin_theme(tag: &str, decor: &str) -> (std::path::PathBuf, wind_theme::Resolved) {
    let dir = std::env::temp_dir().join(format!(
        "wind_scene_render_limits_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let t = dir.join("t");
    std::fs::create_dir_all(&t).unwrap();
    let px = |w, h| image::RgbaImage::from_pixel(w, h, image::Rgba([200, 200, 200, 255]));
    px(16, 16).save(t.join("frame.png")).unwrap();
    px(4, 4).save(t.join("dot.png")).unwrap();
    std::fs::write(
        t.join("theme.toml"),
        format!(
            "[meta]\nname = \"t\"\n[skin]\ndensity = 1\n\
                 [skin.horizontal.frame]\nimage = \"frame.png\"\n\
                 stretch_x = [[4, 12]]\nstretch_y = [[4, 12]]\n\
                 [[skin.horizontal.decor]]\nimage = \"dot.png\"\nanchor = \"frame.top_left\"\n{decor}\n"
        ),
    )
    .unwrap();
    let theme = wind_theme::load_resolved(&dir, "t", false).unwrap();
    assert!(theme.skin.is_some());
    (dir, theme)
}

fn render_with(theme: &wind_theme::Resolved) -> (CandidateFrame, bool) {
    let (f, scene) = render_scene(theme);
    (f, scene.skin_geom.is_some())
}

fn render_scene(theme: &wind_theme::Resolved) -> (CandidateFrame, CandidateScene) {
    let text = MockText::new("", 16.0).unwrap();
    let opts = CandidateSceneOptions::default();
    let cands = [cand("你好")];
    let inp = CandidateSceneInput {
        candidates: &cands,
        preedit: "nihao",
        preedit_caret: 5,
        preedit_view: None,
        mode_label: "",
        selected: 0,
        hover: -1,
        page: 1,
        total_pages: 1,
        grid: None,
        vertical: false,
        rotated: false,
        upright: false,
        preedit_embedded: false,
        above: false,
        theme,
        base_font_logical: 16.0,
        scale: 1.0,
        screen_extent_px: Some((1920, 1080)),
        text_renderer: &text,
        opts: &opts,
    };
    let clock = AnimClock {
        t: std::time::Duration::ZERO,
        showing: true,
        allowed: false,
    };
    let mut scene = CandidateScene::default();
    let f = render_candidate(&mut scene, &inp, clock, false);
    (f, scene)
}

#[test]
fn hostile_skin_geometry_stays_within_image_limits() {
    // 正常的装饰：皮肤照常启用。
    let (d0, ok) = skin_theme("ok", "offset = [2, 2]");
    assert!(render_with(&ok).1, "正常皮肤应启用");
    // 偏移大到外扩撑破上限：整套回退普通窗口，缓冲是普通尺寸。
    let (d1, far) = skin_theme("far", "offset = [100000000, 0]");
    let (f, skinned) = render_with(&far);
    assert!(!skinned, "外扩超限应回退");
    assert!(
        crate::skin::fits_image_limits(f.width, f.height),
        "{}x{}",
        f.width,
        f.height
    );
    // 声明巨大尺寸的装饰：按比例钳进上限，不去分配那么大的位图。
    let (d2, huge) = skin_theme("huge", "size = [1000000, 1000000]");
    let (f, _) = render_with(&huge);
    assert!(
        crate::skin::fits_image_limits(f.width, f.height),
        "{}x{}",
        f.width,
        f.height
    );
    for d in [d0, d1, d2] {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// 超限的帧在绘制前挡住；不超限时与 `render_candidate` 同一帧。
#[test]
fn within_rejects_oversized_frames() {
    let theme = wind_theme::Resolved::default();
    let text = MockText::new("", 16.0).unwrap();
    let opts = CandidateSceneOptions::default();
    let cands = [cand("你好")];
    let inp = CandidateSceneInput {
        candidates: &cands,
        preedit: "nihao",
        preedit_caret: 5,
        preedit_view: None,
        mode_label: "",
        selected: 0,
        hover: -1,
        page: 1,
        total_pages: 1,
        grid: None,
        vertical: false,
        rotated: false,
        upright: false,
        preedit_embedded: false,
        above: false,
        theme: &theme,
        base_font_logical: 16.0,
        scale: 1.0,
        screen_extent_px: Some((1920, 1080)),
        text_renderer: &text,
        opts: &opts,
    };
    let clock = AnimClock {
        t: std::time::Duration::ZERO,
        showing: true,
        allowed: false,
    };
    let mut scene = CandidateScene::default();
    let full = render_candidate(&mut scene, &inp, clock, false);
    let ok = render_candidate_within(&mut scene, &inp, clock, false, 4096, 1 << 24).unwrap();
    assert_eq!(ok.bgra, full.bgra);
    let e = render_candidate_within(&mut scene, &inp, clock, false, full.width - 1, 1 << 24)
        .err()
        .expect("单边超限");
    assert!(
        e.contains(&format!("{}×{}", full.width, full.height)),
        "{e}"
    );
    let px = u64::from(full.width) * u64::from(full.height);
    assert!(render_candidate_within(&mut scene, &inp, clock, false, 4096, px - 1).is_err());
}

#[test]
fn to_rgba_swaps_channels_and_unpremultiplies() {
    let f = CandidateFrame {
        width: 3,
        height: 1,
        bgra: vec![10, 20, 30, 255, 64, 32, 16, 128, 9, 9, 9, 0],
        nodes: Vec::new(),
        hits: Vec::new(),
        safety_clamped: false,
        skin: None,
    };
    assert_eq!(
        f.to_rgba(),
        vec![30, 20, 10, 255, 32, 64, 128, 128, 0, 0, 0, 0]
    );
}

/// 装饰 flip 只翻像素：外接框、命中 / 穿透矩形与不翻时一致，框内像素左右互换；
/// `states` 引用的附加文件同样翻。
#[test]
fn decor_flip_mirrors_pixels_but_keeps_rects() {
    let dir = std::env::temp_dir().join(format!("wind_scene_decor_flip_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let t = dir.join("t");
    std::fs::create_dir_all(&t).unwrap();
    image::RgbaImage::from_pixel(16, 16, image::Rgba([200, 200, 200, 255]))
        .save(t.join("frame.png"))
        .unwrap();
    // 非对称：首列一色、其余另一色。
    let two = |a: [u8; 4], b: [u8; 4]| {
        image::RgbaImage::from_fn(4, 4, |x, _| image::Rgba(if x == 0 { a } else { b }))
    };
    two([255, 0, 0, 255], [0, 0, 255, 255])
        .save(t.join("dot.png"))
        .unwrap();
    two([0, 255, 0, 255], [255, 255, 255, 255])
        .save(t.join("alt.png"))
        .unwrap();
    let load = |decor: &str| {
        std::fs::write(
            t.join("theme.toml"),
            format!(
                "[meta]\nname = \"t\"\n[skin]\ndensity = 1\n\
                     [skin.horizontal.frame]\nimage = \"frame.png\"\n\
                     stretch_x = [[4, 12]]\nstretch_y = [[4, 12]]\n\
                     [[skin.horizontal.decor]]\nimage = \"dot.png\"\nanchor = \"frame.top_left\"\n\
                     pivot = \"bottom_right\"\nz = -1\nhit = \"pass\"\n{decor}\n"
            ),
        )
        .unwrap();
        wind_theme::load_resolved(&dir, "t", false).unwrap()
    };
    // 左上像素 RGB（BGRA 预乘，全不透明）。
    let rgb = |f: &CandidateFrame, x: i32, y: i32| {
        let i = ((y as u32 * f.width + x as u32) * 4) as usize;
        [f.bgra[i + 2], f.bgra[i + 1], f.bgra[i]]
    };
    // 外接框、宿主区域、粗输入区、可点矩形、窗体框，逐字段对拍（Rect 没有 PartialEq）。
    let rects = |s: &CandidateScene| {
        let g = s.skin_geom.as_ref().expect("皮肤启用");
        format!(
            "{:?}",
            (
                g.decor_rects_for_test(),
                g.host_decor(),
                g.coarse_input_rects(),
                g.click_rects(),
                g.frame_for_test(),
                g.no_drag_rects(),
            )
        )
    };
    for (extra, left, right) in [
        ("", [255, 0, 0], [0, 0, 255]),
        (
            "states = { idle = { image = \"alt.png\" } }",
            [0, 255, 0],
            [255, 255, 255],
        ),
    ] {
        let (plain, ps) = render_scene(&load(extra));
        let ft = load(&format!("flip = \"x\"\n{extra}"));
        let (flipped, fs) = render_scene(&ft);
        assert_eq!(rects(&ps), rects(&fs), "{extra:?}：几何随 flip 变了");
        assert_eq!((plain.width, plain.height), (flipped.width, flipped.height));
        let (x, y, w, _) = ps.skin_geom.as_ref().unwrap().decor_rects_for_test()[0];
        let last = x + w as i32 - 1;
        assert_eq!(
            (rgb(&plain, x, y), rgb(&plain, last, y)),
            (left, right),
            "{extra:?}"
        );
        assert_eq!(
            (rgb(&flipped, x, y), rgb(&flipped, last, y)),
            (right, left),
            "{extra:?}"
        );
        let skin = ft.skin.as_deref().unwrap();
        let snap = fs.skin_geom.as_ref().unwrap().snapshot(skin).unwrap();
        assert_eq!(snap.decor[0].flip, wind_theme::Flip { x: true, y: false });
    }
    let _ = std::fs::remove_dir_all(dir);
}

/// 展开态页脚按「屏」计数（每屏 grid.rows 行），收起态仍是页。
#[test]
fn page_number_pair_counts_screens_in_grid() {
    let theme = wind_theme::Resolved::default();
    let text = MockText::new("", 16.0).unwrap();
    let opts = CandidateSceneOptions::default();
    let cands = [cand("你好")];
    let mk = |page, total_pages, rows: Option<u16>| CandidateSceneInput {
        candidates: &cands,
        preedit: "",
        preedit_caret: 0,
        preedit_view: None,
        mode_label: "",
        selected: 0,
        hover: -1,
        page,
        total_pages,
        grid: rows.map(|rows| wind_ui_types::CandidateGrid {
            cols: 5,
            rows,
            highlight_row: 0,
            index_start: 0,
            index_count: 0,
            tabs: 0,
            active_tab: 0,
        }),
        vertical: false,
        rotated: false,
        upright: false,
        preedit_embedded: false,
        above: false,
        theme: &theme,
        base_font_logical: 16.0,
        scale: 1.0,
        screen_extent_px: Some((1920, 1080)),
        text_renderer: &text,
        opts: &opts,
    };
    assert_eq!(mk(2, 7, None).page_number_pair(), (2, 7), "收起态按页");
    assert_eq!(mk(1, 8, Some(4)).page_number_pair(), (1, 2));
    assert_eq!(mk(4, 8, Some(4)).page_number_pair(), (1, 2));
    assert_eq!(mk(5, 8, Some(4)).page_number_pair(), (2, 2));
    assert_eq!(
        mk(7, 7, Some(4)).page_number_pair(),
        (2, 2),
        "末屏不足一屏也算一屏"
    );
    assert_eq!(mk(1, 3, Some(4)).page_number_pair(), (1, 1));
}

fn collect_views<'a>(v: &'a crate::view::View, out: &mut Vec<&'a crate::view::View>) {
    out.push(v);
    for ch in &v.children {
        collect_views(ch, out);
    }
}

fn wcag_contrast(fg: [u8; 4], bg: [u8; 4]) -> f32 {
    let chan = |c: u8| {
        let s = f32::from(c) / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    let l1 = 0.2126 * chan(fg[0]) + 0.7152 * chan(fg[1]) + 0.0722 * chan(fg[2]);
    let l2 = 0.2126 * chan(bg[0]) + 0.7152 * chan(bg[1]) + 0.0722 * chan(bg[2]);
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (hi + 0.05) / (lo + 0.05)
}

#[test]
fn diff_highlighting_colors_only_diff_scalars_and_handles_cjk_ext_b_and_upright() {
    use wind_ui_types::DiffCharRange;

    let theme = wind_theme::Resolved::default();
    let text = MockText::new("", 16.0).unwrap();
    let opts = CandidateSceneOptions::default();

    let mut c1 = cand("开发账号");
    c1.diff_ranges = vec![DiffCharRange {
        char_start: 1,
        char_end: 2,
    }];
    let mut c2 = cand("开设账号");
    c2.diff_ranges = vec![DiffCharRange {
        char_start: 1,
        char_end: 2,
    }];
    // 4-byte UTF-8 CJK Extension B scalar `𠀀` (U+20000) at char index 1.
    let mut c3 = cand("开𠀀账号");
    c3.diff_ranges = vec![
        DiffCharRange {
            char_start: 1,
            char_end: 2,
        },
        DiffCharRange {
            char_start: 2,
            char_end: 3,
        },
    ];
    let c4 = cand("开发账号");
    let cands = [c1, c2, c3, c4];

    let inp = CandidateSceneInput {
        candidates: &cands,
        preedit: "kafa",
        preedit_caret: 4,
        preedit_view: None,
        mode_label: "",
        selected: 0,
        hover: -1,
        page: 1,
        total_pages: 1,
        grid: None,
        vertical: false,
        rotated: false,
        upright: false,
        preedit_embedded: false,
        above: false,
        theme: &theme,
        base_font_logical: 16.0,
        scale: 1.0,
        screen_extent_px: Some((1920, 1080)),
        text_renderer: &text,
        opts: &opts,
    };

    let mut scene = CandidateScene::default();
    let root = scene.build_tree(&inp);
    let mut nodes = Vec::new();
    collect_views(&root, &mut nodes);

    // Selected candidate #1 with diff range gets WCAG >= 3.0 diff highlight against selected bg.
    let leaf1 = nodes
        .iter()
        .find(|v| v.text.as_deref() == Some("开发账号") && !v.color_runs.is_empty())
        .expect("selected candidate with diff_ranges must carry color_runs");
    assert_eq!(leaf1.color_runs.len(), 1);
    assert_eq!(
        &"开发账号"[leaf1.color_runs[0].start as usize..leaf1.color_runs[0].end as usize],
        "发"
    );
    let sel_bg = theme
        .views
        .item
        .selected
        .as_deref()
        .and_then(|s| s.bg_color)
        .unwrap_or(wind_theme::fallback::SELECTED_BG);
    assert!(
        wcag_contrast(leaf1.color_runs[0].rgba, sel_bg) >= 3.0,
        "selected diff color {:?} must maintain >= 3.0 contrast on {:?}",
        leaf1.color_runs[0].rgba,
        sel_bg
    );

    // Unselected candidate #2 highlights only "设" (bytes 3..6) with >= 3.0 contrast on window bg.
    let leaf2 = nodes
        .iter()
        .find(|v| v.text.as_deref() == Some("开设账号"))
        .expect("expected candidate #2 leaf");
    assert_eq!(leaf2.color_runs.len(), 1);
    assert_eq!(
        &"开设账号"[leaf2.color_runs[0].start as usize..leaf2.color_runs[0].end as usize],
        "设"
    );
    let win_bg = theme
        .views
        .window
        .bg_color
        .unwrap_or(wind_theme::fallback::WINDOW_BG);
    assert!(
        wcag_contrast(leaf2.color_runs[0].rgba, win_bg) >= 3.0,
        "normal diff color {:?} must maintain >= 3.0 contrast on {:?}",
        leaf2.color_runs[0].rgba,
        win_bg
    );

    // 4-byte UTF-8 CJK Ext B scalar `𠀀` (bytes 3..7) + adjacent `账` (bytes 7..10) stay on UTF-8 boundaries.
    let leaf3 = nodes
        .iter()
        .find(|v| v.text.as_deref() == Some("开𠀀账号"))
        .expect("expected CJK Ext B candidate leaf");
    assert!(!leaf3.color_runs.is_empty());
    let mut covered = String::new();
    for run in &leaf3.color_runs {
        let (s, e) = (run.start as usize, run.end as usize);
        assert!("开𠀀账号".is_char_boundary(s));
        assert!("开𠀀账号".is_char_boundary(e));
        covered.push_str(&"开𠀀账号"[s..e]);
    }
    assert_eq!(covered, "𠀀账");

    // Candidate #4 without diff_ranges stays on the zero-overhead plain text path.
    let plain4 = nodes
        .iter()
        .find(|v| v.text.as_deref() == Some("开发账号") && v.color_runs.is_empty())
        .expect("candidate without diff_ranges must keep empty color_runs");
    assert!(plain4.color_runs.is_empty());

    // Upright mode renders diff-highlighted candidates cleanly without panicking.
    let clock = AnimClock {
        t: std::time::Duration::ZERO,
        showing: true,
        allowed: false,
    };
    let upright_frame = render_candidate(
        &mut scene,
        &CandidateSceneInput {
            rotated: true,
            upright: true,
            ..inp
        },
        clock,
        false,
    );
    assert!(upright_frame.width >= 40 && upright_frame.height >= 24);
}

#[test]
fn structured_preedit_view_renders_suspect_focus_capsule_warning_and_elision() {
    use wind_ui_types::{PreeditSegFocus, PreeditSegView, PreeditView};

    let theme = wind_theme::Resolved::default();
    let text = MockText::new("", 16.0).unwrap();
    let opts = CandidateSceneOptions::default();
    let cands = [cand("开设账号")];

    let pv = PreeditView {
        segments: vec![
            PreeditSegView {
                display: "开".into(),
                suspect_level: 1,
                focus_kind: PreeditSegFocus::None,
            },
            PreeditSegView {
                display: "发".into(),
                suspect_level: 2,
                focus_kind: PreeditSegFocus::SoftSuspect,
            },
            PreeditSegView {
                display: "账".into(),
                suspect_level: 0,
                focus_kind: PreeditSegFocus::LockedSolid,
            },
            PreeditSegView {
                display: "号".into(),
                suspect_level: 0,
                focus_kind: PreeditSegFocus::AmendPreview,
            },
            PreeditSegView {
                display: "吗".into(),
                suspect_level: 0,
                focus_kind: PreeditSegFocus::Pinned,
            },
        ],
        capsule: Some("+补码 s_".into()),
        status_hint: Some("选字钉死 · Space 上屏".into()),
        warning: Some("该码未命中".into()),
        force_show_in_window: true,
    };

    let inp = CandidateSceneInput {
        candidates: &cands,
        preedit: "ka fa zh ho ma",
        preedit_caret: 14,
        preedit_view: Some(&pv),
        mode_label: "",
        selected: 0,
        hover: -1,
        page: 1,
        total_pages: 1,
        grid: None,
        vertical: false,
        rotated: false,
        upright: false,
        preedit_embedded: false,
        above: false,
        theme: &theme,
        base_font_logical: 16.0,
        scale: 1.0,
        screen_extent_px: Some((1920, 1080)),
        text_renderer: &text,
        opts: &opts,
    };

    let mut scene = CandidateScene::default();
    let root = scene.build_tree(&inp);
    let mut nodes = Vec::new();
    collect_views(&root, &mut nodes);

    assert!(
        nodes
            .iter()
            .any(|v| v.text.as_deref() == Some("开") && v.dotted_underline.is_some()),
        "suspect segment must carry dotted_underline"
    );
    assert!(
        nodes
            .iter()
            .any(|v| v.text.as_deref() == Some("发") && v.dashed_border && v.border.is_some()),
        "SoftSuspect segment must render dashed border"
    );
    assert!(
        nodes
            .iter()
            .any(|v| v.text.as_deref() == Some("账") && !v.dashed_border && v.border.is_some()),
        "LockedSolid segment must render solid border"
    );
    assert!(
        nodes
            .iter()
            .any(|v| v.text.as_deref() == Some("号") && v.bg.is_some()),
        "AmendPreview segment must render accent background"
    );
    assert!(
        nodes
            .iter()
            .any(|v| v.text.as_deref() == Some("吗") && (v.bg.is_some() || v.border.is_some())),
        "Pinned segment must render pin badge decoration"
    );
    assert!(nodes.iter().any(|v| v.text.as_deref() == Some("+补码 s_")));
    assert!(nodes.iter().any(|v| v.text.as_deref() == Some("该码未命中")));
    assert!(
        nodes
            .iter()
            .any(|v| v.text.as_deref() == Some("选字钉死 · Space 上屏"))
    );

    let clock = AnimClock {
        t: std::time::Duration::ZERO,
        showing: true,
        allowed: false,
    };
    let frame = render_candidate(&mut scene, &inp, clock, false);
    assert!(frame.width >= 40 && frame.height >= 24);
    assert!(frame.bgra.as_chunks::<4>().0.iter().any(|p| p[3] == 255));

    // Long sentence overflow elision keeps the focused segment visible and inserts `…`.
    let long_pv = PreeditView {
        segments: (0..24)
            .map(|i| PreeditSegView {
                display: format!("字{i}"),
                suspect_level: 0,
                focus_kind: if i == 18 {
                    PreeditSegFocus::LockedSolid
                } else {
                    PreeditSegFocus::None
                },
            })
            .collect(),
        capsule: Some("锁格".into()),
        status_hint: None,
        warning: None,
        force_show_in_window: true,
    };
    let narrow_inp = CandidateSceneInput {
        preedit_view: Some(&long_pv),
        screen_extent_px: Some((260, 1080)),
        ..inp
    };
    let narrow_root = scene.build_tree(&narrow_inp);
    let mut narrow_nodes = Vec::new();
    collect_views(&narrow_root, &mut narrow_nodes);
    assert!(
        narrow_nodes
            .iter()
            .any(|v| v.text.as_deref() == Some("字18")),
        "elision must always preserve the focused segment"
    );
    assert!(
        narrow_nodes.iter().any(|v| v.text.as_deref() == Some("…")),
        "long preedit under narrow budget must elide outer segments with `…`"
    );
    assert!(
        narrow_nodes
            .iter()
            .any(|v| v.text.as_deref() == Some("锁格")),
        "capsule must stay visible even when outer segments elide"
    );
}
