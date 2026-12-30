use super::*;

fn cand(text: &str) -> CandidateItem {
    CandidateItem {
        text: text.to_string(),
        ..Default::default()
    }
}

/// 造一个候选窗并布局，返回 (窗口, 根节点)。scale 钉 1.0 使 dp == 设备像素。
fn build(vertical: bool, texts: &[&str]) -> (CandidateWindow, View) {
    let (tx, _rx) = std::sync::mpsc::channel();
    let mut w = CandidateWindow::new(CandidateWindowConfig::default(), tx).unwrap();
    w.scale = 1.0;
    w.set_orientation(vertical);
    let items: Vec<CandidateItem> = texts.iter().map(|t| cand(t)).collect();
    w.update("", 0, "", items, 0, -1, 1, 1);
    let mut root = w.scene.build_tree(&w.scene_input(false));
    root.layout(0.0, 0.0, &w.text_renderer);
    (w, root)
}

/// 横排多候选：整行宽度不得超过屏幕安全上限，与候选个数无关。
#[test]
fn horizontal_row_never_exceeds_screen_budget_for_any_candidate_count() {
    let long = "超长候选".repeat(200);
    for n in 1..=12usize {
        let texts: Vec<&str> = (0..n).map(|_| long.as_str()).collect();
        let (w, root) = build(false, &texts);
        let cap = w.screen_safety_max_width_px() as f32;
        let got = root.measured_size().0;
        assert!(
            got <= cap + 0.5,
            "{n} 个超长候选横排时整行宽 {got} 超出上限 {cap}"
        );
    }
}

/// 横排「一条长整句 + 若干短词」：短词原样显示不被误截，长句吃掉剩余空间。
#[test]
fn horizontal_short_candidates_survive_next_to_a_long_one() {
    let long = "长".repeat(500);
    let mut texts: Vec<&str> = vec![long.as_str()];
    texts.extend(["你好", "世界", "输入", "法"]);
    let (w, root) = build(false, &texts);
    assert!(
        root.measured_size().0 <= w.screen_safety_max_width_px() as f32 + 0.5,
        "整行仍不得超上限"
    );
    let mut in_tree = Vec::new();
    collect_texts(&root, &mut in_tree);
    for short in ["你好", "世界", "输入", "法"] {
        assert!(
            in_tree.iter().any(|t| t == short),
            "短候选 {short} 不该被截断，树内文本：{in_tree:?}"
        );
    }
}

/// 竖排：每候选独占一行、各自用满整行预算，行宽同样不得超上限。
#[test]
fn vertical_rows_never_exceed_screen_budget() {
    let long = "超长候选".repeat(200);
    let texts: Vec<&str> = (0..9).map(|_| long.as_str()).collect();
    let (w, root) = build(true, &texts);
    let cap = w.screen_safety_max_width_px() as f32;
    let got = root.measured_size().0;
    assert!(got <= cap + 0.5, "竖排宽 {got} 超出上限 {cap}");
}

/// 正常长度的候选完全不受影响（零回归）。
#[test]
fn normal_candidates_are_untouched() {
    for vertical in [false, true] {
        let (_, root) = build(vertical, &["你好", "世界", "输入法"]);
        let mut in_tree = Vec::new();
        collect_texts(&root, &mut in_tree);
        for t in ["你好", "世界", "输入法"] {
            assert!(
                in_tree.iter().any(|x| x == t),
                "vertical={vertical} 下正常候选 {t} 被改动了：{in_tree:?}"
            );
        }
    }
}

fn collect_texts(v: &View, out: &mut Vec<String>) {
    if let Some(t) = &v.text {
        out.push(t.clone());
    }
    for c in &v.children {
        collect_texts(c, out);
    }
}
