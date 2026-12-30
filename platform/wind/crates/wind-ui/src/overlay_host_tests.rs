use super::*;

#[test]
fn host_units_follow_platform() {
    assert_eq!(px_per_unit_for(2.0, true), 2.0);
    assert_eq!(px_per_unit_for(0.5, true), 1.0, "缩放不会小于 1");
    assert_eq!(px_per_unit_for(2.0, false), 1.0);
    let k = px_per_unit_for(2.0, true);
    assert_eq!((61.0_f32 / k).round() as i32, 31);
    assert_eq!((30.0_f32 * k).round() as i32, 60);
}

#[test]
fn toast_positions_map_to_distinct_anchors() {
    let all = [
        ToastPosition::Center,
        ToastPosition::TopCenter,
        ToastPosition::BottomCenter,
        ToastPosition::TopLeft,
        ToastPosition::TopRight,
        ToastPosition::BottomLeft,
        ToastPosition::BottomRight,
    ];
    let mut codes: Vec<u32> = all.iter().map(|p| toast_anchor_code(*p)).collect();
    codes.sort();
    codes.dedup();
    assert_eq!(codes.len(), all.len());
}

struct Cap(std::sync::Mutex<Vec<Vec<u8>>>);
impl HostRenderSink for Cap {
    fn push_frame(&self, f: &[u8]) {
        self.0.lock().unwrap().push(f.to_vec());
    }
}

#[test]
fn hide_without_show_sends_nothing_and_show_then_hide_sends_hidden_frame() {
    let cap = Cap(std::sync::Mutex::new(Vec::new()));
    let mut shms = OverlayShms::new(format!("_t{}", std::process::id()));
    shms.hide_toast(&cap);
    assert!(cap.0.lock().unwrap().is_empty(), "没显示过就不该发隐藏帧");
    let ov = Overlay {
        buf: vec![255; 4 * 4 * 2],
        width: 4,
        height: 2,
        content_x: 0,
        content_y: 0,
        content_w: 4,
        content_h: 2,
        software_shadow: false,
        place: Place::Anchor {
            anchor: OVERLAY_ANCHOR_CENTER,
            margin: 16,
        },
        scale: 1.0,
    };
    shms.show_toast(&cap, &ov, 1200);
    shms.hide_toast(&cap);
    let frames = cap.0.lock().unwrap().clone();
    assert_eq!(frames.len(), 2);
    let u = |f: &[u8], o: usize| u32::from_le_bytes(f[8 + o..12 + o].try_into().unwrap());
    assert_eq!(u(&frames[0], 0), OVERLAY_KIND_TOAST);
    assert_ne!(u(&frames[0], 16) & SharedRenderHeader::FLAG_VISIBLE, 0);
    assert_eq!(u(&frames[0], 20), OVERLAY_PLACE_ANCHOR);
    assert_eq!(u(&frames[1], 16) & SharedRenderHeader::FLAG_VISIBLE, 0);
    assert!(u(&frames[1], 4) > u(&frames[0], 4), "隐藏帧也推进 seq");
}
