use super::*;

fn flags_of(buf: &[u8]) -> u32 {
    u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]])
}

type StatusEncoder = Box<dyn Fn(bool) -> Vec<u8>>;

#[test]
fn every_status_encoding_carries_the_hotkey_session_bit() {
    let cases: [(&str, StatusEncoder); 3] = [
        (
            "encode_status_update",
            Box::new(|on| {
                encode_status_update(
                    true,
                    false,
                    true,
                    true,
                    false,
                    false,
                    false,
                    false,
                    on,
                    &[],
                    &[],
                    "中",
                )
            }),
        ),
        (
            "encode_activation_status_push",
            Box::new(|on| {
                encode_activation_status_push(
                    true,
                    false,
                    true,
                    true,
                    false,
                    false,
                    false,
                    false,
                    on,
                    &[],
                    &[],
                    "中",
                )
            }),
        ),
        (
            "encode_state_push",
            Box::new(|on| {
                encode_state_push(true, false, true, true, false, false, false, on, "中")
            }),
        ),
    ];

    for (name, enc) in cases {
        let on = flags_of(&enc(true));
        let off = flags_of(&enc(false));
        assert_ne!(on & STATUS_HOTKEY_SESSION, 0, "{name}");
        assert_eq!(off & STATUS_HOTKEY_SESSION, 0, "{name}");
        assert_eq!(on ^ off, STATUS_HOTKEY_SESSION, "{name}");
    }
}

fn focus_payload_with_bundle(id: &str) -> Vec<u8> {
    let mut p = vec![0u8; 39];
    p.extend_from_slice(&(id.len() as u32).to_le_bytes());
    p.extend_from_slice(id.as_bytes());
    p
}

#[test]
fn uielement_page_empty_encodes_valid_frame() {
    let empty = UiElementPage {
        page_size: 5,
        ..Default::default()
    };
    let frame = encode_uielement_page(&empty);
    assert_eq!(u16::from_le_bytes([frame[2], frame[3]]), CMD_UIELEMENT_PAGE);
    let body_len = u32::from_le_bytes(frame[4..8].try_into().unwrap()) as usize;
    assert_eq!(body_len, 16);
    assert_eq!(frame.len(), 24);
}

fn build_ext_payload(kind: &str, body: &[u8]) -> Vec<u8> {
    let mut p = Vec::with_capacity(8 + kind.len() + body.len());
    p.extend_from_slice(&(kind.len() as u32).to_le_bytes());
    p.extend_from_slice(kind.as_bytes());
    p.extend_from_slice(&(body.len() as u32).to_le_bytes());
    p.extend_from_slice(body);
    p
}

#[test]
fn ext_envelope_roundtrip() {
    let p = build_ext_payload("host.display", br#"{"inline_preedit":false}"#);
    let (kind, body) = decode_ext(&p).expect("解不出信封");
    assert_eq!(kind, "host.display");
    assert_eq!(body, br#"{"inline_preedit":false}"#);
    let p2 = build_ext_payload("menu.dismiss", b"");
    assert_eq!(decode_ext(&p2), Some(("menu.dismiss", &b""[..])));
}

#[test]
fn ext_envelope_rejects_truncated_or_invalid() {
    let mut bad = 99u32.to_le_bytes().to_vec();
    bad.extend_from_slice(b"abc");
    assert_eq!(decode_ext(&bad), None);
    let mut bad2 = 3u32.to_le_bytes().to_vec();
    bad2.extend_from_slice(b"abc");
    bad2.extend_from_slice(&99u32.to_le_bytes());
    assert_eq!(decode_ext(&bad2), None);
    let mut bad3 = 2u32.to_le_bytes().to_vec();
    bad3.extend_from_slice(&[0xFF, 0xFE]);
    bad3.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(decode_ext(&bad3), None);
    assert_eq!(decode_ext(&[]), None);
}

#[test]
fn focus_gained_bundle_id_roundtrip() {
    let p = focus_payload_with_bundle("com.apple.TextEdit");
    assert_eq!(decode_focus_gained_bundle_id(&p), "com.apple.TextEdit");
    assert!(decode_focus_gained(&p).is_ok());
}

fn focus_payload_with_sections(bundle: &str, class: &str) -> Vec<u8> {
    let mut p = vec![0u8; 39];
    p.extend_from_slice(&(bundle.len() as u32).to_le_bytes());
    p.extend_from_slice(bundle.as_bytes());
    p.extend_from_slice(&(class.len() as u32).to_le_bytes());
    p.extend_from_slice(class.as_bytes());
    p
}

fn focus_payload_with_title(bundle: &str, class: &str, title: &str) -> Vec<u8> {
    let mut p = focus_payload_with_sections(bundle, class);
    p.extend_from_slice(&(title.len() as u32).to_le_bytes());
    p.extend_from_slice(title.as_bytes());
    p
}

#[test]
fn focus_gained_var_sections_roundtrip_and_bounds() {
    let win = focus_payload_with_title("", "Chrome_WidgetWin_1", "新标签页 - Google Chrome");
    assert_eq!(decode_focus_gained_bundle_id(&win), "");
    assert_eq!(decode_focus_gained_window_class(&win), "Chrome_WidgetWin_1");
    assert_eq!(
        decode_focus_gained_window_title(&win),
        "新标签页 - Google Chrome"
    );

    let mac = focus_payload_with_title("com.apple.TextEdit", "NSWindow", "Untitled");
    assert_eq!(decode_focus_gained_bundle_id(&mac), "com.apple.TextEdit");
    assert_eq!(decode_focus_gained_window_class(&mac), "NSWindow");
    assert_eq!(decode_focus_gained_window_title(&mac), "Untitled");

    let mut huge = focus_payload_with_sections("", "C");
    huge.extend_from_slice(&u32::MAX.to_le_bytes());
    huge.extend_from_slice(b"abc");
    assert_eq!(decode_focus_gained_window_title(&huge), "");
    assert_eq!(read_len_prefixed(&huge, usize::MAX - 2), ("", None));
}

#[test]
fn test_encode_host_render_setup_layout_matches_cpp() {
    use crate::protocol::HostRenderSetupEntry;
    let entries = vec![HostRenderSetupEntry {
        window_kind: 0,
        max_buffer_size: 4 * 1024 * 1024,
        shm_name: "Local\\W_SHM".to_string(),
        event_name: "Local\\W_EVT".to_string(),
    }];
    let buf = encode_host_render_setup(7, &entries);
    let p = &buf[8..];
    assert_eq!(u32::from_le_bytes(p[0..4].try_into().unwrap()), 7);
    assert_eq!(u32::from_le_bytes(p[4..8].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(p[8..12].try_into().unwrap()), 0);
    assert_eq!(
        u32::from_le_bytes(p[12..16].try_into().unwrap()),
        4 * 1024 * 1024
    );
    assert_eq!(u32::from_le_bytes(p[16..20].try_into().unwrap()), 11);
    assert_eq!(u32::from_le_bytes(p[20..24].try_into().unwrap()), 11);
    assert_eq!(&p[24..35], b"Local\\W_SHM");
    assert_eq!(&p[35..46], b"Local\\W_EVT");
    assert_eq!(p.len(), 46);
}

#[test]
fn test_host_render_hit_rect_layout() {
    use crate::protocol::HostRenderHitRect;
    let r = HostRenderHitRect {
        index: -1,
        x: 1,
        y: 2,
        w: 3,
        h: 4,
    };
    let b = r.to_bytes();
    assert_eq!(b.len(), 20);
    assert_eq!(i32::from_le_bytes(b[0..4].try_into().unwrap()), -1);
    assert_eq!(i32::from_le_bytes(b[16..20].try_into().unwrap()), 4);
}

#[test]
fn test_encode_native_panel_ext_layout_matches_cpp() {
    let frame = encode_native_panel(&NativePanelData {
        visible: true,
        has_prev: true,
        has_next: false,
        vertical: true,
        in_amend: true,
        selected: 1,
        page: 2,
        total_pages: 2,
        preedit: "wo [shi]".into(),
        aux_up: "[+补码 a_]".into(),
        aux_down: "2/2".into(),
        candidates: vec![NativePanelCandidate {
            label: "1".into(),
            text: "我是".into(),
            comment: "ws".into(),
        }],
    });
    assert_eq!(u16::from_le_bytes([frame[2], frame[3]]), CMD_EXT);
    let (kind, body) = decode_ext(&frame[8..]).expect("valid ext envelope");
    assert_eq!(kind, ext_kind::NATIVE_PANEL);
    let expected_flags = native_panel::NATIVE_PANEL_VISIBLE
        | native_panel::NATIVE_PANEL_HAS_PREV
        | native_panel::NATIVE_PANEL_VERTICAL
        | native_panel::NATIVE_PANEL_IN_AMEND;
    assert_eq!(u32::from_le_bytes(body[0..4].try_into().unwrap()), expected_flags);
    assert_eq!(u32::from_le_bytes(body[4..8].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(body[8..12].try_into().unwrap()), 2);
    assert_eq!(u32::from_le_bytes(body[12..16].try_into().unwrap()), 2);
}
