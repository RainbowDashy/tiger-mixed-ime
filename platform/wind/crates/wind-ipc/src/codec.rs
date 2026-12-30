//! 二进制协议编解码器。线格式定义见 [`crate::protocol`]，与 C++ DLL / Swift `.app` 两侧解码器对齐。

use crate::protocol::overlay::{OVERLAY_KIND_SOFTKEYBOARD, OVERLAY_KIND_TOOLBAR};
use crate::protocol::*;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CodecError {
    #[error("buffer too short: need {need}, got {got}")]
    BufferTooShort { need: usize, got: usize },
    #[error("unsupported protocol version: 0x{version:04X}")]
    UnsupportedVersion { version: u16 },
    #[error("payload too large: {size} > {max}")]
    PayloadTooLarge { size: usize, max: usize },
    #[error("invalid UTF-8 in payload: {0}")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),
}

/// 最大二进制协议载荷大小 (1 MiB；与 C++ / Swift 客户端上限对齐，防恶意长度头分配大内存)
pub const MAX_PAYLOAD_SIZE: usize = 1024 * 1024;

/// 从字节流解码 IPC Header
pub fn decode_header(buf: &[u8]) -> Result<IpcHeader, CodecError> {
    if buf.len() < IpcHeader::SIZE {
        return Err(CodecError::BufferTooShort {
            need: IpcHeader::SIZE,
            got: buf.len(),
        });
    }
    let header = IpcHeader::from_bytes(&buf[..8].try_into().unwrap());

    let major = header.major_version();
    let expected_major = PROTOCOL_VERSION & VERSION_MASK;
    if major != expected_major {
        return Err(CodecError::UnsupportedVersion {
            version: header.version,
        });
    }

    if header.length as usize > MAX_PAYLOAD_SIZE {
        return Err(CodecError::PayloadTooLarge {
            size: header.length as usize,
            max: MAX_PAYLOAD_SIZE,
        });
    }

    Ok(header)
}

/// 从载荷字节解码 KeyPayload
pub fn decode_key_payload(payload: &[u8]) -> Result<KeyPayload, CodecError> {
    KeyPayload::from_bytes(payload).ok_or(CodecError::BufferTooShort {
        need: KeyPayload::LEGACY_SIZE,
        got: payload.len(),
    })
}

/// 从载荷字节解码 FocusGainedPayload
pub fn decode_focus_gained(payload: &[u8]) -> Result<FocusGainedPayload, CodecError> {
    FocusGainedPayload::from_bytes(payload).ok_or(CodecError::BufferTooShort {
        need: FocusGainedPayload::SIZE,
        got: payload.len(),
    })
}

/// 解扩展信封载荷 → `(kind, body)`。
pub fn decode_ext(payload: &[u8]) -> Option<(&str, &[u8])> {
    let kind_len = u32::from_le_bytes(payload.get(0..4)?.try_into().ok()?) as usize;
    let kind = std::str::from_utf8(payload.get(4..4 + kind_len)?).ok()?;
    let off = 4 + kind_len;
    let body_len = u32::from_le_bytes(payload.get(off..off + 4)?.try_into().ok()?) as usize;
    let body = payload.get(off + 4..off + 4 + body_len)?;
    Some((kind, body))
}

fn read_len_prefixed(payload: &[u8], off: usize) -> (&str, Option<usize>) {
    let Some(start) = off.checked_add(4) else {
        return ("", None);
    };
    let Some(len_bytes) = payload.get(off..start) else {
        return ("", None);
    };
    let n = u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]]) as usize;
    let Some(end) = start.checked_add(n) else {
        return ("", None);
    };
    match payload.get(start..end) {
        Some(b) => (std::str::from_utf8(b).unwrap_or(""), Some(end)),
        None => ("", None),
    }
}

/// 解 CMD_FOCUS_GAINED 载荷尾部的 darwin bundleID 段（`bundleIdLen:u32 + utf8`，偏移 39）。
pub fn decode_focus_gained_bundle_id(payload: &[u8]) -> &str {
    read_len_prefixed(payload, FocusGainedPayload::VAR_SECTION_OFFSET).0
}

/// 焦点所在顶层窗口的类名；旧 DLL / 段缺失时返回空串。
pub fn decode_focus_gained_window_class(payload: &[u8]) -> &str {
    match read_len_prefixed(payload, FocusGainedPayload::VAR_SECTION_OFFSET) {
        (_, Some(next)) => read_len_prefixed(payload, next).0,
        (_, None) => "",
    }
}

/// 焦点所在顶层窗口的标题（变长段 ③）；旧 DLL / 段缺失时返回空串。
pub fn decode_focus_gained_window_title(payload: &[u8]) -> &str {
    let Some(class_off) = read_len_prefixed(payload, FocusGainedPayload::VAR_SECTION_OFFSET).1
    else {
        return "";
    };
    match read_len_prefixed(payload, class_off) {
        (_, Some(next)) => read_len_prefixed(payload, next).0,
        (_, None) => "",
    }
}

/// 从载荷字节解码 InputStateReportPayload（CMD_INPUT_STATE_REPORT 0x0213）
pub fn decode_input_state_report(payload: &[u8]) -> Result<InputStateReportPayload, CodecError> {
    InputStateReportPayload::from_bytes(payload).ok_or(CodecError::BufferTooShort {
        need: InputStateReportPayload::SIZE,
        got: payload.len(),
    })
}

/// 编码 `CMD_UIELEMENT_PAGE`（0x0219）响应：同步查询空页应答（防旧 DLL 阻塞超时）。
pub fn encode_uielement_page(page: &UiElementPage) -> Vec<u8> {
    let items: Vec<&str> = page
        .items
        .iter()
        .take(UIELEMENT_MAX_ITEMS)
        .map(|s| {
            let mut end = s.len().min(u16::MAX as usize);
            while end > 0 && !s.is_char_boundary(end) {
                end -= 1;
            }
            &s[..end]
        })
        .collect();
    let body_len = 16 + items.iter().map(|s| 2 + s.len()).sum::<usize>();
    let mut buf = Vec::with_capacity(IpcHeader::SIZE + body_len);
    buf.extend_from_slice(&IpcHeader::new(CMD_UIELEMENT_PAGE, body_len as u32).to_bytes());
    buf.extend_from_slice(&page.selected.to_le_bytes());
    buf.extend_from_slice(&page.page_size.max(1).to_le_bytes());
    buf.extend_from_slice(&page.current_page.to_le_bytes());
    buf.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for s in items {
        buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    buf
}

/// 编码 CommitText 响应 (CMD_COMMIT_TEXT 0x0101)
pub fn encode_commit_text(
    text: &str,
    new_composition: Option<&str>,
    mode_changed: bool,
    chinese_mode: bool,
    has_new_composition: bool,
) -> Vec<u8> {
    let text_bytes = text.as_bytes();
    let comp_bytes = new_composition.map(|s| s.as_bytes());
    let comp_len = comp_bytes.map_or(0, |b| b.len());

    let mut flags: u32 = 0;
    if mode_changed {
        flags |= 0x01;
    }
    if comp_bytes.is_some() || has_new_composition {
        flags |= 0x02;
    }
    if chinese_mode {
        flags |= 0x04;
    }

    let total = 12 + text_bytes.len() + comp_len;
    let mut buf = Vec::with_capacity(IpcHeader::SIZE + total);

    let ipc = IpcHeader::new(CMD_COMMIT_TEXT, total as u32);
    buf.extend_from_slice(&ipc.to_bytes());

    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&(text_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(comp_len as u32).to_le_bytes());
    buf.extend_from_slice(text_bytes);
    if let Some(comp) = comp_bytes {
        buf.extend_from_slice(comp);
    }

    buf
}

/// 编码 CommitResult 响应 (CMD_COMMIT_RESULT 0x0105)
pub fn encode_commit_result(
    barrier_seq: u16,
    text: &str,
    new_composition: Option<&str>,
    mode_changed: bool,
    chinese_mode: bool,
) -> Vec<u8> {
    let text_bytes = text.as_bytes();
    let comp_bytes = new_composition.map(|s| s.as_bytes());
    let comp_len = comp_bytes.map_or(0, |b| b.len());

    let mut flags: u16 = 0;
    if mode_changed {
        flags |= COMMIT_FLAG_MODE_CHANGED;
    }
    if comp_bytes.is_some() {
        flags |= COMMIT_FLAG_HAS_NEW_COMPOSITION;
    }
    if chinese_mode {
        flags |= COMMIT_FLAG_CHINESE_MODE;
    }

    let total = 12 + text_bytes.len() + comp_len;
    let mut buf = Vec::with_capacity(IpcHeader::SIZE + total);

    let ipc = IpcHeader::new(CMD_COMMIT_RESULT, total as u32);
    buf.extend_from_slice(&ipc.to_bytes());

    buf.extend_from_slice(&barrier_seq.to_le_bytes());
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&(text_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(comp_len as u32).to_le_bytes());
    buf.extend_from_slice(text_bytes);
    if let Some(comp) = comp_bytes {
        buf.extend_from_slice(comp);
    }

    buf
}

/// 从载荷字节解码 CommitRequestPayload
pub fn decode_commit_request(payload: &[u8]) -> Result<CommitRequestPayload, CodecError> {
    if payload.len() < 8 {
        return Err(CodecError::BufferTooShort {
            need: 8,
            got: payload.len(),
        });
    }
    let barrier_seq = u16::from_le_bytes([payload[0], payload[1]]);
    let trigger_key = u16::from_le_bytes([payload[2], payload[3]]);
    let modifiers = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);

    let input_buffer = if payload.len() >= 12 {
        let buf_len =
            u32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]) as usize;
        if payload.len() >= 12 + buf_len {
            String::from_utf8(payload[12..12 + buf_len].to_vec()).unwrap_or_default()
        } else {
            String::new()
        }
    } else {
        String::new()
    };

    Ok(CommitRequestPayload {
        barrier_seq,
        trigger_key,
        modifiers,
        input_buffer,
    })
}

/// 编码 UpdateComposition 响应
pub fn encode_update_composition(text: &str, caret_pos: u32) -> Vec<u8> {
    let text_bytes = text.as_bytes();
    let payload_len = 4 + text_bytes.len();
    let mut buf = Vec::with_capacity(IpcHeader::SIZE + payload_len);
    let ipc = IpcHeader::new(CMD_UPDATE_COMPOSITION, payload_len as u32);
    buf.extend_from_slice(&ipc.to_bytes());
    buf.extend_from_slice(&caret_pos.to_le_bytes());
    buf.extend_from_slice(text_bytes);
    buf
}

/// 编码 ACK 响应
pub fn encode_ack() -> Vec<u8> {
    IpcHeader::new(CMD_ACK, 0).to_bytes().to_vec()
}

/// 编码 ModePush 响应（FocusGained 同步路径）
pub fn encode_mode_push(chinese_mode: bool, full_width: bool, chinese_punct: bool) -> Vec<u8> {
    let mut flags: u32 = 0;
    if chinese_mode {
        flags |= STATUS_CHINESE_MODE;
    }
    if full_width {
        flags |= STATUS_FULL_WIDTH;
    }
    if chinese_punct {
        flags |= STATUS_CHINESE_PUNCT;
    }
    let ipc = IpcHeader::new(CMD_MODE_PUSH, 4);
    let mut out = ipc.to_bytes().to_vec();
    out.extend_from_slice(&flags.to_le_bytes());
    out
}

/// 编码「只重取语言栏图标」推送（无载荷，见 [`CMD_REFRESH_ICON`]）。
pub fn encode_refresh_icon() -> Vec<u8> {
    IpcHeader::new(CMD_REFRESH_ICON, 0).to_bytes().to_vec()
}

/// 编码 PassThrough 响应
pub fn encode_pass_through() -> Vec<u8> {
    IpcHeader::new(CMD_PASS_THROUGH, 0).to_bytes().to_vec()
}

/// 编码 Consumed 响应
pub fn encode_consumed() -> Vec<u8> {
    IpcHeader::new(CMD_CONSUMED, 0).to_bytes().to_vec()
}

/// 编码 ClearComposition 响应
pub fn encode_clear_composition() -> Vec<u8> {
    IpcHeader::new(CMD_CLEAR_COMPOSITION, 0).to_bytes().to_vec()
}

/// 编码 StatusUpdate 响应 (CMD_STATUS_UPDATE 0x0202)
#[allow(clippy::too_many_arguments)]
pub fn encode_status_update(
    chinese_mode: bool,
    full_width: bool,
    chinese_punct: bool,
    toolbar_visible: bool,
    caps_lock: bool,
    host_render_avail: bool,
    soft_keyboard: bool,
    soft_keyboard_keys: bool,
    hotkey_session: bool,
    key_down_hashes: &[u32],
    key_up_hashes: &[u32],
    icon_label: &str,
) -> Vec<u8> {
    encode_status_update_ex(
        CMD_STATUS_UPDATE,
        chinese_mode,
        full_width,
        chinese_punct,
        toolbar_visible,
        caps_lock,
        host_render_avail,
        soft_keyboard,
        soft_keyboard_keys,
        hotkey_session,
        key_down_hashes,
        key_up_hashes,
        icon_label,
    )
}

/// 编码 ActivationStatusPush (CMD_ACTIVATION_STATUS_PUSH 0x020C)
#[allow(clippy::too_many_arguments)]
pub fn encode_activation_status_push(
    chinese_mode: bool,
    full_width: bool,
    chinese_punct: bool,
    toolbar_visible: bool,
    caps_lock: bool,
    host_render_avail: bool,
    soft_keyboard: bool,
    soft_keyboard_keys: bool,
    hotkey_session: bool,
    key_down_hashes: &[u32],
    key_up_hashes: &[u32],
    icon_label: &str,
) -> Vec<u8> {
    encode_status_update_ex(
        CMD_ACTIVATION_STATUS_PUSH,
        chinese_mode,
        full_width,
        chinese_punct,
        toolbar_visible,
        caps_lock,
        host_render_avail,
        soft_keyboard,
        soft_keyboard_keys,
        hotkey_session,
        key_down_hashes,
        key_up_hashes,
        icon_label,
    )
}

/// 编码 StatePush (CMD_STATE_PUSH 0x0206)
#[allow(clippy::too_many_arguments)]
pub fn encode_state_push(
    chinese_mode: bool,
    full_width: bool,
    chinese_punct: bool,
    toolbar_visible: bool,
    caps_lock: bool,
    soft_keyboard: bool,
    soft_keyboard_keys: bool,
    hotkey_session: bool,
    icon_label: &str,
) -> Vec<u8> {
    encode_status_update_ex(
        CMD_STATE_PUSH,
        chinese_mode,
        full_width,
        chinese_punct,
        toolbar_visible,
        caps_lock,
        false,
        soft_keyboard,
        soft_keyboard_keys,
        hotkey_session,
        &[],
        &[],
        icon_label,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_status_update_ex(
    command: u16,
    chinese_mode: bool,
    full_width: bool,
    chinese_punct: bool,
    toolbar_visible: bool,
    caps_lock: bool,
    host_render_avail: bool,
    soft_keyboard: bool,
    soft_keyboard_keys: bool,
    hotkey_session: bool,
    key_down_hashes: &[u32],
    key_up_hashes: &[u32],
    icon_label: &str,
) -> Vec<u8> {
    let mut flags: u32 = 0;
    if chinese_mode {
        flags |= STATUS_CHINESE_MODE;
    }
    if full_width {
        flags |= STATUS_FULL_WIDTH;
    }
    if chinese_punct {
        flags |= STATUS_CHINESE_PUNCT;
    }
    if toolbar_visible {
        flags |= STATUS_TOOLBAR_VISIBLE;
    }
    if caps_lock {
        flags |= STATUS_CAPS_LOCK;
    }
    if host_render_avail {
        flags |= STATUS_HOST_RENDER_AVAIL;
    }
    if soft_keyboard {
        flags |= STATUS_SOFT_KEYBOARD;
    }
    if soft_keyboard_keys {
        flags |= STATUS_SOFT_KEYBOARD_KEYS;
    }
    if hotkey_session {
        flags |= STATUS_HOTKEY_SESSION;
    }

    let key_down_count = key_down_hashes.len() as u32;
    let key_up_count = key_up_hashes.len() as u32;
    let label_bytes = icon_label.as_bytes();
    let hash_total = (key_down_count + key_up_count) as usize * 4;
    let payload_len = 12 + hash_total + label_bytes.len();

    let mut buf = Vec::with_capacity(IpcHeader::SIZE + payload_len);
    let ipc = IpcHeader::new(command, payload_len as u32);
    buf.extend_from_slice(&ipc.to_bytes());
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&key_down_count.to_le_bytes());
    buf.extend_from_slice(&key_up_count.to_le_bytes());
    for h in key_down_hashes {
        buf.extend_from_slice(&h.to_le_bytes());
    }
    for h in key_up_hashes {
        buf.extend_from_slice(&h.to_le_bytes());
    }
    buf.extend_from_slice(label_bytes);
    buf
}

/// 编码批处理响应
pub fn encode_batch_response(sub_messages: &[Vec<u8>]) -> Vec<u8> {
    let sub_total: usize = sub_messages.iter().map(|m| m.len()).sum();
    let payload_len = 4 + sub_total;

    let mut buf = Vec::with_capacity(IpcHeader::SIZE + payload_len);
    let ipc = IpcHeader::new(CMD_BATCH_RESPONSE, payload_len as u32);
    buf.extend_from_slice(&ipc.to_bytes());
    buf.extend_from_slice(&(sub_messages.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    for msg in sub_messages {
        buf.extend_from_slice(msg);
    }
    buf
}

/// 编码 HostRenderSetup 响应 (CMD_HOST_RENDER_SETUP 0x0501，Windows)
pub fn encode_host_render_setup(
    instance_id: u32,
    entries: &[crate::protocol::HostRenderSetupEntry],
) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&instance_id.to_le_bytes());
    payload.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        let shm = e.shm_name.as_bytes();
        let evt = e.event_name.as_bytes();
        payload.extend_from_slice(&e.window_kind.to_le_bytes());
        payload.extend_from_slice(&e.max_buffer_size.to_le_bytes());
        payload.extend_from_slice(&(shm.len() as u32).to_le_bytes());
        payload.extend_from_slice(&(evt.len() as u32).to_le_bytes());
        payload.extend_from_slice(shm);
        payload.extend_from_slice(evt);
    }
    let mut buf = Vec::with_capacity(IpcHeader::SIZE + payload.len());
    let ipc = IpcHeader::new(CMD_HOST_RENDER_SETUP, payload.len() as u32);
    buf.extend_from_slice(&ipc.to_bytes());
    buf.extend_from_slice(&payload);
    buf
}

#[cfg(test)]
mod refresh_icon_tests {
    use super::*;

    #[test]
    fn refresh_icon_command_id_is_frozen_at_0x0216() {
        assert_eq!(
            CMD_REFRESH_ICON, 0x0216,
            "改了命令号必须同步 wind_tsf/include/BinaryProtocol.h 的 CMD_REFRESH_ICON"
        );
    }

    #[test]
    fn refresh_icon_frame_is_header_only() {
        let f = encode_refresh_icon();
        assert_eq!(f.len(), IpcHeader::SIZE, "刷新图标帧应当只有 header");
        assert_eq!(u16::from_le_bytes([f[2], f[3]]), CMD_REFRESH_ICON);
        assert_eq!(u32::from_le_bytes(f[4..8].try_into().unwrap()), 0);
    }
}

#[cfg(test)]
#[path = "codec_tests.rs"]
mod tests;

// ── darwin / linux host-render push 帧编码器 ──

fn push_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn frame(cmd: u16, payload: Vec<u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(IpcHeader::SIZE + payload.len());
    out.extend_from_slice(&IpcHeader::new(cmd, payload.len() as u32).to_bytes());
    out.extend_from_slice(&payload);
    out
}

/// CmdHostRenderFrame (0x0502, 60B)
#[allow(clippy::too_many_arguments)]
pub fn encode_host_render_frame(
    seq: u32,
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    flags: u32,
    scale: u32,
    content: (i32, i32),
    above: (i32, i32),
    place_box: (i32, i32, i32, i32),
) -> Vec<u8> {
    let mut p = Vec::with_capacity(60);
    p.extend_from_slice(&seq.to_le_bytes());
    p.extend_from_slice(&x.to_le_bytes());
    p.extend_from_slice(&y.to_le_bytes());
    p.extend_from_slice(&w.to_le_bytes());
    p.extend_from_slice(&h.to_le_bytes());
    p.extend_from_slice(&flags.to_le_bytes());
    p.extend_from_slice(&scale.to_le_bytes());
    p.extend_from_slice(&content.0.to_le_bytes());
    p.extend_from_slice(&content.1.to_le_bytes());
    let (bx, by, bw, bh) = place_box;
    for v in [above.0, above.1, bx, by, bw, bh] {
        p.extend_from_slice(&v.to_le_bytes());
    }
    frame(CMD_HOST_RENDER_FRAME, p)
}

/// CmdCandidateRects (0x0503)
pub fn encode_candidate_rects(rects: &[(i32, i32, i32, i32, i32)]) -> Vec<u8> {
    let mut p = Vec::with_capacity(4 + rects.len() * 20);
    p.extend_from_slice(&(rects.len() as u32).to_le_bytes());
    for (idx, x, y, w, h) in rects {
        for v in [idx, x, y, w, h] {
            p.extend_from_slice(&v.to_le_bytes());
        }
    }
    frame(CMD_CANDIDATE_RECTS, p)
}

/// CmdModeStatus (0x0504): flags:u32 + effective_mode:u32 + labelLen:u32 + label(UTF-8)
pub fn encode_mode_status(flags: u32, effective_mode: u32, label: &str) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&flags.to_le_bytes());
    p.extend_from_slice(&effective_mode.to_le_bytes());
    push_string(&mut p, label);
    frame(CMD_MODE_STATUS, p)
}

/// 统一菜单树的线格式节点。
#[derive(Debug, Clone, Default)]
pub struct MenuNode {
    pub id: i32,
    pub separator: bool,
    pub checked: bool,
    pub disabled: bool,
    pub label: String,
    pub children: Vec<MenuNode>,
}

/// CmdMenuShow (0x0506): 统一菜单树。
pub fn encode_menu_show(items: &[MenuNode]) -> Vec<u8> {
    let mut p = Vec::new();
    push_menu_items(&mut p, items);
    frame(CMD_MENU_SHOW, p)
}

fn push_menu_items(out: &mut Vec<u8>, items: &[MenuNode]) {
    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for it in items {
        out.extend_from_slice(&it.id.to_le_bytes());
        let flags = (it.separator as u8) | ((it.checked as u8) << 1) | ((it.disabled as u8) << 2);
        out.push(flags);
        push_string(out, &it.label);
        push_menu_items(out, &it.children);
    }
}

/// [`CMD_OVERLAY_FRAME`] 的元数据（像素在该层的 SHM 段里）。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OverlayFrameMeta {
    pub kind: u32,
    pub seq: u32,
    pub width: u32,
    pub height: u32,
    pub flags: u32,
    pub place: u32,
    pub x: i32,
    pub y: i32,
    pub alt_x: i32,
    pub alt_y: i32,
    pub anchor: u32,
    pub margin: i32,
    pub content_x: i32,
    pub content_y: i32,
    pub content_w: u32,
    pub content_h: u32,
    pub duration_ms: i32,
    pub scale: f32,
    pub drag: Vec<[i32; 4]>,
}

/// CmdOverlayFrame (0x0513, 72B)
pub fn encode_overlay_frame(m: &OverlayFrameMeta) -> Vec<u8> {
    let mut p = Vec::with_capacity(72);
    for v in [m.kind, m.seq, m.width, m.height, m.flags, m.place] {
        p.extend_from_slice(&v.to_le_bytes());
    }
    for v in [m.x, m.y, m.alt_x, m.alt_y] {
        p.extend_from_slice(&v.to_le_bytes());
    }
    p.extend_from_slice(&m.anchor.to_le_bytes());
    for v in [m.margin, m.content_x, m.content_y] {
        p.extend_from_slice(&v.to_le_bytes());
    }
    for v in [m.content_w, m.content_h] {
        p.extend_from_slice(&v.to_le_bytes());
    }
    p.extend_from_slice(&m.duration_ms.to_le_bytes());
    p.extend_from_slice(&m.scale.to_le_bytes());
    if matches!(m.kind, OVERLAY_KIND_TOOLBAR | OVERLAY_KIND_SOFTKEYBOARD) {
        p.extend_from_slice(&(m.drag.len() as u32).to_le_bytes());
        for r in &m.drag {
            for v in r {
                p.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    frame(CMD_OVERLAY_FRAME, p)
}

/// 编码扩展信封消息 (CMD_EXT 0x0E01)：`kindLen u32 + kind + bodyLen u32 + body`。
pub fn encode_ext(kind: &str, body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(8 + kind.len() + body.len());
    push_string(&mut payload, kind);
    payload.extend_from_slice(&(body.len() as u32).to_le_bytes());
    payload.extend_from_slice(body);
    frame(CMD_EXT, payload)
}

/// Linux Fcitx5 原生候选面板的单条候选。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NativePanelCandidate {
    pub label: String,
    pub text: String,
    pub comment: String,
}

/// Linux Fcitx5 原生候选面板快照（经 `CMD_EXT("native.panel")` 下发）。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NativePanelData {
    pub visible: bool,
    pub has_prev: bool,
    pub has_next: bool,
    pub vertical: bool,
    pub in_amend: bool,
    pub selected: u32,
    pub page: u32,
    pub total_pages: u32,
    pub preedit: String,
    pub aux_up: String,
    pub aux_down: String,
    pub candidates: Vec<NativePanelCandidate>,
}

/// 编码 Linux Fcitx5 原生候选面板快照（与 `wind_linux::decodeNativePanel` 字节对齐）。
pub fn encode_native_panel(data: &NativePanelData) -> Vec<u8> {
    use crate::protocol::native_panel::*;
    let mut flags = 0u32;
    if data.visible {
        flags |= NATIVE_PANEL_VISIBLE;
    }
    if data.has_prev {
        flags |= NATIVE_PANEL_HAS_PREV;
    }
    if data.has_next {
        flags |= NATIVE_PANEL_HAS_NEXT;
    }
    if data.vertical {
        flags |= NATIVE_PANEL_VERTICAL;
    }
    if data.in_amend {
        flags |= NATIVE_PANEL_IN_AMEND;
    }
    let mut body = Vec::with_capacity(64 + data.candidates.len() * 32);
    for v in [flags, data.selected, data.page, data.total_pages] {
        body.extend_from_slice(&v.to_le_bytes());
    }
    push_string(&mut body, &data.preedit);
    push_string(&mut body, &data.aux_up);
    push_string(&mut body, &data.aux_down);
    body.extend_from_slice(&(data.candidates.len() as u32).to_le_bytes());
    for c in &data.candidates {
        push_string(&mut body, &c.label);
        push_string(&mut body, &c.text);
        push_string(&mut body, &c.comment);
    }
    encode_ext(ext_kind::NATIVE_PANEL, &body)
}

/// 编码配置同步消息 (CMD_SYNC_CONFIG 0x0303)
pub fn encode_sync_config(key: &str, value: &[u8]) -> Vec<u8> {
    let key_bytes = key.as_bytes();
    let mut payload = Vec::with_capacity(2 + 4 + key_bytes.len() + value.len());
    payload.extend_from_slice(&(key_bytes.len() as u16).to_le_bytes());
    payload.extend_from_slice(&(value.len() as u32).to_le_bytes());
    payload.extend_from_slice(key_bytes);
    payload.extend_from_slice(value);
    frame(CMD_SYNC_CONFIG, payload)
}

/// 编码「英半列有自定义映射的源字符集合」（对齐 TSF KeyEventSink::OnSyncConfig）
pub fn encode_custom_en_punct_value(chars: &[char]) -> Vec<u8> {
    let n = chars.len().min(u8::MAX as usize);
    let mut value = Vec::with_capacity(1 + n * 2);
    value.push(n as u8);
    for c in chars.iter().take(n) {
        value.extend_from_slice(&(*c as u16).to_le_bytes());
    }
    value
}

#[cfg(test)]
mod custom_en_punct_tests {
    use super::*;

    #[test]
    fn layout_is_count_then_utf16_le() {
        assert_eq!(encode_custom_en_punct_value(&[]), vec![0]);
        assert_eq!(
            encode_custom_en_punct_value(&['"', '\'']),
            vec![2, 0x22, 0x00, 0x27, 0x00]
        );
    }
}

#[cfg(test)]
#[path = "codec_darwin_push_tests.rs"]
mod darwin_push_tests;
