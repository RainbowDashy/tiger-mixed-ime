// 帧编解码（纯 C++17，不依赖 Fcitx5）。
//
// 线上格式：8 字节头（u16 version | u16 cmd | u32 length，全部小端）+ payload。
// 帧布局真源是 Rust `wind-ipc/src/codec.rs`。
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace windlinux {

using Bytes = std::vector<uint8_t>;

struct Frame {
    uint16_t cmd = 0;
    bool isAsync = false;
    Bytes payload;
};

// ── 头 ──────────────────────────────────────────────────────────────
constexpr size_t HEADER_SIZE = 8;
constexpr uint32_t MAX_PAYLOAD_SIZE = 1024 * 1024;

Bytes encodeHeader(uint16_t cmd, uint32_t payloadLen, bool async = false);

struct HeaderInfo {
    uint16_t cmd = 0;
    uint32_t length = 0;
    bool isAsync = false;
};

enum class HeaderError { None, VersionMismatch, PayloadTooLarge };

/// 解 8 字节头。版本只比 major（高 4 位，剥掉 AsyncFlag 之后），与 Swift/Rust 一致。
HeaderError decodeHeader(const uint8_t* buf, HeaderInfo& out);

// ── 上行编码（返回完整帧：头 + payload）────────────────────────────────

Bytes encodeEmptyFrame(uint16_t cmd, bool async = false);

struct KeyEvent {
    uint32_t keyCode = 0;   // Windows VK
    uint32_t scanCode = 0;  // Linux 不上报扫描码，恒 0（同 macOS）
    uint32_t modifiers = 0; // KEYMOD_* 通用位
    uint8_t eventType = 0;  // KEY_EVENT_DOWN / KEY_EVENT_UP
    uint8_t toggles = 0;    // TOGGLE_CAPSLOCK / TOGGLE_NUMLOCK
    uint16_t eventSeq = 0;
    uint16_t prevChar = 0;  // 光标前一字符（UTF-16，0 = 不可用）
    uint16_t seqChar = 0;   // 保留线字段（20 字节 KeyPayload 布局），恒 0
};

/// CMD_KEY_EVENT：20 字节 payload（KeyPayload）。
Bytes encodeKeyEventFrame(const KeyEvent& e);

/// CMD_FOCUS_GAINED：39 字节定长段 + `bundleIdLen u32 + bundleId` + `windowClassLen u32 + windowClass`。
Bytes encodeFocusGainedFrame(uint64_t clientToken, uint64_t inputScopeMask,
                             const std::string& hostName, const std::string& windowClass);

/// CMD_FOCUS_LOST：clientToken u64 + reason u8（9 字节）。同步发送、服务端回 ack。
Bytes encodeFocusLostFrame(uint64_t clientToken, uint8_t reason);

/// CMD_IME_ACTIVATED / CMD_IME_DEACTIVATED：clientToken u64（带 AsyncFlag）。
Bytes encodeClientTokenFrame(uint16_t cmd, uint64_t clientToken);

/// CMD_CARET_UPDATE：x/y/height（12 字节版）。
Bytes encodeCaretUpdateFrame(int32_t x, int32_t y, int32_t height);

/// CMD_CANDIDATE_SELECT：页内下标 i32（<0 为翻页按钮：-1 上页 / -2 下页）。
Bytes encodeCandidateSelectFrame(int32_t index);
/// CMD_CANDIDATE_HOVER：页内下标 i32；负值折成 INT32_MIN。
Bytes encodeCandidateHoverFrame(int32_t index);
/// CMD_CANDIDATE_SCROLL：delta i32，WHEEL_DELTA(120) 倍数，正 = 上滚。
Bytes encodeCandidateScrollFrame(int32_t delta);
/// CMD_MENU_ACTION：菜单 id i32。
Bytes encodeMenuActionFrame(int32_t id);
/// CMD_EXT（上行扩展信封）：kindLen u32 + kind + bodyLen u32 + body。
Bytes encodeExtFrame(const std::string& kind, const std::string& body);

// ── 下行解码（只解 payload，不含头）────────────────────────────────────

struct CommitTextPayload {
    uint32_t flags = 0;
    std::string text;
    std::string newComposition;
};
/// CMD_COMMIT_TEXT：flags u32 + textLen u32 + compLen u32 + text + composition。
std::optional<CommitTextPayload> decodeCommitText(const Bytes& p);

struct UpdateCompositionPayload {
    uint32_t caretPos = 0; // 组合内光标，UTF-16 码元
    std::string text;
};
/// CMD_UPDATE_COMPOSITION：caretPos u32 + text（剩余字节）。
std::optional<UpdateCompositionPayload> decodeUpdateComposition(const Bytes& p);

struct ExtEnvelope {
    std::string kind;
    Bytes body;
};
/// CMD_EXT（下行扩展信封）。解不出返回空——调用方按「未知消息」安静忽略。
std::optional<ExtEnvelope> decodeExt(const Bytes& p);

/// Linux Fcitx5 原生面板中的单条候选。
struct NativeCandidate {
    std::string label;
    std::string text;
    std::string comment;
};

/// `CMD_EXT(kind="native.panel")` 的结构化文本面板快照。
struct NativePanelPayload {
    uint32_t flags = 0;
    uint32_t selected = 0;
    uint32_t page = 1;
    uint32_t totalPages = 1;
    std::string preedit;
    std::string auxUp;
    std::string auxDown;
    std::vector<NativeCandidate> candidates;

    bool visible() const { return (flags & 0x0001u) != 0; }
    bool hasPrev() const { return (flags & 0x0002u) != 0; }
    bool hasNext() const { return (flags & 0x0004u) != 0; }
    bool vertical() const { return (flags & 0x0008u) != 0; }
    bool inAmend() const { return (flags & 0x0010u) != 0; }
};
/// 解码 `EXT_KIND_NATIVE_PANEL` body（对齐 Rust `wind_ipc::codec::encode_native_panel`）。
std::optional<NativePanelPayload> decodeNativePanel(const Bytes& body);

// ── 工具 ────────────────────────────────────────────────────────────

/// FNV-1a 32 位散列，结果恒非 0（空串返回 0）。
uint32_t stableHash(const std::string& s);

} // namespace windlinux
