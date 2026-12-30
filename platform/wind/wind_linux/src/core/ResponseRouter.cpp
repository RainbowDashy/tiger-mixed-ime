#include "ResponseRouter.h"

#include "Protocol.h"
#include "Utf.h"

namespace windlinux {

uint16_t DigitTracker::digitChar(uint32_t vk, uint32_t modifiers)
{
    // Ctrl/Alt/Win + 数字是宿主快捷键，一个字符都不往文档写；记了就是幻影数字。
    if (modifiers & (KEYMOD_CTRL | KEYMOD_ALT | KEYMOD_WIN)) {
        return 0;
    }
    if (vk >= 0x30 && vk <= 0x39) {
        // Shift + 主键盘数字产出的是符号（!@#…）而非数字。
        return (modifiers & KEYMOD_SHIFT) ? 0 : uint16_t(vk);
    }
    if (vk >= 0x60 && vk <= 0x69) { // VK_NUMPAD0..9：主键盘与小键盘都要认
        return uint16_t(0x30 + (vk - 0x60));
    }
    return 0;
}

void DigitTracker::noteCommittedText(const std::string& utf8)
{
    if (utf8.empty()) {
        return;
    }
    uint32_t last = lastCodepoint(utf8);
    prevChar_ = (last >= 0x30 && last <= 0x39) ? uint16_t(last) : 0;
}

void ResponseRouter::reset()
{
    compositionText_.clear();
    digits_.reset();
}

bool ResponseRouter::apply(const Frame& frame, TextSink* sink, bool hostShortcut)
{
    switch (frame.cmd) {
    case CMD_PASS_THROUGH:
        return false;

    case CMD_CONSUMED:
    case CMD_ACK:
        return true;

    case CMD_COMMIT_TEXT:
        if (auto p = decodeCommitText(frame.payload)) {
            applyCommitText(*p, sink);
        }
        return true;

    case CMD_UPDATE_COMPOSITION:
        if (auto p = decodeUpdateComposition(frame.payload)) {
            applyUpdateComposition(*p, sink);
        }
        return true;

    case CMD_CLEAR_COMPOSITION:
        applyClearComposition(sink);
        // 快捷键组合触发的清组合：组合已清，但按键交还宿主。
        return !hostShortcut;

    default:
        return true; // 未知 cmd（含 STATUS_UPDATE / MODE_PUSH）：默认消费，避免重复出字符
    }
}

void ResponseRouter::applyCommitText(const CommitTextPayload& p, TextSink* sink)
{
    // 先上屏、再收掉旧组合，与 Fcitx5 自带引擎同序。Fcitx5 的 commitString 不会顺带清
    // client preedit；反过来先清空预编辑，Electron 输入框冷启动后的第一次会把随后的 CommitString 丢掉。
    insertCommitted(p.text, sink);
    clearPreeditIfAny(sink);

    if (!p.newComposition.empty()) {
        // 内联 preedit：commit 后立即开始新一轮组合
        compositionText_ = p.newComposition;
        applyMarkedText(p.newComposition, utf16Length(p.newComposition), sink);
    }
}

void ResponseRouter::applyUpdateComposition(const UpdateCompositionPayload& p, TextSink* sink)
{
    compositionText_ = p.text;
    applyMarkedText(p.text, p.caretPos, sink);
}

void ResponseRouter::applyClearComposition(TextSink* sink)
{
    if (sink) {
        sink->setPreedit("", 0);
    }
    compositionText_.clear();
}

void ResponseRouter::insertCommitted(const std::string& text, TextSink* sink)
{
    // 真写进文档的唯一出口：上屏 + 记账。sink 为空 = 什么都没写进文档，也就不记账。
    if (!sink) {
        return;
    }
    sink->commitText(text);
    digits_.noteCommittedText(text);
}

void ResponseRouter::applyMarkedText(const std::string& text, size_t caretUtf16, TextSink* sink)
{
    if (!sink) {
        return;
    }
    size_t len16 = utf16Length(text);
    if (caretUtf16 > len16) {
        caretUtf16 = len16;
    }
    sink->setPreedit(text, utf16OffsetToUtf8(text, caretUtf16));
    // 组合串也是「看得见地摆在光标前」的东西，同样记账；光标不在串尾时拿不准，清零。
    if (caretUtf16 >= len16) {
        digits_.noteCommittedText(text);
    } else {
        digits_.reset();
    }
}

void ResponseRouter::clearPreeditIfAny(TextSink* sink)
{
    // 上屏之后再调；为什么不能反过来见 applyCommitText。
    if (!compositionText_.empty() && sink) {
        sink->setPreedit("", 0);
    }
    compositionText_.clear();
}

} // namespace windlinux
