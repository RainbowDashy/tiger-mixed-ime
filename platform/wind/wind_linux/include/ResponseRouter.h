// 把服务回来的响应帧路由成对宿主文本框的操作（纯逻辑，不依赖 Fcitx5）。
//
// 这是 wind_macos/Sources/WindInputKit/IPC/BridgeResponseRouter.swift 的 C++ 移植，
// 语义逐条对齐（组合 / 上屏 / 数字后智能标点记账）。
// 抽成纯逻辑的理由与 Swift 侧相同：单测不必起 Fcitx5。
#pragma once

#include "Codec.h"

#include <cstdint>
#include <string>

namespace windlinux {

/// 宿主文本框的抽象（Fcitx5 侧由 InputContext 实现，单测用桩）。
class TextSink {
public:
    virtual ~TextSink() = default;
    /// 真上屏。
    virtual void commitText(const std::string& utf8) = 0;
    /// 摆组合串（预编辑）。`utf8` 为空 = 清除组合。`caretBytes` 为组合内光标的 UTF-8 字节偏移。
    virtual void setPreedit(const std::string& utf8, size_t caretBytes) = 0;
};

/// 数字后智能标点的 prevChar 记账——对位 Swift `SmartPunctDigitTracker`。「数字后」只认本记账
/// （三平台一致）：宿主 surrounding text 里的数字不算——那会把「光标恰好停在旧数字后面」也当成
/// 数字后，用户在那里打不出全角标点。
class DigitTracker {
public:
    uint16_t prevChar() const { return prevChar_; }
    /// 发给服务端的 prevChar（对位 Windows `WindSmartPunct::ResolvePrevChar`）。`hostChar` 是
    /// surrounding text 读到的光标前字符（0 = 读不到）：记账有数字就报记账；否则报宿主字符，
    /// 但 ASCII 数字抹成 0。
    uint16_t resolve(uint16_t hostChar) const
    {
        if (prevChar_ != 0) {
            return prevChar_;
        }
        return hostChar >= 0x30 && hostChar <= 0x39 ? 0 : hostChar;
    }
    void reset() { prevChar_ = 0; }
    /// 这一键产出的数字字符（0 = 不产出数字）。Ctrl/Alt/Win + 数字是宿主快捷键，不记。
    static uint16_t digitChar(uint32_t vk, uint32_t modifiers);
    /// 按键透传回宿主：产出数字则记，否则清零。
    void noteKeyPassthrough(uint32_t vk, uint32_t modifiers) { prevChar_ = digitChar(vk, modifiers); }
    /// 经引擎上屏的文本：末位是 ASCII 数字则记，否则清零；空串不动。
    void noteCommittedText(const std::string& utf8);

private:
    uint16_t prevChar_ = 0;
};

class ResponseRouter {
public:
    /// 路由一帧。返回值 = 按键是否被输入法消费（false ⇒ 交还宿主）。
    ///
    /// `hostShortcut`：触发本帧的按键带 Ctrl/Alt/Super。此时 ClearComposition 只表示「把组合
    /// 清掉」，不表示这个键归输入法——宿主仍须收到它去执行复制/粘贴（对位 Swift 同名参数）。
    bool apply(const Frame& frame, TextSink* sink, bool hostShortcut = false);

    /// 结束组合（失焦 / 宿主要求 reset）。
    void applyClearComposition(TextSink* sink);

    /// 焦点换了：本端状态全部作废（不碰宿主）。
    void reset();

    bool hasComposition() const { return !compositionText_.empty(); }
    const std::string& compositionText() const { return compositionText_; }
    DigitTracker& digitTracker() { return digits_; }
    /// 按键透传回宿主。
    void noteKeyPassthrough(uint32_t vk, uint32_t modifiers)
    {
        digits_.noteKeyPassthrough(vk, modifiers);
    }

private:
    void applyCommitText(const CommitTextPayload& p, TextSink* sink);
    void applyUpdateComposition(const UpdateCompositionPayload& p, TextSink* sink);
    void insertCommitted(const std::string& text, TextSink* sink);
    void applyMarkedText(const std::string& text, size_t caretUtf16, TextSink* sink);
    void clearPreeditIfAny(TextSink* sink);

    std::string compositionText_;
    DigitTracker digits_;
};

} // namespace windlinux
