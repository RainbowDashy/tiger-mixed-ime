// 交给 Fcitx5 呈现的那部分宿主 UI 的纯逻辑：托盘 / 面板的中英模式图标、应用内预编辑显示什么。
//
// 与候选窗、浮层不同，这两样不是自绘的：模式图标由 Fcitx5 的 UI 模块（classicui 托盘、
// notificationitem 的 StatusNotifierItem、kimpanel）经 `subModeIcon` 取，预编辑由应用自己画。
// 本端只决定给它们什么。
#pragma once

#include "Codec.h"

#include <cstdint>
#include <optional>
#include <string>

namespace windlinux {

/// 状态帧里与托盘图标有关的那几项。
struct ModeStatus {
    bool chinese = true;
    /// 大写锁定：只有带完整状态头的帧（`STATUS_UPDATE` / `STATE_PUSH` / `ACTIVATION_STATUS_PUSH`）
    /// 才说得上来；`MODE_PUSH` 只有中英 / 全角 / 标点三位，不能拿它的「没置位」当「没开」。
    std::optional<bool> capsLock;
    /// 服务端算好的模式主字（`mode_icon_label`：有效中文取方案标签、大写锁定取 caps_lock、
    /// 英文取 english），同样只在完整状态帧里有。
    std::optional<std::string> label;
};

/// 帧里携带的模式；不带模式的帧返回空。
std::optional<ModeStatus> modeStatusOf(const Frame& frame);

/// 中英 / 大写锁定 / 方案标签的本端镜像。中英与标签只从服务端的帧里学；大写锁定另认
/// 本端按键（见 `CapsLockTracker`）——两者读的是同一个数据（按键的 Lock 位），不是两个真相源。
///
/// 图标规则对齐 Windows 语言栏（`effective_chinese = chinese && !caps`）：大写锁定时无论中英都是
/// caps 图标；否则英文态 english；有效中文态 chinese。使用随包种子图标 `windinput-zh/en/caps`。
class ModeIndicator {
public:
    /// 帧里带模式就记下；返回托盘图标 / 标签是否变了（调用方据此刷新状态区）。
    bool update(const Frame& frame);

    /// 本端判定的大写锁定态（`CapsLockTracker` 的结论）；返回图标 / 标签是否变了。
    bool noteCapsLock(bool on);

    /// 还没从服务端学到过模式。此时图标用输入法条目自己的（`Icon=windinput`）。
    bool known() const { return chinese_.has_value(); }
    bool chinese() const { return chinese_.value_or(true); }
    bool capsLock() const { return caps_; }

    /// 托盘 / 面板图标名：未知时为空，Fcitx5 据此退回条目图标；已知时用随包种子图标。
    std::string iconName() const;
    /// 面板的文字标签（kimpanel、classicui 偏好文字图标时）：当前态的主字；未知时为空。
    std::string label() const;
    /// 子模式名（Fcitx5 输入法信息提示里跟在输入法名后面）。
    std::string subModeName() const;

    /// 状态档：图标名里的状态段。
    enum class Variant { Chinese, English, Caps };
    Variant variant() const;
    /// 随包种子：`windinput-zh` / `windinput-en` / `windinput-caps`。
    static std::string seedIconName(Variant v);

private:
    std::optional<bool> chinese_;
    bool caps_ = false;
    /// 按状态分存的标签：本端大写锁定翻转时不必等服务端再发一帧就能给出对的字；
    /// 且大写锁定 / 英文态下服务端发的是 caps / english 标签，不能拿它覆盖方案标签。
    std::string schemaLabel_ = "中";
    std::string englishLabel_ = "英";
    std::string capsLabel_ = "A";
};

/// 大写锁定的本端判定（纯逻辑）。
///
/// X11 事件里的修饰状态是事件之前的（XKB 在按下时上锁、松开时解锁，关锁那次松开仍带 Lock），
/// 所以 Caps_Lock 自身的事件读不出「之后」的状态，只能按「按下时没锁 ⇒ 松开后锁上」推；
/// 别的键的 Lock 位就是当前锁定态，拿来校准（在别处切过大写回来，第一个键就对上）。
class CapsLockTracker {
public:
    /// 喂一个按键事件（按下 / 松开都喂）；返回本事件之后的锁定态（能判定时）。
    std::optional<bool> onKey(uint32_t keysym, uint32_t states, bool release);

    /// 焦点切换：作废半截的 Caps_Lock 按下（它的松开会落到别的 IC / 根本收不到）。
    void reset() { pressLocked_.reset(); }

private:
    /// 最近一次 Caps_Lock 按下时的 Lock 位；松开时消费。
    std::optional<bool> pressLocked_;
};

/// 服务端下发的组合串 → 应用内预编辑该显示的文本。
///
/// 非嵌入模式（`preedit_display` ≠ app_inline）等模式下，服务端让宿主挂一段单个空格的占位组合
/// （`COMPOSITION_PLACEHOLDER`）。Fcitx5 直接给 `cursorRect`，不需要它；本端照常把它记成「有组合」，
/// 只是不显示。
std::string clientPreeditText(const std::string& composition);

} // namespace windlinux
