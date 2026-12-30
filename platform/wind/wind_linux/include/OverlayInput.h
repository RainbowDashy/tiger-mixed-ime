// Toast / 候选窗鼠标交互与输出工作区的纯逻辑（不依赖 Fcitx5 / X11）。
#pragma once

#include "ShmFrame.h"

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <utility>

namespace windlinux {

/// 指针在浮层上按下时做什么：Toast 点击提前关闭（左右中键，不含滚轮）。
enum class OverlayPress { None, Close };
OverlayPress overlayPressAction(uint32_t kind, uint8_t button);

/// 悬停门控：「收到移动事件」不等于「用户动了鼠标」。浮层弹在静止指针下面时 X 会发进入 / 移动，
/// 以窗口出现那一刻的指针位置为基线，位置真变了才算悬停。
class HoverGate {
public:
    /// 窗口从隐藏变为显示时调用，基线取此刻的指针位置。已显示时不要调（会抹掉真实悬停）。
    void rebase(int32_t x, int32_t y)
    {
        x_ = x;
        y_ = y;
    }
    /// 一次指针事件：与基线不同才算真实移动（并推进基线）。
    bool accept(int32_t x, int32_t y)
    {
        if (x == x_ && y == y_) {
            return false;
        }
        x_ = x;
        y_ = y;
        return true;
    }

private:
    int32_t x_ = INT32_MIN;
    int32_t y_ = INT32_MIN;
};

/// 候选窗左键点选：按下只记命中，松开时仍落在同一项上才选（候选与翻页按钮同理；移出后松开
/// 视为放弃）。对位 macOS `CandidateContentView.mouseUp`。
class ClickGate {
public:
    void press(int32_t hit) { pressed_ = hit; }
    /// 返回要选的命中（候选下标 / 翻页 -1 -2），不选返回 kNoHit。每次按下只交出一次。
    int32_t release(int32_t hit)
    {
        const int32_t p = pressed_;
        pressed_ = kNoHit;
        return p != kNoHit && p == hit ? p : kNoHit;
    }
    /// 候选窗收起 / 指针离开：按下作废。
    void cancel() { pressed_ = kNoHit; }

private:
    int32_t pressed_ = kNoHit;
};

/// 拖动启动阈值（各轴 ≤ 4px 不算拖动）。
constexpr int32_t kCandidateDragSlop = 4;

/// 候选窗本端拖动（X11 / XWayland）：按在空白处时 `press`；指针任一轴挪过
/// `kCandidateDragSlop` 才开始跟随。坐标一律是根窗口坐标。
class CandidateDragGate {
public:
    /// 按下：指针 `(px, py)`，窗口左上 `(wx, wy)`。
    void press(int32_t px, int32_t py, int32_t wx, int32_t wy)
    {
        armed_ = true;
        moving_ = false;
        px_ = px;
        py_ = py;
        wx_ = wx;
        wy_ = wy;
    }
    /// 指针移到 `(px, py)`：已在跟随（含这一步刚过阈值）返回窗口该去的左上（未夹工作区），否则空。
    std::optional<std::pair<int32_t, int32_t>> move(int32_t px, int32_t py)
    {
        if (!armed_) {
            return std::nullopt;
        }
        if (!moving_
            && std::abs(px - px_) <= kCandidateDragSlop && std::abs(py - py_) <= kCandidateDragSlop) {
            return std::nullopt;
        }
        moving_ = true;
        return std::make_pair(wx_ + px - px_, wy_ + py - py_);
    }
    /// 松开：返回这次是不是拖了。每次按下只交一次。
    bool release()
    {
        const bool moved = armed_ && moving_;
        cancel();
        return moved;
    }
    /// 一次移动事件里左键是否还按着（`held`）。松开事件丢失时按松开收尾。
    std::optional<bool> releaseIfUp(bool held)
    {
        if (!armed_ || held) {
            return std::nullopt;
        }
        return release();
    }
    /// 候选窗收起 / 窗口重建 / 右键 / 菜单打开：按下作废。
    void cancel()
    {
        armed_ = false;
        moving_ = false;
    }
    bool moving() const { return armed_ && moving_; }

private:
    bool armed_ = false;
    bool moving_ = false;
    int32_t px_ = 0;
    int32_t py_ = 0;
    int32_t wx_ = 0;
    int32_t wy_ = 0;
};

/// 窗口矩形里是否包含屏幕点（半开区间）。
bool rectContains(const Rect& r, int32_t x, int32_t y);

/// 一块输出的工作区：输出矩形 ∩ `_NET_WORKAREA`。没有该属性或交集为空时取整块输出。
Rect outputWorkArea(const Rect& output, const std::optional<Rect>& netWorkArea);

/// 逻辑矩形 → 缩放后的像素坐标（四个量各自 × 缩放取整）。缩放非正时按 1。
Rect scaleRect(const Rect& logical, double scale);

/// Wayland 输出可用区（逻辑坐标）：原点取输出原点，宽高取探测 layer surface 的可用尺寸。
/// 某一维没量到（≤ 0）或比输出还大时那一维取整块输出。
Rect layerUsableArea(const Rect& outputLogical, int32_t availW, int32_t availH);

} // namespace windlinux
