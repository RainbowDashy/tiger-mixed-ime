// X11 候选窗 + Toast + 自绘菜单：把服务光栅化好的 BGRA 帧贴到 override-redirect 顶层窗口上。
//
// 对位 macOS `CandidatePanel.swift`（NSPanel）。像素不在本进程画，这里只负责：建窗、贴图、
// 落位（翻转/钳制规则在纯逻辑 `placePanel`）、隐藏，以及把鼠标点击/悬停/滚轮翻成
// CMD_CANDIDATE_SELECT/HOVER/SCROLL 交回服务（结果经 push 通道异步回来）。
#pragma once

#include "Codec.h"
#include "ExtProtocol.h"
#include "OverlayInput.h"
#include "ShmFrame.h"

#include <fcitx-utils/event.h>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <xcb/xcb.h>

namespace windlinux {

class X11CandidatePanel {
public:
    struct Callbacks {
        std::function<void(int32_t index)> select; // 候选下标；-1 上页 / -2 下页
        std::function<void(int32_t index)> hover;  // -1 = 离开
        std::function<void(int32_t delta)> scroll; // WHEEL_DELTA(120) 倍数，正 = 上滚
        /// 候选窗上右键：target ≥ 0 为命中的候选（页内下标），-1 为空白 / 翻页按钮（主菜单）；
        /// (x, y) 为根窗口坐标。
        std::function<void(int32_t target, int32_t x, int32_t y)> contextMenu;
        /// 菜单打开期间的指针事件（MENU_POINTER_*、X11 按键号、根窗口坐标）→ CMD_MENU_POINTER。
        std::function<void(uint32_t event, uint32_t button, int32_t x, int32_t y)> menuPointer;
        /// 本端自己把菜单收掉了（空闲超时…），reason 报给服务端复位 menu_open。
        std::function<void(const std::string& reason)> menuDismissed;
    };

    X11CandidatePanel(fcitx::EventLoop& loop, Callbacks cb);
    ~X11CandidatePanel();

    /// 贴一帧并显示。`x/y` 为服务端建议的左上角（wire 坐标 = 根窗口坐标）。
    /// `content`：窗口左上 → 内容左上的偏移（候选帧尾的字段），拖动锚按它换算。
    /// 没有 X 连接（无 DISPLAY / 连不上）时返回 false、什么都不做。
    bool show(const SharedFrame& frame, int32_t x, int32_t y, bool absolute,
              std::optional<std::pair<int32_t, int32_t>> content);
    void hide();
    /// 命中矩形（CMD_CANDIDATE_RECTS，晚于帧到达）。坐标是位图内的像素。
    void setRects(std::vector<CandidateHitRect> rects) { rects_ = std::move(rects); }

    /// Toast 浮层（OVERLAY_KIND_TOAST）：`durationMs > 0` 时到点自动收起，悬停暂停、点击关闭。
    bool showOverlay(uint32_t kind, const SharedFrame& frame, const OverlayFramePayload& p);
    void hideOverlay(uint32_t kind);
    void hideAllOverlays();

    /// 自绘菜单第 `level` 级（CMD_OVERLAY_FRAME kind = OVERLAY_KIND_MENU + level）：按 EXACT
    /// 原样摆放。第一级出现时抓住指针、起空闲计时。
    bool showMenuLevel(uint32_t level, const SharedFrame& frame, const OverlayFramePayload& p);
    /// 服务端推来的隐藏帧：摘掉这一级；全部摘掉后放开指针（不报 dismiss）。
    void hideMenuLevel(uint32_t level);
    /// 本端收菜单（全部级）。`reason` 非空时经 `menuDismissed` 报给服务端。
    void closeMenu(const char* reason);
    bool menuOpen() const;
    /// 有菜单相关的键盘活动：空闲计时重新起算。
    void noteMenuActivity();

    /// X11 会话的界面缩放因子（RESOURCE_MANAGER `Xft.dpi / 96` 或 `GDK_SCALE`）。
    double hostScale(double textScaling = 1.0);
    /// XSETTINGS 里的 `Gdk/UnscaledDPI` 字体缩放因子。
    double textScaling();
    /// 工作区（根窗口，不分显示器）。还没连上 / 连接已坏时返回空（不在这里重连）。
    std::optional<Rect> screenWorkArea();
    /// 当前指针位置（根窗口坐标）。还没连上 / 连接已坏时返回空（不在这里重连）。
    std::optional<std::pair<int32_t, int32_t>> pointerPosition();
    /// 屏幕点所在输出的 RandR 名字与工作区（输出矩形 ∩ `_NET_WORKAREA`）。
    std::optional<HostOutput> outputAt(int32_t x, int32_t y);

private:
    struct Surface {
        const char* instance = ""; // WM_CLASS 实例名
        bool interactive = false;  // 收鼠标（候选窗 / 菜单 / Toast）
        bool toast = false;        // Toast 浮层：收松开 / 进入、窗口类型为 TOOLTIP
        xcb_window_t window = 0;
        xcb_pixmap_t pixmap = 0;
        xcb_gcontext_t gc = 0;
        xcb_colormap_t colormap = 0;
        bool argb = false;
        uint8_t depth = 0;
        uint32_t pixW = 0;
        uint32_t pixH = 0;
        // 候选窗显示期间只增不缩，多出来的边用透明填（防 KWin 改尺寸闪烁）。
        uint32_t winW = 0;
        uint32_t winH = 0;
        bool mapped = false;
        int32_t x = 0;
        int32_t y = 0;
        std::unique_ptr<fcitx::EventSourceTime> hideTimer;
        // ── 仅 Toast ──
        OverlayFramePayload geo;
        HoverGate gate;
        bool hovered = false;
    };
    static constexpr size_t kMenuLevels = OVERLAY_MENU_LEVELS;

    bool ensureConnection();
    void dropConnection();
    bool connectionUsable() const;
    bool hasCompositor();
    bool ensureWindow(Surface& s, bool argb);
    void destroyWindow(Surface& s);
    bool present(Surface& s, const SharedFrame& frame, const Rect& r, bool raise = true);
    void unmap(Surface& s);
    void unmapWindow(Surface& s);
    void upload(Surface& s, const SharedFrame& frame, uint32_t winW, uint32_t winH);
    void applyShape(Surface& s, const SharedFrame& frame, uint8_t kind);
    void applyCandidateInput();
    Rect workArea() const;
    static Rect rectOf(const Surface& s) { return Rect{s.x, s.y, int32_t(s.pixW), int32_t(s.pixH)}; }
    void onReadable();
    void handleEvent(xcb_generic_event_t* ev);
    void setHover(int32_t index);

    // ── Toast 交互 ──
    void handleToastEvent(xcb_generic_event_t* ev);
    void refreshToastHold();
    void armToastHide();

    // ── 候选窗本地拖动 ──
    void setMoveCursor(Surface& s, bool on);
    void moveCandidate(int32_t wx, int32_t wy);
    void endCandidateDrag(bool moved);
    void cancelCandidateDrag();

    // ── 自绘菜单 ──
    void resyncAfterMenu();
    bool pointerOn(const Surface& s, const std::optional<std::pair<int32_t, int32_t>>& p) const;
    void armTimer(std::unique_ptr<fcitx::EventSourceTime>& t, uint32_t ms,
                  void (X11CandidatePanel::*fn)());
    void handleMenuEvent(xcb_generic_event_t* ev);
    void flushMenuMotion();
    void grabPointer();
    void releasePointer();
    void armMenuIdle();
    void armMenuDeadline();
    void onMenuDeadline();
    void dropMenu();

    // ── 输出与工作区 ──
    struct OutputInfo {
        std::string name;
        Rect rect;
        Rect work;
    };
    std::vector<OutputInfo> queryOutputs();
    std::optional<Rect> netWorkArea();

    fcitx::EventLoop& loop_;
    Callbacks cb_;
    xcb_connection_t* conn_ = nullptr;
    xcb_screen_t* screen_ = nullptr;
    int screenNum_ = 0;
    std::unique_ptr<fcitx::EventSourceIO> ioEvent_;
    bool warnedNoDisplay_ = false;
    bool shapeAvailable_ = false;
    bool randrAvailable_ = false;

    Surface cand_;
    Surface toast_;
    Surface menus_[kMenuLevels];

    std::vector<CandidateHitRect> rects_;
    xcb_window_t candInputWindow_ = 0;
    std::optional<Rect> candInputClip_;
    int32_t hover_ = -1;
    ClickGate click_;
    CandidateDragGate candDrag_;
    std::optional<std::pair<int32_t, int32_t>> candPin_;
    int32_t candContentX_ = 0;
    int32_t candContentY_ = 0;
    xcb_cursor_t dragCursor_ = 0;

    bool menuActive_ = false;
    bool pointerGrabbed_ = false;
    int grabAttempts_ = 0;
    std::unique_ptr<fcitx::EventSourceTime> grabRetry_;
    std::unique_ptr<fcitx::EventSourceTime> menuIdle_;
    std::unique_ptr<fcitx::EventSourceTime> menuDeadline_;
    uint32_t menuIdleMs_;
    uint32_t menuMaxGrabMs_;
    std::optional<std::pair<int32_t, int32_t>> pendingMotion_;

    xcb_atom_t atomWorkArea_ = 0;
    xcb_atom_t atomCurrentDesktop_ = 0;
};

} // namespace windlinux
