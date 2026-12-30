// Wayland 候选窗 + Toast + 自绘菜单：把服务光栅化好的 BGRA 帧贴到由合成器按文本光标摆位的
// surface 上——input-method-v2 的 popup surface（treeland 等），或 input-method-v1 的
// overlay 面板（KWin）；Toast 与屏幕坐标系菜单走 wlr-layer-shell。
#pragma once

#include "Codec.h"
#include "ExtProtocol.h"
#include "Menu.h"
#include "OverlayInput.h"
#include "RetiredSurfaces.h"
#include "ShmFrame.h"

#include <fcitx-utils/event.h>
#include <fcitx-utils/handlertable.h>
#include <fcitx/addoninstance.h>
#include <fcitx/inputcontext.h>
#include <fcitx/instance.h>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

struct wl_display;
struct wl_registry;
struct wl_compositor;
struct wl_shm;
struct wl_surface;
struct wl_buffer;
struct wl_callback;
struct wl_seat;
struct wl_pointer;
struct wl_output;
struct zxdg_output_manager_v1;
struct zxdg_output_v1;
struct wp_viewporter;
struct wp_viewport;
struct zwp_input_method_v2;
struct zwp_input_popup_surface_v2;
struct zwp_input_panel_v1;
struct zwp_input_panel_surface_v1;
struct zwlr_layer_shell_v1;
struct zwlr_layer_surface_v1;
struct wl_subcompositor;
struct wl_subsurface;

namespace windlinux {

class WaylandCandidatePanel {
public:
    explicit WaylandCandidatePanel(fcitx::Instance* instance);
    ~WaylandCandidatePanel();

    /// 该 IC 是否由本类负责：Wayland 原生前端 `wayland_v2`，或 `wayland`（input-method-v1）且
    /// 绑到了 `zwp_input_panel_v1`。其余走 X11 窗口。
    bool handles(const fcitx::InputContext* ic) const;
    /// 已拿到连接且 wl_compositor / wl_shm 就绪。
    bool ready() const { return compositor_ && shm_; }

    /// 贴一帧候选并显示。
    bool show(fcitx::InputContext* ic, const SharedFrame& frame);
    /// 只收起候选这一层（其余层还在就继续显示）。
    void hide();

    /// Toast 浮层（OVERLAY_KIND_TOAST）：有 wlr-layer-shell 时开 overlay 层 surface；否则退回 popup。
    bool showOverlay(fcitx::InputContext* ic, uint32_t kind, const SharedFrame& frame,
                     const OverlayFramePayload& geo);
    void hideOverlay(uint32_t kind);
    /// 这一帧 Toast 是否走 layer-shell（屏幕锚点 / 固定位置，且合成器有 layer-shell）。
    bool wantsLayer(uint32_t kind, const OverlayFramePayload& geo) const;
    /// 全部层一并收起（焦点走了 / 服务断了）。
    void hideAll();

    /// 合成器有 layer-shell 时：焦点输出的名字与工作区（`host.display` 上报用）。
    std::optional<HostOutput> hostOutput() const;
    void setOnLayerShell(std::function<void()> cb) { onLayerShell_ = std::move(cb); }
    void setOnWorkChanged(std::function<void()> cb) { onWorkChanged_ = std::move(cb); }

    /// 候选窗所在输出的界面缩放因子（1.0 = 100%）。
    double scale() const;
    void setReportedScale(double s) { reportedScale_ = s > 0 ? s : 1.0; }
    void setOnScaleChanged(std::function<void()> cb) { onScaleChanged_ = std::move(cb); }

    struct Callbacks {
        std::function<void(int32_t index)> select; // 候选下标；-1 上页 / -2 下页
        std::function<void(int32_t index)> hover;  // -1 = 离开
        std::function<void(int32_t delta)> scroll; // WHEEL_DELTA(120) 倍数，正 = 上滚
        /// 右键：target 同 `menu.open`；x y 是 popup 位图里的像素坐标。
        std::function<void(int32_t target, int32_t x, int32_t y)> contextMenu;
        /// 菜单开着期间的指针事件（event 取 MENU_POINTER_*，button 左 1 中 2 右 3）。
        std::function<void(uint32_t event, uint32_t button, int32_t x, int32_t y)> menuPointer;
        /// 屏幕坐标系的菜单：x y 与工作区都是输出坐标（位图像素）。
        std::function<void(int32_t target, int32_t x, int32_t y, Rect workArea)> screenMenu;
        /// 本端自己收了屏幕菜单（空闲 / 上限超时、请求没回音）：报服务端复位 menu_open。
        std::function<void(const std::string& reason)> menuDismissed;
    };

    /// 自绘菜单。
    bool showMenuLevel(fcitx::InputContext* ic, uint32_t level, const SharedFrame& frame,
                       const OverlayFramePayload& p);
    void hideMenuLevel(uint32_t level);
    bool menuOpen() const;
    bool screenMenuActive() const { return screenMenu_; }
    /// 在指针处开屏幕菜单（状态区「虎码输入法菜单」用）：没有 layer-shell 返回 false，退回 X11。
    bool openMenuAtPointer(int32_t target);
    /// 本端收起菜单（不报服务端）。
    void closeMenu();
    Rect virtualWorkArea() const;
    void setCallbacks(Callbacks cb) { cb_ = std::move(cb); }
    void setRects(std::vector<CandidateHitRect> rects) { rects_ = std::move(rects); }

private:
    struct Output {
        WaylandCandidatePanel* owner = nullptr;
        uint32_t name = 0;
        wl_output* wl = nullptr;
        zxdg_output_v1* xdg = nullptr;
        int32_t scaleInt = 1;
        int32_t modeW = 0, modeH = 0;
        int32_t logW = 0, logH = 0;
        int32_t logX = 0, logY = 0;
        uint32_t version = 0;
        std::string wlName;
        wl_surface* probeSurface = nullptr;
        zwlr_layer_surface_v1* probe = nullptr;
        int32_t availW = 0, availH = 0;
        char fakeUserData[1024] = {};
    };
    static Rect outputLogicalRect(const Output& o);
    static Rect usableLogicalRect(const Output& o);
    static Rect noOutputRect();
    void ensureWorkProbes();
    void destroyWorkProbe(Output& o, bool alive);
    void probeConfigured(Output& o, uint32_t serial, uint32_t w, uint32_t h);
    void onGlobalRemove(uint32_t name);
    static double outputScale(const Output& o);
    void attachXdgOutput(Output& o);
    void scaleMaybeChanged();
    void onConnection(const std::string& name, wl_display* display);
    void onClosed(wl_display* display);
    void onGlobal(uint32_t name, const char* interface, uint32_t version);
    void teardown(bool connectionAlive);
    bool ensurePopup(fcitx::InputContext* ic);
    bool ensureSurface();
    bool ensurePopupV2(fcitx::InputContext* ic);
    bool ensurePanelV1();
    void retireSurface();
    void reapRetired(bool all, bool alive = true);
    bool present(fcitx::InputContext* ic);
    bool attachPixels(const uint8_t* data, uint32_t w, uint32_t h, uint32_t stride,
                      uint32_t inputW, uint32_t inputH);
    void hidePopup();
    void dropPopup();
    wl_buffer* makeBuffer(const uint8_t* data, uint32_t w, uint32_t h, uint32_t stride);
    void applyScale(wl_surface* s, wp_viewport*& vp, uint32_t w, uint32_t h);
    void releaseBuffer(wl_buffer* b);
    static zwp_input_method_v2* rawProxyOf(void* wrapper);

    fcitx::Instance* instance_;
    std::unique_ptr<fcitx::HandlerTableEntryBase> connCreated_;
    std::unique_ptr<fcitx::HandlerTableEntryBase> connClosed_;

    wl_display* display_ = nullptr;
    wl_registry* registry_ = nullptr;
    wl_compositor* compositor_ = nullptr;
    uint32_t compositorVersion_ = 0;
    wl_shm* shm_ = nullptr;
    std::vector<std::unique_ptr<Output>> outputs_;
    Output* currentOutput_ = nullptr;
    zxdg_output_manager_v1* xdgManager_ = nullptr;
    wp_viewporter* viewporter_ = nullptr;
    wp_viewport* viewport_ = nullptr;
    double reportedScale_ = 1.0;
    double lastNotifiedScale_ = 1.0;
    std::function<void()> onScaleChanged_;
    std::function<void()> onLayerShell_;
    std::function<void()> onWorkChanged_;
    wl_seat* seat_ = nullptr;
    wl_pointer* pointer_ = nullptr;
    wl_surface* surface_ = nullptr;
    zwp_input_method_v2* im_ = nullptr;
    zwp_input_popup_surface_v2* popup_ = nullptr;
    enum class Role { None, PopupV2, PanelV1 };
    Role surfaceRole_ = Role::None;
    zwp_input_panel_v1* inputPanel_ = nullptr;
    zwp_input_panel_surface_v1* panelSurf_ = nullptr;
    struct Retired {
        WaylandCandidatePanel* owner = nullptr;
        wl_surface* surface = nullptr;
        wp_viewport* viewport = nullptr;
        zwp_input_panel_surface_v1* role = nullptr;
        wl_callback* sync = nullptr;
    };
    std::vector<std::unique_ptr<Retired>> retiredRes_;
    RetiredSurfaces retired_;
    wl_buffer* buffer_ = nullptr;

    struct Layer {
        SharedFrame frame;
        OverlayFramePayload geo;
        bool on = false;
        bool onLayer = false;
        std::unique_ptr<fcitx::EventSourceTime> hideTimer;
    };
    Layer cand_;
    Layer toast_;

    static constexpr size_t kMenuLevels = OVERLAY_MENU_LEVELS;
    struct MenuLayer {
        SharedFrame frame;
        Rect rect;
        bool on = false;
    };
    MenuLayer menus_[kMenuLevels];
    std::optional<std::pair<int32_t, int32_t>> lastMenuMotion_;

    // ── Toast（wlr-layer-shell）──
    struct LayerSurf {
        WaylandCandidatePanel* owner = nullptr;
        wl_surface* surface = nullptr;
        zwlr_layer_surface_v1* layer = nullptr;
        wp_viewport* viewport = nullptr;
        bool configured = false;
        bool waiting = false;
        bool mapped = false;
        bool wanted = false;
        SharedFrame frame;
        OverlayFramePayload geo;
        uint32_t anchor = 0;
        int32_t mTop = 0, mRight = 0, mBottom = 0, mLeft = 0;
        int32_t lw = 0, lh = 0;
        bool hovered = false;
        char fakeUserData[1024] = {};
    };
    zwlr_layer_shell_v1* layerShell_ = nullptr;
    uint32_t layerShellVersion_ = 0;
    LayerSurf toastLs_;
    bool pointerOnToast_ = false;
    void showOnLayer(LayerSurf& ls, const SharedFrame& f, const OverlayFramePayload& geo);
    void mapLayer(LayerSurf& ls);
    void hideLayer(LayerSurf& ls);
    void placeLayer(LayerSurf& ls);
    void commitLayer(LayerSurf& ls);
    void layerConfigured(LayerSurf& ls, uint32_t serial);
    void layerClosed(LayerSurf& ls);
    void armToastHide();

    // ── 屏幕坐标系的菜单（wlr-layer-shell + wl_subcompositor）──
    wl_subcompositor* subcomp_ = nullptr;
    struct Catcher {
        wl_surface* surface = nullptr;
        zwlr_layer_surface_v1* layer = nullptr;
        wp_viewport* viewport = nullptr;
        bool configured = false, waiting = false, mapped = false;
        int32_t w = 0, h = 0;
        char fakeUserData[1024] = {};
    };
    struct MenuSurf {
        wl_surface* surface = nullptr;
        wl_subsurface* sub = nullptr;
        wp_viewport* viewport = nullptr;
        bool mapped = false;
        int32_t x = 0, y = 0;
        char fakeUserData[1024] = {};
    };
    Catcher catcher_;
    MenuSurf menuSurfs_[kMenuLevels];
    bool screenMenu_ = false;
    bool screenMenuShown_ = false;
    struct PendingMenu {
        int32_t target, x, y;
        bool locate = false;
    };
    std::optional<PendingMenu> pendingMenu_;
    std::unique_ptr<fcitx::EventSourceTime> menuWait_;
    std::unique_ptr<fcitx::EventSourceTime> menuIdle_;
    std::unique_ptr<fcitx::EventSourceTime> menuMax_;
    wl_surface* menuPtrSurface_ = nullptr;
    int32_t menuPtrOffX_ = 0, menuPtrOffY_ = 0;
    void openScreenMenu(int32_t target, int32_t x, int32_t y, bool locate = false);
    void openContextMenu(int32_t target);
    void showCatcher();
    void catcherConfigured(uint32_t serial, uint32_t w, uint32_t h);
    void sendPendingMenu();
    bool showScreenMenuLevel(uint32_t level, const SharedFrame& f, const OverlayFramePayload& p);
    void hideScreenMenuLevel(uint32_t level);
    void closeScreenMenu(const char* reason);
    bool screenMenuOffset(wl_surface* s, int32_t& ox, int32_t& oy) const;
    void reportScreenMenuPointer(uint32_t event, uint32_t button);
    void armTimer(std::unique_ptr<fcitx::EventSourceTime>& t, uint32_t ms,
                  void (WaylandCandidatePanel::*fn)());
    static void disarm(std::unique_ptr<fcitx::EventSourceTime>& t);
    void onMenuWaitExpired();
    void onMenuIdleExpired();
    void onMenuMaxExpired();
    uint32_t menuIdleMs_ = kDefaultMenuIdleTimeoutMs;
    uint32_t menuMaxMs_ = kDefaultMenuMaxGrabMs;
    double layerPtrX_ = 0, layerPtrY_ = 0;
    void reportMenuPointer(uint32_t event, uint32_t button);

    Callbacks cb_;
    std::vector<CandidateHitRect> rects_;
    bool pointerInside_ = false;
    double pointerX_ = 0, pointerY_ = 0;
    int32_t hover_ = -1;
    ClickGate click_;
    int32_t hitAtPointer() const;
    std::pair<int32_t, int32_t> pointerPx() const;
    void setHover(int32_t index);
    void updateHover();
    bool warnedProbe_ = false;
    bool warnedNoIm_ = false;

    friend struct WaylandListeners;
};

} // namespace windlinux
