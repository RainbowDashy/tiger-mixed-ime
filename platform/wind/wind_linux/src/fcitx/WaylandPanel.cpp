#include "WaylandPanel.h"

#include "ExtProtocol.h"
#include "Menu.h"
#include "WaylandIm.h"

#include <fcitx-utils/event.h>
#include <fcitx-utils/log.h>
#include <fcitx-utils/misc.h>
#include <fcitx/addoninstance.h>
#include <fcitx/addonmanager.h>
#include <wayland_public.h>

#include <wayland-client.h>
#include "input-method-unstable-v1-client-protocol.h"
#include "input-method-unstable-v2-client-protocol.h"
#include "viewporter-client-protocol.h"
// 生成的头文件里有名为 `namespace` 的参数（C 合法、C++ 关键字），包含时改个名
#define namespace namespace_
#include "wlr-layer-shell-unstable-v1-client-protocol.h"
#undef namespace
#include "xdg-output-unstable-v1-client-protocol.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>

FCITX_DECLARE_LOG_CATEGORY(windinput_log);

#define WIND_DEBUG() FCITX_LOGC(windinput_log, Debug)
#define WIND_WARN() FCITX_LOGC(windinput_log, Warn)
#define WIND_INFO() FCITX_LOGC(windinput_log, Info)

namespace windlinux {

namespace {

/// 读本进程内任意地址：地址无效时返回 false 而不是崩溃（`rawProxyOf` 在猜指针）。
bool safeRead(const void* addr, void* out, size_t n)
{
    struct iovec local{out, n};
    struct iovec remote{const_cast<void*>(addr), n};
    return process_vm_readv(getpid(), &local, 1, &remote, 1, 0) == ssize_t(n);
}

} // namespace

/// libwayland 的 C 回调落点（需要访问私有成员，故做成友元）。
struct WaylandListeners {
    static void registryGlobal(void* data, wl_registry*, uint32_t name, const char* iface,
                               uint32_t version)
    {
        static_cast<WaylandCandidatePanel*>(data)->onGlobal(name, iface, version);
    }
    static void registryRemove(void* data, wl_registry*, uint32_t name)
    {
        static_cast<WaylandCandidatePanel*>(data)->onGlobalRemove(name);
    }

    static void bufferRelease(void* data, wl_buffer* b)
    {
        static_cast<WaylandCandidatePanel*>(data)->releaseBuffer(b);
    }

    static const wl_pointer_listener kPtr;
    static void seatCaps(void* data, wl_seat* seat, uint32_t caps)
    {
        auto* self = static_cast<WaylandCandidatePanel*>(data);
        if ((caps & WL_SEAT_CAPABILITY_POINTER) && !self->pointer_) {
            self->pointer_ = wl_seat_get_pointer(seat);
            wl_pointer_add_listener(self->pointer_, &kPtr, self);
        } else if (!(caps & WL_SEAT_CAPABILITY_POINTER) && self->pointer_) {
            wl_pointer_destroy(self->pointer_);
            self->pointer_ = nullptr;
        }
    }
    static void seatName(void*, wl_seat*, const char*) {}

    static void ptrEnter(void* data, wl_pointer*, uint32_t, wl_surface* surface, wl_fixed_t x,
                         wl_fixed_t y)
    {
        auto* self = static_cast<WaylandCandidatePanel*>(data);
        self->retired_.pointerEnter(reinterpret_cast<uintptr_t>(surface));
        if (int32_t ox, oy; self->screenMenu_ && self->screenMenuOffset(surface, ox, oy)) {
            self->menuPtrSurface_ = surface;
            self->menuPtrOffX_ = ox;
            self->menuPtrOffY_ = oy;
            self->layerPtrX_ = wl_fixed_to_double(x);
            self->layerPtrY_ = wl_fixed_to_double(y);
            if (self->pendingMenu_ && self->pendingMenu_->locate) {
                self->pendingMenu_->x = ox + int32_t(std::lround(self->layerPtrX_));
                self->pendingMenu_->y = oy + int32_t(std::lround(self->layerPtrY_));
                self->pendingMenu_->locate = false;
                if (self->catcher_.mapped) {
                    self->sendPendingMenu();
                }
                return;
            }
            self->reportScreenMenuPointer(MENU_POINTER_MOTION, 0);
            return;
        }
        if (surface && surface == self->toastLs_.surface) {
            self->pointerOnToast_ = true;
            self->toastLs_.hovered = true;
            self->toast_.hideTimer.reset();
            return;
        }
        if (!surface || surface != self->surface_) {
            return;
        }
        self->pointerInside_ = true;
        self->pointerX_ = wl_fixed_to_double(x);
        self->pointerY_ = wl_fixed_to_double(y);
        self->updateHover();
    }

    static void ptrLeave(void* data, wl_pointer*, uint32_t, wl_surface* surface)
    {
        auto* self = static_cast<WaylandCandidatePanel*>(data);
        self->retired_.pointerLeave(reinterpret_cast<uintptr_t>(surface));
        self->reapRetired(false);
        if (surface && surface == self->menuPtrSurface_) {
            self->menuPtrSurface_ = nullptr;
            return;
        }
        if (self->pointerOnToast_ && surface == self->toastLs_.surface) {
            self->pointerOnToast_ = false;
            self->toastLs_.hovered = false;
            self->armToastHide();
            return;
        }
        if (!surface || surface != self->surface_) {
            return;
        }
        self->pointerInside_ = false;
        self->click_.cancel();
        self->setHover(-1);
    }

    static void ptrMotion(void* data, wl_pointer*, uint32_t, wl_fixed_t x, wl_fixed_t y)
    {
        auto* self = static_cast<WaylandCandidatePanel*>(data);
        if (self->menuPtrSurface_) {
            self->layerPtrX_ = wl_fixed_to_double(x);
            self->layerPtrY_ = wl_fixed_to_double(y);
            self->reportScreenMenuPointer(MENU_POINTER_MOTION, 0);
            return;
        }
        if (!self->pointerInside_) {
            return;
        }
        self->pointerX_ = wl_fixed_to_double(x);
        self->pointerY_ = wl_fixed_to_double(y);
        if (self->menuOpen()) {
            self->reportMenuPointer(MENU_POINTER_MOTION, 0);
            return;
        }
        self->updateHover();
    }

    static void ptrButton(void* data, wl_pointer*, uint32_t, uint32_t, uint32_t button,
                          uint32_t state)
    {
        auto* self = static_cast<WaylandCandidatePanel*>(data);
        constexpr uint32_t kBtnLeft = 0x110, kBtnRight = 0x111, kBtnMiddle = 0x112;
        const bool pressed = state == WL_POINTER_BUTTON_STATE_PRESSED;
        if (self->menuPtrSurface_) {
            if (pressed && (button == kBtnLeft || button == kBtnMiddle || button == kBtnRight)) {
                self->reportScreenMenuPointer(MENU_POINTER_PRESS,
                                              button == kBtnLeft ? 1 : button == kBtnMiddle ? 2 : 3);
            }
            return;
        }
        if (self->screenMenu_) {
            return;
        }
        if (self->pointerOnToast_) {
            if (pressed && (button == kBtnLeft || button == kBtnMiddle || button == kBtnRight)) {
                WIND_DEBUG() << "Toast 被点击，提前收起";
                self->toast_.on = false;
                self->toast_.onLayer = false;
                self->toast_.hideTimer.reset();
                self->hideLayer(self->toastLs_);
            }
            return;
        }
        if (!self->pointerInside_) {
            return;
        }
        if (!pressed) {
            if (button == kBtnLeft) {
                const int32_t idx = self->click_.release(self->hitAtPointer());
                if (idx != kNoHit && self->cb_.select) {
                    const auto [px, py] = self->pointerPx();
                    WIND_DEBUG() << "Wayland 候选窗点选 " << idx << " @(" << px << "," << py << ")";
                    self->cb_.select(idx);
                }
            }
            return;
        }
        if (self->menuOpen()) {
            if (button == kBtnLeft || button == kBtnMiddle || button == kBtnRight) {
                self->reportMenuPointer(MENU_POINTER_PRESS,
                                        button == kBtnLeft ? 1 : button == kBtnMiddle ? 2 : 3);
            }
            return;
        }
        if (button == kBtnLeft) {
            self->click_.press(self->hitAtPointer());
        } else if (button == kBtnRight && self->cb_.contextMenu) {
            const int32_t hit = self->hitAtPointer();
            self->setHover(-1);
            self->openContextMenu(contextMenuTarget(hit));
        }
    }

    static void ptrAxis(void* data, wl_pointer*, uint32_t, uint32_t axis, wl_fixed_t value)
    {
        auto* self = static_cast<WaylandCandidatePanel*>(data);
        if (!self->pointerInside_ || axis != WL_POINTER_AXIS_VERTICAL_SCROLL || value == 0
            || !self->cb_.scroll) {
            return;
        }
        self->cb_.scroll(value > 0 ? -120 : 120);
    }

    static void catcherConfigure(void* data, zwlr_layer_surface_v1*, uint32_t serial, uint32_t w,
                                 uint32_t h)
    {
        static_cast<WaylandCandidatePanel*>(data)->catcherConfigured(serial, w, h);
    }
    static void catcherClosed(void* data, zwlr_layer_surface_v1*)
    {
        auto* self = static_cast<WaylandCandidatePanel*>(data);
        if (self->catcher_.layer) {
            zwlr_layer_surface_v1_destroy(self->catcher_.layer);
            self->catcher_.layer = nullptr;
        }
        self->catcher_.configured = self->catcher_.waiting = self->catcher_.mapped = false;
        self->closeScreenMenu("closed");
    }

    static void layerConfigure(void* data, zwlr_layer_surface_v1*, uint32_t serial, uint32_t w,
                               uint32_t h)
    {
        auto* ls = static_cast<WaylandCandidatePanel::LayerSurf*>(data);
        if (!ls->mapped) {
            WIND_DEBUG() << "layer toast configure " << w << "x" << h;
        }
        ls->owner->layerConfigured(*ls, serial);
    }
    static void layerClosed(void* data, zwlr_layer_surface_v1*)
    {
        auto* ls = static_cast<WaylandCandidatePanel::LayerSurf*>(data);
        ls->owner->layerClosed(*ls);
    }
    static void probeConfigure(void* data, zwlr_layer_surface_v1*, uint32_t serial, uint32_t w,
                               uint32_t h)
    {
        auto* o = static_cast<WaylandCandidatePanel::Output*>(data);
        o->owner->probeConfigured(*o, serial, w, h);
    }
    static void probeClosed(void* data, zwlr_layer_surface_v1*)
    {
        auto* o = static_cast<WaylandCandidatePanel::Output*>(data);
        WaylandCandidatePanel* self = o->owner;
        self->destroyWorkProbe(*o, true);
        if (self->onWorkChanged_) {
            self->onWorkChanged_();
        }
    }

    // ── 输出与缩放 ──
    static void outGeometry(void*, wl_output*, int32_t, int32_t, int32_t, int32_t, int32_t,
                            const char*, const char*, int32_t)
    {
    }
    static void outMode(void* data, wl_output*, uint32_t flags, int32_t w, int32_t h, int32_t)
    {
        auto* o = static_cast<WaylandCandidatePanel::Output*>(data);
        if (flags & WL_OUTPUT_MODE_CURRENT) {
            o->modeW = w;
            o->modeH = h;
            o->owner->scaleMaybeChanged();
        }
    }
    static void outDone(void*, wl_output*) {}
    static void outName(void* data, wl_output*, const char* name)
    {
        auto* o = static_cast<WaylandCandidatePanel::Output*>(data);
        o->wlName = name ? name : "";
    }
    static void outDesc(void*, wl_output*, const char*) {}
    static void outScale(void* data, wl_output*, int32_t factor)
    {
        auto* o = static_cast<WaylandCandidatePanel::Output*>(data);
        o->scaleInt = factor > 0 ? factor : 1;
        o->owner->scaleMaybeChanged();
    }
    static void xdgPos(void* data, zxdg_output_v1*, int32_t x, int32_t y)
    {
        auto* o = static_cast<WaylandCandidatePanel::Output*>(data);
        o->logX = x;
        o->logY = y;
    }
    static void xdgSize(void* data, zxdg_output_v1*, int32_t w, int32_t h)
    {
        auto* o = static_cast<WaylandCandidatePanel::Output*>(data);
        o->logW = w;
        o->logH = h;
        o->owner->scaleMaybeChanged();
    }
    static void xdgDone(void*, zxdg_output_v1*) {}
    static void xdgName(void*, zxdg_output_v1*, const char*) {}
    static void xdgDesc(void*, zxdg_output_v1*, const char*) {}

    static constexpr size_t kFakeSelfOffset = 512;
    static void surfaceEnter(void* data, wl_surface*, wl_output* out)
    {
        auto* self = *reinterpret_cast<WaylandCandidatePanel**>(static_cast<char*>(data) +
                                                                kFakeSelfOffset);
        for (auto& o : self->outputs_) {
            if (o->wl == out) {
                self->currentOutput_ = o.get();
                self->scaleMaybeChanged();
                break;
            }
        }
    }
    static void surfaceLeave(void*, wl_surface*, wl_output*) {}

    static void retiredSynced(void* data, wl_callback* cb, uint32_t)
    {
        auto* r = static_cast<WaylandCandidatePanel::Retired*>(data);
        wl_callback_destroy(cb);
        r->sync = nullptr;
        r->owner->retired_.synced(reinterpret_cast<uintptr_t>(r->surface));
        r->owner->reapRetired(false);
    }

    static void popupRect(void*, zwp_input_popup_surface_v2*, int32_t x, int32_t y, int32_t w,
                          int32_t h)
    {
        static int32_t last[4] = {-1, -1, -1, -1};
        if (last[0] != x || last[1] != y || last[2] != w || last[3] != h) {
            last[0] = x, last[1] = y, last[2] = w, last[3] = h;
            WIND_DEBUG() << "popup text_input_rectangle (" << x << "," << y << " " << w << "x" << h
                        << ")";
        }
    }
};

namespace {
const wl_registry_listener kRegistryListener = {WaylandListeners::registryGlobal,
                                                WaylandListeners::registryRemove};
const wl_buffer_listener kBufferListener = {WaylandListeners::bufferRelease};
const zwp_input_popup_surface_v2_listener kPopupListener = {WaylandListeners::popupRect};
const wl_callback_listener kRetiredSyncListener = {WaylandListeners::retiredSynced};
#ifdef WL_OUTPUT_NAME_SINCE_VERSION
constexpr uint32_t kOutputMaxVersion = 4;
#else
constexpr uint32_t kOutputMaxVersion = 3;
#endif
const wl_output_listener kOutputListener = [] {
    wl_output_listener l{};
    l.geometry = WaylandListeners::outGeometry;
    l.mode = WaylandListeners::outMode;
    l.done = WaylandListeners::outDone;
    l.scale = WaylandListeners::outScale;
#ifdef WL_OUTPUT_NAME_SINCE_VERSION
    l.name = WaylandListeners::outName;
    l.description = WaylandListeners::outDesc;
#endif
    return l;
}();
const zxdg_output_v1_listener kXdgOutputListener = [] {
    zxdg_output_v1_listener l{};
    l.logical_position = WaylandListeners::xdgPos;
    l.logical_size = WaylandListeners::xdgSize;
    l.done = WaylandListeners::xdgDone;
    l.name = WaylandListeners::xdgName;
    l.description = WaylandListeners::xdgDesc;
    return l;
}();
const wl_surface_listener kSurfaceListener = [] {
    wl_surface_listener l{};
    l.enter = WaylandListeners::surfaceEnter;
    l.leave = WaylandListeners::surfaceLeave;
    return l;
}();
const wl_seat_listener kSeatListener = {WaylandListeners::seatCaps, WaylandListeners::seatName};
const zwlr_layer_surface_v1_listener kCatcherListener = [] {
    zwlr_layer_surface_v1_listener l{};
    l.configure = WaylandListeners::catcherConfigure;
    l.closed = WaylandListeners::catcherClosed;
    return l;
}();
const zwlr_layer_surface_v1_listener kLayerListener = [] {
    zwlr_layer_surface_v1_listener l{};
    l.configure = WaylandListeners::layerConfigure;
    l.closed = WaylandListeners::layerClosed;
    return l;
}();
const zwlr_layer_surface_v1_listener kProbeListener = [] {
    zwlr_layer_surface_v1_listener l{};
    l.configure = WaylandListeners::probeConfigure;
    l.closed = WaylandListeners::probeClosed;
    return l;
}();
} // namespace

const wl_pointer_listener WaylandListeners::kPtr = [] {
    wl_pointer_listener l{};
    l.enter = ptrEnter;
    l.leave = ptrLeave;
    l.motion = ptrMotion;
    l.button = ptrButton;
    l.axis = ptrAxis;
    return l;
}();

WaylandCandidatePanel::WaylandCandidatePanel(fcitx::Instance* instance) : instance_(instance)
{
    toastLs_.owner = this;
    menuIdleMs_ = menuIdleTimeoutMs(std::getenv("WIND_MENU_IDLE_TIMEOUT_MS"));
    menuMaxMs_ = menuMaxGrabMs(std::getenv("WIND_MENU_MAX_GRAB_MS"));
    auto* wayland = instance_->addonManager().addon("wayland", true);
    if (!wayland) {
        WIND_DEBUG() << "没有 wayland 模块，Wayland 候选窗不可用";
        return;
    }
    connCreated_ = wayland->call<fcitx::IWaylandModule::addConnectionCreatedCallback>(
        [this](const std::string& name, wl_display* display, fcitx::FocusGroup*) {
            onConnection(name, display);
        });
    connClosed_ = wayland->call<fcitx::IWaylandModule::addConnectionClosedCallback>(
        [this](const std::string&, wl_display* display) { onClosed(display); });
}

WaylandCandidatePanel::~WaylandCandidatePanel()
{
    connCreated_.reset();
    connClosed_.reset();
    cb_ = Callbacks{};
    teardown(display_ != nullptr);
}

bool WaylandCandidatePanel::handles(const fcitx::InputContext* ic) const
{
    if (!ic) {
        return false;
    }
    if (std::strcmp(ic->frontend(), "wayland_v2") == 0) {
        return true;
    }
    return inputPanel_ && std::strcmp(ic->frontend(), "wayland") == 0;
}

void WaylandCandidatePanel::onConnection(const std::string& name, wl_display* display)
{
    if (display_) {
        return;
    }
    display_ = display;
    registry_ = wl_display_get_registry(display_);
    wl_registry_add_listener(registry_, &kRegistryListener, this);
    wl_display_flush(display_);
    WIND_INFO() << "Wayland 候选窗：借用 Fcitx5 的连接 " << name;
}

void WaylandCandidatePanel::onClosed(wl_display* display)
{
    if (display == display_) {
        teardown(false);
    }
}

void WaylandCandidatePanel::onGlobal(uint32_t name, const char* iface, uint32_t version)
{
    if (std::strcmp(iface, "wl_compositor") == 0) {
        compositorVersion_ = version < 4 ? version : 4;
        compositor_ = static_cast<wl_compositor*>(
            wl_registry_bind(registry_, name, &wl_compositor_interface, compositorVersion_));
    } else if (std::strcmp(iface, "wl_shm") == 0) {
        shm_ = static_cast<wl_shm*>(wl_registry_bind(registry_, name, &wl_shm_interface, 1));
    } else if (std::strcmp(iface, "wl_output") == 0) {
        auto o = std::make_unique<Output>();
        o->owner = this;
        o->name = name;
        const uint32_t v = version < kOutputMaxVersion ? version : kOutputMaxVersion;
        o->version = v;
        o->wl = static_cast<wl_output*>(wl_registry_bind(registry_, name, &wl_output_interface, v));
        wl_output_add_listener(o->wl, &kOutputListener, o.get());
        attachXdgOutput(*o);
        outputs_.push_back(std::move(o));
    } else if (std::strcmp(iface, "zxdg_output_manager_v1") == 0 && !xdgManager_) {
        const uint32_t v = version < 3 ? version : 3;
        xdgManager_ = static_cast<zxdg_output_manager_v1*>(
            wl_registry_bind(registry_, name, &zxdg_output_manager_v1_interface, v));
        for (auto& o : outputs_) {
            attachXdgOutput(*o);
        }
    } else if (std::strcmp(iface, "wp_viewporter") == 0 && !viewporter_) {
        viewporter_ = static_cast<wp_viewporter*>(
            wl_registry_bind(registry_, name, &wp_viewporter_interface, 1));
    } else if (std::strcmp(iface, "zwlr_layer_shell_v1") == 0 && !layerShell_) {
        layerShellVersion_ = version < 4 ? version : 4;
        WIND_INFO() << "layer-shell v" << layerShellVersion_ << " 可用";
        layerShell_ = static_cast<zwlr_layer_shell_v1*>(
            wl_registry_bind(registry_, name, &zwlr_layer_shell_v1_interface, layerShellVersion_));
        if (onLayerShell_) {
            onLayerShell_();
        }
    } else if (std::strcmp(iface, "wl_subcompositor") == 0 && !subcomp_) {
        subcomp_ = static_cast<wl_subcompositor*>(
            wl_registry_bind(registry_, name, &wl_subcompositor_interface, 1));
    } else if (std::strcmp(iface, "zwp_input_panel_v1") == 0 && !inputPanel_) {
        inputPanel_ = static_cast<zwp_input_panel_v1*>(
            wl_registry_bind(registry_, name, &zwp_input_panel_v1_interface, 1));
        WIND_INFO() << "input-method-v1 面板可用（KWin）：Wayland 原生应用的候选窗走 overlay 面板";
        if (onScaleChanged_) {
            onScaleChanged_();
        }
    } else if (std::strcmp(iface, "wl_seat") == 0 && !seat_) {
        seat_ = static_cast<wl_seat*>(wl_registry_bind(registry_, name, &wl_seat_interface, 1));
        wl_seat_add_listener(seat_, &kSeatListener, this);
    }
    ensureWorkProbes();
}

void WaylandCandidatePanel::attachXdgOutput(Output& o)
{
    if (!xdgManager_ || o.xdg) {
        return;
    }
    o.xdg = zxdg_output_manager_v1_get_xdg_output(xdgManager_, o.wl);
    zxdg_output_v1_add_listener(o.xdg, &kXdgOutputListener, &o);
}

double WaylandCandidatePanel::outputScale(const Output& o)
{
    double s = o.scaleInt > 0 ? o.scaleInt : 1;
    if (o.modeW > 0 && o.modeH > 0 && o.logW > 0 && o.logH > 0) {
        s = std::sqrt(double(o.modeW) * o.modeH / (double(o.logW) * o.logH));
    }
    s = std::round(s * 100.0) / 100.0;
    return s < 1.0 ? 1.0 : (s > 4.0 ? 4.0 : s);
}

double WaylandCandidatePanel::scale() const
{
    const Output* o = currentOutput_ ? currentOutput_ : (outputs_.empty() ? nullptr : outputs_[0].get());
    return o ? outputScale(*o) : 1.0;
}

void WaylandCandidatePanel::scaleMaybeChanged()
{
    const double s = scale();
    if (s == lastNotifiedScale_) {
        return;
    }
    lastNotifiedScale_ = s;
    WIND_INFO() << "输出缩放变为 " << s;
    if (onScaleChanged_) {
        onScaleChanged_();
    }
}

void WaylandCandidatePanel::teardown(bool alive)
{
    if (alive) {
        for (auto& m : menuSurfs_) {
            if (m.sub) {
                wl_subsurface_destroy(m.sub);
            }
            if (m.viewport) {
                wp_viewport_destroy(m.viewport);
            }
            if (m.surface) {
                wl_surface_destroy(m.surface);
            }
        }
        if (catcher_.layer) {
            zwlr_layer_surface_v1_destroy(catcher_.layer);
        }
        if (catcher_.viewport) {
            wp_viewport_destroy(catcher_.viewport);
        }
        if (catcher_.surface) {
            wl_surface_destroy(catcher_.surface);
        }
        if (subcomp_) {
            wl_subcompositor_destroy(subcomp_);
        }
        if (toastLs_.layer) {
            zwlr_layer_surface_v1_destroy(toastLs_.layer);
        }
        if (toastLs_.viewport) {
            wp_viewport_destroy(toastLs_.viewport);
        }
        if (toastLs_.surface) {
            wl_surface_destroy(toastLs_.surface);
        }
        if (layerShell_) {
            if (layerShellVersion_ >= 3) {
                zwlr_layer_shell_v1_destroy(layerShell_);
            } else {
                wl_proxy_destroy(reinterpret_cast<wl_proxy*>(layerShell_));
            }
        }
        dropPopup();
        reapRetired(true);
        if (buffer_) {
            wl_buffer_destroy(buffer_);
        }
        if (panelSurf_) {
            zwp_input_panel_surface_v1_destroy(panelSurf_);
        }
        if (surface_) {
            wl_surface_destroy(surface_);
        }
        if (inputPanel_) {
            zwp_input_panel_v1_destroy(inputPanel_);
        }
        if (viewport_) {
            wp_viewport_destroy(viewport_);
        }
        if (viewporter_) {
            wp_viewporter_destroy(viewporter_);
        }
        for (auto& o : outputs_) {
            destroyWorkProbe(*o, true);
            if (o->xdg) {
                zxdg_output_v1_destroy(o->xdg);
            }
            wl_output_destroy(o->wl);
        }
        if (xdgManager_) {
            zxdg_output_manager_v1_destroy(xdgManager_);
        }
        if (pointer_) {
            wl_pointer_destroy(pointer_);
        }
        if (seat_) {
            wl_seat_destroy(seat_);
        }
        if (shm_) {
            wl_shm_destroy(shm_);
        }
        if (compositor_) {
            wl_compositor_destroy(compositor_);
        }
        if (registry_) {
            wl_registry_destroy(registry_);
        }
        if (display_) {
            wl_display_flush(display_);
        }
    }
    toastLs_.surface = nullptr;
    toastLs_.layer = nullptr;
    toastLs_.viewport = nullptr;
    toastLs_.configured = toastLs_.waiting = toastLs_.mapped = toastLs_.wanted = false;
    toastLs_.hovered = false;
    pointerOnToast_ = false;
    for (auto& m : menuSurfs_) {
        m.surface = nullptr;
        m.sub = nullptr;
        m.viewport = nullptr;
        m.mapped = false;
    }
    catcher_.surface = nullptr;
    catcher_.layer = nullptr;
    catcher_.viewport = nullptr;
    catcher_.configured = catcher_.waiting = catcher_.mapped = false;
    subcomp_ = nullptr;
    screenMenu_ = false;
    pendingMenu_.reset();
    menuPtrSurface_ = nullptr;
    layerShell_ = nullptr;
    reapRetired(true, false);
    buffer_ = nullptr;
    surface_ = nullptr;
    surfaceRole_ = Role::None;
    panelSurf_ = nullptr;
    inputPanel_ = nullptr;
    popup_ = nullptr;
    im_ = nullptr;
    viewport_ = nullptr;
    viewporter_ = nullptr;
    outputs_.clear();
    currentOutput_ = nullptr;
    xdgManager_ = nullptr;
    pointer_ = nullptr;
    seat_ = nullptr;
    shm_ = nullptr;
    compositor_ = nullptr;
    registry_ = nullptr;
    display_ = nullptr;
}

void WaylandCandidatePanel::dropPopup()
{
    if (popup_) {
        zwp_input_popup_surface_v2_destroy(popup_);
        popup_ = nullptr;
    }
    im_ = nullptr;
}

void WaylandCandidatePanel::releaseBuffer(wl_buffer* b)
{
    if (b == buffer_) {
        buffer_ = nullptr;
    }
    wl_buffer_destroy(b);
}

zwp_input_method_v2* WaylandCandidatePanel::rawProxyOf(void* wrapper)
{
    constexpr size_t kScanBytes = 192;
    for (size_t off = 0; off + sizeof(void*) <= kScanBytes; off += sizeof(void*)) {
        void* cand = nullptr;
        std::memcpy(&cand, static_cast<char*>(wrapper) + off, sizeof(cand));
        if (!cand || (reinterpret_cast<uintptr_t>(cand) & 7) != 0) {
            continue;
        }
        const void* iface = nullptr;
        if (!safeRead(cand, &iface, sizeof(iface)) || !iface) {
            continue;
        }
        const char* namePtr = nullptr;
        if (!safeRead(iface, &namePtr, sizeof(namePtr)) || !namePtr) {
            continue;
        }
        char name[32] = {};
        if (!safeRead(namePtr, name, sizeof(name) - 1)) {
            continue;
        }
        if (std::strcmp(name, "zwp_input_method_v2") != 0) {
            continue;
        }
        auto* proxy = static_cast<wl_proxy*>(cand);
        if (wl_proxy_get_user_data(proxy) != wrapper) {
            continue;
        }
        return reinterpret_cast<zwp_input_method_v2*>(proxy);
    }
    return nullptr;
}

bool WaylandCandidatePanel::ensurePopup(fcitx::InputContext* ic)
{
    if (ic && std::strcmp(ic->frontend(), "wayland") == 0 && inputPanel_) {
        return ensurePanelV1();
    }
    return ensurePopupV2(ic);
}

bool WaylandCandidatePanel::ensureSurface()
{
    if (!surface_) {
        surface_ = wl_compositor_create_surface(compositor_);
        static char fakeWrapper[1024] = {};
        *reinterpret_cast<WaylandCandidatePanel**>(fakeWrapper + WaylandListeners::kFakeSelfOffset) =
            this;
        wl_surface_add_listener(surface_, &kSurfaceListener, fakeWrapper);
        wl_surface_set_user_data(surface_, fakeWrapper);
        WIND_INFO() << "Wayland 候选窗：surface 已建";
    }
    return surface_ != nullptr;
}

bool WaylandCandidatePanel::ensurePanelV1()
{
    if (surface_ && surfaceRole_ != Role::PanelV1 && surfaceRole_ != Role::None) {
        retireSurface();
    }
    if (!ensureSurface()) {
        return false;
    }
    if (panelSurf_) {
        return true;
    }
    panelSurf_ = zwp_input_panel_v1_get_input_panel_surface(inputPanel_, surface_);
    zwp_input_panel_surface_v1_set_overlay_panel(panelSurf_);
    surfaceRole_ = Role::PanelV1;
    WIND_DEBUG() << "Wayland 候选窗：已把 surface 登记为 input-method-v1 overlay 面板";
    return true;
}

bool WaylandCandidatePanel::ensurePopupV2(fcitx::InputContext* ic)
{
    auto* waylandim = instance_->addonManager().addon("waylandim");
    if (!waylandim) {
        return false;
    }
    auto* wrapper = waylandim->call<fcitx::IWaylandIMModule::getInputMethodV2>(ic);
    if (!wrapper) {
        if (!warnedNoIm_) {
            warnedNoIm_ = true;
            WIND_WARN() << "waylandim 没给出 zwp_input_method_v2，Wayland 候选窗不可用";
        }
        return false;
    }
    zwp_input_method_v2* im = rawProxyOf(wrapper);
    if (!im) {
        if (!warnedProbe_) {
            warnedProbe_ = true;
            WIND_WARN() << "认不出 Fcitx5 输入法对象里的 wl 代理，Wayland 候选窗不可用";
        }
        return false;
    }
    if (surface_ && surfaceRole_ == Role::PanelV1) {
        retireSurface();
    }
    if (!ensureSurface()) {
        return false;
    }
    if (popup_ && im_ == im) {
        return true;
    }
    dropPopup();
    popup_ = zwp_input_method_v2_get_input_popup_surface(im, surface_);
    zwp_input_popup_surface_v2_add_listener(popup_, &kPopupListener, this);
    im_ = im;
    surfaceRole_ = Role::PopupV2;
    WIND_DEBUG() << "Wayland 候选窗：已把 surface 登记为 input popup";
    return true;
}

bool WaylandCandidatePanel::show(fcitx::InputContext* ic, const SharedFrame& f)
{
    cand_.frame = f;
    cand_.on = true;
    return present(ic);
}

bool WaylandCandidatePanel::showOverlay(fcitx::InputContext* ic, uint32_t kind,
                                        const SharedFrame& f, const OverlayFramePayload& geo)
{
    if (kind != OVERLAY_KIND_TOAST) {
        return false;
    }
    const bool wasInPopup = toast_.on && !toast_.onLayer;
    toast_.frame = f;
    toast_.geo = geo;
    toast_.geo.width = f.width;
    toast_.geo.height = f.height;
    toast_.on = true;
    const bool onLayer = wantsLayer(kind, toast_.geo);
    if (toast_.onLayer && !onLayer) {
        hideLayer(toastLs_);
    }
    toast_.onLayer = onLayer;
    armToastHide();
    if (onLayer) {
        showOnLayer(toastLs_, f, toast_.geo);
        if (wasInPopup && handles(ic)) {
            present(ic);
        }
        return true;
    }
    return present(ic);
}

void WaylandCandidatePanel::armToastHide()
{
    toast_.hideTimer.reset();
    if (!toast_.on || toast_.geo.durationMs <= 0) {
        return;
    }
    if (toast_.onLayer && toastLs_.hovered) {
        return;
    }
    toast_.hideTimer = instance_->eventLoop().addTimeEvent(
        CLOCK_MONOTONIC, fcitx::now(CLOCK_MONOTONIC) + uint64_t(toast_.geo.durationMs) * 1000, 0,
        [this](fcitx::EventSourceTime*, uint64_t) {
            WIND_DEBUG() << "Toast 到时自动收起";
            toast_.on = false;
            if (toast_.onLayer) {
                toast_.onLayer = false;
                hideLayer(toastLs_);
            } else if (auto* ic = instance_->mostRecentInputContext()) {
                present(ic);
            } else {
                hidePopup();
            }
            return true;
        });
}

void WaylandCandidatePanel::hideOverlay(uint32_t kind)
{
    if (kind != OVERLAY_KIND_TOAST || !toast_.on) {
        return;
    }
    WIND_DEBUG() << "Toast 被服务端收起";
    toast_.on = false;
    toast_.hideTimer.reset();
    if (toast_.onLayer) {
        toast_.onLayer = false;
        hideLayer(toastLs_);
        return;
    }
    if (auto* ic = instance_->mostRecentInputContext()) {
        present(ic);
    } else {
        hidePopup();
    }
}

void WaylandCandidatePanel::hide()
{
    if (!cand_.on) {
        return;
    }
    cand_.on = false;
    pointerInside_ = false;
    hover_ = -1;
    rects_.clear();
    if (auto* ic = instance_->mostRecentInputContext()) {
        present(ic);
    } else {
        hidePopup();
    }
}

void WaylandCandidatePanel::hideAll()
{
    cand_.on = false;
    toast_.on = false;
    toast_.onLayer = false;
    toast_.hideTimer.reset();
    closeScreenMenu(nullptr);
    hideLayer(toastLs_);
    for (auto& m : menus_) {
        m.on = false;
    }
    lastMenuMotion_.reset();
    pointerInside_ = false;
    hover_ = -1;
    rects_.clear();
    hidePopup();
}

bool WaylandCandidatePanel::present(fcitx::InputContext* ic)
{
    struct Placed {
        const SharedFrame* f;
        int32_t x, y;
    };
    Placed placed[2 + kMenuLevels];
    int n = 0;
    auto usable = [](const Layer& l) {
        const SharedFrame& f = l.frame;
        return l.on && !l.onLayer && f.width != 0 && f.height != 0 && f.stride >= f.width * 4
               && f.bgra.size() >= size_t(f.stride) * f.height;
    };
    uint32_t candW = 0, candH = 0, canvasW = 0, canvasH = 0;
    auto grow = [&](const Placed& p) {
        canvasW = std::max<int64_t>(canvasW, int64_t(p.x) + p.f->width);
        canvasH = std::max<int64_t>(canvasH, int64_t(p.y) + p.f->height);
    };
    if (usable(cand_)) {
        placed[n++] = {&cand_.frame, 0, 0};
        candW = cand_.frame.width;
        candH = cand_.frame.height;
        grow(placed[0]);
    }
    if (usable(toast_)) {
        placed[n] = {&toast_.frame, 0, int32_t(candH)};
        grow(placed[n]);
        ++n;
    }
    bool menuOn = false;
    for (size_t k = 0; k < kMenuLevels; ++k) {
        if (menus_[k].on && menus_[k].frame.width && menus_[k].frame.height
            && menus_[k].frame.bgra.size()
                   >= size_t(menus_[k].frame.stride) * menus_[k].frame.height) {
            placed[n] = {&menus_[k].frame, menus_[k].rect.x, menus_[k].rect.y};
            grow(placed[n]);
            ++n;
            menuOn = true;
        }
    }
    if (n == 0) {
        hidePopup();
        return true;
    }
    if (!ready() || !ensurePopup(ic)) {
        return false;
    }
    if (menuOn) {
        candW = canvasW;
        candH = canvasH;
    }
    if (n == 1 && placed[0].x == 0 && placed[0].y == 0) {
        const SharedFrame& f = *placed[0].f;
        return attachPixels(f.bgra.data(), f.width, f.height, f.stride, candW, candH);
    }
    const uint32_t stride = canvasW * 4;
    std::vector<uint8_t> canvas(size_t(stride) * canvasH, 0);
    for (int i = 0; i < n; ++i) {
        const SharedFrame& f = *placed[i].f;
        const int32_t sx = std::max(0, -placed[i].x), sy = std::max(0, -placed[i].y);
        for (int32_t r = sy; r < int32_t(f.height); ++r) {
            uint8_t* dst = canvas.data() + size_t(placed[i].y + r) * stride
                           + size_t(placed[i].x + sx) * 4;
            const uint8_t* src = f.bgra.data() + size_t(r) * f.stride + size_t(sx) * 4;
            for (uint32_t px = 0; px < f.width - sx; ++px, dst += 4, src += 4) {
                const uint32_t inv = 255 - src[3];
                for (int ch = 0; ch < 4; ++ch) {
                    dst[ch] = uint8_t(std::min<uint32_t>(255, src[ch] + (dst[ch] * inv + 127) / 255));
                }
            }
        }
    }
    return attachPixels(canvas.data(), canvasW, canvasH, stride, candW, candH);
}

wl_buffer* WaylandCandidatePanel::makeBuffer(const uint8_t* data, uint32_t w, uint32_t h,
                                             uint32_t stride)
{
    const size_t size = size_t(stride) * h;
    int fd = memfd_create("windinput-frame", MFD_CLOEXEC);
    if (fd < 0 || ftruncate(fd, off_t(size)) != 0) {
        WIND_WARN() << "memfd 建不起来，丢这一帧";
        if (fd >= 0) {
            close(fd);
        }
        return nullptr;
    }
    void* map = mmap(nullptr, size, PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        return nullptr;
    }
    std::memcpy(map, data, size);
    munmap(map, size);
    wl_shm_pool* pool = wl_shm_create_pool(shm_, fd, int32_t(size));
    close(fd);
    wl_buffer* buf = wl_shm_pool_create_buffer(pool, 0, int32_t(w), int32_t(h), int32_t(stride),
                                               WL_SHM_FORMAT_ARGB8888);
    wl_shm_pool_destroy(pool);
    wl_buffer_add_listener(buf, &kBufferListener, this);
    return buf;
}

void WaylandCandidatePanel::applyScale(wl_surface* s, wp_viewport*& vp, uint32_t w, uint32_t h)
{
    const double sc = reportedScale_;
    if (viewporter_ && (sc != 1.0 || vp)) {
        if (!vp) {
            vp = wp_viewporter_get_viewport(viewporter_, s);
        }
        if (sc == 1.0) {
            wp_viewport_set_destination(vp, -1, -1);
        } else {
            wp_viewport_set_destination(vp, std::max(1, int(std::lround(w / sc))),
                                        std::max(1, int(std::lround(h / sc))));
        }
    } else if (!viewporter_ && sc >= 2.0 && std::fabs(sc - std::round(sc)) < 0.01) {
        wl_surface_set_buffer_scale(s, int(std::round(sc)));
    } else if (!viewporter_ && sc != 1.0) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            WIND_WARN() << "合成器没有 wp_viewporter，分数缩放 " << sc << " 下界面大小会不准";
        }
    }
}

bool WaylandCandidatePanel::attachPixels(const uint8_t* data, uint32_t w, uint32_t h,
                                         uint32_t stride, uint32_t inputW, uint32_t inputH)
{
    wl_buffer* buf = makeBuffer(data, w, h, stride);
    if (!buf) {
        return false;
    }
    wl_region* region = wl_compositor_create_region(compositor_);
    if (inputW > 0 && inputH > 0) {
        const Rect r = toLogicalCover(Rect{0, 0, int32_t(inputW), int32_t(inputH)}, reportedScale_);
        wl_region_add(region, r.x, r.y, r.w, r.h);
    }
    wl_surface_set_input_region(surface_, region);
    wl_region_destroy(region);
    applyScale(surface_, viewport_, w, h);
    wl_surface_attach(surface_, buf, 0, 0);
    if (compositorVersion_ >= 4) {
        wl_surface_damage_buffer(surface_, 0, 0, int32_t(w), int32_t(h));
    } else {
        wl_surface_damage(surface_, 0, 0, int32_t(w), int32_t(h));
    }
    wl_surface_commit(surface_);
    wl_display_flush(display_);
    buffer_ = buf;
    return true;
}

void WaylandCandidatePanel::reportMenuPointer(uint32_t event, uint32_t button)
{
    const int32_t x = int32_t(std::lround(pointerX_ * reportedScale_));
    const int32_t y = int32_t(std::lround(pointerY_ * reportedScale_));
    if (event == MENU_POINTER_MOTION) {
        if (lastMenuMotion_ && *lastMenuMotion_ == std::make_pair(x, y)) {
            return;
        }
        lastMenuMotion_ = std::make_pair(x, y);
    }
    if (cb_.menuPointer) {
        cb_.menuPointer(event, button, x, y);
    }
}

bool WaylandCandidatePanel::menuOpen() const
{
    for (const auto& m : menus_) {
        if (m.on) {
            return true;
        }
    }
    return false;
}

Rect WaylandCandidatePanel::virtualWorkArea() const
{
    const Output* o = currentOutput_ ? currentOutput_ : (outputs_.empty() ? nullptr : outputs_[0].get());
    int32_t w = 3840, h = 2160;
    if (o) {
        const double s = outputScale(*o);
        const int32_t lw = o->logW > 0 ? o->logW : int32_t(o->modeW / std::max(1.0, s));
        const int32_t lh = o->logH > 0 ? o->logH : int32_t(o->modeH / std::max(1.0, s));
        if (lw > 0 && lh > 0) {
            w = int32_t(std::lround(lw * reportedScale_));
            h = int32_t(std::lround(lh * reportedScale_));
        }
    }
    return Rect{0, 0, w, h};
}

bool WaylandCandidatePanel::showMenuLevel(fcitx::InputContext* ic, uint32_t level,
                                          const SharedFrame& f, const OverlayFramePayload& p)
{
    if (level >= kMenuLevels) {
        return false;
    }
    if (screenMenu_) {
        return showScreenMenuLevel(level, f, p);
    }
    OverlayFramePayload geo = p;
    geo.width = f.width;
    geo.height = f.height;
    menus_[level].frame = f;
    menus_[level].rect = placeOverlay(geo, virtualWorkArea(), 0, 0);
    menus_[level].on = true;
    return present(ic);
}

void WaylandCandidatePanel::hideMenuLevel(uint32_t level)
{
    if (screenMenu_) {
        hideScreenMenuLevel(level);
        return;
    }
    if (level >= kMenuLevels || !menus_[level].on) {
        return;
    }
    menus_[level].on = false;
    lastMenuMotion_.reset();
    if (auto* ic = instance_->mostRecentInputContext()) {
        present(ic);
    } else {
        hidePopup();
    }
}

void WaylandCandidatePanel::closeMenu()
{
    closeScreenMenu(nullptr);
    if (!menuOpen()) {
        return;
    }
    for (auto& m : menus_) {
        m.on = false;
    }
    lastMenuMotion_.reset();
    if (auto* ic = instance_->mostRecentInputContext()) {
        present(ic);
    } else {
        hidePopup();
    }
}

int32_t WaylandCandidatePanel::hitAtPointer() const
{
    const auto [px, py] = pointerPx();
    return hitTest(rects_, px, py);
}

std::pair<int32_t, int32_t> WaylandCandidatePanel::pointerPx() const
{
    return {int32_t(std::lround(pointerX_ * reportedScale_)),
            int32_t(std::lround(pointerY_ * reportedScale_))};
}

void WaylandCandidatePanel::updateHover()
{
    const int32_t idx = hitAtPointer();
    setHover(idx != kNoHit && idx >= 0 ? idx : -1);
}

void WaylandCandidatePanel::setHover(int32_t index)
{
    if (index == hover_) {
        return;
    }
    hover_ = index;
    if (cb_.hover) {
        cb_.hover(index);
    }
}

void WaylandCandidatePanel::hidePopup()
{
    if (!surface_ || !display_) {
        return;
    }
    click_.cancel();
    wl_surface_attach(surface_, nullptr, 0, 0);
    wl_surface_commit(surface_);
    if (surfaceRole_ == Role::PanelV1) {
        retireSurface();
    } else {
        dropPopup();
    }
    wl_display_flush(display_);
    buffer_ = nullptr;
}

void WaylandCandidatePanel::retireSurface()
{
    if (!surface_) {
        return;
    }
    wl_surface_attach(surface_, nullptr, 0, 0);
    wl_surface_commit(surface_);
    auto r = std::make_unique<Retired>();
    r->owner = this;
    r->surface = surface_;
    r->viewport = viewport_;
    r->role = panelSurf_;
    r->sync = wl_display_sync(display_);
    wl_callback_add_listener(r->sync, &kRetiredSyncListener, r.get());
    retired_.retire(reinterpret_cast<uintptr_t>(surface_));
    retiredRes_.push_back(std::move(r));
    WIND_DEBUG() << "Wayland 候选窗：surface 退役，待销毁 " << retired_.size();
    surface_ = nullptr;
    viewport_ = nullptr;
    panelSurf_ = nullptr;
    surfaceRole_ = Role::None;
    dropPopup();
    pointerInside_ = false;
    hover_ = -1;
}

void WaylandCandidatePanel::reapRetired(bool all, bool alive)
{
    const auto ids = all ? retired_.takeAll() : retired_.takeDestroyable();
    for (uintptr_t id : ids) {
        auto it = std::find_if(retiredRes_.begin(), retiredRes_.end(), [id](const auto& r) {
            return reinterpret_cast<uintptr_t>(r->surface) == id;
        });
        if (it == retiredRes_.end()) {
            continue;
        }
        Retired& r = **it;
        if (r.sync) {
            wl_callback_destroy(r.sync);
        }
        if (r.role) {
            zwp_input_panel_surface_v1_destroy(r.role);
        }
        if (alive) {
            if (r.viewport) {
                wp_viewport_destroy(r.viewport);
            }
            wl_surface_destroy(r.surface);
        }
        retiredRes_.erase(it);
    }
    if (!ids.empty()) {
        WIND_DEBUG() << "Wayland 候选窗：销毁退役 surface " << ids.size() << " 个，余 "
                     << retired_.size();
    }
}

// ── Toast（wlr-layer-shell）──────────────────────────────────────────

bool WaylandCandidatePanel::wantsLayer(uint32_t kind, const OverlayFramePayload& geo) const
{
    if (!layerShell_ || kind != OVERLAY_KIND_TOAST) {
        return false;
    }
    return geo.place == OVERLAY_PLACE_ANCHOR || geo.place == OVERLAY_PLACE_ABSOLUTE;
}

void WaylandCandidatePanel::placeLayer(LayerSurf& ls)
{
    const OverlayFramePayload& g = ls.geo;
    const double sc = reportedScale_;
    auto lg = [sc](double px) { return int32_t(std::lround(px / sc)); };
    ls.lw = std::max(1, lg(g.width));
    ls.lh = std::max(1, lg(g.height));
    const int32_t cx = lg(g.contentX), cy = lg(g.contentY);
    const int32_t cw = lg(g.contentW ? g.contentW : g.width);
    const int32_t ch = lg(g.contentH ? g.contentH : g.height);
    const int32_t m = lg(g.margin);
    const int32_t padR = ls.lw - cx - cw, padB = ls.lh - cy - ch;
    constexpr uint32_t T = ZWLR_LAYER_SURFACE_V1_ANCHOR_TOP, B = ZWLR_LAYER_SURFACE_V1_ANCHOR_BOTTOM,
                       L = ZWLR_LAYER_SURFACE_V1_ANCHOR_LEFT, R = ZWLR_LAYER_SURFACE_V1_ANCHOR_RIGHT;
    ls.mTop = ls.mRight = ls.mBottom = ls.mLeft = 0;
    if (g.place == OVERLAY_PLACE_ABSOLUTE) {
        ls.anchor = T | L;
        ls.mLeft = lg(g.x - g.contentX);
        ls.mTop = lg(g.y - g.contentY);
        return;
    }
    switch (g.anchor) {
    case OVERLAY_ANCHOR_TOP_LEFT: ls.anchor = T | L; ls.mTop = m - cy; ls.mLeft = m - cx; break;
    case OVERLAY_ANCHOR_TOP_RIGHT: ls.anchor = T | R; ls.mTop = m - cy; ls.mRight = m - padR; break;
    case OVERLAY_ANCHOR_BOTTOM_LEFT: ls.anchor = B | L; ls.mBottom = m - padB; ls.mLeft = m - cx; break;
    case OVERLAY_ANCHOR_BOTTOM_RIGHT: ls.anchor = B | R; ls.mBottom = m - padB; ls.mRight = m - padR; break;
    case OVERLAY_ANCHOR_TOP_CENTER: ls.anchor = T; ls.mTop = m - cy; break;
    case OVERLAY_ANCHOR_BOTTOM_CENTER: ls.anchor = B; ls.mBottom = m - padB; break;
    case OVERLAY_ANCHOR_CENTER:
    default: ls.anchor = 0; break;
    }
}

void WaylandCandidatePanel::showOnLayer(LayerSurf& ls, const SharedFrame& f,
                                        const OverlayFramePayload& geo)
{
    if (!ready() || f.width == 0 || f.height == 0 || f.stride < f.width * 4
        || f.bgra.size() < size_t(f.stride) * f.height) {
        return;
    }
    ls.frame = f;
    ls.geo = geo;
    ls.wanted = true;
    placeLayer(ls);
    mapLayer(ls);
}

void WaylandCandidatePanel::mapLayer(LayerSurf& ls)
{
    if (!ls.surface) {
        ls.surface = wl_compositor_create_surface(compositor_);
        wl_surface_set_user_data(ls.surface, ls.fakeUserData);
    }
    if (!ls.layer) {
        ls.layer = zwlr_layer_shell_v1_get_layer_surface(
            layerShell_, ls.surface, nullptr, ZWLR_LAYER_SHELL_V1_LAYER_OVERLAY, "windinput-toast");
        zwlr_layer_surface_v1_add_listener(ls.layer, &kLayerListener, &ls);
        zwlr_layer_surface_v1_set_keyboard_interactivity(ls.layer, 0);
        zwlr_layer_surface_v1_set_exclusive_zone(ls.layer, 0);
        ls.configured = ls.waiting = ls.mapped = false;
    }
    if (ls.configured) {
        commitLayer(ls);
        return;
    }
    if (!ls.waiting) {
        zwlr_layer_surface_v1_set_size(ls.layer, uint32_t(ls.lw), uint32_t(ls.lh));
        zwlr_layer_surface_v1_set_anchor(ls.layer, ls.anchor);
        zwlr_layer_surface_v1_set_margin(ls.layer, ls.mTop, ls.mRight, ls.mBottom, ls.mLeft);
        wl_surface_commit(ls.surface);
        ls.waiting = true;
        wl_display_flush(display_);
    }
}

void WaylandCandidatePanel::layerConfigured(LayerSurf& ls, uint32_t serial)
{
    zwlr_layer_surface_v1_ack_configure(ls.layer, serial);
    ls.configured = true;
    ls.waiting = false;
    if (ls.wanted && !ls.mapped) {
        commitLayer(ls);
    }
}

void WaylandCandidatePanel::commitLayer(LayerSurf& ls)
{
    const SharedFrame& f = ls.frame;
    wl_buffer* buf = makeBuffer(f.bgra.data(), f.width, f.height, f.stride);
    if (!buf) {
        return;
    }
    zwlr_layer_surface_v1_set_size(ls.layer, uint32_t(ls.lw), uint32_t(ls.lh));
    zwlr_layer_surface_v1_set_anchor(ls.layer, ls.anchor);
    zwlr_layer_surface_v1_set_margin(ls.layer, ls.mTop, ls.mRight, ls.mBottom, ls.mLeft);
    applyScale(ls.surface, ls.viewport, f.width, f.height);
    wl_surface_attach(ls.surface, buf, 0, 0);
    if (compositorVersion_ >= 4) {
        wl_surface_damage_buffer(ls.surface, 0, 0, int32_t(f.width), int32_t(f.height));
    } else {
        wl_surface_damage(ls.surface, 0, 0, int32_t(f.width), int32_t(f.height));
    }
    wl_surface_commit(ls.surface);
    wl_display_flush(display_);
    ls.mapped = true;
}

void WaylandCandidatePanel::hideLayer(LayerSurf& ls)
{
    ls.wanted = false;
    if (!ls.surface || !display_) {
        return;
    }
    if (ls.mapped) {
        wl_surface_attach(ls.surface, nullptr, 0, 0);
        wl_surface_commit(ls.surface);
    }
    if (ls.layer) {
        zwlr_layer_surface_v1_destroy(ls.layer);
        ls.layer = nullptr;
    }
    ls.mapped = ls.configured = ls.waiting = false;
    wl_display_flush(display_);
}

void WaylandCandidatePanel::layerClosed(LayerSurf& ls)
{
    WIND_DEBUG() << "layer surface toast 被合成器关闭";
    if (ls.layer) {
        zwlr_layer_surface_v1_destroy(ls.layer);
        ls.layer = nullptr;
    }
    ls.configured = ls.waiting = ls.mapped = false;
}

// ── 输出工作区探测（host.display）────────────────────────────────────

Rect WaylandCandidatePanel::outputLogicalRect(const Output& o)
{
    const double s = std::max(1.0, outputScale(o));
    const int32_t w = o.logW > 0 ? o.logW : int32_t(o.modeW / s);
    const int32_t h = o.logH > 0 ? o.logH : int32_t(o.modeH / s);
    const Rect none = (w > 0 && h > 0) ? Rect{} : noOutputRect();
    return Rect{o.logX, o.logY, w > 0 ? w : none.w, h > 0 ? h : none.h};
}

Rect WaylandCandidatePanel::usableLogicalRect(const Output& o)
{
    return layerUsableArea(outputLogicalRect(o), o.availW, o.availH);
}

Rect WaylandCandidatePanel::noOutputRect()
{
    WIND_DEBUG() << "没有可用的输出尺寸，按 1920x1080 兜底";
    return Rect{0, 0, 1920, 1080};
}

void WaylandCandidatePanel::ensureWorkProbes()
{
    if (!compositor_ || !layerShell_) {
        return;
    }
    for (auto& op : outputs_) {
        Output& o = *op;
        if (o.probe) {
            continue;
        }
        if (!o.probeSurface) {
            o.probeSurface = wl_compositor_create_surface(compositor_);
            wl_surface_set_user_data(o.probeSurface, o.fakeUserData);
        }
        o.probe = zwlr_layer_shell_v1_get_layer_surface(layerShell_, o.probeSurface, o.wl,
                                                        ZWLR_LAYER_SHELL_V1_LAYER_TOP,
                                                        "windinput-probe");
        zwlr_layer_surface_v1_add_listener(o.probe, &kProbeListener, &o);
        zwlr_layer_surface_v1_set_keyboard_interactivity(o.probe, 0);
        zwlr_layer_surface_v1_set_exclusive_zone(o.probe, 0);
        zwlr_layer_surface_v1_set_anchor(o.probe, ZWLR_LAYER_SURFACE_V1_ANCHOR_TOP
                                                      | ZWLR_LAYER_SURFACE_V1_ANCHOR_BOTTOM
                                                      | ZWLR_LAYER_SURFACE_V1_ANCHOR_LEFT
                                                      | ZWLR_LAYER_SURFACE_V1_ANCHOR_RIGHT);
        zwlr_layer_surface_v1_set_size(o.probe, 0, 0);
        wl_surface_commit(o.probeSurface);
    }
    if (display_) {
        wl_display_flush(display_);
    }
}

void WaylandCandidatePanel::destroyWorkProbe(Output& o, bool alive)
{
    if (alive) {
        if (o.probe) {
            zwlr_layer_surface_v1_destroy(o.probe);
        }
        if (o.probeSurface) {
            wl_surface_destroy(o.probeSurface);
        }
    }
    o.probe = nullptr;
    o.probeSurface = nullptr;
    o.availW = o.availH = 0;
}

void WaylandCandidatePanel::probeConfigured(Output& o, uint32_t serial, uint32_t w, uint32_t h)
{
    zwlr_layer_surface_v1_ack_configure(o.probe, serial);
    if (int32_t(w) == o.availW && int32_t(h) == o.availH) {
        return;
    }
    o.availW = int32_t(w);
    o.availH = int32_t(h);
    WIND_DEBUG() << "输出 " << (o.wlName.empty() ? std::to_string(o.name) : o.wlName) << " 可用区 "
                 << w << "x" << h;
    if (onWorkChanged_) {
        onWorkChanged_();
    }
}

void WaylandCandidatePanel::onGlobalRemove(uint32_t name)
{
    auto it = std::find_if(outputs_.begin(), outputs_.end(),
                           [name](const auto& o) { return o->name == name; });
    if (it == outputs_.end()) {
        return;
    }
    Output* o = it->get();
    WIND_INFO() << "输出 " << (o->wlName.empty() ? std::to_string(name) : o->wlName) << " 已移除";
    if (currentOutput_ == o) {
        currentOutput_ = nullptr;
    }
    destroyWorkProbe(*o, true);
    if (o->xdg) {
        zxdg_output_v1_destroy(o->xdg);
    }
    if (o->version >= 3) {
        wl_output_release(o->wl);
    } else {
        wl_output_destroy(o->wl);
    }
    outputs_.erase(it);
    scaleMaybeChanged();
}

std::optional<HostOutput> WaylandCandidatePanel::hostOutput() const
{
    if (!layerShell_ || !ready()) {
        return std::nullopt;
    }
    const Output* o = currentOutput_ ? currentOutput_ : (outputs_.empty() ? nullptr : outputs_[0].get());
    if (!o) {
        return std::nullopt;
    }
    HostOutput out;
    out.name = o->wlName;
    out.work = scaleRect(usableLogicalRect(*o), reportedScale_);
    return out;
}

// ── 屏幕坐标系的菜单（wlr-layer-shell + wl_subcompositor）────────────

void WaylandCandidatePanel::armTimer(std::unique_ptr<fcitx::EventSourceTime>& t, uint32_t ms,
                                     void (WaylandCandidatePanel::*fn)())
{
    const uint64_t due = fcitx::now(CLOCK_MONOTONIC) + uint64_t(ms) * 1000;
    if (t) {
        t->setTime(due);
        t->setOneShot();
        return;
    }
    t = instance_->eventLoop().addTimeEvent(CLOCK_MONOTONIC, due, 0,
                                            [this, fn](fcitx::EventSourceTime*, uint64_t) {
                                                (this->*fn)();
                                                return true;
                                            });
}

void WaylandCandidatePanel::disarm(std::unique_ptr<fcitx::EventSourceTime>& t)
{
    if (t) {
        t->setEnabled(false);
    }
}

bool WaylandCandidatePanel::openMenuAtPointer(int32_t target)
{
    if (!layerShell_ || !subcomp_ || !ready()) {
        return false;
    }
    openScreenMenu(target, 0, 0, true);
    return true;
}

void WaylandCandidatePanel::openContextMenu(int32_t target)
{
    if (layerShell_ && subcomp_) {
        openScreenMenu(target, 0, 0, true);
        return;
    }
    if (cb_.contextMenu) {
        cb_.contextMenu(target, int32_t(std::lround(pointerX_ * reportedScale_)),
                        int32_t(std::lround(pointerY_ * reportedScale_)));
    }
}

void WaylandCandidatePanel::openScreenMenu(int32_t target, int32_t x, int32_t y, bool locate)
{
    if (!layerShell_ || !subcomp_ || !ready()) {
        WIND_WARN() << "开不了屏幕菜单：layer-shell/subcompositor 缺";
        return;
    }
    WIND_DEBUG() << "请求屏幕菜单 target=" << target << " @(" << x << "," << y << ")";
    closeMenu();
    screenMenu_ = true;
    screenMenuShown_ = false;
    pendingMenu_ = PendingMenu{target, x, y, locate};
    armTimer(menuMax_, menuMaxMs_, &WaylandCandidatePanel::onMenuMaxExpired);
    armTimer(menuIdle_, menuIdleMs_, &WaylandCandidatePanel::onMenuIdleExpired);
    showCatcher();
    if (locate) {
        armTimer(menuWait_, 2000, &WaylandCandidatePanel::onMenuWaitExpired);
    }
    if (catcher_.mapped) {
        sendPendingMenu();
    }
}

void WaylandCandidatePanel::showCatcher()
{
    if (!catcher_.surface) {
        catcher_.surface = wl_compositor_create_surface(compositor_);
        wl_surface_set_user_data(catcher_.surface, catcher_.fakeUserData);
    }
    if (!catcher_.layer) {
        catcher_.layer = zwlr_layer_shell_v1_get_layer_surface(
            layerShell_, catcher_.surface, nullptr, ZWLR_LAYER_SHELL_V1_LAYER_OVERLAY,
            "windinput-menu");
        zwlr_layer_surface_v1_add_listener(catcher_.layer, &kCatcherListener, this);
        zwlr_layer_surface_v1_set_keyboard_interactivity(catcher_.layer, 0);
        zwlr_layer_surface_v1_set_exclusive_zone(catcher_.layer, -1);
        zwlr_layer_surface_v1_set_anchor(catcher_.layer, ZWLR_LAYER_SURFACE_V1_ANCHOR_TOP
                                                             | ZWLR_LAYER_SURFACE_V1_ANCHOR_BOTTOM
                                                             | ZWLR_LAYER_SURFACE_V1_ANCHOR_LEFT
                                                             | ZWLR_LAYER_SURFACE_V1_ANCHOR_RIGHT);
        zwlr_layer_surface_v1_set_size(catcher_.layer, 0, 0);
        catcher_.configured = catcher_.waiting = catcher_.mapped = false;
    }
    if (!catcher_.mapped && !catcher_.waiting && !catcher_.configured) {
        wl_surface_commit(catcher_.surface);
        catcher_.waiting = true;
        wl_display_flush(display_);
    } else if (catcher_.configured && !catcher_.mapped) {
        catcherConfigured(0, uint32_t(catcher_.w), uint32_t(catcher_.h));
    }
}

void WaylandCandidatePanel::catcherConfigured(uint32_t serial, uint32_t w, uint32_t h)
{
    if (serial) {
        zwlr_layer_surface_v1_ack_configure(catcher_.layer, serial);
    }
    catcher_.configured = true;
    catcher_.waiting = false;
    catcher_.w = int32_t(w);
    catcher_.h = int32_t(h);
    WIND_DEBUG() << "菜单底板 configure " << w << "x" << h;
    if (!screenMenu_ || catcher_.mapped || w == 0 || h == 0) {
        return;
    }
    const bool tiny = viewporter_ != nullptr;
    const uint32_t bw = tiny ? 1 : w, bh = tiny ? 1 : h;
    std::vector<uint8_t> px(size_t(bw) * bh * 4, 0);
    wl_buffer* buf = makeBuffer(px.data(), bw, bh, bw * 4);
    if (!buf) {
        closeScreenMenu("no_buffer");
        return;
    }
    if (tiny) {
        if (!catcher_.viewport) {
            catcher_.viewport = wp_viewporter_get_viewport(viewporter_, catcher_.surface);
        }
        wp_viewport_set_destination(catcher_.viewport, int32_t(w), int32_t(h));
    }
    wl_surface_attach(catcher_.surface, buf, 0, 0);
    wl_surface_commit(catcher_.surface);
    wl_display_flush(display_);
    catcher_.mapped = true;
    sendPendingMenu();
}

void WaylandCandidatePanel::sendPendingMenu()
{
    if (!pendingMenu_ || pendingMenu_->locate) {
        return;
    }
    const PendingMenu m = *pendingMenu_;
    pendingMenu_.reset();
    const double sc = reportedScale_;
    const Rect wa{0, 0, int32_t(std::lround(catcher_.w * sc)), int32_t(std::lround(catcher_.h * sc))};
    armTimer(menuWait_, 2000, &WaylandCandidatePanel::onMenuWaitExpired);
    if (cb_.screenMenu) {
        cb_.screenMenu(m.target, int32_t(std::lround(m.x * sc)), int32_t(std::lround(m.y * sc)), wa);
    }
}

bool WaylandCandidatePanel::showScreenMenuLevel(uint32_t level, const SharedFrame& f,
                                                const OverlayFramePayload& p)
{
    if (f.width == 0 || f.height == 0 || f.bgra.size() < size_t(f.stride) * f.height
        || !catcher_.mapped) {
        return false;
    }
    disarm(menuWait_);
    armTimer(menuIdle_, menuIdleMs_, &WaylandCandidatePanel::onMenuIdleExpired);
    if (!menuSurfs_[level].mapped) {
        WIND_DEBUG() << "屏幕菜单第 " << level << " 级出现 " << f.width << "x" << f.height;
    }
    const double sc = reportedScale_;
    OverlayFramePayload geo = p;
    geo.width = f.width;
    geo.height = f.height;
    const Rect wa{0, 0, int32_t(std::lround(catcher_.w * sc)), int32_t(std::lround(catcher_.h * sc))};
    const Rect r = placeOverlay(geo, wa, 0, 0);
    MenuSurf& m = menuSurfs_[level];
    if (!m.surface) {
        m.surface = wl_compositor_create_surface(compositor_);
        wl_surface_set_user_data(m.surface, m.fakeUserData);
        m.sub = wl_subcompositor_get_subsurface(subcomp_, m.surface, catcher_.surface);
        wl_subsurface_set_desync(m.sub);
    }
    m.x = int32_t(std::lround(r.x / sc));
    m.y = int32_t(std::lround(r.y / sc));
    wl_buffer* buf = makeBuffer(f.bgra.data(), f.width, f.height, f.stride);
    if (!buf) {
        return false;
    }
    wl_subsurface_set_position(m.sub, m.x, m.y);
    applyScale(m.surface, m.viewport, f.width, f.height);
    wl_surface_attach(m.surface, buf, 0, 0);
    if (compositorVersion_ >= 4) {
        wl_surface_damage_buffer(m.surface, 0, 0, int32_t(f.width), int32_t(f.height));
    } else {
        wl_surface_damage(m.surface, 0, 0, int32_t(f.width), int32_t(f.height));
    }
    wl_surface_commit(m.surface);
    wl_surface_commit(catcher_.surface);
    wl_display_flush(display_);
    m.mapped = true;
    screenMenuShown_ = true;
    return true;
}

void WaylandCandidatePanel::hideScreenMenuLevel(uint32_t level)
{
    if (level >= kMenuLevels) {
        return;
    }
    MenuSurf& m = menuSurfs_[level];
    if (m.mapped && m.surface) {
        wl_surface_attach(m.surface, nullptr, 0, 0);
        wl_surface_commit(m.surface);
        wl_display_flush(display_);
        m.mapped = false;
    }
    if (!screenMenuShown_) {
        return;
    }
    for (const auto& s : menuSurfs_) {
        if (s.mapped) {
            return;
        }
    }
    closeScreenMenu(nullptr);
}

void WaylandCandidatePanel::closeScreenMenu(const char* reason)
{
    if (!screenMenu_) {
        return;
    }
    WIND_DEBUG() << "收起屏幕菜单" << (reason ? std::string("：") + reason : std::string());
    screenMenu_ = false;
    pendingMenu_.reset();
    menuPtrSurface_ = nullptr;
    lastMenuMotion_.reset();
    disarm(menuWait_);
    disarm(menuIdle_);
    disarm(menuMax_);
    for (auto& m : menuSurfs_) {
        if (m.mapped && m.surface) {
            wl_surface_attach(m.surface, nullptr, 0, 0);
            wl_surface_commit(m.surface);
            m.mapped = false;
        }
    }
    if (catcher_.surface && catcher_.mapped) {
        wl_surface_attach(catcher_.surface, nullptr, 0, 0);
        wl_surface_commit(catcher_.surface);
    }
    if (catcher_.layer) {
        zwlr_layer_surface_v1_destroy(catcher_.layer);
        catcher_.layer = nullptr;
    }
    catcher_.mapped = catcher_.configured = catcher_.waiting = false;
    if (display_) {
        wl_display_flush(display_);
    }
    if (reason && cb_.menuDismissed) {
        cb_.menuDismissed(reason);
    }
}

bool WaylandCandidatePanel::screenMenuOffset(wl_surface* s, int32_t& ox, int32_t& oy) const
{
    if (!s) {
        return false;
    }
    if (s == catcher_.surface) {
        ox = oy = 0;
        return true;
    }
    for (const auto& m : menuSurfs_) {
        if (m.surface == s) {
            ox = m.x;
            oy = m.y;
            return true;
        }
    }
    return false;
}

void WaylandCandidatePanel::reportScreenMenuPointer(uint32_t event, uint32_t button)
{
    const double sc = reportedScale_;
    const int32_t x = int32_t(std::lround((menuPtrOffX_ + layerPtrX_) * sc));
    const int32_t y = int32_t(std::lround((menuPtrOffY_ + layerPtrY_) * sc));
    if (event == MENU_POINTER_MOTION) {
        if (lastMenuMotion_ && *lastMenuMotion_ == std::make_pair(x, y)) {
            return;
        }
        lastMenuMotion_ = std::make_pair(x, y);
    } else {
        armTimer(menuIdle_, menuIdleMs_, &WaylandCandidatePanel::onMenuIdleExpired);
    }
    if (cb_.menuPointer) {
        cb_.menuPointer(event, button, x, y);
    }
}

void WaylandCandidatePanel::onMenuWaitExpired()
{
    if (screenMenu_) {
        bool any = false;
        for (const auto& m : menuSurfs_) {
            any = any || m.mapped;
        }
        if (!any) {
            closeScreenMenu("no_menu");
        }
    }
}

void WaylandCandidatePanel::onMenuIdleExpired()
{
    closeScreenMenu("idle");
}

void WaylandCandidatePanel::onMenuMaxExpired()
{
    closeScreenMenu("max_grab");
}

} // namespace windlinux
