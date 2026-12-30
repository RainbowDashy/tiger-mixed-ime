#include "X11Panel.h"

#include "ExtProtocol.h"
#include "GnomeCaretGeom.h"
#include "Menu.h"

#include <fcitx-utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <time.h>
#include <xcb/randr.h>
#include <xcb/shape.h>

FCITX_DECLARE_LOG_CATEGORY(windinput_log);
#define WIND_DEBUG() FCITX_LOGC(windinput_log, Debug)
#define WIND_WARN() FCITX_LOGC(windinput_log, Warn)
#define WIND_INFO() FCITX_LOGC(windinput_log, Info)

namespace windlinux {

namespace {

xcb_atom_t internAtom(xcb_connection_t* c, const std::string& name)
{
    auto cookie = xcb_intern_atom(c, 0, uint16_t(name.size()), name.c_str());
    xcb_intern_atom_reply_t* r = xcb_intern_atom_reply(c, cookie, nullptr);
    xcb_atom_t a = r ? r->atom : xcb_atom_t(XCB_ATOM_NONE);
    std::free(r);
    return a;
}

/// 找一个 32 位 TrueColor visual（ARGB）；没有返回 nullptr。
xcb_visualtype_t* findArgbVisual(xcb_screen_t* s)
{
    for (auto d = xcb_screen_allowed_depths_iterator(s); d.rem; xcb_depth_next(&d)) {
        if (d.data->depth != 32) {
            continue;
        }
        for (auto v = xcb_depth_visuals_iterator(d.data); v.rem; xcb_visualtype_next(&v)) {
            if (v.data->_class == XCB_VISUAL_CLASS_TRUE_COLOR) {
                return v.data;
            }
        }
    }
    return nullptr;
}

/// 停掉一个一次性计时器（不销毁：调用方可能正处在它的回调里）。
void disarm(std::unique_ptr<fcitx::EventSourceTime>& t)
{
    if (t) {
        t->setEnabled(false);
    }
}

bool armed(const std::unique_ptr<fcitx::EventSourceTime>& t)
{
    return t && t->isEnabled();
}

/// 该深度的 ZPixmap 每像素位数（X 服务器声明的格式表）。
int bitsPerPixel(xcb_connection_t* c, uint8_t depth)
{
    const xcb_setup_t* setup = xcb_get_setup(c);
    for (auto f = xcb_setup_pixmap_formats_iterator(setup); f.rem; xcb_format_next(&f)) {
        if (f.data->depth == depth) {
            return f.data->bits_per_pixel;
        }
    }
    return 0;
}

} // namespace

X11CandidatePanel::X11CandidatePanel(fcitx::EventLoop& loop, Callbacks cb)
    : loop_(loop), cb_(std::move(cb)),
      menuIdleMs_(menuIdleTimeoutMs(std::getenv("WIND_MENU_IDLE_TIMEOUT_MS"))),
      menuMaxGrabMs_(menuMaxGrabMs(std::getenv("WIND_MENU_MAX_GRAB_MS")))
{
    cand_.instance = "wind-candidate";
    cand_.interactive = true;
    toast_.instance = "wind-toast";
    toast_.interactive = true;
    toast_.toast = true;
    static const char* const kMenuNames[kMenuLevels] = {"wind-menu-0", "wind-menu-1", "wind-menu-2",
                                                        "wind-menu-3", "wind-menu-4", "wind-menu-5"};
    for (size_t k = 0; k < kMenuLevels; ++k) {
        menus_[k].instance = kMenuNames[k];
        menus_[k].interactive = true;
    }
}

X11CandidatePanel::~X11CandidatePanel()
{
    cb_ = Callbacks{};
    dropConnection();
}

bool X11CandidatePanel::ensureConnection()
{
    if (conn_ && !xcb_connection_has_error(conn_)) {
        return true;
    }
    dropConnection();
    const char* display = std::getenv("DISPLAY");
    if (!display || !*display) {
        if (!warnedNoDisplay_) {
            WIND_WARN() << "没有 DISPLAY：X11 候选窗不可用（Wayland 原生应用走 input popup，见 WaylandPanel）";
            warnedNoDisplay_ = true;
        }
        return false;
    }
    conn_ = xcb_connect(nullptr, &screenNum_);
    if (xcb_connection_has_error(conn_)) {
        WIND_WARN() << "连不上 X 服务器 " << display << "，候选窗不显示";
        xcb_disconnect(conn_);
        conn_ = nullptr;
        return false;
    }
    auto it = xcb_setup_roots_iterator(xcb_get_setup(conn_));
    for (int i = 0; i < screenNum_ && it.rem; ++i) {
        xcb_screen_next(&it);
    }
    screen_ = it.data;
    const xcb_query_extension_reply_t* shape = xcb_get_extension_data(conn_, &xcb_shape_id);
    shapeAvailable_ = shape && shape->present;
    randrAvailable_ = false;
    const xcb_query_extension_reply_t* randr = xcb_get_extension_data(conn_, &xcb_randr_id);
    if (randr && randr->present) {
        auto* v =
            xcb_randr_query_version_reply(conn_, xcb_randr_query_version(conn_, 1, 3), nullptr);
        randrAvailable_ = v && (v->major_version > 1 || v->minor_version >= 3);
        std::free(v);
    }
    atomWorkArea_ = internAtom(conn_, "_NET_WORKAREA");
    atomCurrentDesktop_ = internAtom(conn_, "_NET_CURRENT_DESKTOP");
    ioEvent_ = loop_.addIOEvent(xcb_get_file_descriptor(conn_), fcitx::IOEventFlag::In,
                                [this](fcitx::EventSourceIO*, int, fcitx::IOEventFlags) {
                                    onReadable();
                                    return true;
                                });
    return true;
}

void X11CandidatePanel::dropConnection()
{
    ioEvent_.reset();
    disarm(grabRetry_);
    disarm(menuIdle_);
    disarm(menuDeadline_);
    pointerGrabbed_ = false;
    pendingMotion_.reset();
    menuActive_ = false;
    if (conn_) {
        if (dragCursor_) {
            xcb_free_cursor(conn_, dragCursor_);
            dragCursor_ = 0;
        }
        destroyWindow(cand_);
        destroyWindow(toast_);
        for (Surface& m : menus_) {
            destroyWindow(m);
        }
        xcb_disconnect(conn_);
        conn_ = nullptr;
    }
    screen_ = nullptr;
}

bool X11CandidatePanel::hasCompositor()
{
    xcb_atom_t sel = internAtom(conn_, "_NET_WM_CM_S" + std::to_string(screenNum_));
    if (sel == XCB_ATOM_NONE) {
        return false;
    }
    auto r = xcb_get_selection_owner_reply(conn_, xcb_get_selection_owner(conn_, sel), nullptr);
    bool owned = r && r->owner != XCB_NONE;
    std::free(r);
    return owned;
}

bool X11CandidatePanel::ensureWindow(Surface& s, bool argb)
{
    if (s.window && s.argb == argb) {
        return true;
    }
    destroyWindow(s);
    xcb_visualid_t visual = screen_->root_visual;
    s.depth = screen_->root_depth;
    s.colormap = 0;
    if (argb) {
        xcb_visualtype_t* v = findArgbVisual(screen_);
        if (!v) {
            argb = false;
        } else {
            visual = v->visual_id;
            s.depth = 32;
            s.colormap = xcb_generate_id(conn_);
            xcb_create_colormap(conn_, XCB_COLORMAP_ALLOC_NONE, s.colormap, screen_->root, visual);
        }
    }
    s.argb = argb;
    s.window = xcb_generate_id(conn_);
    uint32_t mask = XCB_CW_BACK_PIXEL | XCB_CW_BORDER_PIXEL | XCB_CW_OVERRIDE_REDIRECT
        | XCB_CW_EVENT_MASK | XCB_CW_COLORMAP;
    uint32_t events = 0;
    if (s.interactive) {
        events = XCB_EVENT_MASK_BUTTON_PRESS | XCB_EVENT_MASK_POINTER_MOTION
            | XCB_EVENT_MASK_LEAVE_WINDOW;
    }
    if (&s == &cand_) {
        events |= XCB_EVENT_MASK_BUTTON_RELEASE;
    }
    if (s.toast) {
        events |= XCB_EVENT_MASK_BUTTON_RELEASE | XCB_EVENT_MASK_ENTER_WINDOW;
    }
    uint32_t values[] = {
        0,
        0,
        1, // override-redirect：不归窗口管理器管，不抢焦点、不加边框
        events,
        s.colormap ? s.colormap : screen_->default_colormap,
    };
    xcb_create_window(conn_, s.depth, s.window, screen_->root, 0, 0, 1, 1, 0,
                      XCB_WINDOW_CLASS_INPUT_OUTPUT, visual, mask, values);
    std::string cls = std::string(s.instance) + '\0' + "WindInput" + '\0';
    xcb_change_property(conn_, XCB_PROP_MODE_REPLACE, s.window, XCB_ATOM_WM_CLASS,
                        XCB_ATOM_STRING, 8, uint32_t(cls.size()), cls.data());
    std::string name = std::string("WindInput ") + s.instance;
    xcb_change_property(conn_, XCB_PROP_MODE_REPLACE, s.window, XCB_ATOM_WM_NAME,
                        XCB_ATOM_STRING, 8, uint32_t(name.size()), name.data());
    xcb_atom_t type = internAtom(conn_, "_NET_WM_WINDOW_TYPE");
    xcb_atom_t kind = internAtom(conn_, s.interactive && !s.toast
                                            ? "_NET_WM_WINDOW_TYPE_POPUP_MENU"
                                            : "_NET_WM_WINDOW_TYPE_TOOLTIP");
    if (type && kind) {
        xcb_change_property(conn_, XCB_PROP_MODE_REPLACE, s.window, type, XCB_ATOM_ATOM, 32, 1,
                            &kind);
    }
    if (!s.interactive && shapeAvailable_) {
        xcb_shape_rectangles(conn_, XCB_SHAPE_SO_SET, XCB_SHAPE_SK_INPUT,
                             XCB_CLIP_ORDERING_UNSORTED, s.window, 0, 0, 0, nullptr);
    }
    s.gc = xcb_generate_id(conn_);
    xcb_create_gc(conn_, s.gc, s.window, 0, nullptr);
    WIND_DEBUG() << s.instance << " 已建："
                 << (s.argb ? "ARGB（有合成器）" : "根 visual + XShape（无合成器）");
    return true;
}

void X11CandidatePanel::destroyWindow(Surface& s)
{
    s.hideTimer.reset();
    if (!conn_) {
        return;
    }
    if (s.pixmap) {
        xcb_free_pixmap(conn_, s.pixmap);
        s.pixmap = 0;
    }
    if (s.gc) {
        xcb_free_gc(conn_, s.gc);
        s.gc = 0;
    }
    if (s.window) {
        xcb_destroy_window(conn_, s.window);
        s.window = 0;
    }
    if (s.colormap) {
        xcb_free_colormap(conn_, s.colormap);
        s.colormap = 0;
    }
    s.pixW = s.pixH = 0;
    s.winW = s.winH = 0;
    s.mapped = false;
    s.hovered = false;
    if (&s == &menus_[0]) {
        pointerGrabbed_ = false;
    }
}

void X11CandidatePanel::upload(Surface& s, const SharedFrame& f, uint32_t winW, uint32_t winH)
{
    if (!s.pixmap || s.winW != winW || s.winH != winH) {
        if (s.pixmap) {
            xcb_free_pixmap(conn_, s.pixmap);
        }
        s.pixmap = xcb_generate_id(conn_);
        xcb_create_pixmap(conn_, s.depth, s.pixmap, s.window, uint16_t(winW), uint16_t(winH));
        s.winW = winW;
        s.winH = winH;
    }
    s.pixW = f.width;
    s.pixH = f.height;
    const uint32_t rowBytes = f.width * 4;
    const uint8_t* src = f.bgra.data();
    std::vector<uint8_t> packed;
    if (f.stride != rowBytes) {
        packed.resize(size_t(rowBytes) * f.height);
        for (uint32_t y = 0; y < f.height; ++y) {
            std::memcpy(&packed[size_t(y) * rowBytes], src + size_t(y) * f.stride, rowBytes);
        }
        src = packed.data();
    }
    uint32_t maxBytes = xcb_get_maximum_request_length(conn_) * 4 - 64;
    auto putRect = [&](const uint8_t* data, uint32_t stride, uint32_t x0, uint32_t y0, uint32_t w,
                       uint32_t h) {
        uint32_t rb = w * 4;
        uint32_t rowsPerChunk = std::max<uint32_t>(1, maxBytes / rb);
        for (uint32_t y = 0; y < h; y += rowsPerChunk) {
            uint32_t rows = std::min(rowsPerChunk, h - y);
            xcb_put_image(conn_, XCB_IMAGE_FORMAT_Z_PIXMAP, s.pixmap, s.gc, uint16_t(w),
                          uint16_t(rows), int16_t(x0), int16_t(y0 + y), 0, s.depth, rows * rb,
                          data + size_t(y) * stride);
        }
    };
    putRect(src, rowBytes, 0, 0, f.width, f.height);
    if (winW > f.width || winH > f.height) {
        const size_t rightBytes = size_t(winW > f.width ? winW - f.width : 0) * winH * 4;
        const size_t bottomBytes = size_t(f.width) * (winH > f.height ? winH - f.height : 0) * 4;
        std::vector<uint8_t> zero(std::max(rightBytes, bottomBytes), 0);
        if (winW > f.width) {
            putRect(zero.data(), (winW - f.width) * 4, f.width, 0, winW - f.width, winH);
        }
        if (winH > f.height) {
            putRect(zero.data(), f.width * 4, 0, f.height, f.width, winH - f.height);
        }
    }
    xcb_change_window_attributes(conn_, s.window, XCB_CW_BACK_PIXMAP, &s.pixmap);
    xcb_clear_area(conn_, 0, s.window, 0, 0, uint16_t(winW), uint16_t(winH));
}

void X11CandidatePanel::applyShape(Surface& s, const SharedFrame& f, uint8_t kind)
{
    if (!shapeAvailable_) {
        return;
    }
    std::vector<xcb_rectangle_t> rects;
    for (uint32_t y = 0; y < f.height; ++y) {
        const uint8_t* row = f.bgra.data() + size_t(y) * f.stride;
        uint32_t x = 0;
        while (x < f.width) {
            while (x < f.width && row[x * 4 + 3] < 128) {
                ++x;
            }
            uint32_t start = x;
            while (x < f.width && row[x * 4 + 3] >= 128) {
                ++x;
            }
            if (x > start) {
                rects.push_back({int16_t(start), int16_t(y), uint16_t(x - start), 1});
            }
        }
    }
    xcb_shape_rectangles(conn_, XCB_SHAPE_SO_SET, kind, XCB_CLIP_ORDERING_YX_SORTED, s.window, 0,
                         0, uint32_t(rects.size()), rects.data());
}

Rect X11CandidatePanel::workArea() const
{
    return Rect{0, 0, screen_->width_in_pixels, screen_->height_in_pixels};
}

bool X11CandidatePanel::present(Surface& s, const SharedFrame& f, const Rect& r, bool raise)
{
    uint32_t winW = f.width;
    uint32_t winH = f.height;
    if (&s == &cand_ && s.argb && s.mapped) {
        if (f.width > s.winW) {
            winW = std::min<uint32_t>(f.width + 256, std::max<uint32_t>(f.width, screen_->width_in_pixels));
        } else {
            winW = s.winW;
        }
        winH = std::max(winH, s.winH);
    }
    uint32_t geo[] = {uint32_t(r.x), uint32_t(r.y), winW, winH, XCB_STACK_MODE_ABOVE};
    uint16_t mask = XCB_CONFIG_WINDOW_X | XCB_CONFIG_WINDOW_Y | XCB_CONFIG_WINDOW_WIDTH
        | XCB_CONFIG_WINDOW_HEIGHT;
    if (raise) {
        mask |= XCB_CONFIG_WINDOW_STACK_MODE;
    }
    xcb_configure_window(conn_, s.window, mask, geo);
    s.x = r.x;
    s.y = r.y;
    upload(s, f, winW, winH);
    if (!s.argb) {
        applyShape(s, f, XCB_SHAPE_SK_BOUNDING);
    } else if (s.toast) {
        applyShape(s, f, XCB_SHAPE_SK_INPUT);
    }
    if (&s == &cand_) {
        applyCandidateInput();
    }
    if (!s.mapped) {
        if (s.toast) {
            s.hovered = false;
            if (auto* p = xcb_query_pointer_reply(conn_, xcb_query_pointer(conn_, screen_->root),
                                                  nullptr)) {
                s.gate.rebase(p->root_x, p->root_y);
                std::free(p);
            }
        }
        xcb_map_window(conn_, s.window);
        s.mapped = true;
    }
    xcb_flush(conn_);
    WIND_DEBUG() << s.instance << " " << f.width << "x" << f.height << " @ (" << r.x << ","
                 << r.y << ")";
    return true;
}

void X11CandidatePanel::unmap(Surface& s)
{
    s.hideTimer.reset();
    unmapWindow(s);
}

void X11CandidatePanel::unmapWindow(Surface& s)
{
    if (conn_ && s.window && s.mapped) {
        xcb_unmap_window(conn_, s.window);
        xcb_flush(conn_);
    }
    s.mapped = false;
    s.hovered = false;
}

bool X11CandidatePanel::show(const SharedFrame& f, int32_t x, int32_t y, bool absolute,
                             std::optional<std::pair<int32_t, int32_t>> content)
{
    if (f.width == 0 || f.height == 0 || f.bgra.empty() || !ensureConnection()) {
        return false;
    }
    if (!ensureWindow(cand_, hasCompositor())) {
        return false;
    }
    if (bitsPerPixel(conn_, cand_.depth) != 32) {
        WIND_WARN() << "深度 " << int(cand_.depth) << " 的像素格式不是 32 bpp，候选窗不显示";
        return false;
    }
    if (content) {
        candContentX_ = content->first;
        candContentY_ = content->second;
    }
    Rect r = placeCandidate(x, y, int32_t(f.width), int32_t(f.height), workArea(), absolute,
                            candPin_, candContentX_, candContentY_);
    return present(cand_, f, r);
}

void X11CandidatePanel::moveCandidate(int32_t wx, int32_t wy)
{
    if (!conn_ || !cand_.window || !cand_.mapped) {
        return;
    }
    const Rect r = placePanel(wx, wy, int32_t(cand_.pixW), int32_t(cand_.pixH), workArea(), true);
    candPin_ = std::make_pair(r.x + candContentX_, r.y + candContentY_);
    if (r.x == cand_.x && r.y == cand_.y) {
        return;
    }
    const uint32_t xy[] = {uint32_t(r.x), uint32_t(r.y)};
    xcb_configure_window(conn_, cand_.window, XCB_CONFIG_WINDOW_X | XCB_CONFIG_WINDOW_Y, xy);
    xcb_flush(conn_);
    cand_.x = r.x;
    cand_.y = r.y;
}

void X11CandidatePanel::applyCandidateInput()
{
    if (!conn_ || !cand_.window || cand_.pixW == 0 || !shapeAvailable_) {
        return;
    }
    if (candInputWindow_ != cand_.window) {
        candInputWindow_ = cand_.window;
        candInputClip_.reset();
    }
    std::optional<Rect> clip;
    if (cand_.winW > cand_.pixW || cand_.winH > cand_.pixH) {
        // 窗口比内容大：透明边不收鼠标。
        clip = Rect{0, 0, int32_t(cand_.pixW), int32_t(cand_.pixH)};
    }
    if (clip == candInputClip_) {
        return;
    }
    if (clip) {
        xcb_rectangle_t r{int16_t(clip->x), int16_t(clip->y), uint16_t(clip->w), uint16_t(clip->h)};
        xcb_shape_rectangles(conn_, XCB_SHAPE_SO_SET, XCB_SHAPE_SK_INPUT,
                             XCB_CLIP_ORDERING_UNSORTED, cand_.window, 0, 0, 1, &r);
    } else {
        xcb_shape_mask(conn_, XCB_SHAPE_SO_SET, XCB_SHAPE_SK_INPUT, cand_.window, 0, 0, XCB_NONE);
    }
    candInputClip_ = clip;
    xcb_flush(conn_);
}

void X11CandidatePanel::endCandidateDrag(bool moved)
{
    if (!moved) {
        return;
    }
    setMoveCursor(cand_, false);
}

void X11CandidatePanel::cancelCandidateDrag()
{
    if (candDrag_.moving()) {
        setMoveCursor(cand_, false);
    }
    candDrag_.cancel();
}

void X11CandidatePanel::setMoveCursor(Surface& s, bool on)
{
    if (!conn_ || !s.window) {
        return;
    }
    if (on && !dragCursor_) {
        xcb_font_t font = xcb_generate_id(conn_);
        xcb_open_font(conn_, font, 6, "cursor");
        dragCursor_ = xcb_generate_id(conn_);
        xcb_create_glyph_cursor(conn_, dragCursor_, font, font, 52, 53, 0, 0, 0, 0xFFFF, 0xFFFF,
                                0xFFFF);
        xcb_close_font(conn_, font);
    }
    const uint32_t cursor = on ? dragCursor_ : uint32_t(XCB_NONE);
    xcb_change_window_attributes(conn_, s.window, XCB_CW_CURSOR, &cursor);
    xcb_flush(conn_);
}

void X11CandidatePanel::hide()
{
    cancelCandidateDrag();
    candPin_.reset();
    unmap(cand_);
    rects_.clear();
    hover_ = -1;
    click_.cancel();
}

bool X11CandidatePanel::showOverlay(uint32_t kind, const SharedFrame& f,
                                    const OverlayFramePayload& p)
{
    if (kind != OVERLAY_KIND_TOAST || f.width == 0 || f.height == 0 || f.bgra.empty()
        || !ensureConnection()) {
        return false;
    }
    if (!ensureWindow(toast_, hasCompositor())) {
        return false;
    }
    if (bitsPerPixel(conn_, toast_.depth) != 32) {
        return false;
    }
    OverlayFramePayload geo = p;
    geo.width = f.width;
    geo.height = f.height;
    Rect r = placeOverlay(geo, workArea(), 0, 0);
    toast_.geo = geo;
    present(toast_, f, r);
    armToastHide();
    return true;
}

void X11CandidatePanel::armToastHide()
{
    toast_.hideTimer.reset();
    if (toast_.geo.durationMs <= 0 || !toast_.mapped || toast_.hovered) {
        return;
    }
    toast_.hideTimer = loop_.addTimeEvent(
        CLOCK_MONOTONIC, fcitx::now(CLOCK_MONOTONIC) + uint64_t(toast_.geo.durationMs) * 1000, 0,
        [this](fcitx::EventSourceTime*, uint64_t) {
            if (!toast_.hovered) {
                unmapWindow(toast_);
            }
            return true;
        });
}

void X11CandidatePanel::refreshToastHold()
{
    if (!toast_.mapped) {
        return;
    }
    if (toast_.hovered) {
        toast_.hideTimer.reset();
    } else if (!toast_.hideTimer) {
        armToastHide();
    }
}

void X11CandidatePanel::hideOverlay(uint32_t kind)
{
    if (kind == OVERLAY_KIND_TOAST) {
        unmap(toast_);
    }
}

void X11CandidatePanel::hideAllOverlays()
{
    unmap(toast_);
}

void X11CandidatePanel::onReadable()
{
    while (conn_) {
        xcb_generic_event_t* ev = xcb_poll_for_event(conn_);
        if (!ev) {
            break;
        }
        handleEvent(ev);
        std::free(ev);
    }
    flushMenuMotion();
    if (conn_ && xcb_connection_has_error(conn_) && ioEvent_) {
        WIND_WARN() << "X 连接断开，下一帧重连";
        ioEvent_->setEnabled(false);
    }
}

void X11CandidatePanel::handleEvent(xcb_generic_event_t* ev)
{
    const uint8_t type = ev->response_type & 0x7F;
    if (menuOpen() && type != 0) {
        handleMenuEvent(ev);
        return;
    }
    switch (type) {
    case XCB_BUTTON_PRESS:
    case XCB_BUTTON_RELEASE:
    case XCB_MOTION_NOTIFY:
    case XCB_ENTER_NOTIFY:
    case XCB_LEAVE_NOTIFY:
        if (toast_.window
            && reinterpret_cast<xcb_motion_notify_event_t*>(ev)->event == toast_.window) {
            handleToastEvent(ev);
            return;
        }
        break;
    default:
        break;
    }
    switch (type) {
    case XCB_BUTTON_PRESS: {
        auto* e = reinterpret_cast<xcb_button_press_event_t*>(ev);
        if (e->event != cand_.window) {
            break;
        }
        if (e->detail == 1) {
            const int32_t hit = hitTest(rects_, e->event_x, e->event_y);
            click_.press(hit);
            if (hit == kNoHit) {
                candDrag_.press(e->root_x, e->root_y, cand_.x, cand_.y);
            } else {
                candDrag_.cancel();
            }
        } else if (e->detail == 3 && cb_.contextMenu) {
            cancelCandidateDrag();
            setHover(-1);
            cb_.contextMenu(contextMenuTarget(hitTest(rects_, e->event_x, e->event_y)),
                            e->root_x, e->root_y);
        } else if ((e->detail == 4 || e->detail == 5) && cb_.scroll) {
            cb_.scroll(e->detail == 4 ? 120 : -120);
        }
        break;
    }
    case XCB_BUTTON_RELEASE: {
        auto* e = reinterpret_cast<xcb_button_release_event_t*>(ev);
        if (e->event != cand_.window || e->detail != 1) {
            break;
        }
        if (candDrag_.release()) {
            endCandidateDrag(true);
            break;
        }
        const int32_t hit = hitTest(rects_, e->event_x, e->event_y);
        const int32_t idx = click_.release(hit);
        if (idx != kNoHit && cb_.select) {
            cb_.select(idx);
        }
        break;
    }
    case XCB_MOTION_NOTIFY: {
        auto* e = reinterpret_cast<xcb_motion_notify_event_t*>(ev);
        if (e->event != cand_.window) {
            break;
        }
        if (auto moved = candDrag_.releaseIfUp((e->state & XCB_KEY_BUT_MASK_BUTTON_1) != 0)) {
            endCandidateDrag(*moved);
        }
        const bool wasMoving = candDrag_.moving();
        if (auto to = candDrag_.move(e->root_x, e->root_y)) {
            if (!wasMoving) {
                setMoveCursor(cand_, true);
                setHover(-1);
            }
            moveCandidate(to->first, to->second);
            break;
        }
        int32_t idx = hitTest(rects_, e->event_x, e->event_y);
        setHover(idx >= 0 ? idx : -1);
        break;
    }
    case XCB_LEAVE_NOTIFY:
        if (reinterpret_cast<xcb_leave_notify_event_t*>(ev)->event == cand_.window) {
            setHover(-1);
        }
        break;
    case 0: {
        auto* e = reinterpret_cast<xcb_generic_error_t*>(ev);
        WIND_DEBUG() << "X 错误 code=" << int(e->error_code) << " major=" << int(e->major_code);
        break;
    }
    default:
        break;
    }
}

void X11CandidatePanel::setHover(int32_t index)
{
    if (index == hover_) {
        return;
    }
    hover_ = index;
    if (cb_.hover) {
        cb_.hover(index);
    }
}

void X11CandidatePanel::handleToastEvent(xcb_generic_event_t* ev)
{
    switch (ev->response_type & 0x7F) {
    case XCB_BUTTON_PRESS: {
        auto* e = reinterpret_cast<xcb_button_press_event_t*>(ev);
        if (overlayPressAction(OVERLAY_KIND_TOAST, e->detail) == OverlayPress::Close) {
            WIND_DEBUG() << toast_.instance << " 被点击，提前收起";
            unmap(toast_);
        }
        break;
    }
    case XCB_MOTION_NOTIFY: {
        auto* e = reinterpret_cast<xcb_motion_notify_event_t*>(ev);
        if (toast_.gate.accept(e->root_x, e->root_y) && !toast_.hovered) {
            toast_.hovered = true;
            refreshToastHold();
        }
        break;
    }
    case XCB_LEAVE_NOTIFY: {
        auto* e = reinterpret_cast<xcb_leave_notify_event_t*>(ev);
        if (e->mode != XCB_NOTIFY_MODE_NORMAL || e->detail == XCB_NOTIFY_DETAIL_INFERIOR) {
            break;
        }
        toast_.hovered = false;
        refreshToastHold();
        break;
    }
    default:
        break;
    }
}

void X11CandidatePanel::armTimer(std::unique_ptr<fcitx::EventSourceTime>& t, uint32_t ms,
                                 void (X11CandidatePanel::*fn)())
{
    const uint64_t due = fcitx::now(CLOCK_MONOTONIC) + uint64_t(ms) * 1000;
    if (t) {
        t->setTime(due);
        t->setOneShot();
        return;
    }
    t = loop_.addTimeEvent(CLOCK_MONOTONIC, due, 0,
                           [this, fn](fcitx::EventSourceTime*, uint64_t) {
                               (this->*fn)();
                               return true;
                           });
}

bool X11CandidatePanel::pointerOn(const Surface& s,
                                  const std::optional<std::pair<int32_t, int32_t>>& p) const
{
    return p && s.mapped && rectContains(rectOf(s), p->first, p->second);
}

void X11CandidatePanel::resyncAfterMenu()
{
    const auto p = pointerPosition();
    const bool onCand = pointerOn(cand_, p);
    const int32_t hit = onCand ? hitTest(rects_, p->first - cand_.x, p->second - cand_.y) : kNoHit;
    setHover(onCand && hit >= 0 ? hit : -1);
    toast_.hovered = pointerOn(toast_, p);
    if (p) {
        toast_.gate.rebase(p->first, p->second);
    }
    refreshToastHold();
}

// ── 自绘菜单 ──────────────────────────────────────────────────────────

bool X11CandidatePanel::menuOpen() const
{
    for (const Surface& m : menus_) {
        if (m.mapped) {
            return true;
        }
    }
    return false;
}

bool X11CandidatePanel::showMenuLevel(uint32_t level, const SharedFrame& f,
                                      const OverlayFramePayload& p)
{
    if (level >= kMenuLevels || f.width == 0 || f.height == 0 || f.bgra.empty()
        || !ensureConnection()) {
        return false;
    }
    Surface& s = menus_[level];
    const xcb_window_t before = s.window;
    if (!ensureWindow(s, hasCompositor()) || bitsPerPixel(conn_, s.depth) != 32) {
        return false;
    }
    const bool recreated = before != 0 && s.window != before;
    OverlayFramePayload geo = p;
    geo.width = f.width;
    geo.height = f.height;
    const bool first = !menuOpen();
    present(s, f, placeOverlay(geo, workArea(), 0, 0), !s.mapped);
    if (first) {
        if (!armed(menuDeadline_)) {
            armMenuDeadline();
        }
        cancelCandidateDrag();
        menuActive_ = true;
    }
    if (level == 0 && (first || recreated) && !pointerGrabbed_ && !armed(grabRetry_)) {
        grabAttempts_ = 0;
        grabPointer();
    }
    armMenuIdle();
    return true;
}

void X11CandidatePanel::hideMenuLevel(uint32_t level)
{
    if (level >= kMenuLevels) {
        return;
    }
    unmap(menus_[level]);
    if (!menuOpen()) {
        dropMenu();
    }
}

void X11CandidatePanel::closeMenu(const char* reason)
{
    if (!menuOpen()) {
        return;
    }
    WIND_DEBUG() << "本端收起菜单：" << (reason ? reason : "（不报服务端）");
    dropMenu();
    if (reason && cb_.menuDismissed) {
        cb_.menuDismissed(reason);
    }
}

void X11CandidatePanel::dropMenu()
{
    for (Surface& m : menus_) {
        unmap(m);
    }
    releasePointer();
    disarm(grabRetry_);
    disarm(menuIdle_);
    disarm(menuDeadline_);
    pendingMotion_.reset();
    if (menuActive_) {
        menuActive_ = false;
        resyncAfterMenu();
    }
}

void X11CandidatePanel::noteMenuActivity()
{
    if (menuOpen()) {
        armMenuIdle();
    }
}

void X11CandidatePanel::armMenuIdle()
{
    const uint64_t due = fcitx::now(CLOCK_MONOTONIC) + uint64_t(menuIdleMs_) * 1000;
    if (menuIdle_) {
        menuIdle_->setTime(due);
        menuIdle_->setOneShot();
        return;
    }
    menuIdle_ = loop_.addTimeEvent(CLOCK_MONOTONIC, due, 0,
                                   [this](fcitx::EventSourceTime*, uint64_t) {
                                       if (menuOpen()) {
                                           WIND_INFO() << "菜单空闲 " << menuIdleMs_
                                                       << "ms 无操作，本端收起";
                                           dropMenu();
                                           if (cb_.menuDismissed) {
                                               cb_.menuDismissed("idle");
                                           }
                                       }
                                       return true;
                                   });
}

void X11CandidatePanel::armMenuDeadline()
{
    armTimer(menuDeadline_, menuMaxGrabMs_, &X11CandidatePanel::onMenuDeadline);
}

void X11CandidatePanel::onMenuDeadline()
{
    if (menuOpen()) {
        WIND_WARN() << "菜单已开 " << menuMaxGrabMs_ << "ms（抓指针上限），本端收起";
        closeMenu("max_grab");
    }
}

void X11CandidatePanel::grabPointer()
{
    if (pointerGrabbed_ || !conn_ || !menus_[0].window || !menus_[0].mapped) {
        return;
    }
    const uint16_t mask = XCB_EVENT_MASK_BUTTON_PRESS | XCB_EVENT_MASK_BUTTON_RELEASE
        | XCB_EVENT_MASK_POINTER_MOTION;
    auto cookie = xcb_grab_pointer(conn_, 1, menus_[0].window, mask, XCB_GRAB_MODE_ASYNC,
                                   XCB_GRAB_MODE_ASYNC, XCB_NONE, XCB_NONE, XCB_CURRENT_TIME);
    xcb_grab_pointer_reply_t* r = xcb_grab_pointer_reply(conn_, cookie, nullptr);
    const uint8_t status = r ? r->status : uint8_t(0xFF);
    std::free(r);
    if (status == XCB_GRAB_STATUS_SUCCESS) {
        pointerGrabbed_ = true;
        return;
    }
    if (++grabAttempts_ > 20) {
        WIND_WARN() << "抓不住指针（status=" << int(status) << "），菜单外的点击将无法收起菜单";
        return;
    }
    const uint64_t due = fcitx::now(CLOCK_MONOTONIC) + 50 * 1000;
    if (grabRetry_) {
        grabRetry_->setTime(due);
        grabRetry_->setOneShot();
        return;
    }
    grabRetry_ = loop_.addTimeEvent(CLOCK_MONOTONIC, due, 0,
                                    [this](fcitx::EventSourceTime*, uint64_t) {
                                        grabPointer();
                                        return true;
                                    });
}

void X11CandidatePanel::releasePointer()
{
    if (pointerGrabbed_ && conn_) {
        xcb_ungrab_pointer(conn_, XCB_CURRENT_TIME);
        xcb_flush(conn_);
    }
    pointerGrabbed_ = false;
}

void X11CandidatePanel::handleMenuEvent(xcb_generic_event_t* ev)
{
    switch (ev->response_type & 0x7F) {
    case XCB_MOTION_NOTIFY: {
        auto* e = reinterpret_cast<xcb_motion_notify_event_t*>(ev);
        pendingMotion_ = std::make_pair(int32_t(e->root_x), int32_t(e->root_y));
        break;
    }
    case XCB_BUTTON_PRESS: {
        auto* e = reinterpret_cast<xcb_button_press_event_t*>(ev);
        if (e->detail < 1 || e->detail > 3) {
            break;
        }
        flushMenuMotion();
        if (!menuOpen()) {
            break;
        }
        armMenuIdle();
        if (cb_.menuPointer) {
            cb_.menuPointer(MENU_POINTER_PRESS, e->detail, e->root_x, e->root_y);
        }
        break;
    }
    default:
        break;
    }
}

void X11CandidatePanel::flushMenuMotion()
{
    if (!pendingMotion_) {
        return;
    }
    auto [x, y] = *pendingMotion_;
    pendingMotion_.reset();
    if (!menuOpen()) {
        return;
    }
    if (cb_.menuPointer) {
        cb_.menuPointer(MENU_POINTER_MOTION, 0, x, y);
    }
}

namespace {

double parseXftDpi(const std::string& rm)
{
    size_t pos = 0;
    while (pos < rm.size()) {
        size_t end = rm.find('\n', pos);
        if (end == std::string::npos) {
            end = rm.size();
        }
        const std::string line = rm.substr(pos, end - pos);
        pos = end + 1;
        if (line.compare(0, 8, "Xft.dpi:") == 0) {
            return std::atof(line.c_str() + 8);
        }
    }
    return 0.0;
}

double clampScale(double s)
{
    s = std::round(s * 100.0) / 100.0;
    return s < 1.0 ? 1.0 : (s > 4.0 ? 4.0 : s);
}

} // namespace

double X11CandidatePanel::hostScale(double textScaling)
{
    if (!conn_) {
        ensureConnection();
    }
    if (connectionUsable() && screen_) {
        xcb_get_property_cookie_t ck = xcb_get_property(
            conn_, 0, screen_->root, XCB_ATOM_RESOURCE_MANAGER, XCB_ATOM_STRING, 0, 65536);
        if (xcb_get_property_reply_t* r = xcb_get_property_reply(conn_, ck, nullptr)) {
            const int len = xcb_get_property_value_length(r);
            const double dpi =
                len > 0 ? parseXftDpi(std::string(static_cast<const char*>(xcb_get_property_value(r)),
                                                  size_t(len)))
                        : 0.0;
            std::free(r);
            if (dpi > 0.0) {
                return xftDpiToX11Scale(dpi, textScaling);
            }
        }
    }
    if (const char* gdk = std::getenv("GDK_SCALE"); gdk && *gdk) {
        if (double v = std::atof(gdk); v > 0.0) {
            return clampScale(v);
        }
    }
    return 1.0;
}

double X11CandidatePanel::textScaling()
{
    if (!conn_) {
        ensureConnection();
    }
    if (!connectionUsable()) {
        return 1.0;
    }
    const xcb_atom_t sel = internAtom(conn_, "_XSETTINGS_S" + std::to_string(screenNum_));
    const xcb_atom_t prop = internAtom(conn_, "_XSETTINGS_SETTINGS");
    if (sel == XCB_ATOM_NONE || prop == XCB_ATOM_NONE) {
        return 1.0;
    }
    auto owner = xcb_get_selection_owner_reply(conn_, xcb_get_selection_owner(conn_, sel), nullptr);
    const xcb_window_t win = owner ? owner->owner : XCB_NONE;
    std::free(owner);
    if (win == XCB_NONE) {
        return 1.0;
    }
    xcb_get_property_cookie_t ck =
        xcb_get_property(conn_, 0, win, prop, XCB_GET_PROPERTY_TYPE_ANY, 0, 65536);
    xcb_get_property_reply_t* r = xcb_get_property_reply(conn_, ck, nullptr);
    if (!r) {
        return 1.0;
    }
    const int len = r->format == 8 ? xcb_get_property_value_length(r) : 0;
    const double ts = xsettingsTextScaling(static_cast<const uint8_t*>(xcb_get_property_value(r)),
                                           size_t(len > 0 ? len : 0));
    std::free(r);
    return ts;
}

bool X11CandidatePanel::connectionUsable() const
{
    return conn_ && screen_ && !xcb_connection_has_error(conn_);
}

std::optional<Rect> X11CandidatePanel::screenWorkArea()
{
    if (!connectionUsable()) {
        return std::nullopt;
    }
    return workArea();
}

std::optional<std::pair<int32_t, int32_t>> X11CandidatePanel::pointerPosition()
{
    if (!connectionUsable()) {
        return std::nullopt;
    }
    auto* r = xcb_query_pointer_reply(conn_, xcb_query_pointer(conn_, screen_->root), nullptr);
    if (!r) {
        return std::nullopt;
    }
    std::pair<int32_t, int32_t> p{r->root_x, r->root_y};
    std::free(r);
    return p;
}

std::optional<Rect> X11CandidatePanel::netWorkArea()
{
    if (!connectionUsable() || !atomWorkArea_) {
        return std::nullopt;
    }
    uint32_t desktop = 0;
    if (atomCurrentDesktop_) {
        auto ck = xcb_get_property(conn_, 0, screen_->root, atomCurrentDesktop_,
                                   XCB_ATOM_CARDINAL, 0, 1);
        if (auto* r = xcb_get_property_reply(conn_, ck, nullptr)) {
            if (r->format == 32 && xcb_get_property_value_length(r) >= 4) {
                desktop = *static_cast<const uint32_t*>(xcb_get_property_value(r));
            }
            std::free(r);
        }
    }
    auto ck = xcb_get_property(conn_, 0, screen_->root, atomWorkArea_, XCB_ATOM_CARDINAL, 0, 4096);
    auto* r = xcb_get_property_reply(conn_, ck, nullptr);
    if (!r) {
        return std::nullopt;
    }
    std::optional<Rect> out;
    const uint32_t n = r->format == 32 ? uint32_t(xcb_get_property_value_length(r)) / 4 : 0;
    if (n >= 4) {
        const uint32_t* v = static_cast<const uint32_t*>(xcb_get_property_value(r));
        const uint32_t base = (desktop + 1) * 4 <= n ? desktop * 4 : 0;
        out = Rect{int32_t(v[base]), int32_t(v[base + 1]), int32_t(v[base + 2]),
                   int32_t(v[base + 3])};
    }
    std::free(r);
    return out;
}

std::vector<X11CandidatePanel::OutputInfo> X11CandidatePanel::queryOutputs()
{
    std::vector<OutputInfo> out;
    if (!randrAvailable_ || !connectionUsable()) {
        return out;
    }
    auto* res = xcb_randr_get_screen_resources_current_reply(
        conn_, xcb_randr_get_screen_resources_current(conn_, screen_->root), nullptr);
    if (!res) {
        return out;
    }
    xcb_randr_output_t primary = XCB_NONE;
    if (auto* pr = xcb_randr_get_output_primary_reply(
            conn_, xcb_randr_get_output_primary(conn_, screen_->root), nullptr)) {
        primary = pr->output;
        std::free(pr);
    }
    const std::optional<Rect> net = netWorkArea();
    const xcb_randr_output_t* outs = xcb_randr_get_screen_resources_current_outputs(res);
    const int n = xcb_randr_get_screen_resources_current_outputs_length(res);
    for (int i = 0; i < n; ++i) {
        auto* info = xcb_randr_get_output_info_reply(
            conn_, xcb_randr_get_output_info(conn_, outs[i], res->config_timestamp), nullptr);
        if (!info) {
            continue;
        }
        if (info->crtc != XCB_NONE) {
            auto* crtc = xcb_randr_get_crtc_info_reply(
                conn_, xcb_randr_get_crtc_info(conn_, info->crtc, res->config_timestamp), nullptr);
            if (crtc && crtc->width > 0 && crtc->height > 0) {
                OutputInfo o;
                o.name.assign(reinterpret_cast<const char*>(xcb_randr_get_output_info_name(info)),
                              size_t(xcb_randr_get_output_info_name_length(info)));
                o.rect = Rect{crtc->x, crtc->y, crtc->width, crtc->height};
                o.work = outputWorkArea(o.rect, net);
                if (outs[i] == primary) {
                    out.insert(out.begin(), std::move(o));
                } else {
                    out.push_back(std::move(o));
                }
            }
            std::free(crtc);
        }
        std::free(info);
    }
    std::free(res);
    return out;
}

std::optional<HostOutput> X11CandidatePanel::outputAt(int32_t x, int32_t y)
{
    for (const OutputInfo& o : queryOutputs()) {
        if (rectContains(o.rect, x, y)) {
            return HostOutput{o.name, o.work};
        }
    }
    return std::nullopt;
}

} // namespace windlinux
