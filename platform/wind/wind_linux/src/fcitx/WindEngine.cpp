#include "WindEngine.h"

#include "ExtProtocol.h"
#include "GnomeCaret.h"
#include "GnomeCaretGeom.h"
#include "Menu.h"
#include "Protocol.h"
#include "ServiceLauncher.h"
#include "Utf.h"
#include "X11Panel.h"
#ifdef WIND_HAVE_WAYLAND
#include "WaylandPanel.h"
#endif

#include <fcitx-utils/capabilityflags.h>
#include <fcitx-utils/log.h>
#include <fcitx-utils/misc.h>
#include <fcitx-utils/utf8.h>
#include <fcitx/globalconfig.h>
#include <fcitx/inputpanel.h>
#include <fcitx/statusarea.h>
#include <fcitx/text.h>
#include <fcitx/userinterface.h>
#include <fcitx/userinterfacemanager.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <tuple>

FCITX_DEFINE_LOG_CATEGORY(windinput_log, "windinput");
#define WIND_DEBUG() FCITX_LOGC(windinput_log, Debug)
#define WIND_INFO() FCITX_LOGC(windinput_log, Info)
#define WIND_WARN() FCITX_LOGC(windinput_log, Warn)

namespace windlinux {

namespace {

std::string hex(uint32_t v)
{
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%04X", v);
    return buf;
}

uint64_t nowMs()
{
    using namespace std::chrono;
    return uint64_t(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

#ifdef WIND_HAVE_WAYLAND
/// Fcitx5 `InputContext::display()`：`wayland:<socket>` 与 `x11:<name>`（如 `x11::0`）。
bool icOnWaylandDisplay(const fcitx::InputContext* ic)
{
    const std::string d = ic->display();
    return d.size() >= 8 && d.compare(0, 8, "wayland:") == 0;
}

/// GNOME Wayland、且 Wayland 面板不接管该 IC：dbus / ibus / fcitx4 的候选仍走 X11 面板。
bool isGnomeX11PanelFrontend(const fcitx::InputContext* ic, const WaylandCandidatePanel* wl)
{
    if (!wl || !ic || wl->handles(ic)) {
        return false;
    }
    if (!icOnWaylandDisplay(ic)) {
        return false;
    }
    if (!xdgCurrentDesktopIsGnome(std::getenv("XDG_CURRENT_DESKTOP"))) {
        return false;
    }
    return isX11PanelFallbackFrontend(ic->frontend());
}

double gnomeX11CoordScale(X11CandidatePanel& panel)
{
    return panel.hostScale(panel.textScaling());
}

bool needsWindowRelCaretFix(const fcitx::InputContext* ic, const WaylandCandidatePanel* wl)
{
    return isGnomeX11PanelFrontend(ic, wl)
        && ic->capabilityFlags().test(fcitx::CapabilityFlag::RelativeRect);
}

struct ResolvedCaret {
    int x = 0;
    int y = 0;
    int h = 0;
    bool fromExtension = false;
};

struct SentCaret {
    static constexpr uint64_t kReuseMaxMs = 1000;
    bool valid = false;
    uint64_t atMs = 0;
    const fcitx::InputContext* ic = nullptr;
    int left = 0;
    int top = 0;
    int width = 0;
    int height = 0;
    double sf = 0;
    double buf = 0;
    double out = 0;
    int x = 0;
    int y = 0;
    int h = 0;
};

SentCaret g_sentCaret;

bool sentMatches(const fcitx::InputContext* ic, double buf, double out)
{
    const fcitx::Rect& r = ic->cursorRect();
    const uint64_t age = nowMs() - g_sentCaret.atMs;
    return g_sentCaret.valid && age < SentCaret::kReuseMaxMs && g_sentCaret.ic == ic
        && g_sentCaret.left == r.left() && g_sentCaret.top == r.top()
        && g_sentCaret.width == r.width() && g_sentCaret.height == r.height()
        && g_sentCaret.sf == ic->scaleFactor() && g_sentCaret.buf == buf && g_sentCaret.out == out;
}

void rememberSent(const fcitx::InputContext* ic, double buf, double out, const ResolvedCaret& got)
{
    const fcitx::Rect& r = ic->cursorRect();
    g_sentCaret = SentCaret{true,
                            nowMs(),
                            ic,
                            r.left(),
                            r.top(),
                            r.width(),
                            r.height(),
                            ic->scaleFactor(),
                            buf,
                            out,
                            got.x,
                            got.y,
                            got.h};
}

ResolvedCaret resolveWindowRelCaret(const fcitx::InputContext* ic, double x11BufScale,
                                    double outputScale)
{
    if (sentMatches(ic, x11BufScale, outputScale)) {
        return {g_sentCaret.x, g_sentCaret.y, g_sentCaret.h, true};
    }
    const fcitx::Rect& r = ic->cursorRect();
    const int rw = r.width() > 0 ? r.width() : 0;
    const int rh = r.height() > 0 ? r.height() : 16;
    const double sf = ic->scaleFactor() > 0.01 ? ic->scaleFactor() : 1.0;
    const double buf = x11BufScale > 0.0 ? x11BufScale : 1.0;
    const double spotScale = spotScaleForGnomeExt(sf, buf, outputScale, ic->frontend());
#ifdef WIND_HAVE_GNOME_CARET
    if (auto spot = translateRelativeSpot(r.left(), r.top(), rw, rh, spotScale)) {
        const double toX11 = stageToX11Mul(spot->shellScale, buf);
        const int h = spot->h > 0 ? spot->h : rh;
        ResolvedCaret got{int(std::lround(spot->x * toX11)), int(std::lround(spot->y * toX11)),
                          int(std::lround(h * toX11)), true};
        WIND_DEBUG() << "window-rel fe=" << ic->frontend() << " (" << r.left() << "," << r.top()
                     << ") sf=" << sf << " spot=" << spotScale << " → (" << got.x << "," << got.y
                     << ")";
        rememberSent(ic, x11BufScale, outputScale, got);
        return got;
    }
#endif
    (void)rw;
    (void)rh;
    (void)spotScale;
    g_sentCaret.valid = false;
    const CaretPx fb =
        windowRelCaretToX11(r.left(), r.top(), r.height(), ic->scaleFactor(), x11BufScale);
    return {fb.x, fb.y, fb.h, false};
}

std::tuple<int, int, int> resolveAbsoluteWaylandCaret(const fcitx::InputContext* ic,
                                                      double x11BufScale)
{
    const fcitx::Rect& r = ic->cursorRect();
    const double sf = ic->scaleFactor() > 0.01 ? ic->scaleFactor() : 1.0;
    const CaretPx out =
        absoluteCaretToX11(r.left(), r.top(), r.height(), ic->scaleFactor(), x11BufScale);
    WIND_DEBUG() << "window-abs fe=" << ic->frontend() << " (" << r.left() << "," << r.top()
                 << ") sf=" << sf << " → (" << out.x << "," << out.y << ")";
    return {out.x, out.y, out.h};
}
#endif

/// InputContext → TextSink 适配器（对位 Swift `IMKClientAdapter`）。每次响应现造，短命。
class ICSink final : public TextSink {
public:
    explicit ICSink(fcitx::InputContext* ic) : ic_(ic) {}

    void commitText(const std::string& utf8) override
    {
        if (!utf8.empty()) {
            ic_->commitString(utf8);
        }
    }

    void setPreedit(const std::string& composition, size_t caretBytes) override
    {
        fcitx::Text text;
        // 占位组合（单个空格）不进应用：Fcitx5 直接给 cursorRect，不靠它取坐标（见 HostUi.h）。
        const std::string utf8 = clientPreeditText(composition);
        if (!utf8.empty()) {
            // DontCommit：失焦时编码不应被当成正文上屏。
            text.append(utf8, {fcitx::TextFormatFlag::Underline, fcitx::TextFormatFlag::DontCommit});
            text.setCursor(int(caretBytes));
        }
        // 宿主支持内嵌预编辑就摆在光标处；不支持的由服务端把编码画进候选窗。
        if (ic_->capabilityFlags().test(fcitx::CapabilityFlag::Preedit)) {
            ic_->inputPanel().setClientPreedit(text);
            ic_->updatePreedit();
        }
    }

private:
    fcitx::InputContext* ic_;
};

bool isSwitchEvent(const fcitx::InputContextEvent& event)
{
    return event.type() == fcitx::EventType::InputContextSwitchInputMethod;
}

} // namespace

WindEngine::WindEngine(fcitx::Instance* instance) : instance_(instance)
{
    dispatcher_.attach(&instance_->eventLoop());

    // 候选窗交互：鼠标事件在主线程（X 连接的 fd 挂在 Fcitx5 事件循环上），直接复用请求连接。
    X11CandidatePanel::Callbacks cb;
    cb.select = [this](int32_t i) { sendAndDrain(encodeCandidateSelectFrame(i)); };
    cb.hover = [this](int32_t i) { sendAndDrain(encodeCandidateHoverFrame(i)); };
    cb.scroll = [this](int32_t d) { sendAndDrain(encodeCandidateScrollFrame(d)); };
    cb.contextMenu = [this](int32_t target, int32_t x, int32_t y) { requestMenu(target, x, y); };
    cb.menuPointer = [this](uint32_t e, uint32_t b, int32_t x, int32_t y) {
        if (!sendAndDrain(encodeMenuPointerFrame(e, b, x, y))) {
            WIND_WARN() << "菜单指针事件报不上去，本端收起菜单、放开指针";
            panel_->closeMenu(nullptr);
        }
    };
    cb.menuDismissed = [this](const std::string& reason) {
        sendAndDrain(encodeMenuDismissFrame(reason));
    };
    panel_ = std::make_unique<X11CandidatePanel>(instance_->eventLoop(), std::move(cb));

#ifdef WIND_HAVE_WAYLAND
    wlPanel_ = std::make_unique<WaylandCandidatePanel>(instance_);
    {
        WaylandCandidatePanel::Callbacks wcb;
        wcb.select = [this](int32_t i) { sendAndDrain(encodeCandidateSelectFrame(i)); };
        wcb.hover = [this](int32_t i) { sendAndDrain(encodeCandidateHoverFrame(i)); };
        wcb.scroll = [this](int32_t d) { sendAndDrain(encodeCandidateScrollFrame(d)); };
        wcb.contextMenu = [this](int32_t target, int32_t x, int32_t y) {
            requestMenu(target, x, y);
        };
        wcb.screenMenu = [this](int32_t target, int32_t x, int32_t y, Rect wa) {
            WIND_DEBUG() << "请求打开屏幕菜单 target=" << target << " @(" << x << "," << y << ")";
            if (!sendAndDrain(encodeMenuOpenFrame(target, x, y, wa.x, wa.y, wa.x + wa.w, wa.y + wa.h))) {
                wlPanel_->closeMenu();
            }
        };
        wcb.menuDismissed = [this](const std::string& reason) {
            sendAndDrain(encodeMenuDismissFrame(reason));
        };
        wcb.menuPointer = [this](uint32_t ev, uint32_t b, int32_t x, int32_t y) {
            if (!sendAndDrain(encodeMenuPointerFrame(ev, b, x, y))) {
                WIND_WARN() << "菜单指针事件报不上去，本端收起菜单";
                wlPanel_->closeMenu();
            }
        };
        wlPanel_->setCallbacks(std::move(wcb));
    }
    wlPanel_->setOnLayerShell([this]() {
        if (fcitx::InputContext* ic = focusedIC()) {
            sendHostDisplay(ic);
        }
    });
    wlPanel_->setOnWorkChanged([this]() {
        if (fcitx::InputContext* ic = focusedIC()) {
            sendHostDisplay(ic);
        }
    });
    wlPanel_->setOnScaleChanged([this]() {
        if (fcitx::InputContext* ic = focusedIC(); ic && wlPanel_->handles(ic)) {
            sendHostDisplay(ic);
        }
    });
#endif

    menuAction_.setShortText("虎码输入法菜单");
    menuAction_.setIcon("application-menu");
    menuAction_.connect<fcitx::SimpleAction::Activated>(
        [this](fcitx::InputContext*) { openMainMenuAtPointer(); });
    instance_->userInterfaceManager().registerAction("tigerime-menu", &menuAction_);

    // Fcitx5 出厂 AltTriggerKeys=Shift_L：在 PreInputMethod 阶段把 Shift 单击接过来（见 claimShiftTap）。
    shiftClaim_ = instance_->watchEvent(
        fcitx::EventType::InputContextKeyEvent, fcitx::EventWatcherPhase::PreInputMethod,
        [this](fcitx::Event& e) { claimShiftTap(static_cast<fcitx::KeyEvent&>(e)); });
    capabilityWatch_ = instance_->watchEvent(
        fcitx::EventType::InputContextCapabilityChanged, fcitx::EventWatcherPhase::Default,
        [this](fcitx::Event& e) {
            auto& ce = static_cast<fcitx::CapabilityChangedEvent&>(e);
            if (ce.inputContext() == focusedIC()
                && ce.oldFlags().test(fcitx::CapabilityFlag::Preedit)
                    != ce.newFlags().test(fcitx::CapabilityFlag::Preedit)) {
                sendHostDisplay(ce.inputContext());
            }
        });

    push_ = std::make_unique<PushClient>(
        pushSocketPath(),
        [this](Frame f) {
            dispatcher_.schedule([this, f = std::move(f)]() mutable { onPushFrame(std::move(f)); });
        },
        [this](bool connected) {
            if (!connected) {
                dispatcher_.schedule([this]() {
                    if (panel_) {
                        panel_->closeMenu(nullptr);
                    }
                });
            }
        });
    push_->start();
    ensureConnected();
    WIND_INFO() << "Tiger Mixed IME 引擎已加载，服务端点 " << requestSocketPath();
}

void WindEngine::claimShiftTap(fcitx::KeyEvent& event)
{
    const fcitx::KeySym sym = event.origKey().sym();
    if (sym != FcitxKey_Shift_L && sym != FcitxKey_Shift_R) {
        return;
    }
    fcitx::InputContext* ic = event.inputContext();
    const fcitx::InputMethodEntry* entry = instance_->inputMethodEntry(ic);
    if (!entry || instance_->inputMethodEngine(ic) != static_cast<fcitx::InputMethodEngine*>(this)) {
        return;
    }
    if (!fcitx::Key(sym).checkKeyList(instance_->globalConfig().altTriggerKeys())) {
        return;
    }
    keyEvent(*entry, event);
    event.filter();
}

WindEngine::~WindEngine()
{
    // 顺序要紧：先停推送线程（之后不再有 schedule），再拆 dispatcher。
    push_.reset();
#ifdef WIND_HAVE_WAYLAND
    wlPanel_.reset();
#endif
    panel_.reset();
    dispatcher_.detach();
}

// ── 连接 ──────────────────────────────────────────────────────────────

bool WindEngine::ensureConnected()
{
    if (bridge_.isConnected()) {
        return true;
    }
    return reconnect();
}

bool WindEngine::reconnect()
{
    if (bridge_.connect(requestSocketPath())) {
        WIND_INFO() << "已连上服务";
        noteStall();
        if (stallPending_) {
            stallPending_ = false;
            resyncAfterStall();
        }
        if (focusUnreported_) {
            if (fcitx::InputContext* ic = focusedIC()) {
                reportFocus(ic);
            }
            focusUnreported_ = false;
        }
        return true;
    }
    switch (bridge_.lastFailure()) {
    case BridgeClient::Failure::Suspended:
        return false;
    case BridgeClient::Failure::ConnectTimeout:
        WIND_WARN() << "服务无响应（连接排队超时），按键暂时透传";
        noteStall();
        return false;
    case BridgeClient::Failure::Untrusted:
        if (!untrustedWarned_) {
            WIND_WARN() << bridge_.lastError();
            untrustedWarned_ = true;
        }
        return false;
    default:
        break;
    }
    WIND_DEBUG() << "连不上服务: " << bridge_.lastError();
    if (launcher_.maybeLaunch()) {
        WIND_INFO() << "服务未运行，已尝试拉起 " << servicePath();
    }
    return false;
}

bool WindEngine::requestWithRetry(const Bytes& frame, Frame& resp)
{
    if (windlinux::requestWithRetry(bridge_, frame, resp, [this] { return reconnect(); })) {
        return true;
    }
    if (bridge_.lastFailure() != BridgeClient::Failure::Suspended) {
        WIND_WARN() << "服务 I/O 失败（" << bridge_.lastError() << "），本键透传";
    }
    noteStall();
    return false;
}

bool WindEngine::sendAndDrain(const Bytes& frame)
{
    Frame ignored;
    if (!ensureConnected() || !bridge_.request(frame, ignored)) {
        WIND_DEBUG() << "发送失败: " << bridge_.lastError();
        noteStall();
        return false;
    }
    return true;
}

void WindEngine::sendAsync(const Bytes& frame)
{
    if (!ensureConnected() || !bridge_.send(frame)) {
        WIND_DEBUG() << "异步发送失败: " << bridge_.lastError();
        noteStall();
    }
}

void WindEngine::noteStall()
{
    if (!bridge_.takeStallFlag() || stallPending_) {
        return;
    }
    WIND_WARN() << "服务无响应：本端收起组字与候选窗，恢复前按键透传";
    stallPending_ = true;
    if (fcitx::InputContext* ic = focusedIC(); ic && router_.hasComposition()) {
        ICSink sink(ic);
        router_.applyClearComposition(&sink);
    } else {
        router_.reset();
    }
    panel_->closeMenu(nullptr);
    hideCandidate();
    panel_->hideAllOverlays();
    hideAllWayland();
}

void WindEngine::resyncAfterStall()
{
    WIND_INFO() << "服务恢复响应，对齐组字与焦点状态";
    sendAsync(encodeEmptyFrame(CMD_COMPOSITION_TERMINATED, true));
    if (fcitx::InputContext* ic = focusedIC()) {
        sendFocusGained(ic);
    }
}

// ── 焦点 ──────────────────────────────────────────────────────────────

uint64_t WindEngine::clientToken(fcitx::InputContext* ic) const
{
    uint32_t host = stableHash(ic->program());
    const auto& uuid = ic->uuid();
    std::string uuidBytes(uuid.begin(), uuid.end());
    uint32_t low = stableHash(uuidBytes);
    return (uint64_t(host) << 32) | low;
}

uint64_t WindEngine::inputScopeMask(fcitx::InputContext* ic) const
{
    return ic->capabilityFlags().testAny(fcitx::CapabilityFlag::PasswordOrSensitive)
        ? INPUT_SCOPE_PASSWORD_BIT
        : 0;
}

void WindEngine::sendHostDisplay(fcitx::InputContext* ic)
{
    if (!ensureConnected()) {
        return;
    }
    bool caretFree = false;
    double scale = panel_->hostScale();
#ifdef WIND_HAVE_WAYLAND
    if (wlPanel_ && wlPanel_->handles(ic)) {
        caretFree = true;
        scale = wlPanel_->scale();
    }
    if (wlPanel_) {
        wlPanel_->setReportedScale(scale);
    }
#endif
    const bool inlinePreedit = ic->capabilityFlags().test(fcitx::CapabilityFlag::Preedit);
    sendAndDrain(encodeHostDisplayFrame(caretFree, true, inlinePreedit, scale, hostOutput(ic)));
}

HostOutput WindEngine::hostOutput(fcitx::InputContext* ic)
{
    HostOutput out;
#ifdef WIND_HAVE_WAYLAND
    if (wlPanel_) {
        if (std::optional<HostOutput> o = wlPanel_->hostOutput()) {
            return *o;
        }
    }
    if (wlPanel_ && wlPanel_->handles(ic)) {
        return out;
    }
#endif
    std::optional<std::pair<int32_t, int32_t>> at;
    const fcitx::Rect& caret = ic->cursorRect();
    if (caret.left() != 0 || caret.top() != 0 || caret.width() != 0 || caret.height() != 0) {
#ifdef WIND_HAVE_WAYLAND
        const double outScale = wlPanel_ ? wlPanel_->scale() : panel_->hostScale();
        if (needsWindowRelCaretFix(ic, wlPanel_.get())) {
            const ResolvedCaret got = resolveWindowRelCaret(ic, gnomeX11CoordScale(*panel_), outScale);
            at = std::make_pair(got.x, got.y);
        } else if (isGnomeX11PanelFrontend(ic, wlPanel_.get())) {
            auto [x, y, h] = resolveAbsoluteWaylandCaret(ic, gnomeX11CoordScale(*panel_));
            (void)h;
            at = std::make_pair(x, y);
        } else
#endif
        {
            at = std::make_pair(caret.left(), caret.top());
        }
    } else {
        at = panel_->pointerPosition();
    }
    if (at) {
        if (std::optional<HostOutput> o = panel_->outputAt(at->first, at->second)) {
            return *o;
        }
    }
    out.work = panel_->screenWorkArea();
    return out;
}

void WindEngine::sendFocusGained(fcitx::InputContext* ic)
{
    uint64_t mask = inputScopeMask(ic);
    lastReportedSecure_ = mask != 0;
    sendHostDisplay(ic);
    Frame resp;
    if (ensureConnected()
        && bridge_.request(encodeFocusGainedFrame(clientToken(ic), mask, ic->program(), std::string()),
                           resp)) {
        noteMode(resp);
    } else {
        WIND_DEBUG() << "发送失败: " << bridge_.lastError();
        noteStall();
    }
}

void WindEngine::sendCaretUpdate(fcitx::InputContext* ic)
{
    const fcitx::Rect& r = ic->cursorRect();
    if (r.height() <= 0 && r.width() <= 0 && r.left() == 0 && r.top() == 0) {
        return;
    }
#ifdef WIND_HAVE_WAYLAND
    const double outScale = wlPanel_ ? wlPanel_->scale() : panel_->hostScale();
    if (needsWindowRelCaretFix(ic, wlPanel_.get())) {
        const ResolvedCaret got = resolveWindowRelCaret(ic, gnomeX11CoordScale(*panel_), outScale);
        sendAndDrain(encodeCaretUpdateFrame(got.x, got.y, got.h));
        return;
    }
    if (isGnomeX11PanelFrontend(ic, wlPanel_.get())) {
        auto [x, y, h] = resolveAbsoluteWaylandCaret(ic, gnomeX11CoordScale(*panel_));
        sendAndDrain(encodeCaretUpdateFrame(x, y, h));
        return;
    }
#endif
    int h = r.height() > 0 ? r.height() : 16;
    sendAndDrain(encodeCaretUpdateFrame(r.left(), r.top(), h));
}

uint16_t WindEngine::prevCharFor(fcitx::InputContext* ic)
{
    uint16_t hostChar = 0;
    if (ic->capabilityFlags().test(fcitx::CapabilityFlag::SurroundingText)) {
        const auto& st = ic->surroundingText();
        if (st.isValid() && st.cursor() > 0 && st.anchor() == st.cursor()) {
            const std::string& text = st.text();
            size_t len = fcitx::utf8::length(text);
            if (st.cursor() <= len) {
                auto it = fcitx::utf8::nextNChar(text.begin(), st.cursor() - 1);
                uint32_t cp = fcitx::utf8::getChar(it, text.end());
                hostChar = cp < 0x10000 && cp != fcitx::utf8::INVALID_CHAR ? uint16_t(cp) : 0;
            }
        }
    }
    return router_.digitTracker().resolve(hostChar);
}

bool WindEngine::applyResponse(fcitx::InputContext* ic, const Frame& resp, bool hostShortcut)
{
    noteMode(resp);
    ICSink sink(ic);
    return router_.apply(resp, &sink, hostShortcut);
}

void WindEngine::noteMode(const Frame& frame)
{
    if (mode_.update(frame)) {
        refreshModeIcon();
    }
}

void WindEngine::refreshModeIcon()
{
    WIND_DEBUG() << "模式图标 → " << mode_.iconName() << "（" << mode_.label() << "）";
    if (fcitx::InputContext* ic = focusedIC()) {
        ic->updateUserInterface(fcitx::UserInterfaceComponent::StatusArea);
    }
}

std::string WindEngine::subMode(const fcitx::InputMethodEntry&, fcitx::InputContext&)
{
    return mode_.subModeName();
}

std::string WindEngine::subModeIconImpl(const fcitx::InputMethodEntry&, fcitx::InputContext&)
{
    return mode_.iconName();
}

std::string WindEngine::subModeLabelImpl(const fcitx::InputMethodEntry&, fcitx::InputContext&)
{
    return mode_.label();
}

void WindEngine::sendKeyUp(fcitx::InputContext* ic, uint32_t vk, uint32_t mods, uint8_t toggles)
{
    sendCaretUpdate(ic);
    KeyEvent e;
    e.keyCode = vk;
    e.modifiers = mods;
    e.eventType = KEY_EVENT_UP;
    e.toggles = toggles;
    e.eventSeq = ++keySeq_;
    e.prevChar = prevCharFor(ic);
    Frame resp;
    if (requestWithRetry(encodeKeyEventFrame(e), resp)) {
        applyResponse(ic, resp, false);
    }
}

void WindEngine::activate(const fcitx::InputMethodEntry&, fcitx::InputContextEvent& event)
{
    fcitx::InputContext* ic = event.inputContext();
    if (fcitx::InputContext* old = currentIC_.get(); old && old != ic) {
        ICSink sink(old);
        router_.applyClearComposition(&sink);
        if (bridge_.isConnected()) {
            sendAndDrain(encodeFocusLostFrame(clientToken(old), FOCUS_LOST_REASON_THREAD));
        }
    }
    currentIC_ = ic->watch();
    ic->statusArea().addAction(fcitx::StatusGroup::InputMethod, &menuAction_);
    router_.reset();
    tap_.reset();
    caps_.reset();
    eatenKeys_.clear();
    if (!ensureConnected()) {
        focusUnreported_ = true;
        return;
    }
    if (isSwitchEvent(event)) {
        sendAsync(encodeClientTokenFrame(CMD_IME_ACTIVATED, clientToken(ic)));
    }
    reportFocus(ic);
}

void WindEngine::reportFocus(fcitx::InputContext* ic)
{
    focusUnreported_ = false;
    sendFocusGained(ic);
    sendCaretUpdate(ic);
}

void WindEngine::deactivate(const fcitx::InputMethodEntry&, fcitx::InputContextEvent& event)
{
    fcitx::InputContext* ic = event.inputContext();
    focusUnreported_ = false;
    tap_.reset();
    panel_->closeMenu("focus_out");
    if (router_.hasComposition()) {
        ICSink sink(ic);
        router_.applyClearComposition(&sink);
    } else {
        router_.reset();
    }
    ic->inputPanel().reset();
    ic->updatePreedit();
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
    eatenKeys_.clear();
    if (!bridge_.isConnected()) {
        return;
    }
    uint64_t token = clientToken(ic);
    sendAndDrain(encodeFocusLostFrame(token, FOCUS_LOST_REASON_THREAD));
    if (isSwitchEvent(event)) {
        sendAsync(encodeClientTokenFrame(CMD_IME_DEACTIVATED, token));
    }
    if (currentIC_.get() == ic) {
        currentIC_.unwatch();
    }
}

void WindEngine::reset(const fcitx::InputMethodEntry&, fcitx::InputContextEvent& event)
{
    fcitx::InputContext* ic = event.inputContext();
    if (!router_.hasComposition()) {
        return;
    }
    ICSink sink(ic);
    router_.applyClearComposition(&sink);
    if (bridge_.isConnected()) {
        sendAsync(encodeEmptyFrame(CMD_COMPOSITION_TERMINATED, true));
    }
}

// ── 按键 ──────────────────────────────────────────────────────────────

void WindEngine::keyEvent(const fcitx::InputMethodEntry&, fcitx::KeyEvent& event)
{
    fcitx::InputContext* ic = event.inputContext();
    currentIC_ = ic->watch();
    const fcitx::Key& key = event.rawKey();
    uint32_t sym = uint32_t(key.sym());
    uint32_t states = uint32_t(key.states());
    int code = key.code() != 0 ? key.code() : -int(sym);

    // 大写锁定：本端先判（托盘图标立即换，不等服务端），见 CapsLockTracker。
    const std::optional<bool> caps = caps_.onKey(sym, states, event.isRelease());
    if (caps && mode_.noteCapsLock(*caps)) {
        refreshModeIcon();
    }
    if (sym == uint32_t(FcitxKey_Caps_Lock)) {
        if (!event.isRelease()) {
            tap_.onPress(sym, nowMs());
        } else if (caps && ensureConnected()) {
            uint8_t toggles = statesToToggles(states) & ~TOGGLE_CAPSLOCK;
            sendKeyUp(ic, keysymToVK(sym), statesToModifiers(states),
                      *caps ? uint8_t(toggles | TOGGLE_CAPSLOCK) : toggles);
        }
        return;
    }

    if (event.isRelease()) {
        if (uint32_t vk = tap_.onRelease(sym, nowMs()); vk != 0) {
            if (ensureConnected()) {
                sendKeyUp(ic, vk, 0, statesToToggles(states));
            }
            return;
        }
        if (eatenKeys_.onRelease(code)) {
            event.filterAndAccept();
        }
        return;
    }

    eatenKeys_.onPress(code, false);
    tap_.onPress(sym, nowMs());
    panel_->noteMenuActivity();
    if (key.isModifier()) {
        return;
    }
    uint32_t vk = keysymToVK(sym);
    uint32_t mods = alignModifiersForKeysym(sym, states);
    if (vk == 0) {
        router_.noteKeyPassthrough(0, mods);
        return;
    }
    if (!ensureConnected()) {
        router_.noteKeyPassthrough(vk, mods);
        return;
    }

    bool secure = inputScopeMask(ic) != 0;
    if (secure != lastReportedSecure_) {
        sendFocusGained(ic);
    }
    if (!router_.hasComposition()) {
        sendCaretUpdate(ic);
    }

    KeyEvent e;
    e.keyCode = vk;
    e.modifiers = mods;
    e.eventType = KEY_EVENT_DOWN;
    e.toggles = statesToToggles(states);
    e.eventSeq = ++keySeq_;
    e.prevChar = prevCharFor(ic);
    Frame resp;
    if (!requestWithRetry(encodeKeyEventFrame(e), resp)) {
        router_.noteKeyPassthrough(vk, mods);
        return;
    }
    bool consumed = applyResponse(ic, resp, isHostShortcut(states));
    WIND_DEBUG() << "key vk=" << hex(vk) << " mods=" << hex(mods) << " resp=" << hex(resp.cmd)
                 << (consumed ? " 吃" : " 透传");
    if (router_.hasComposition()) {
        sendCaretUpdate(ic);
    }
    if (consumed) {
        eatenKeys_.onPress(code, true);
        event.filterAndAccept();
    } else {
        router_.noteKeyPassthrough(vk, mods);
    }
}

// ── push ──────────────────────────────────────────────────────────────

fcitx::InputContext* WindEngine::focusedIC()
{
    fcitx::InputContext* ic = currentIC_.get();
    return (ic && ic->hasFocus()) ? ic : nullptr;
}

void WindEngine::onPushFrame(Frame frame)
{
    switch (frame.cmd) {
    case CMD_SERVICE_READY:
        shm_.close();
        toastShm_.close();
        for (auto& r : menuShm_) {
            r.close();
        }
        hideCandidate();
        panel_->hideAllOverlays();
        hideAllWayland();
        {
            const bool hadMenu = panel_->menuOpen();
            panel_->closeMenu(nullptr);
            if (serviceSeenOnce_) {
                WIND_INFO() << "服务已重启，重建连接";
                bridge_.close();
                if (fcitx::InputContext* ic = focusedIC(); ic && reconnect()) {
                    sendFocusGained(ic);
                }
            }
            if (hadMenu) {
                sendAndDrain(encodeMenuDismissFrame("service_ready"));
            }
        }
        serviceSeenOnce_ = true;
        break;
    case CMD_STATE_PUSH:
    case CMD_ACTIVATION_STATUS_PUSH:
    case CMD_MODE_PUSH:
        noteMode(frame);
        break;
    case CMD_COMMIT_TEXT:
    case CMD_UPDATE_COMPOSITION:
    case CMD_CLEAR_COMPOSITION:
        if (fcitx::InputContext* ic = focusedIC()) {
            applyResponse(ic, frame, false);
        } else {
            WIND_DEBUG() << "push cmd=" << hex(frame.cmd) << " 无焦点 IC，丢弃";
        }
        break;
    case CMD_HOST_RENDER_FRAME:
        if (auto p = decodeHostRenderFrame(frame.payload)) {
            onRenderFrame(*p);
        }
        break;
    case CMD_CANDIDATE_RECTS:
        if (auto rects = decodeCandidateRects(frame.payload)) {
#ifdef WIND_HAVE_WAYLAND
            if (wlPanel_) {
                wlPanel_->setRects(*rects);
            }
#endif
            panel_->setRects(std::move(*rects));
        }
        break;
    case CMD_OVERLAY_FRAME:
        if (auto p = decodeOverlayFrame(frame.payload)) {
            onOverlayFrame(*p);
        }
        break;
    default:
        break;
    }
}

void WindEngine::onRenderFrame(const HostRenderFramePayload& p)
{
    if (!p.visible() || p.width == 0 || p.height == 0) {
        hideCandidate();
        return;
    }
    if (!shm_.isOpen() && !shm_.open(shmName())) {
        WIND_WARN() << "打不开候选窗共享内存 " << shmName() << "：" << shm_.lastError();
        return;
    }
    SharedFrame f;
    if (!shm_.snapshot(f) || f.bgra.empty()) {
        WIND_DEBUG() << "候选帧 seq=" << p.seq << " 读取失败或为空";
        return;
    }
    if (p.scale > 1) {
        WIND_DEBUG() << "候选帧 scale=" << p.scale << "：X11 下按物理像素原样贴";
    }
#ifdef WIND_HAVE_WAYLAND
    if (wlPanel_ && wlPanel_->handles(focusedIC())) {
        panel_->hide();
        wlPanel_->show(focusedIC(), f);
        return;
    }
    wlPanel_->hide();
#endif
    panel_->show(f, f.screenX, f.screenY, (p.flags & FRAME_FLAG_ABSOLUTE_POS) != 0,
                 frameContentOffset(p, f.sequence));
}

void WindEngine::hideAllWayland()
{
#ifdef WIND_HAVE_WAYLAND
    if (wlPanel_) {
        wlPanel_->closeMenu();
        wlPanel_->hideAll();
    }
#endif
}

void WindEngine::hideCandidate()
{
    panel_->hide();
#ifdef WIND_HAVE_WAYLAND
    if (wlPanel_) {
        wlPanel_->hide();
    }
#endif
}

void WindEngine::onOverlayFrame(const OverlayFramePayload& p)
{
    if (int level = menuLevelOfKind(p.kind); level >= 0) {
        onMenuFrame(uint32_t(level), p);
        return;
    }
    if (p.kind != OVERLAY_KIND_TOAST) {
        WIND_DEBUG() << "忽略非 Toast 浮层 kind=" << p.kind;
        return;
    }
    if (!p.visible() || p.width == 0 || p.height == 0) {
        panel_->hideOverlay(p.kind);
#ifdef WIND_HAVE_WAYLAND
        if (wlPanel_) {
            wlPanel_->hideOverlay(p.kind);
        }
#endif
        return;
    }
    const std::string name = overlayShmName(p.kind);
    if (!toastShm_.isOpen() && !toastShm_.open(name)) {
        WIND_WARN() << "打不开浮层共享内存 " << name << "：" << toastShm_.lastError();
        return;
    }
    SharedFrame f;
    if (!toastShm_.snapshot(f) || f.bgra.empty()) {
        WIND_DEBUG() << "浮层 kind=" << p.kind << " seq=" << p.seq << " 读取失败或为空";
        return;
    }
#ifdef WIND_HAVE_WAYLAND
    if (wlPanel_ && (wlPanel_->handles(focusedIC()) || wlPanel_->wantsLayer(p.kind, p))) {
        panel_->hideOverlay(p.kind);
        wlPanel_->showOverlay(focusedIC(), p.kind, f, p);
        return;
    }
    wlPanel_->hideOverlay(p.kind);
#endif
    panel_->showOverlay(p.kind, f, p);
}

void WindEngine::onMenuFrame(uint32_t level, const OverlayFramePayload& p)
{
    if (!p.visible() || p.width == 0 || p.height == 0) {
        panel_->hideMenuLevel(level);
#ifdef WIND_HAVE_WAYLAND
        if (wlPanel_) {
            wlPanel_->hideMenuLevel(level);
        }
#endif
        return;
    }
    ShmFrameReader& shm = menuShm_[level];
    const std::string name = overlayShmName(p.kind);
    if (!shm.isOpen() && !shm.open(name)) {
        WIND_WARN() << "打不开菜单共享内存 " << name << "：" << shm.lastError();
        return;
    }
    SharedFrame f;
    if (!shm.snapshot(f) || f.bgra.empty()) {
        WIND_DEBUG() << "菜单第 " << level << " 级 seq=" << p.seq << " 读取失败或为空";
        return;
    }
#ifdef WIND_HAVE_WAYLAND
    if (wlPanel_ && (wlPanel_->screenMenuActive() || wlPanel_->handles(focusedIC()))) {
        panel_->hideMenuLevel(level);
        wlPanel_->showMenuLevel(focusedIC(), level, f, p);
        return;
    }
#endif
    panel_->showMenuLevel(level, f, p);
}

void WindEngine::requestMenu(int32_t target, int32_t x, int32_t y)
{
    Rect wa = panel_->screenWorkArea().value_or(Rect{});
#ifdef WIND_HAVE_WAYLAND
    if (wlPanel_ && wlPanel_->handles(focusedIC())) {
        wa = wlPanel_->virtualWorkArea();
    }
#endif
    WIND_DEBUG() << "请求打开菜单 target=" << target << " @(" << x << "," << y << ")";
    sendAndDrain(encodeMenuOpenFrame(target, x, y, wa.x, wa.y, wa.x + wa.w, wa.y + wa.h));
}

void WindEngine::openMainMenuAtPointer()
{
    if (!ensureConnected()) {
        WIND_WARN() << "虎码输入法菜单：服务不在，打不开";
        return;
    }
#ifdef WIND_HAVE_WAYLAND
    if (wlPanel_ && wlPanel_->openMenuAtPointer(MENU_TARGET_MAIN)) {
        return;
    }
#endif
    const auto p = panel_->pointerPosition();
    if (!p) {
        WIND_WARN() << "虎码输入法菜单：取不到指针位置，打不开";
        return;
    }
    requestMenu(MENU_TARGET_MAIN, p->first, p->second);
}

} // namespace windlinux

FCITX_ADDON_FACTORY(windlinux::WindEngineFactory);
