#include "WindEngine.h"

#include "Menu.h"
#include "Protocol.h"
#include "Utf.h"

#include <fcitx-utils/capabilityflags.h>
#include <fcitx-utils/log.h>
#include <fcitx-utils/utf8.h>
#include <fcitx/candidatelist.h>
#include <fcitx/globalconfig.h>
#include <fcitx/inputpanel.h>
#include <fcitx/statusarea.h>
#include <fcitx/text.h>
#include <fcitx/userinterface.h>
#include <fcitx/userinterfacemanager.h>

#include <chrono>
#include <cstdio>
#include <stdexcept>

FCITX_DEFINE_LOG_CATEGORY(windinput_log, "windinput");
#define WIND_DEBUG() FCITX_LOGC(windinput_log, Debug)
#define WIND_INFO() FCITX_LOGC(windinput_log, Info)
#define WIND_WARN() FCITX_LOGC(windinput_log, Warn)

namespace windlinux {

namespace {

uint64_t nowMs()
{
    using namespace std::chrono;
    return uint64_t(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

/// Fcitx5 原生候选项：点击后回传 `CMD_CANDIDATE_SELECT` 交给服务端定稿或补码钉死。
class WindCandidateWord final : public fcitx::CandidateWord {
public:
    WindCandidateWord(WindEngine* engine, int32_t index, const NativeCandidate& item)
        : engine_(engine), index_(index)
    {
        setText(fcitx::Text(item.text));
        if (!item.comment.empty()) {
            setComment(fcitx::Text(item.comment));
        }
    }

    void select(fcitx::InputContext* inputContext) const override
    {
        engine_->selectCandidate(inputContext, index_);
    }

private:
    WindEngine* engine_;
    int32_t index_;
};

/// Fcitx5 原生翻页候选列表：支持横竖排提示、高亮下标、注释与鼠标点击翻页。
class WindCandidateList final : public fcitx::CandidateList,
                                public fcitx::PageableCandidateList {
public:
    WindCandidateList(WindEngine* engine, const NativePanelPayload& panel)
        : engine_(engine),
          cursorIndex_(panel.candidates.empty()
                           ? -1
                           : int(panel.selected < panel.candidates.size() ? panel.selected : 0)),
          hasPrev_(panel.hasPrev()),
          hasNext_(panel.hasNext()),
          layoutHint_(panel.vertical() ? fcitx::CandidateLayoutHint::Vertical
                                       : fcitx::CandidateLayoutHint::Horizontal)
    {
        setPageable(this);
        labels_.reserve(panel.candidates.size());
        words_.reserve(panel.candidates.size());
        for (size_t i = 0; i < panel.candidates.size(); ++i) {
            const auto& item = panel.candidates[i];
            std::string lbl = item.label.empty() ? std::to_string(i + 1) : item.label;
            lbl += ". ";
            labels_.emplace_back(lbl);
            words_.push_back(std::make_unique<WindCandidateWord>(engine_, int32_t(i), item));
        }
    }

    const fcitx::Text& label(int idx) const override
    {
        if (idx < 0 || size_t(idx) >= labels_.size()) {
            throw std::out_of_range("candidate label index out of range");
        }
        return labels_[size_t(idx)];
    }

    const fcitx::CandidateWord& candidate(int idx) const override
    {
        if (idx < 0 || size_t(idx) >= words_.size()) {
            throw std::out_of_range("candidate word index out of range");
        }
        return *words_[size_t(idx)];
    }

    int size() const override { return int(words_.size()); }
    int cursorIndex() const override { return cursorIndex_; }
    fcitx::CandidateLayoutHint layoutHint() const override { return layoutHint_; }

    bool hasPrev() const override { return hasPrev_; }
    bool hasNext() const override { return hasNext_; }
    void prev() override { engine_->scrollCandidates(120); }
    void next() override { engine_->scrollCandidates(-120); }
    bool usedNextBefore() const override { return hasPrev_; }

private:
    WindEngine* engine_;
    std::vector<fcitx::Text> labels_;
    std::vector<std::unique_ptr<WindCandidateWord>> words_;
    int cursorIndex_ = -1;
    bool hasPrev_ = false;
    bool hasNext_ = false;
    fcitx::CandidateLayoutHint layoutHint_ = fcitx::CandidateLayoutHint::Horizontal;
};

/// InputContext → TextSink 适配器。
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
        const std::string utf8 = clientPreeditText(composition);
        if (!utf8.empty()) {
            text.append(utf8, {fcitx::TextFormatFlag::Underline, fcitx::TextFormatFlag::DontCommit});
            text.setCursor(int(caretBytes));
        }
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

    // 原生 Fcitx5 状态区下拉菜单（直接发 CMD_MENU_ACTION 给服务）。
    menuAction_.setShortText("虎码输入法");
    menuAction_.setIcon("windinput");
    for (const auto& item : nativeMenuItems()) {
        auto act = std::make_unique<fcitx::SimpleAction>();
        act->setShortText(item.label);
        const int32_t id = item.id;
        act->connect<fcitx::SimpleAction::Activated>(
            [this, id](fcitx::InputContext*) { sendAndDrain(encodeMenuActionFrame(id)); });
        instance_->userInterfaceManager().registerAction(item.actionName, act.get());
        nativeMenu_.addAction(act.get());
        menuItemActions_.push_back(std::move(act));
    }
    menuAction_.setMenu(&nativeMenu_);
    instance_->userInterfaceManager().registerAction("tigerime-menu", &menuAction_);

    shiftClaim_ = instance_->watchEvent(
        fcitx::EventType::InputContextKeyEvent, fcitx::EventWatcherPhase::PreInputMethod,
        [this](fcitx::Event& e) { claimShiftTap(static_cast<fcitx::KeyEvent&>(e)); });

    push_ = std::make_unique<PushClient>(
        pushSocketPath(),
        [this](Frame f) {
            dispatcher_.schedule([this, f = std::move(f)]() mutable { onPushFrame(std::move(f)); });
        },
        [this](bool connected) {
            if (!connected) {
                dispatcher_.schedule([this]() {
                    if (fcitx::InputContext* ic = focusedIC()) {
                        clearNativePanel(ic);
                    }
                });
            }
        });
    push_->start();
    ensureConnected();
    WIND_INFO() << "Tiger Mixed IME 原生 Fcitx5 引擎已加载，服务端点 " << requestSocketPath();
}

WindEngine::~WindEngine()
{
    push_.reset();
    menuAction_.setMenu(nullptr);
    dispatcher_.detach();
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

void WindEngine::selectCandidate(fcitx::InputContext*, int32_t pageLocalIndex)
{
    sendAndDrain(encodeCandidateSelectFrame(pageLocalIndex));
}

void WindEngine::scrollCandidates(int32_t delta)
{
    sendAndDrain(encodeCandidateScrollFrame(delta));
}

// ── 连接 ──────────────────────────────────────────────────────────────

bool WindEngine::ensureConnected()
{
    return bridge_.isConnected() || reconnect();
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
                sendFocusGained(ic);
                sendCaretUpdate(ic);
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
    WIND_WARN() << "服务无响应：本端收起组字与原生候选面板，恢复前按键透传";
    stallPending_ = true;
    if (fcitx::InputContext* ic = focusedIC()) {
        if (router_.hasComposition()) {
            ICSink sink(ic);
            router_.applyClearComposition(&sink);
        } else {
            router_.reset();
        }
        clearNativePanel(ic);
    } else {
        router_.reset();
    }
}

void WindEngine::resyncAfterStall()
{
    WIND_INFO() << "服务恢复响应，对齐组字与焦点状态";
    sendAsync(encodeEmptyFrame(CMD_COMPOSITION_TERMINATED, true));
    if (fcitx::InputContext* ic = focusedIC()) {
        sendFocusGained(ic);
    }
}

// ── 焦点与状态 ────────────────────────────────────────────────────────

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

void WindEngine::sendFocusGained(fcitx::InputContext* ic)
{
    uint64_t mask = inputScopeMask(ic);
    lastReportedSecure_ = mask != 0;
    Frame resp;
    if (ensureConnected()
        && bridge_.request(encodeFocusGainedFrame(clientToken(ic), mask, ic->program(), std::string()),
                           resp)) {
        noteMode(resp);
    } else {
        WIND_DEBUG() << "FocusGained 发送失败: " << bridge_.lastError();
        noteStall();
    }
}

void WindEngine::sendCaretUpdate(fcitx::InputContext* ic)
{
    const fcitx::Rect& r = ic->cursorRect();
    if (r.height() <= 0 && r.width() <= 0 && r.left() == 0 && r.top() == 0) {
        return;
    }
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
        clearNativePanel(old);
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
    focusUnreported_ = false;
    sendFocusGained(ic);
    sendCaretUpdate(ic);
}

void WindEngine::deactivate(const fcitx::InputMethodEntry&, fcitx::InputContextEvent& event)
{
    fcitx::InputContext* ic = event.inputContext();
    focusUnreported_ = false;
    tap_.reset();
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
    clearNativePanel(ic);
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
    if (key.isModifier()) {
        return;
    }
    uint32_t vk = keysymToVK(sym);
    uint32_t mods = alignModifiersForKeysym(sym, states);
    if (vk == 0 || !ensureConnected()) {
        router_.noteKeyPassthrough(vk, mods);
        return;
    }

    bool secure = inputScopeMask(ic) != 0;
    if (secure != lastReportedSecure_) {
        sendFocusGained(ic);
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
    if (consumed) {
        eatenKeys_.onPress(code, true);
        event.filterAndAccept();
    } else {
        router_.noteKeyPassthrough(vk, mods);
    }
}

// ── push 与原生面板渲染 ──────────────────────────────────────────────

fcitx::InputContext* WindEngine::focusedIC()
{
    fcitx::InputContext* ic = currentIC_.get();
    return (ic && ic->hasFocus()) ? ic : nullptr;
}

void WindEngine::clearNativePanel(fcitx::InputContext* ic)
{
    auto& panel = ic->inputPanel();
    panel.setPreedit(fcitx::Text());
    panel.setAuxUp(fcitx::Text());
    panel.setAuxDown(fcitx::Text());
    panel.setCandidateList(nullptr);
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
}

void WindEngine::applyNativePanel(fcitx::InputContext* ic, const NativePanelPayload& p)
{
    if (!p.visible()
        || (p.preedit.empty() && p.candidates.empty() && p.auxUp.empty() && p.auxDown.empty())) {
        clearNativePanel(ic);
        return;
    }

    auto& panel = ic->inputPanel();
    const bool clientPreedit = ic->capabilityFlags().test(fcitx::CapabilityFlag::Preedit);
    if (!clientPreedit || p.inAmend()) {
        fcitx::Text pre;
        if (!p.preedit.empty()) {
            pre.append(p.preedit);
            pre.setCursor(int(p.preedit.size()));
        }
        panel.setPreedit(pre);
    } else {
        panel.setPreedit(fcitx::Text());
    }

    panel.setAuxUp(p.auxUp.empty() ? fcitx::Text() : fcitx::Text(p.auxUp));
    panel.setAuxDown(p.auxDown.empty() ? fcitx::Text() : fcitx::Text(p.auxDown));
    if (!p.candidates.empty()) {
        panel.setCandidateList(std::make_unique<WindCandidateList>(this, p));
    } else {
        panel.setCandidateList(nullptr);
    }
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
}

void WindEngine::onPushFrame(Frame frame)
{
    switch (frame.cmd) {
    case CMD_SERVICE_READY:
        if (fcitx::InputContext* ic = focusedIC()) {
            clearNativePanel(ic);
        }
        if (serviceSeenOnce_) {
            WIND_INFO() << "服务已重启，重建连接";
            bridge_.close();
            if (fcitx::InputContext* ic = focusedIC(); ic && reconnect()) {
                sendFocusGained(ic);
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
        }
        break;
    case CMD_EXT:
        if (auto env = decodeExt(frame.payload); env && env->kind == EXT_KIND_NATIVE_PANEL) {
            if (auto p = decodeNativePanel(env->body)) {
                if (fcitx::InputContext* ic = focusedIC()) {
                    applyNativePanel(ic, *p);
                }
            }
        }
        break;
    default:
        break;
    }
}

} // namespace windlinux

FCITX_ADDON_FACTORY(windlinux::WindEngineFactory);
