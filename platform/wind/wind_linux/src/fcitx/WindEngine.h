// Fcitx5 原生 UI 输入法引擎：虎码整句输入法在 Linux 上的轻量薄壳。
//
// 按键经现有 wind-ipc Unix Socket 转发给 tiger-wind-service，候选列表、预编辑与
// Smart Amend 提示直接通过 Fcitx5 原生 `InputPanel` / `CandidateList` 渲染，
// 零 Wayland/X11 客户端合成器与 SHM 位图依赖。
#pragma once

#include "Bridge.h"
#include "EatenKeys.h"
#include "ExtProtocol.h"
#include "HostUi.h"
#include "KeyMap.h"
#include "ResponseRouter.h"
#include "ServiceLauncher.h"

#include <fcitx-utils/event.h>
#include <fcitx-utils/eventdispatcher.h>
#include <fcitx-utils/trackableobject.h>
#include <fcitx/action.h>
#include <fcitx/addonfactory.h>
#include <fcitx/addoninstance.h>
#include <fcitx/addonmanager.h>
#include <fcitx/inputcontext.h>
#include <fcitx/inputmethodengine.h>
#include <fcitx/instance.h>
#include <fcitx/menu.h>

#include <memory>
#include <vector>

namespace windlinux {

class WindEngine final : public fcitx::InputMethodEngineV2 {
public:
    explicit WindEngine(fcitx::Instance* instance);
    ~WindEngine() override;

    void keyEvent(const fcitx::InputMethodEntry& entry, fcitx::KeyEvent& event) override;
    void activate(const fcitx::InputMethodEntry& entry, fcitx::InputContextEvent& event) override;
    void deactivate(const fcitx::InputMethodEntry& entry, fcitx::InputContextEvent& event) override;
    void reset(const fcitx::InputMethodEntry& entry, fcitx::InputContextEvent& event) override;

    std::string subMode(const fcitx::InputMethodEntry& entry, fcitx::InputContext& ic) override;
    std::string subModeIconImpl(const fcitx::InputMethodEntry& entry, fcitx::InputContext& ic) override;
    std::string subModeLabelImpl(const fcitx::InputMethodEntry& entry, fcitx::InputContext& ic) override;

    /// Fcitx5 原生候选列表回调：选词与翻页。
    void selectCandidate(fcitx::InputContext* ic, int32_t pageLocalIndex);
    void scrollCandidates(int32_t delta);

private:
    ServiceLauncher launcher_;
    bool ensureConnected();
    bool reconnect();
    bool requestWithRetry(const Bytes& frame, Frame& resp);
    bool sendAndDrain(const Bytes& frame);
    void sendAsync(const Bytes& frame);
    void noteStall();
    void resyncAfterStall();

    uint64_t clientToken(fcitx::InputContext* ic) const;
    uint64_t inputScopeMask(fcitx::InputContext* ic) const;
    void sendFocusGained(fcitx::InputContext* ic);
    void sendCaretUpdate(fcitx::InputContext* ic);
    uint16_t prevCharFor(fcitx::InputContext* ic);
    void sendKeyUp(fcitx::InputContext* ic, uint32_t vk, uint32_t mods, uint8_t toggles);
    bool applyResponse(fcitx::InputContext* ic, const Frame& resp, bool hostShortcut);
    void noteMode(const Frame& frame);
    void refreshModeIcon();

    void onPushFrame(Frame frame);
    void applyNativePanel(fcitx::InputContext* ic, const NativePanelPayload& panel);
    void clearNativePanel(fcitx::InputContext* ic);
    void claimShiftTap(fcitx::KeyEvent& event);
    fcitx::InputContext* focusedIC();

    fcitx::Instance* instance_;
    BridgeClient bridge_;
    ResponseRouter router_;
    ToggleTapDetector tap_;
    CapsLockTracker caps_;
    uint16_t keySeq_ = 0;
    bool lastReportedSecure_ = false;
    bool serviceSeenOnce_ = false;
    bool focusUnreported_ = false;
    bool stallPending_ = false;
    bool untrustedWarned_ = false;
    EatenKeys eatenKeys_;

    fcitx::TrackableObjectReference<fcitx::InputContext> currentIC_;
    fcitx::EventDispatcher dispatcher_;
    std::unique_ptr<PushClient> push_;

    std::vector<std::unique_ptr<fcitx::SimpleAction>> menuItemActions_;
    fcitx::Menu nativeMenu_;
    fcitx::SimpleAction menuAction_;
    std::unique_ptr<fcitx::HandlerTableEntry<fcitx::EventHandler>> shiftClaim_;
    ModeIndicator mode_;
};

class WindEngineFactory : public fcitx::AddonFactory {
public:
    fcitx::AddonInstance* create(fcitx::AddonManager* manager) override
    {
        return new WindEngine(manager->instance());
    }
};

} // namespace windlinux
