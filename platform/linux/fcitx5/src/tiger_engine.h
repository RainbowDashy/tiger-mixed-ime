#pragma once

#include "ipc_client.h"

#include <cstddef>
#include <cstdint>
#include <string>

#include <fcitx-utils/key.h>
#include <fcitx/addonfactory.h>
#include <fcitx/addonmanager.h>
#include <fcitx/inputcontext.h>
#include <fcitx/inputcontextproperty.h>
#include <fcitx/inputmethodengine.h>
#include <fcitx/instance.h>

namespace tiger {

class TigerEngine;

/// Per-InputContext state storing the `tiger-mixed-ime-daemon` session handle and composition metadata.
class TigerContextState : public fcitx::InputContextProperty {
public:
    TigerContextState(TigerEngine* engine, fcitx::InputContext* ic);
    ~TigerContextState() override;

    uint64_t sessionId() const noexcept { return session_id_; }
    void setSessionId(uint64_t id) noexcept { session_id_ = id; }

    bool hasPreedit() const noexcept { return has_preedit_; }
    void setHasPreedit(bool value) noexcept { has_preedit_ = value; }

    const std::string& mode() const noexcept { return mode_; }
    void setMode(std::string mode) { mode_ = std::move(mode); }

    std::size_t candidateCount() const noexcept { return candidate_count_; }
    void setCandidateCount(std::size_t count) noexcept { candidate_count_ = count; }

    const std::string& lastSurroundingLeft() const noexcept { return last_surrounding_left_; }
    void setLastSurroundingLeft(std::string text) { last_surrounding_left_ = std::move(text); }

    void clearLocalState() noexcept {
        has_preedit_ = false;
        mode_ = "idle";
        candidate_count_ = 0;
    }

private:
    TigerEngine* engine_ = nullptr;
    fcitx::InputContext* ic_ = nullptr;
    uint64_t session_id_ = 0;
    bool has_preedit_ = false;
    std::string mode_ = "idle";
    std::size_t candidate_count_ = 0;
    std::string last_surrounding_left_;
};

/// Fcitx5 InputMethodEngineV2 frontend for `tiger-mixed-ime` backed by `tiger-mixed-ime-daemon`.
class TigerEngine : public fcitx::InputMethodEngineV2 {
public:
    explicit TigerEngine(fcitx::Instance* instance);
    ~TigerEngine() override = default;

    void activate(const fcitx::InputMethodEntry& entry,
                  fcitx::InputContextEvent& event) override;
    void deactivate(const fcitx::InputMethodEntry& entry,
                    fcitx::InputContextEvent& event) override;
    void keyEvent(const fcitx::InputMethodEntry& entry,
                  fcitx::KeyEvent& keyEvent) override;
    void reset(const fcitx::InputMethodEntry& entry,
               fcitx::InputContextEvent& event) override;

    void selectCandidate(fcitx::InputContext* ic, std::size_t one_based_index);
    void destroySession(uint64_t session_id);

private:
    bool ensureSession(fcitx::InputContext* ic, TigerContextState* state);
    void syncSurroundingContext(fcitx::InputContext* ic, TigerContextState* state);
    bool dispatchKeyAction(fcitx::InputContext* ic,
                           TigerContextState* state,
                           const KeyAction& action,
                           bool secure_input,
                           ParsedSnapshot& out_snapshot);
    void applySnapshot(fcitx::InputContext* ic,
                       TigerContextState* state,
                       const ParsedSnapshot& snapshot);
    void clearInputPanel(fcitx::InputContext* ic, TigerContextState* state);

    fcitx::Instance* instance_ = nullptr;
    IpcClient ipc_;
    fcitx::KeyList selection_keys_;
    fcitx::FactoryFor<TigerContextState> factory_;
};

class TigerEngineFactory : public fcitx::AddonFactory {
public:
    fcitx::AddonInstance* create(fcitx::AddonManager* manager) override {
        return new TigerEngine(manager->instance());
    }
};

}  // namespace tiger
