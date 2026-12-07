#include "tiger_engine.h"

#include <algorithm>
#include <cctype>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <fcitx-utils/capabilityflags.h>
#include <fcitx-utils/keysym.h>
#include <fcitx-utils/log.h>
#include <fcitx/candidatelist.h>
#include <fcitx/inputcontextmanager.h>
#include <fcitx/inputpanel.h>
#include <fcitx/surroundingtext.h>
#include <fcitx/text.h>

namespace tiger {

namespace {

constexpr std::size_t kMaxCandidates = 9;
constexpr std::size_t kMaxSurroundingCodepoints = 64;

std::string clean_comment(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size();) {
        if (i + 3 <= raw.size() && static_cast<unsigned char>(raw[i]) == 0xE2 &&
            static_cast<unsigned char>(raw[i + 1]) == 0x9A &&
            static_cast<unsigned char>(raw[i + 2]) == 0xA1) {
            i += 3;
            continue;
        }
        out.push_back(raw[i++]);
    }
    while (!out.empty() && std::isspace(static_cast<unsigned char>(out.front()))) out.erase(out.begin());
    while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) out.pop_back();
    return out;
}

class TigerCandidateWord : public fcitx::CandidateWord {
public:
    TigerCandidateWord(TigerEngine* engine,
                       std::size_t one_based_index,
                       const std::string& text,
                       const std::optional<std::string>& comment)
        : engine_(engine), index_(one_based_index) {
        setText(fcitx::Text(text));
        if (comment.has_value()) {
            const std::string cleaned = clean_comment(*comment);
            if (!cleaned.empty()) setComment(fcitx::Text(cleaned));
        }
    }

    void select(fcitx::InputContext* inputContext) const override {
        if (engine_ != nullptr && inputContext != nullptr) {
            engine_->selectCandidate(inputContext, index_);
        }
    }

private:
    TigerEngine* engine_ = nullptr;
    std::size_t index_ = 0;
};

class TigerCandidateList : public fcitx::CandidateList, public fcitx::PageableCandidateList {
public:
    TigerCandidateList(TigerEngine* engine,
                       fcitx::InputContext* ic,
                       const ParsedSnapshot& snapshot,
                       std::size_t count)
        : engine_(engine),
          ic_(ic),
          page_index_(snapshot.page_index),
          total_pages_(std::max<std::size_t>(1, snapshot.total_pages)) {
        setPageable(this);
        labels_.reserve(count);
        words_.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            labels_.emplace_back(std::to_string(i + 1) + ". ");
            words_.push_back(std::make_unique<TigerCandidateWord>(
                engine, i + 1, snapshot.candidates[i].text, snapshot.candidates[i].comment));
        }
    }

    const fcitx::Text& label(int idx) const override {
        if (idx < 0 || static_cast<std::size_t>(idx) >= labels_.size()) {
            throw std::invalid_argument("Invalid candidate label index");
        }
        return labels_[static_cast<std::size_t>(idx)];
    }

    const fcitx::CandidateWord& candidate(int idx) const override {
        if (idx < 0 || static_cast<std::size_t>(idx) >= words_.size()) {
            throw std::invalid_argument("Invalid candidate index");
        }
        return *words_[static_cast<std::size_t>(idx)];
    }

    int size() const override { return static_cast<int>(words_.size()); }
    int cursorIndex() const override { return words_.empty() ? -1 : 0; }
    fcitx::CandidateLayoutHint layoutHint() const override {
        return fcitx::CandidateLayoutHint::Horizontal;
    }

    bool hasPrev() const override { return page_index_ > 0; }
    bool hasNext() const override { return page_index_ + 1 < total_pages_; }

    void prev() override {
        if (hasPrev() && engine_ != nullptr && ic_ != nullptr) {
            engine_->pageCandidates(ic_, false);
        }
    }

    void next() override {
        if (hasNext() && engine_ != nullptr && ic_ != nullptr) {
            engine_->pageCandidates(ic_, true);
        }
    }

    bool usedNextBefore() const override { return page_index_ > 0; }
    int totalPages() const override { return static_cast<int>(total_pages_); }
    int currentPage() const override { return static_cast<int>(page_index_); }

private:
    TigerEngine* engine_ = nullptr;
    fcitx::InputContext* ic_ = nullptr;
    std::size_t page_index_ = 0;
    std::size_t total_pages_ = 1;
    std::vector<fcitx::Text> labels_;
    std::vector<std::unique_ptr<fcitx::CandidateWord>> words_;
};

std::string extract_left_surrounding(const std::string& utf8_text, unsigned int cursor) {
    if (utf8_text.empty() || cursor == 0) return {};

    std::vector<std::size_t> char_offsets;
    char_offsets.reserve(std::min<std::size_t>(utf8_text.size(), cursor) + 1);
    std::size_t byte_pos = 0;
    for (unsigned int cp_count = 0; byte_pos < utf8_text.size() && cp_count < cursor; ++cp_count) {
        char_offsets.push_back(byte_pos);
        const unsigned char b = static_cast<unsigned char>(utf8_text[byte_pos]);
        std::size_t step = 1;
        if ((b & 0xE0u) == 0xC0u) step = 2;
        else if ((b & 0xF0u) == 0xE0u) step = 3;
        else if ((b & 0xF8u) == 0xF0u) step = 4;
        byte_pos = std::min(utf8_text.size(), byte_pos + step);
    }

    if (char_offsets.empty()) return {};
    const std::size_t start_idx = char_offsets.size() > kMaxSurroundingCodepoints
                                      ? char_offsets.size() - kMaxSurroundingCodepoints
                                      : 0;
    return utf8_text.substr(char_offsets[start_idx], byte_pos - char_offsets[start_idx]);
}

bool is_idle_trigger_char(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
    switch (cp) {
        case '\'': case ';': case '`': case '/': case ',': case '.': case '?': case '!':
        case ':': case '"': case '(': case ')': case '[': case ']': case '<': case '>':
            return true;
        default:
            return false;
    }
}

std::optional<KeyAction> map_key_event(const fcitx::KeyEvent& keyEvent, const TigerContextState* state) {
    const fcitx::Key& key = keyEvent.key();
    const fcitx::KeySym sym = key.sym();
    const bool has_shift = key.states().test(fcitx::KeyState::Shift);
    const bool composing = state->hasPreedit();
    const bool verbatim_or_cap = (state->mode() == "verbatim_span" || state->mode() == "cap_span");

    if (composing) {
        switch (sym) {
            case FcitxKey_BackSpace: return KeyAction::make_backspace();
            case FcitxKey_space: return KeyAction::make_space();
            case FcitxKey_Return:
            case FcitxKey_KP_Enter: return KeyAction::make_enter();
            case FcitxKey_Escape: return KeyAction::make_escape();
            case FcitxKey_Page_Down: return KeyAction::make_page_next();
            case FcitxKey_Page_Up: return KeyAction::make_page_prev();
            case FcitxKey_equal:
                if (!verbatim_or_cap && !has_shift) return KeyAction::make_page_next();
                break;
            case FcitxKey_minus:
                if (!verbatim_or_cap && !has_shift) return KeyAction::make_page_prev();
                break;
            default: break;
        }
    } else {
        switch (sym) {
            case FcitxKey_BackSpace: case FcitxKey_space: case FcitxKey_Return:
            case FcitxKey_KP_Enter: case FcitxKey_Escape: case FcitxKey_Page_Down:
            case FcitxKey_Page_Up:
                return std::nullopt;
            default: break;
        }
    }

    const uint32_t cp = fcitx::Key::keySymToUnicode(sym);
    if (cp < 0x21u || cp > 0x7Eu) return std::nullopt;
    if (composing || (cp < '0' || cp > '9')) {
        if (composing || is_idle_trigger_char(cp)) return KeyAction::make_char(codepoint_to_utf8(cp));
    }
    return std::nullopt;
}

}  // namespace

TigerContextState::TigerContextState(TigerEngine* engine, fcitx::InputContext*) : engine_(engine) {}

TigerContextState::~TigerContextState() {
    if (engine_ != nullptr && session_id_ != 0) {
        engine_->destroySession(session_id_);
        session_id_ = 0;
    }
}

TigerEngine::TigerEngine(fcitx::Instance* instance)
    : instance_(instance),
      ipc_(default_socket_path()),
      factory_([this](fcitx::InputContext& ic) { return new TigerContextState(this, &ic); }) {
    instance_->inputContextManager().registerProperty("tigerState", &factory_);
}

bool TigerEngine::ensureSession(fcitx::InputContext*, TigerContextState* state) {
    if (state->sessionId() != 0) return true;
    if (!ipc_.can_attempt_connect()) return false;
    uint64_t sid = 0;
    std::string err;
    if (!ipc_.create_session(sid, &err)) {
        FCITX_WARN() << "tiger-mixed-ime: create_session failed: " << err;
        return false;
    }
    state->setSessionId(sid);
    return true;
}

void TigerEngine::destroySession(uint64_t session_id) {
    if (session_id != 0 && ipc_.can_attempt_connect()) {
        (void)ipc_.destroy_session(session_id, nullptr);
    }
}

void TigerEngine::syncSurroundingContext(fcitx::InputContext* ic, TigerContextState* state) {
    if (state->hasPreedit() || !ipc_.can_attempt_connect()) return;
    if (!ic->capabilityFlags().test(fcitx::CapabilityFlag::SurroundingText)) return;
    const auto& surrounding = ic->surroundingText();
    if (!surrounding.isValid()) return;
    const std::string left = extract_left_surrounding(surrounding.text(), surrounding.cursor());
    if (left == state->lastSurroundingLeft() || !ensureSession(ic, state)) return;
    if (ipc_.sync_context(state->sessionId(), left, nullptr)) {
        state->setLastSurroundingLeft(left);
    }
}

bool TigerEngine::dispatchKeyAction(fcitx::InputContext* ic,
                                    TigerContextState* state,
                                    const KeyAction& action,
                                    bool secure_input,
                                    ParsedSnapshot& out_snapshot) {
    if (!ensureSession(ic, state)) return false;
    std::string err;
    if (ipc_.process_key(state->sessionId(), action, secure_input, out_snapshot, &err)) return true;

    state->setSessionId(0);
    if (!ensureSession(ic, state)) {
        FCITX_WARN() << "tiger-mixed-ime: session recovery failed: " << err;
        return false;
    }
    std::string retry_err;
    if (!ipc_.process_key(state->sessionId(), action, secure_input, out_snapshot, &retry_err)) {
        FCITX_WARN() << "tiger-mixed-ime: process_key retry failed: " << retry_err;
        return false;
    }
    return true;
}

void TigerEngine::applySnapshot(fcitx::InputContext* ic,
                                TigerContextState* state,
                                const ParsedSnapshot& snapshot) {
    if (snapshot.committed.has_value() && !snapshot.committed->empty()) {
        ic->commitString(*snapshot.committed);
        state->setLastSurroundingLeft({});
    }

    fcitx::Text preedit;
    for (const PreeditSegment& seg : snapshot.preedit_segments) {
        if (seg.display.empty()) continue;
        if (!preedit.empty()) preedit.append(" ", fcitx::TextFormatFlag::Underline);
        preedit.append(seg.display, fcitx::TextFormatFlag::Underline);
    }
    if (preedit.empty() && !snapshot.raw_display.empty()) {
        preedit.append(snapshot.raw_display, fcitx::TextFormatFlag::Underline);
    }
    preedit.setCursor(static_cast<int>(preedit.textLength()));

    auto& panel = ic->inputPanel();
    panel.reset();
    if (ic->capabilityFlags().test(fcitx::CapabilityFlag::Preedit)) panel.setClientPreedit(preedit);
    else panel.setPreedit(preedit);

    const std::size_t count = std::min(snapshot.candidates.size(), kMaxCandidates);
    if (count > 0) {
        panel.setCandidateList(std::make_unique<TigerCandidateList>(this, ic, snapshot, count));
    }

    state->setHasPreedit(!snapshot.preedit_segments.empty() || !snapshot.raw_display.empty());
    state->setMode(snapshot.mode.empty() ? "idle" : snapshot.mode);
    ic->updatePreedit();
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
}

void TigerEngine::clearInputPanel(fcitx::InputContext* ic, TigerContextState* state) {
    state->clearLocalState();
    ic->inputPanel().reset();
    ic->updatePreedit();
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
}

void TigerEngine::activate(const fcitx::InputMethodEntry&, fcitx::InputContextEvent& event) {
    auto* ic = event.inputContext();
    auto* state = ic->propertyFor(&factory_);
    if (!ic->capabilityFlags().test(fcitx::CapabilityFlag::Password)) {
        if (ensureSession(ic, state) && !state->hasPreedit()) {
            syncSurroundingContext(ic, state);
        }
    }
}

void TigerEngine::deactivate(const fcitx::InputMethodEntry& entry, fcitx::InputContextEvent& event) {
    reset(entry, event);
}

void TigerEngine::reset(const fcitx::InputMethodEntry&, fcitx::InputContextEvent& event) {
    auto* ic = event.inputContext();
    auto* state = ic->propertyFor(&factory_);
    if (state->hasPreedit() && state->sessionId() != 0) {
        ParsedSnapshot ignored;
        const bool secure = ic->capabilityFlags().test(fcitx::CapabilityFlag::Password);
        (void)dispatchKeyAction(ic, state, KeyAction::make_escape(), secure, ignored);
    }
    clearInputPanel(ic, state);
}

void TigerEngine::selectCandidate(fcitx::InputContext* ic, std::size_t one_based_index) {
    auto* state = ic->propertyFor(&factory_);
    const bool secure = ic->capabilityFlags().test(fcitx::CapabilityFlag::Password);
    ParsedSnapshot snapshot;
    if (dispatchKeyAction(ic, state, KeyAction::make_select_candidate(one_based_index), secure, snapshot)) {
        applySnapshot(ic, state, snapshot);
    } else {
        clearInputPanel(ic, state);
    }
}

void TigerEngine::pageCandidates(fcitx::InputContext* ic, bool next) {
    auto* state = ic->propertyFor(&factory_);
    const bool secure = ic->capabilityFlags().test(fcitx::CapabilityFlag::Password);
    const KeyAction action = next ? KeyAction::make_page_next() : KeyAction::make_page_prev();
    ParsedSnapshot snapshot;
    if (dispatchKeyAction(ic, state, action, secure, snapshot)) {
        applySnapshot(ic, state, snapshot);
    } else {
        clearInputPanel(ic, state);
    }
}

void TigerEngine::keyEvent(const fcitx::InputMethodEntry&, fcitx::KeyEvent& keyEvent) {
    if (keyEvent.isRelease()) return;
    auto* ic = keyEvent.inputContext();
    auto* state = ic->propertyFor(&factory_);

    const fcitx::KeyStates mods{fcitx::KeyState::Ctrl, fcitx::KeyState::Alt, fcitx::KeyState::Super};
    if (keyEvent.rawKey().states().testAny(mods)) return;

    if (ic->capabilityFlags().test(fcitx::CapabilityFlag::Password)) {
        if (state->hasPreedit()) {
            ParsedSnapshot ignored;
            (void)dispatchKeyAction(ic, state, KeyAction::make_escape(), true, ignored);
            clearInputPanel(ic, state);
        }
        return;
    }

    if (!ipc_.can_attempt_connect()) {
        if (state->hasPreedit()) clearInputPanel(ic, state);
        return;
    }

    const bool was_composing = state->hasPreedit();
    const std::optional<KeyAction> action = map_key_event(keyEvent, state);
    if (!action.has_value()) return;

    if (!was_composing) {
        syncSurroundingContext(ic, state);
    }
    ParsedSnapshot snapshot;
    if (!dispatchKeyAction(ic, state, *action, false, snapshot)) {
        if (state->hasPreedit()) clearInputPanel(ic, state);
        return;
    }
    keyEvent.filterAndAccept();
    applySnapshot(ic, state, snapshot);
}

}  // namespace tiger

FCITX_ADDON_FACTORY(tiger::TigerEngineFactory);
