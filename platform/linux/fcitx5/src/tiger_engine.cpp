#include "tiger_engine.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <utility>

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

constexpr std::size_t kMaxCandidates = 8;
constexpr std::size_t kMaxSurroundingCodepoints = 64;

/// Candidate word wired back to `TigerEngine::selectCandidate`.
class TigerCandidateWord : public fcitx::CandidateWord {
public:
    TigerCandidateWord(TigerEngine* engine,
                       std::size_t one_based_index,
                       const std::string& text,
                       const std::optional<std::string>& comment)
        : engine_(engine), index_(one_based_index) {
        setText(fcitx::Text(text));
        if (comment.has_value() && !comment->empty()) {
            setComment(fcitx::Text(*comment));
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

/// Encodes a single Unicode codepoint into a UTF-8 string.
std::string codepoint_to_utf8(uint32_t cp) {
    std::string out;
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

/// Extracts up to `kMaxSurroundingCodepoints` UTF-8 codepoints immediately left of `cursor`.
std::string extract_left_surrounding(const std::string& utf8_text, unsigned int cursor) {
    if (utf8_text.empty() || cursor == 0) {
        return {};
    }

    std::vector<std::size_t> char_offsets;
    char_offsets.reserve(std::min<std::size_t>(utf8_text.size(), cursor) + 1);

    std::size_t byte_pos = 0;
    unsigned int cp_count = 0;
    while (byte_pos < utf8_text.size() && cp_count < cursor) {
        char_offsets.push_back(byte_pos);
        const unsigned char b = static_cast<unsigned char>(utf8_text[byte_pos]);
        std::size_t step = 1;
        if ((b & 0x80u) == 0) {
            step = 1;
        } else if ((b & 0xE0u) == 0xC0u) {
            step = 2;
        } else if ((b & 0xF0u) == 0xE0u) {
            step = 3;
        } else if ((b & 0xF8u) == 0xF0u) {
            step = 4;
        }
        byte_pos = std::min(utf8_text.size(), byte_pos + step);
        ++cp_count;
    }

    if (char_offsets.empty()) {
        return {};
    }
    const std::size_t start_idx =
        char_offsets.size() > kMaxSurroundingCodepoints
            ? char_offsets.size() - kMaxSurroundingCodepoints
            : 0;
    const std::size_t start_byte = char_offsets[start_idx];
    return utf8_text.substr(start_byte, byte_pos - start_byte);
}

bool is_idle_trigger_char(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) {
        return true;
    }
    switch (cp) {
        case '\'':
        case ';':
        case '`':
        case '/':
        case ',':
        case '.':
        case '?':
        case '!':
        case ':':
        case '"':
        case '(':
        case ')':
        case '[':
        case ']':
        case '<':
        case '>':
            return true;
        default:
            return false;
    }
}

/// Maps an Fcitx5 KeyEvent to a `tiger::KeyAction`, or `std::nullopt` to pass through.
std::optional<KeyAction> map_key_event(const fcitx::KeyEvent& keyEvent,
                                       const TigerContextState* state) {
    const fcitx::KeySym sym = keyEvent.key().sym();
    const bool composing = state->hasPreedit();

    switch (sym) {
        case FcitxKey_BackSpace:
            return composing ? std::optional<KeyAction>(KeyAction::make_backspace())
                             : std::nullopt;
        case FcitxKey_space:
            return composing ? std::optional<KeyAction>(KeyAction::make_space())
                             : std::nullopt;
        case FcitxKey_Return:
        case FcitxKey_KP_Enter:
            return composing ? std::optional<KeyAction>(KeyAction::make_enter())
                             : std::nullopt;
        case FcitxKey_Escape:
            return composing ? std::optional<KeyAction>(KeyAction::make_escape())
                             : std::nullopt;
        default:
            break;
    }

    const uint32_t cp = fcitx::Key::keySymToUnicode(sym);
    if (cp < 0x21u || cp > 0x7Eu) {
        return std::nullopt;
    }

    // Digit keys: select candidate #1..#8 while composing in Chinese/mixed/reverse-lookup modes;
    // type literal digits inside verbatim/cap spans; pass through when idle.
    if (cp >= '0' && cp <= '9') {
        if (!composing) {
            return std::nullopt;
        }
        const bool verbatim_or_cap =
            (state->mode() == "verbatim_span" || state->mode() == "cap_span");
        if (!verbatim_or_cap && cp >= '1' && cp <= '8') {
            const std::size_t idx = static_cast<std::size_t>(cp - '0');
            if (idx <= state->candidateCount()) {
                return KeyAction::make_select_candidate(idx);
            }
        }
        return KeyAction::make_char(codepoint_to_utf8(cp));
    }

    if (composing || is_idle_trigger_char(cp)) {
        return KeyAction::make_char(codepoint_to_utf8(cp));
    }

    return std::nullopt;
}

}  // namespace

TigerContextState::TigerContextState(TigerEngine* engine, fcitx::InputContext* ic)
    : engine_(engine), ic_(ic) {}

TigerContextState::~TigerContextState() {
    if (engine_ != nullptr && session_id_ != 0) {
        engine_->destroySession(session_id_);
        session_id_ = 0;
    }
}

TigerEngine::TigerEngine(fcitx::Instance* instance)
    : instance_(instance),
      ipc_(default_socket_path()),
      selection_keys_{
          fcitx::Key(FcitxKey_1),
          fcitx::Key(FcitxKey_2),
          fcitx::Key(FcitxKey_3),
          fcitx::Key(FcitxKey_4),
          fcitx::Key(FcitxKey_5),
          fcitx::Key(FcitxKey_6),
          fcitx::Key(FcitxKey_7),
          fcitx::Key(FcitxKey_8),
      },
      factory_([this](fcitx::InputContext& ic) {
          return new TigerContextState(this, &ic);
      }) {
    instance_->inputContextManager().registerProperty("tigerState", &factory_);
}

bool TigerEngine::ensureSession(fcitx::InputContext* ic, TigerContextState* state) {
    if (state->sessionId() != 0) {
        return true;
    }
    uint64_t sid = 0;
    std::string err;
    if (!ipc_.create_session(ic->program(), sid, &err)) {
        FCITX_WARN() << "tiger-mixed-ime: create_session failed: " << err;
        return false;
    }
    state->setSessionId(sid);
    return true;
}

void TigerEngine::destroySession(uint64_t session_id) {
    if (session_id == 0) {
        return;
    }
    std::string err;
    if (!ipc_.destroy_session(session_id, &err)) {
        FCITX_DEBUG() << "tiger-mixed-ime: destroy_session(" << session_id
                      << ") ignored error: " << err;
    }
}

void TigerEngine::syncSurroundingContext(fcitx::InputContext* ic, TigerContextState* state) {
    if (!ic->capabilityFlags().test(fcitx::CapabilityFlag::SurroundingText)) {
        return;
    }
    const auto& surrounding = ic->surroundingText();
    if (!surrounding.isValid()) {
        return;
    }
    const std::string left =
        extract_left_surrounding(surrounding.text(), surrounding.cursor());
    if (left == state->lastSurroundingLeft()) {
        return;
    }
    if (!ensureSession(ic, state)) {
        return;
    }
    std::string err;
    if (ipc_.sync_context(state->sessionId(), left, &err)) {
        state->setLastSurroundingLeft(left);
    } else {
        FCITX_DEBUG() << "tiger-mixed-ime: sync_context failed: " << err;
    }
}

bool TigerEngine::dispatchKeyAction(fcitx::InputContext* ic,
                                    TigerContextState* state,
                                    const KeyAction& action,
                                    bool secure_input,
                                    ParsedSnapshot& out_snapshot) {
    if (!ensureSession(ic, state)) {
        return false;
    }

    std::string err;
    if (ipc_.process_key(state->sessionId(), action, secure_input, out_snapshot, &err)) {
        return true;
    }

    // If `tiger-mixed-ime-daemon` restarted, our cached session_id may have expired.
    // Re-create the session once and retry the key action.
    state->setSessionId(0);
    if (!ensureSession(ic, state)) {
        FCITX_WARN() << "tiger-mixed-ime: process_key failed and session recovery failed: " << err;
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
    }

    fcitx::Text preedit;
    for (const PreeditSegment& seg : snapshot.preedit_segments) {
        const fcitx::TextFormatFlags flags =
            seg.frozen ? fcitx::TextFormatFlag::None : fcitx::TextFormatFlag::Underline;
        preedit.append(seg.display, flags);
    }
    if (preedit.empty() && !snapshot.raw_display.empty()) {
        preedit.append(snapshot.raw_display, fcitx::TextFormatFlag::Underline);
    }
    preedit.setCursor(static_cast<int>(preedit.textLength()));

    auto& panel = ic->inputPanel();
    panel.reset();
    if (ic->capabilityFlags().test(fcitx::CapabilityFlag::Preedit)) {
        panel.setClientPreedit(preedit);
    } else {
        panel.setPreedit(preedit);
    }

    const std::size_t count = std::min(snapshot.candidates.size(), kMaxCandidates);
    if (count > 0) {
        auto candidate_list = std::make_unique<fcitx::CommonCandidateList>();
        candidate_list->setSelectionKey(selection_keys_);
        candidate_list->setPageSize(static_cast<int>(kMaxCandidates));
        candidate_list->setLayoutHint(fcitx::CandidateLayoutHint::Horizontal);
        for (std::size_t i = 0; i < count; ++i) {
            const CandidateItem& cand = snapshot.candidates[i];
            candidate_list->append<TigerCandidateWord>(
                this, i + 1, cand.text, cand.comment);
        }
        candidate_list->setGlobalCursorIndex(0);
        panel.setCandidateList(std::move(candidate_list));
    }

    const bool has_preedit =
        !snapshot.preedit_segments.empty() || !snapshot.raw_display.empty();
    state->setHasPreedit(has_preedit);
    state->setMode(snapshot.mode.empty() ? "idle" : snapshot.mode);
    state->setCandidateCount(count);

    ic->updatePreedit();
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
}

void TigerEngine::clearInputPanel(fcitx::InputContext* ic, TigerContextState* state) {
    state->clearLocalState();
    ic->inputPanel().reset();
    ic->updatePreedit();
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
}

void TigerEngine::activate(const fcitx::InputMethodEntry& /*entry*/,
                           fcitx::InputContextEvent& event) {
    auto* ic = event.inputContext();
    auto* state = ic->propertyFor(&factory_);
    if (!ic->capabilityFlags().test(fcitx::CapabilityFlag::Password)) {
        ensureSession(ic, state);
        syncSurroundingContext(ic, state);
    }
}

void TigerEngine::deactivate(const fcitx::InputMethodEntry& entry,
                             fcitx::InputContextEvent& event) {
    reset(entry, event);
}

void TigerEngine::reset(const fcitx::InputMethodEntry& /*entry*/,
                        fcitx::InputContextEvent& event) {
    auto* ic = event.inputContext();
    auto* state = ic->propertyFor(&factory_);
    if (state->hasPreedit() && state->sessionId() != 0) {
        ParsedSnapshot ignored;
        const bool secure_input =
            ic->capabilityFlags().test(fcitx::CapabilityFlag::Password);
        (void)dispatchKeyAction(ic, state, KeyAction::make_escape(), secure_input, ignored);
    }
    clearInputPanel(ic, state);
}

void TigerEngine::selectCandidate(fcitx::InputContext* ic, std::size_t one_based_index) {
    auto* state = ic->propertyFor(&factory_);
    const bool secure_input =
        ic->capabilityFlags().test(fcitx::CapabilityFlag::Password);
    ParsedSnapshot snapshot;
    if (dispatchKeyAction(ic,
                          state,
                          KeyAction::make_select_candidate(one_based_index),
                          secure_input,
                          snapshot)) {
        applySnapshot(ic, state, snapshot);
    } else {
        clearInputPanel(ic, state);
    }
}

void TigerEngine::keyEvent(const fcitx::InputMethodEntry& /*entry*/,
                           fcitx::KeyEvent& keyEvent) {
    if (keyEvent.isRelease()) {
        return;
    }

    auto* ic = keyEvent.inputContext();
    auto* state = ic->propertyFor(&factory_);

    // Always pass through Ctrl / Alt / Super shortcuts unmodified.
    const fcitx::KeyStates passthrough_mods{
        fcitx::KeyState::Ctrl,
        fcitx::KeyState::Alt,
        fcitx::KeyState::Super,
    };
    if (keyEvent.rawKey().states().testAny(passthrough_mods)) {
        return;
    }

    // Pass through password / secure-input fields without buffering or learning keystrokes.
    const bool secure_input =
        ic->capabilityFlags().test(fcitx::CapabilityFlag::Password);
    if (secure_input) {
        if (state->hasPreedit()) {
            ParsedSnapshot ignored;
            (void)dispatchKeyAction(ic, state, KeyAction::make_escape(), true, ignored);
            clearInputPanel(ic, state);
        }
        return;
    }

    // Candidate paging (`PageDown`/`=` -> page_next, `PageUp`/`-` -> page_prev) while composing.
    if (state->hasPreedit()) {
        const fcitx::KeySym sym = keyEvent.key().sym();
        const bool verbatim_or_cap =
            (state->mode() == "verbatim_span" || state->mode() == "cap_span");
        const char* page_action_type = nullptr;
        if (sym == FcitxKey_Page_Down || (!verbatim_or_cap && sym == FcitxKey_equal)) {
            page_action_type = "page_next";
        } else if (sym == FcitxKey_Page_Up || (!verbatim_or_cap && sym == FcitxKey_minus)) {
            page_action_type = "page_prev";
        }
        if (page_action_type != nullptr) {
            if (!ensureSession(ic, state)) {
                return;
            }
            auto send_page = [&](ParsedSnapshot& out_snap, std::string& out_err) -> bool {
                const std::string req =
                    std::string(R"({"op":"process_key","session_id":)") +
                    std::to_string(state->sessionId()) +
                    R"(,"action":{"type":")" + page_action_type +
                    R"("},"secure_input":false})";
                std::string resp;
                if (!ipc_.send_request(req, resp, &out_err)) {
                    return false;
                }
                return parse_snapshot_response(resp, out_snap, &out_err);
            };

            ParsedSnapshot snapshot;
            std::string err;
            bool ok = send_page(snapshot, err);
            if (!ok) {
                state->setSessionId(0);
                if (ensureSession(ic, state)) {
                    std::string retry_err;
                    ok = send_page(snapshot, retry_err);
                }
            }
            if (!ok) {
                clearInputPanel(ic, state);
                return;
            }
            keyEvent.filterAndAccept();
            applySnapshot(ic, state, snapshot);
            return;
        }
    }

    const std::optional<KeyAction> action = map_key_event(keyEvent, state);
    if (!action.has_value()) {
        return;
    }

    syncSurroundingContext(ic, state);

    ParsedSnapshot snapshot;
    if (!dispatchKeyAction(ic, state, *action, secure_input, snapshot)) {
        // Graceful fallback when `tiger-mixed-ime-daemon` is unavailable: clear UI and pass key through.
        if (state->hasPreedit()) {
            clearInputPanel(ic, state);
        }
        return;
    }

    keyEvent.filterAndAccept();
    applySnapshot(ic, state, snapshot);
}

}  // namespace tiger

FCITX_ADDON_FACTORY(tiger::TigerEngineFactory);
