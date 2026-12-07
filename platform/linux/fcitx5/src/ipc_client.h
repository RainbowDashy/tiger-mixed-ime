#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace tiger {

inline constexpr std::size_t kMaxFrameBytes = 4 * 1024 * 1024;
inline constexpr int kDefaultTimeoutMs = 2000;
inline constexpr int kDefaultReconnectCooldownMs = 2000;

struct PreeditSegment { std::string display; };

struct CandidateItem {
    std::string text;
    std::optional<std::string> comment;
};

struct ParsedSnapshot {
    std::optional<std::string> committed;
    std::string raw_display;
    std::string mode;
    std::vector<PreeditSegment> preedit_segments;
    std::vector<CandidateItem> candidates;
    std::size_t page_index = 0;
    std::size_t total_pages = 1;
};

struct PongInfo {
    uint32_t protocol_version = 0;
    bool has_fivegram = false;
    std::size_t active_sessions = 0;
};

enum class KeyActionType {
    Char, Backspace, Space, Enter, Escape, SelectCandidate, PageNext, PagePrev,
};

struct KeyAction {
    KeyActionType type = KeyActionType::Char;
    std::string ch;
    std::size_t index = 0;

    static KeyAction make_char(std::string c) { return {KeyActionType::Char, std::move(c), 0}; }
    static KeyAction make_backspace() { return {KeyActionType::Backspace, {}, 0}; }
    static KeyAction make_space() { return {KeyActionType::Space, {}, 0}; }
    static KeyAction make_enter() { return {KeyActionType::Enter, {}, 0}; }
    static KeyAction make_escape() { return {KeyActionType::Escape, {}, 0}; }
    static KeyAction make_select_candidate(std::size_t idx) { return {KeyActionType::SelectCandidate, {}, idx}; }
    static KeyAction make_page_next() { return {KeyActionType::PageNext, {}, 0}; }
    static KeyAction make_page_prev() { return {KeyActionType::PagePrev, {}, 0}; }
};

void append_utf8(std::string& out, uint32_t cp);
std::string codepoint_to_utf8(uint32_t cp);
std::string default_socket_path();
std::string json_escape(const std::string& input);

std::string build_ping_request();
std::string build_create_session_request();
std::string build_destroy_session_request(uint64_t session_id);
std::string build_process_key_request(uint64_t session_id, const KeyAction& action, bool secure_input);
std::string build_sync_context_request(uint64_t session_id, const std::string& surrounding_left);

bool parse_pong_response(const std::string& json_str, PongInfo& out, std::string* error = nullptr);
bool parse_session_created_response(const std::string& json_str, uint64_t& session_id, std::string* error = nullptr);
bool parse_ok_response(const std::string& json_str, std::string* error = nullptr);
bool parse_snapshot_response(const std::string& json_str, ParsedSnapshot& out, std::string* error = nullptr);

bool write_frame_fd(int fd, const std::string& payload, std::string* error = nullptr);
bool read_frame_fd(int fd, std::string& out_payload, std::string* error = nullptr);

class IpcClient {
public:
    explicit IpcClient(std::string socket_path = default_socket_path(),
                       int timeout_ms = kDefaultTimeoutMs,
                       int reconnect_cooldown_ms = kDefaultReconnectCooldownMs);
    ~IpcClient();

    IpcClient(const IpcClient&) = delete;
    IpcClient& operator=(const IpcClient&) = delete;

    bool is_connected() const noexcept { return fd_ >= 0; }
    bool can_attempt_connect() const noexcept;
    bool connect(std::string* error = nullptr);
    void disconnect() noexcept;
    bool send_request(const std::string& request_json, std::string& response_json, std::string* error = nullptr);

    bool ping(PongInfo& out, std::string* error = nullptr);
    bool create_session(uint64_t& session_id, std::string* error = nullptr);
    bool destroy_session(uint64_t session_id, std::string* error = nullptr);
    bool process_key(uint64_t session_id, const KeyAction& action, bool secure_input, ParsedSnapshot& out, std::string* error = nullptr);
    bool sync_context(uint64_t session_id, const std::string& surrounding_left, std::string* error = nullptr);

private:
    bool send_once(const std::string& request_json, std::string& response_json, std::string* error);

    std::string socket_path_;
    int timeout_ms_ = kDefaultTimeoutMs;
    std::chrono::milliseconds reconnect_cooldown_{kDefaultReconnectCooldownMs};
    std::optional<std::chrono::steady_clock::time_point> last_connect_failure_;
    int fd_ = -1;
};

}  // namespace tiger
