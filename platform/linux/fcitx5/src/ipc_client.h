#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace tiger {

/// Hard upper bound on a single IPC frame payload (4 MiB), matching `tiger-ipc`.
inline constexpr std::size_t kMaxFrameBytes = 4 * 1024 * 1024;

/// Default socket I/O timeout in milliseconds.
inline constexpr int kDefaultTimeoutMs = 2000;

/// Visual segment of the inline preedit line from `SessionSnapshot.preedit_segments`.
struct PreeditSegment {
    std::string display;
    std::string raw;
    bool frozen = false;
    std::string style;
    std::optional<std::string> badge;
};

/// Candidate entry from `SessionSnapshot.candidates`.
struct CandidateItem {
    std::string text;
    std::optional<std::string> comment;
};

/// Parsed subset of `tiger_types::SessionSnapshot` needed by the Fcitx5 engine.
struct ParsedSnapshot {
    std::optional<std::string> committed;
    std::string raw_display;
    std::string mode;
    std::vector<PreeditSegment> preedit_segments;
    std::vector<CandidateItem> candidates;
};

/// Parsed `Pong` response from `tiger-mixed-ime-daemon`.
struct PongInfo {
    uint32_t protocol_version = 0;
    bool has_fivegram = false;
    std::size_t active_sessions = 0;
};

/// Keystroke action types matching `tiger_types::KeyAction`.
enum class KeyActionType {
    Char,
    Backspace,
    Space,
    Enter,
    Escape,
    SelectCandidate,
};

/// Keystroke action payload sent in `ProcessKey`.
struct KeyAction {
    KeyActionType type = KeyActionType::Char;
    std::string ch;
    std::size_t index = 0;

    static KeyAction make_char(std::string utf8_char) {
        KeyAction a;
        a.type = KeyActionType::Char;
        a.ch = std::move(utf8_char);
        return a;
    }

    static KeyAction make_backspace() {
        KeyAction a;
        a.type = KeyActionType::Backspace;
        return a;
    }

    static KeyAction make_space() {
        KeyAction a;
        a.type = KeyActionType::Space;
        return a;
    }

    static KeyAction make_enter() {
        KeyAction a;
        a.type = KeyActionType::Enter;
        return a;
    }

    static KeyAction make_escape() {
        KeyAction a;
        a.type = KeyActionType::Escape;
        return a;
    }

    static KeyAction make_select_candidate(std::size_t one_based_index) {
        KeyAction a;
        a.type = KeyActionType::SelectCandidate;
        a.index = one_based_index;
        return a;
    }
};

/// Resolves the default Unix domain socket path:
/// `$XDG_RUNTIME_DIR/tiger-mixed-ime.sock` (fallback `/tmp/tiger-mixed-ime.sock`).
std::string default_socket_path();

/// Escapes a UTF-8 string for inclusion inside JSON double quotes (without surrounding quotes).
std::string json_escape(const std::string& input);

/// Request JSON builders matching `tiger_ipc::IpcRequest`.
std::string build_ping_request();
std::string build_create_session_request(const std::string& app_id);
std::string build_destroy_session_request(uint64_t session_id);
std::string build_process_key_request(uint64_t session_id,
                                      const KeyAction& action,
                                      bool secure_input);
std::string build_sync_context_request(uint64_t session_id,
                                       const std::string& surrounding_left);

/// Response JSON parsers matching `tiger_ipc::IpcResponse`.
bool parse_pong_response(const std::string& json_str,
                         PongInfo& out,
                         std::string* error = nullptr);
bool parse_session_created_response(const std::string& json_str,
                                    uint64_t& session_id,
                                    std::string* error = nullptr);
bool parse_ok_response(const std::string& json_str,
                       std::string* error = nullptr);
bool parse_snapshot_response(const std::string& json_str,
                             ParsedSnapshot& out,
                             std::string* error = nullptr);

/// Low-level 4-byte little-endian length-prefixed framing over a POSIX fd.
bool write_frame_fd(int fd, const std::string& payload, std::string* error = nullptr);
bool read_frame_fd(int fd, std::string& out_payload, std::string* error = nullptr);

/// Synchronous POSIX Unix domain socket IPC client for `tiger-mixed-ime-daemon`.
/// Zero external dependencies beyond POSIX sockets and C++17 stdlib.
class IpcClient {
public:
    explicit IpcClient(std::string socket_path = default_socket_path(),
                       int timeout_ms = kDefaultTimeoutMs);
    ~IpcClient();

    IpcClient(const IpcClient&) = delete;
    IpcClient& operator=(const IpcClient&) = delete;
    IpcClient(IpcClient&& other) noexcept;
    IpcClient& operator=(IpcClient&& other) noexcept;

    const std::string& socket_path() const noexcept { return socket_path_; }
    bool is_connected() const noexcept { return fd_ >= 0; }

    bool connect(std::string* error = nullptr);
    void disconnect() noexcept;

    /// Sends a raw JSON request frame and receives a raw JSON response frame.
    /// Automatically connects lazily and retries once on broken pipe / peer reset.
    bool send_request(const std::string& request_json,
                      std::string& response_json,
                      std::string* error = nullptr);

    /// High-level typed RPC methods.
    bool ping(PongInfo& out, std::string* error = nullptr);
    bool create_session(const std::string& app_id,
                        uint64_t& session_id,
                        std::string* error = nullptr);
    bool destroy_session(uint64_t session_id, std::string* error = nullptr);
    bool process_key(uint64_t session_id,
                     const KeyAction& action,
                     bool secure_input,
                     ParsedSnapshot& out,
                     std::string* error = nullptr);
    bool sync_context(uint64_t session_id,
                      const std::string& surrounding_left,
                      std::string* error = nullptr);

private:
    bool send_once(const std::string& request_json,
                   std::string& response_json,
                   std::string* error);

    std::string socket_path_;
    int timeout_ms_ = kDefaultTimeoutMs;
    int fd_ = -1;
};

}  // namespace tiger
