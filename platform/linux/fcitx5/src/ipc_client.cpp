#include "ipc_client.h"

#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <utility>

#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

namespace tiger {

namespace {

void set_error(std::string* out, const std::string& msg) {
    if (out != nullptr) {
        *out = msg;
    }
}

bool write_all_fd(int fd, const uint8_t* data, std::size_t len, std::string* error) {
    std::size_t written = 0;
    while (written < len) {
        ssize_t n = 0;
#ifdef MSG_NOSIGNAL
        n = ::send(fd, data + written, len - written, MSG_NOSIGNAL);
#else
        n = ::write(fd, data + written, len - written);
#endif
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            set_error(error, std::string("IPC write error: ") + std::strerror(errno));
            return false;
        }
        if (n == 0) {
            set_error(error, "IPC write error: peer closed connection");
            return false;
        }
        written += static_cast<std::size_t>(n);
    }
    return true;
}

bool read_exact_fd(int fd, uint8_t* buf, std::size_t len, std::string* error) {
    std::size_t offset = 0;
    while (offset < len) {
        const ssize_t n = ::read(fd, buf + offset, len - offset);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            set_error(error, std::string("IPC read error: ") + std::strerror(errno));
            return false;
        }
        if (n == 0) {
            set_error(error, "IPC read error: unexpected EOF");
            return false;
        }
        offset += static_cast<std::size_t>(n);
    }
    return true;
}

// ============================================================================
// Minimal zero-dependency recursive-descent JSON parser (C++17)
// ============================================================================

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    uint64_t uint_val = 0;
    bool has_uint = false;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    const JsonValue* get(const std::string& key) const {
        if (type != Type::Object) {
            return nullptr;
        }
        const auto it = obj_val.find(key);
        return it == obj_val.end() ? nullptr : &it->second;
    }
};

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : src_(src) {}

    bool parse(JsonValue& out, std::string* error) {
        skip_ws();
        if (!parse_value(out, 0, error)) {
            return false;
        }
        skip_ws();
        if (pos_ != src_.size()) {
            set_error(error, "JSON parse error: trailing characters");
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 64;

    void skip_ws() {
        while (pos_ < src_.size()) {
            const unsigned char c = static_cast<unsigned char>(src_[pos_]);
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(JsonValue& out, int depth, std::string* error) {
        if (depth > kMaxDepth) {
            set_error(error, "JSON parse error: max nesting depth exceeded");
            return false;
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            set_error(error, "JSON parse error: unexpected end of input");
            return false;
        }
        const char c = src_[pos_];
        if (c == '{') {
            return parse_object(out, depth + 1, error);
        }
        if (c == '[') {
            return parse_array(out, depth + 1, error);
        }
        if (c == '"') {
            out = JsonValue{};
            out.type = JsonValue::Type::String;
            return parse_string(out.str_val, error);
        }
        if (c == 't') {
            if (src_.compare(pos_, 4, "true") == 0) {
                pos_ += 4;
                out = JsonValue{};
                out.type = JsonValue::Type::Bool;
                out.bool_val = true;
                return true;
            }
            set_error(error, "JSON parse error: invalid literal");
            return false;
        }
        if (c == 'f') {
            if (src_.compare(pos_, 5, "false") == 0) {
                pos_ += 5;
                out = JsonValue{};
                out.type = JsonValue::Type::Bool;
                out.bool_val = false;
                return true;
            }
            set_error(error, "JSON parse error: invalid literal");
            return false;
        }
        if (c == 'n') {
            if (src_.compare(pos_, 4, "null") == 0) {
                pos_ += 4;
                out = JsonValue{};
                out.type = JsonValue::Type::Null;
                return true;
            }
            set_error(error, "JSON parse error: invalid literal");
            return false;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out, error);
        }
        set_error(error, "JSON parse error: unexpected token");
        return false;
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > src_.size()) {
            return false;
        }
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_ + static_cast<std::size_t>(i)];
            val <<= 4;
            if (c >= '0' && c <= '9') {
                val |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                val |= static_cast<uint32_t>(10 + (c - 'a'));
            } else if (c >= 'A' && c <= 'F') {
                val |= static_cast<uint32_t>(10 + (c - 'A'));
            } else {
                return false;
            }
        }
        pos_ += 4;
        out = val;
        return true;
    }

    bool parse_string(std::string& out, std::string* error) {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            set_error(error, "JSON parse error: expected '\"'");
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    set_error(error, "JSON parse error: truncated escape");
                    return false;
                }
                const char esc = src_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) {
                            set_error(error, "JSON parse error: invalid \\uXXXX escape");
                            return false;
                        }
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            // High surrogate; expect low surrogate \uDC00..\uDFFF.
                            if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                uint32_t low = 0;
                                if (!parse_hex4(low) || low < 0xDC00 || low > 0xDFFF) {
                                    set_error(error, "JSON parse error: invalid surrogate pair");
                                    return false;
                                }
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            } else {
                                set_error(error, "JSON parse error: unpaired high surrogate");
                                return false;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        set_error(error, "JSON parse error: unknown escape sequence");
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        set_error(error, "JSON parse error: unterminated string");
        return false;
    }

    bool parse_number(JsonValue& out, std::string* error) {
        const std::size_t start = pos_;
        bool is_negative = false;
        bool is_float = false;

        if (src_[pos_] == '-') {
            is_negative = true;
            ++pos_;
        }
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            set_error(error, "JSON parse error: invalid number");
            return false;
        }
        if (src_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                set_error(error, "JSON parse error: invalid fraction in number");
                return false;
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                set_error(error, "JSON parse error: invalid exponent in number");
                return false;
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }

        const std::string token = src_.substr(start, pos_ - start);
        out = JsonValue{};
        out.type = JsonValue::Type::Number;

        char* end_ptr = nullptr;
        errno = 0;
        out.num_val = std::strtod(token.c_str(), &end_ptr);
        if (errno != 0 || end_ptr != token.c_str() + token.size()) {
            set_error(error, "JSON parse error: number out of range");
            return false;
        }
        if (!is_negative && !is_float) {
            errno = 0;
            char* uend = nullptr;
            const unsigned long long uv = std::strtoull(token.c_str(), &uend, 10);
            if (errno == 0 && uend == token.c_str() + token.size()) {
                out.uint_val = static_cast<uint64_t>(uv);
                out.has_uint = true;
            }
        }
        return true;
    }

    bool parse_array(JsonValue& out, int depth, std::string* error) {
        ++pos_;  // skip '['
        out = JsonValue{};
        out.type = JsonValue::Type::Array;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            JsonValue elem;
            if (!parse_value(elem, depth, error)) {
                return false;
            }
            out.arr_val.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= src_.size()) {
                set_error(error, "JSON parse error: unterminated array");
                return false;
            }
            if (src_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (src_[pos_] != ',') {
                set_error(error, "JSON parse error: expected ',' or ']' in array");
                return false;
            }
            ++pos_;
        }
    }

    bool parse_object(JsonValue& out, int depth, std::string* error) {
        ++pos_;  // skip '{'
        out = JsonValue{};
        out.type = JsonValue::Type::Object;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, error)) {
                return false;
            }
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                set_error(error, "JSON parse error: expected ':' in object");
                return false;
            }
            ++pos_;
            JsonValue val;
            if (!parse_value(val, depth, error)) {
                return false;
            }
            out.obj_val[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ >= src_.size()) {
                set_error(error, "JSON parse error: unterminated object");
                return false;
            }
            if (src_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (src_[pos_] != ',') {
                set_error(error, "JSON parse error: expected ',' or '}' in object");
                return false;
            }
            ++pos_;
        }
    }

    const std::string& src_;
    std::size_t pos_ = 0;
};

bool check_status_and_extract(const std::string& json_str,
                              const char* expected_status,
                              JsonValue& root,
                              std::string* error) {
    JsonParser parser(json_str);
    if (!parser.parse(root, error)) {
        return false;
    }
    if (root.type != JsonValue::Type::Object) {
        set_error(error, "IPC response is not a JSON object");
        return false;
    }
    const JsonValue* status = root.get("status");
    if (status == nullptr || status->type != JsonValue::Type::String) {
        set_error(error, "IPC response missing string 'status' field");
        return false;
    }
    if (status->str_val == "error") {
        const JsonValue* msg = root.get("message");
        if (msg != nullptr && msg->type == JsonValue::Type::String) {
            set_error(error, "daemon error: " + msg->str_val);
        } else {
            set_error(error, "daemon returned error status");
        }
        return false;
    }
    if (status->str_val != expected_status) {
        set_error(error,
                  std::string("unexpected IPC response status: expected '") +
                      expected_status + "', got '" + status->str_val + "'");
        return false;
    }
    return true;
}

}  // namespace

std::string default_socket_path() {
    const char* xdg = std::getenv("XDG_RUNTIME_DIR");
    if (xdg != nullptr) {
        std::string dir(xdg);
        while (!dir.empty() && std::isspace(static_cast<unsigned char>(dir.front()))) {
            dir.erase(dir.begin());
        }
        while (!dir.empty() && std::isspace(static_cast<unsigned char>(dir.back()))) {
            dir.pop_back();
        }
        while (!dir.empty() && dir.back() == '/') {
            dir.pop_back();
        }
        if (!dir.empty()) {
            return dir + "/tiger-mixed-ime.sock";
        }
    }
    return "/tmp/tiger-mixed-ime.sock";
}

std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (unsigned char c : input) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string build_ping_request() {
    return R"({"op":"ping"})";
}

std::string build_create_session_request(const std::string& app_id) {
    if (app_id.empty()) {
        return R"({"op":"create_session","app_id":null})";
    }
    return R"({"op":"create_session","app_id":")" + json_escape(app_id) + R"("})";
}

std::string build_destroy_session_request(uint64_t session_id) {
    return R"({"op":"destroy_session","session_id":)" + std::to_string(session_id) + "}";
}

std::string build_process_key_request(uint64_t session_id,
                                      const KeyAction& action,
                                      bool secure_input) {
    std::string action_json;
    switch (action.type) {
        case KeyActionType::Char:
            action_json = R"({"type":"char","ch":")" + json_escape(action.ch) + R"("})";
            break;
        case KeyActionType::Backspace:
            action_json = R"({"type":"backspace"})";
            break;
        case KeyActionType::Space:
            action_json = R"({"type":"space"})";
            break;
        case KeyActionType::Enter:
            action_json = R"({"type":"enter"})";
            break;
        case KeyActionType::Escape:
            action_json = R"({"type":"escape"})";
            break;
        case KeyActionType::SelectCandidate:
            action_json = R"({"type":"select_candidate","index":)" +
                          std::to_string(action.index) + "}";
            break;
    }

    return R"({"op":"process_key","session_id":)" + std::to_string(session_id) +
           R"(,"action":)" + action_json +
           R"(,"secure_input":)" + (secure_input ? "true" : "false") + "}";
}

std::string build_sync_context_request(uint64_t session_id,
                                       const std::string& surrounding_left) {
    return R"({"op":"sync_context","session_id":)" + std::to_string(session_id) +
           R"(,"surrounding_left":")" + json_escape(surrounding_left) + R"("})";
}

bool parse_pong_response(const std::string& json_str,
                         PongInfo& out,
                         std::string* error) {
    JsonValue root;
    if (!check_status_and_extract(json_str, "pong", root, error)) {
        return false;
    }
    const JsonValue* pv = root.get("protocol_version");
    const JsonValue* fg = root.get("has_fivegram");
    const JsonValue* as = root.get("active_sessions");
    if (pv == nullptr || !pv->has_uint ||
        fg == nullptr || fg->type != JsonValue::Type::Bool ||
        as == nullptr || !as->has_uint) {
        set_error(error, "Pong response missing required fields");
        return false;
    }
    out.protocol_version = static_cast<uint32_t>(pv->uint_val);
    out.has_fivegram = fg->bool_val;
    out.active_sessions = static_cast<std::size_t>(as->uint_val);
    return true;
}

bool parse_session_created_response(const std::string& json_str,
                                    uint64_t& session_id,
                                    std::string* error) {
    JsonValue root;
    if (!check_status_and_extract(json_str, "session_created", root, error)) {
        return false;
    }
    const JsonValue* sid = root.get("session_id");
    if (sid == nullptr || !sid->has_uint) {
        set_error(error, "SessionCreated response missing uint 'session_id'");
        return false;
    }
    session_id = sid->uint_val;
    return true;
}

bool parse_ok_response(const std::string& json_str, std::string* error) {
    JsonValue root;
    return check_status_and_extract(json_str, "ok", root, error);
}

bool parse_snapshot_response(const std::string& json_str,
                             ParsedSnapshot& out,
                             std::string* error) {
    JsonValue root;
    if (!check_status_and_extract(json_str, "snapshot", root, error)) {
        return false;
    }
    const JsonValue* snap = root.get("snapshot");
    if (snap == nullptr || snap->type != JsonValue::Type::Object) {
        set_error(error, "Snapshot response missing object 'snapshot'");
        return false;
    }

    out = ParsedSnapshot{};

    if (const JsonValue* committed = snap->get("committed")) {
        if (committed->type == JsonValue::Type::String) {
            out.committed = committed->str_val;
        }
    }
    if (const JsonValue* raw_display = snap->get("raw_display")) {
        if (raw_display->type == JsonValue::Type::String) {
            out.raw_display = raw_display->str_val;
        }
    }
    if (const JsonValue* mode = snap->get("mode")) {
        if (mode->type == JsonValue::Type::String) {
            out.mode = mode->str_val;
        }
    }

    if (const JsonValue* segs = snap->get("preedit_segments")) {
        if (segs->type == JsonValue::Type::Array) {
            out.preedit_segments.reserve(segs->arr_val.size());
            for (const JsonValue& item : segs->arr_val) {
                if (item.type != JsonValue::Type::Object) {
                    continue;
                }
                PreeditSegment seg;
                if (const JsonValue* v = item.get("display");
                    v != nullptr && v->type == JsonValue::Type::String) {
                    seg.display = v->str_val;
                }
                if (const JsonValue* v = item.get("raw");
                    v != nullptr && v->type == JsonValue::Type::String) {
                    seg.raw = v->str_val;
                }
                if (const JsonValue* v = item.get("frozen");
                    v != nullptr && v->type == JsonValue::Type::Bool) {
                    seg.frozen = v->bool_val;
                }
                if (const JsonValue* v = item.get("style");
                    v != nullptr && v->type == JsonValue::Type::String) {
                    seg.style = v->str_val;
                }
                if (const JsonValue* v = item.get("badge");
                    v != nullptr && v->type == JsonValue::Type::String) {
                    seg.badge = v->str_val;
                }
                out.preedit_segments.push_back(std::move(seg));
            }
        }
    }

    if (const JsonValue* cands = snap->get("candidates")) {
        if (cands->type == JsonValue::Type::Array) {
            out.candidates.reserve(cands->arr_val.size());
            for (const JsonValue& item : cands->arr_val) {
                if (item.type != JsonValue::Type::Object) {
                    continue;
                }
                CandidateItem cand;
                if (const JsonValue* v = item.get("text");
                    v != nullptr && v->type == JsonValue::Type::String) {
                    cand.text = v->str_val;
                }
                if (const JsonValue* v = item.get("comment");
                    v != nullptr && v->type == JsonValue::Type::String) {
                    cand.comment = v->str_val;
                }
                out.candidates.push_back(std::move(cand));
            }
        }
    }

    return true;
}

bool write_frame_fd(int fd, const std::string& payload, std::string* error) {
    if (payload.empty() || payload.size() > kMaxFrameBytes) {
        set_error(error,
                  "Invalid IPC frame length for write: " + std::to_string(payload.size()));
        return false;
    }
    const uint32_t len = static_cast<uint32_t>(payload.size());
    const uint8_t hdr[4] = {
        static_cast<uint8_t>(len & 0xFFu),
        static_cast<uint8_t>((len >> 8) & 0xFFu),
        static_cast<uint8_t>((len >> 16) & 0xFFu),
        static_cast<uint8_t>((len >> 24) & 0xFFu),
    };
    if (!write_all_fd(fd, hdr, sizeof(hdr), error)) {
        return false;
    }
    return write_all_fd(fd,
                        reinterpret_cast<const uint8_t*>(payload.data()),
                        payload.size(),
                        error);
}

bool read_frame_fd(int fd, std::string& out_payload, std::string* error) {
    uint8_t hdr[4] = {0, 0, 0, 0};
    if (!read_exact_fd(fd, hdr, sizeof(hdr), error)) {
        return false;
    }
    const uint32_t len = static_cast<uint32_t>(hdr[0]) |
                         (static_cast<uint32_t>(hdr[1]) << 8) |
                         (static_cast<uint32_t>(hdr[2]) << 16) |
                         (static_cast<uint32_t>(hdr[3]) << 24);
    if (len == 0 || len > kMaxFrameBytes) {
        set_error(error, "Invalid IPC frame length: " + std::to_string(len));
        return false;
    }
    out_payload.resize(len);
    if (!read_exact_fd(fd, reinterpret_cast<uint8_t*>(out_payload.data()), len, error)) {
        out_payload.clear();
        return false;
    }
    return true;
}

IpcClient::IpcClient(std::string socket_path, int timeout_ms)
    : socket_path_(std::move(socket_path)), timeout_ms_(timeout_ms) {}

IpcClient::~IpcClient() {
    disconnect();
}

IpcClient::IpcClient(IpcClient&& other) noexcept
    : socket_path_(std::move(other.socket_path_)),
      timeout_ms_(other.timeout_ms_),
      fd_(other.fd_) {
    other.fd_ = -1;
}

IpcClient& IpcClient::operator=(IpcClient&& other) noexcept {
    if (this != &other) {
        disconnect();
        socket_path_ = std::move(other.socket_path_);
        timeout_ms_ = other.timeout_ms_;
        fd_ = other.fd_;
        other.fd_ = -1;
    }
    return *this;
}

bool IpcClient::connect(std::string* error) {
    if (fd_ >= 0) {
        return true;
    }

    struct sockaddr_un addr {};
    if (socket_path_.empty() || socket_path_.size() >= sizeof(addr.sun_path)) {
        set_error(error, "Invalid Unix socket path length: " + socket_path_);
        return false;
    }

    const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        set_error(error, std::string("socket() failed: ") + std::strerror(errno));
        return false;
    }

    if (timeout_ms_ > 0) {
        struct timeval tv {};
        tv.tv_sec = timeout_ms_ / 1000;
        tv.tv_usec = (timeout_ms_ % 1000) * 1000;
        (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }

#ifdef SO_NOSIGPIPE
    int one = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif

    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, socket_path_.c_str(), socket_path_.size() + 1);

    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
        const std::string err_msg =
            "Failed to connect to " + socket_path_ + ": " + std::strerror(errno);
        ::close(fd);
        set_error(error, err_msg);
        return false;
    }

    fd_ = fd;
    return true;
}

void IpcClient::disconnect() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool IpcClient::send_once(const std::string& request_json,
                          std::string& response_json,
                          std::string* error) {
    if (!write_frame_fd(fd_, request_json, error)) {
        disconnect();
        return false;
    }
    if (!read_frame_fd(fd_, response_json, error)) {
        disconnect();
        return false;
    }
    return true;
}

bool IpcClient::send_request(const std::string& request_json,
                             std::string& response_json,
                             std::string* error) {
    const bool was_connected = (fd_ >= 0);
    if (!was_connected) {
        if (!connect(error)) {
            return false;
        }
    }

    std::string first_err;
    if (send_once(request_json, response_json, &first_err)) {
        return true;
    }

    // If the connection was previously established and broke (e.g. daemon restart / broken pipe),
    // perform one lazy reconnect and retry.
    if (was_connected) {
        if (connect(error)) {
            return send_once(request_json, response_json, error);
        }
        return false;
    }

    set_error(error, first_err);
    return false;
}

bool IpcClient::ping(PongInfo& out, std::string* error) {
    std::string resp;
    if (!send_request(build_ping_request(), resp, error)) {
        return false;
    }
    return parse_pong_response(resp, out, error);
}

bool IpcClient::create_session(const std::string& app_id,
                               uint64_t& session_id,
                               std::string* error) {
    std::string resp;
    if (!send_request(build_create_session_request(app_id), resp, error)) {
        return false;
    }
    return parse_session_created_response(resp, session_id, error);
}

bool IpcClient::destroy_session(uint64_t session_id, std::string* error) {
    std::string resp;
    if (!send_request(build_destroy_session_request(session_id), resp, error)) {
        return false;
    }
    return parse_ok_response(resp, error);
}

bool IpcClient::process_key(uint64_t session_id,
                            const KeyAction& action,
                            bool secure_input,
                            ParsedSnapshot& out,
                            std::string* error) {
    std::string resp;
    if (!send_request(build_process_key_request(session_id, action, secure_input),
                      resp,
                      error)) {
        return false;
    }
    return parse_snapshot_response(resp, out, error);
}

bool IpcClient::sync_context(uint64_t session_id,
                             const std::string& surrounding_left,
                             std::string* error) {
    std::string resp;
    if (!send_request(build_sync_context_request(session_id, surrounding_left),
                      resp,
                      error)) {
        return false;
    }
    return parse_ok_response(resp, error);
}

}  // namespace tiger
