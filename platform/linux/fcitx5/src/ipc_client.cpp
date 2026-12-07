#include "ipc_client.h"

#include <cctype>
#include <cerrno>
#include <charconv>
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

void append_utf8(std::string& out, uint32_t cp) {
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
}

std::string codepoint_to_utf8(uint32_t cp) {
    std::string out;
    append_utf8(out, cp);
    return out;
}

namespace {

void set_error(std::string* out, const std::string& msg) {
    if (out != nullptr) *out = msg;
}

bool write_all_fd(int fd, const uint8_t* data, std::size_t len, std::string* error) {
    for (std::size_t written = 0; written < len;) {
#ifdef MSG_NOSIGNAL
        const ssize_t n = ::send(fd, data + written, len - written, MSG_NOSIGNAL);
#else
        const ssize_t n = ::write(fd, data + written, len - written);
#endif
        if (n < 0) {
            if (errno == EINTR) continue;
            set_error(error, std::string("IPC write error: ") + std::strerror(errno));
            return false;
        }
        if (n == 0) return set_error(error, "IPC write error: peer closed connection"), false;
        written += static_cast<std::size_t>(n);
    }
    return true;
}

bool read_exact_fd(int fd, uint8_t* buf, std::size_t len, std::string* error) {
    for (std::size_t offset = 0; offset < len;) {
        const ssize_t n = ::read(fd, buf + offset, len - offset);
        if (n < 0) {
            if (errno == EINTR) continue;
            set_error(error, std::string("IPC read error: ") + std::strerror(errno));
            return false;
        }
        if (n == 0) return set_error(error, "IPC read error: unexpected EOF"), false;
        offset += static_cast<std::size_t>(n);
    }
    return true;
}

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool bool_val = false;
    uint64_t uint_val = 0;
    bool has_uint = false;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    JsonValue() = default;
    explicit JsonValue(Type t, bool b = false) : type(t), bool_val(b) {}

    const JsonValue* get(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        const auto it = obj_val.find(key);
        return it == obj_val.end() ? nullptr : &it->second;
    }

    std::optional<std::string> opt_str(const std::string& key) const {
        const JsonValue* v = get(key);
        return (v != nullptr && v->type == Type::String) ? std::optional<std::string>(v->str_val) : std::nullopt;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : src_(src) {}

    bool parse(JsonValue& out, std::string* error) {
        skip_ws();
        if (!parse_value(out, 0, error)) return false;
        skip_ws();
        return pos_ == src_.size() || fail(error, "JSON parse error: trailing characters");
    }

private:
    static constexpr int kMaxDepth = 64;

    void skip_ws() {
        while (pos_ < src_.size() && (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\r' || src_[pos_] == '\n')) ++pos_;
    }

    static bool is_ascii_digit(char c) noexcept { return c >= '0' && c <= '9'; }

    bool skip_digits() {
        if (pos_ >= src_.size() || !is_ascii_digit(src_[pos_])) return false;
        while (pos_ < src_.size() && is_ascii_digit(src_[pos_])) ++pos_;
        return true;
    }

    bool fail(std::string* error, const char* msg) { return set_error(error, msg), false; }

    bool parse_value(JsonValue& out, int depth, std::string* error) {
        if (depth > kMaxDepth) return fail(error, "JSON parse error: max nesting depth exceeded");
        skip_ws();
        if (pos_ >= src_.size()) return fail(error, "JSON parse error: unexpected end of input");
        const char c = src_[pos_];
        if (c == '{') return parse_object(out, depth + 1, error);
        if (c == '[') return parse_array(out, depth + 1, error);
        if (c == '"') { out = JsonValue(JsonValue::Type::String); return parse_string(out.str_val, error); }
        if (c == 't' && src_.compare(pos_, 4, "true") == 0) { pos_ += 4; out = JsonValue(JsonValue::Type::Bool, true); return true; }
        if (c == 'f' && src_.compare(pos_, 5, "false") == 0) { pos_ += 5; out = JsonValue(JsonValue::Type::Bool, false); return true; }
        if (c == 'n' && src_.compare(pos_, 4, "null") == 0) { pos_ += 4; out = JsonValue{}; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, error);
        return fail(error, "JSON parse error: unexpected token");
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > src_.size()) return false;
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_ + static_cast<std::size_t>(i)];
            val <<= 4;
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(10 + (c - 'a'));
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(10 + (c - 'A'));
            else return false;
        }
        pos_ += 4;
        out = val;
        return true;
    }

    bool parse_string(std::string& out, std::string* error) {
        if (pos_ >= src_.size() || src_[pos_] != '"') return fail(error, "JSON parse error: expected '\"'");
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return true;
            if (c != '\\') { out.push_back(c); continue; }
            if (pos_ >= src_.size()) return fail(error, "JSON parse error: truncated escape");
            switch (src_[pos_++]) {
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
                    if (!parse_hex4(cp)) return fail(error, "JSON parse error: invalid \\uXXXX");
                    if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return fail(error, "JSON parse error: unpaired low surrogate");
                    }
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (pos_ + 2 > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1] != 'u') {
                            return fail(error, "JSON parse error: unpaired high surrogate");
                        }
                        pos_ += 2;
                        uint32_t low = 0;
                        if (!parse_hex4(low) || low < 0xDC00 || low > 0xDFFF) {
                            return fail(error, "JSON parse error: invalid surrogate pair");
                        }
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: return fail(error, "JSON parse error: unknown escape sequence");
            }
        }
        return fail(error, "JSON parse error: unterminated string");
    }

    bool parse_number(JsonValue& out, std::string* error) {
        const std::size_t start = pos_;
        const bool is_negative = (src_[pos_] == '-');
        if (is_negative) ++pos_;
        if (pos_ < src_.size() && src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && is_ascii_digit(src_[pos_])) {
                return fail(error, "JSON parse error: leading zero in number");
            }
        } else if (!skip_digits()) {
            return fail(error, "JSON parse error: invalid number");
        }

        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (!skip_digits()) return fail(error, "JSON parse error: invalid fraction");
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (!skip_digits()) return fail(error, "JSON parse error: invalid exponent");
        }

        // Validated strictly against RFC 8259 ASCII number grammar above with zero dependency on LC_NUMERIC.
        out = JsonValue(JsonValue::Type::Number);
        if (!is_negative && !is_float) {
            const char* first = src_.data() + start;
            const char* last = src_.data() + pos_;
            uint64_t uv = 0;
            const auto res = std::from_chars(first, last, uv, 10);
            if (res.ec == std::errc{} && res.ptr == last) {
                out.uint_val = uv;
                out.has_uint = true;
            }
        }
        return true;
    }

    bool parse_array(JsonValue& out, int depth, std::string* error) {
        ++pos_;
        out = JsonValue(JsonValue::Type::Array);
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') { ++pos_; return true; }
        while (true) {
            JsonValue elem;
            if (!parse_value(elem, depth, error)) return false;
            out.arr_val.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= src_.size()) return fail(error, "JSON parse error: unterminated array");
            if (src_[pos_] == ']') { ++pos_; return true; }
            if (src_[pos_] != ',') return fail(error, "JSON parse error: expected ',' or ']'");
            ++pos_;
        }
    }

    bool parse_object(JsonValue& out, int depth, std::string* error) {
        ++pos_;
        out = JsonValue(JsonValue::Type::Object);
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') { ++pos_; return true; }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, error)) return false;
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') return fail(error, "JSON parse error: expected ':'");
            ++pos_;
            JsonValue val;
            if (!parse_value(val, depth, error)) return false;
            out.obj_val[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ >= src_.size()) return fail(error, "JSON parse error: unterminated object");
            if (src_[pos_] == '}') { ++pos_; return true; }
            if (src_[pos_] != ',') return fail(error, "JSON parse error: expected ',' or '}'");
            ++pos_;
        }
    }

    const std::string& src_;
    std::size_t pos_ = 0;
};

bool check_status_and_extract(const std::string& json_str, const char* expected, JsonValue& root, std::string* error) {
    JsonParser parser(json_str);
    if (!parser.parse(root, error)) return false;
    if (root.type != JsonValue::Type::Object) return set_error(error, "IPC response is not a JSON object"), false;
    const auto status = root.opt_str("status");
    if (!status.has_value()) return set_error(error, "IPC response missing string 'status' field"), false;
    if (*status == "error") {
        const auto msg = root.opt_str("message");
        set_error(error, msg.has_value() ? "daemon error: " + *msg : "daemon returned error status");
        return false;
    }
    if (*status != expected) {
        set_error(error, std::string("unexpected IPC response status: expected '") + expected + "', got '" + *status + "'");
        return false;
    }
    return true;
}

}  // namespace

std::string default_socket_path() {
    if (const char* xdg = std::getenv("XDG_RUNTIME_DIR")) {
        std::string dir(xdg);
        while (!dir.empty() && std::isspace(static_cast<unsigned char>(dir.front()))) dir.erase(dir.begin());
        while (!dir.empty() && std::isspace(static_cast<unsigned char>(dir.back()))) dir.pop_back();
        while (!dir.empty() && dir.back() == '/') dir.pop_back();
        if (!dir.empty()) return dir + "/tiger-mixed-ime.sock";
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

std::string build_ping_request() { return R"({"op":"ping"})"; }
std::string build_create_session_request() { return R"({"op":"create_session"})"; }
std::string build_destroy_session_request(uint64_t sid) { return R"({"op":"destroy_session","session_id":)" + std::to_string(sid) + "}"; }

std::string build_process_key_request(uint64_t session_id, const KeyAction& action, bool secure_input) {
    std::string a;
    switch (action.type) {
        case KeyActionType::Char: a = R"({"type":"char","ch":")" + json_escape(action.ch) + R"("})"; break;
        case KeyActionType::Backspace: a = R"({"type":"backspace"})"; break;
        case KeyActionType::Space: a = R"({"type":"space"})"; break;
        case KeyActionType::Enter: a = R"({"type":"enter"})"; break;
        case KeyActionType::Escape: a = R"({"type":"escape"})"; break;
        case KeyActionType::SelectCandidate: a = R"({"type":"select_candidate","index":)" + std::to_string(action.index) + "}"; break;
        case KeyActionType::PageNext: a = R"({"type":"page_next"})"; break;
        case KeyActionType::PagePrev: a = R"({"type":"page_prev"})"; break;
    }
    return R"({"op":"process_key","session_id":)" + std::to_string(session_id) + R"(,"action":)" + a +
           R"(,"secure_input":)" + (secure_input ? "true" : "false") + "}";
}

std::string build_sync_context_request(uint64_t session_id, const std::string& surrounding_left) {
    return R"({"op":"sync_context","session_id":)" + std::to_string(session_id) +
           R"(,"surrounding_left":")" + json_escape(surrounding_left) + R"("})";
}

bool parse_pong_response(const std::string& json_str, PongInfo& out, std::string* error) {
    JsonValue root;
    if (!check_status_and_extract(json_str, "pong", root, error)) return false;
    const JsonValue* pv = root.get("protocol_version");
    const JsonValue* fg = root.get("has_fivegram");
    const JsonValue* as = root.get("active_sessions");
    if (!pv || !pv->has_uint || !fg || fg->type != JsonValue::Type::Bool || !as || !as->has_uint) {
        return set_error(error, "Pong response missing required fields"), false;
    }
    out = {static_cast<uint32_t>(pv->uint_val), fg->bool_val, static_cast<std::size_t>(as->uint_val)};
    return true;
}

bool parse_session_created_response(const std::string& json_str, uint64_t& session_id, std::string* error) {
    JsonValue root;
    if (!check_status_and_extract(json_str, "session_created", root, error)) return false;
    const JsonValue* sid = root.get("session_id");
    if (!sid || !sid->has_uint) return set_error(error, "SessionCreated response missing uint 'session_id'"), false;
    session_id = sid->uint_val;
    return true;
}

bool parse_ok_response(const std::string& json_str, std::string* error) {
    JsonValue root;
    return check_status_and_extract(json_str, "ok", root, error);
}

bool parse_snapshot_response(const std::string& json_str, ParsedSnapshot& out, std::string* error) {
    JsonValue root;
    if (!check_status_and_extract(json_str, "snapshot", root, error)) return false;
    const JsonValue* snap = root.get("snapshot");
    if (!snap || snap->type != JsonValue::Type::Object) return set_error(error, "Snapshot response missing object 'snapshot'"), false;

    out = {snap->opt_str("committed"), snap->opt_str("raw_display").value_or(""), snap->opt_str("mode").value_or(""), {}, {}, 0, 1};
    if (const JsonValue* segs = snap->get("preedit_segments"); segs && segs->type == JsonValue::Type::Array) {
        out.preedit_segments.reserve(segs->arr_val.size());
        for (const JsonValue& item : segs->arr_val) {
            if (item.type == JsonValue::Type::Object) out.preedit_segments.push_back({item.opt_str("display").value_or("")});
        }
    }
    if (const JsonValue* cands = snap->get("candidates"); cands && cands->type == JsonValue::Type::Array) {
        out.candidates.reserve(cands->arr_val.size());
        for (const JsonValue& item : cands->arr_val) {
            if (item.type == JsonValue::Type::Object) out.candidates.push_back({item.opt_str("text").value_or(""), item.opt_str("comment")});
        }
    }
    if (const JsonValue* pi = snap->get("page_index"); pi && pi->has_uint) {
        out.page_index = static_cast<std::size_t>(pi->uint_val);
    }
    if (const JsonValue* tp = snap->get("total_pages"); tp && tp->has_uint && tp->uint_val > 0) {
        out.total_pages = static_cast<std::size_t>(tp->uint_val);
    }
    return true;
}

bool write_frame_fd(int fd, const std::string& payload, std::string* error) {
    if (payload.empty() || payload.size() > kMaxFrameBytes) {
        return set_error(error, "Invalid IPC frame length for write: " + std::to_string(payload.size())), false;
    }
    const uint32_t len = static_cast<uint32_t>(payload.size());
    const uint8_t hdr[4] = {
        static_cast<uint8_t>(len & 0xFFu), static_cast<uint8_t>((len >> 8) & 0xFFu),
        static_cast<uint8_t>((len >> 16) & 0xFFu), static_cast<uint8_t>((len >> 24) & 0xFFu),
    };
    return write_all_fd(fd, hdr, sizeof(hdr), error) &&
           write_all_fd(fd, reinterpret_cast<const uint8_t*>(payload.data()), payload.size(), error);
}

bool read_frame_fd(int fd, std::string& out_payload, std::string* error) {
    uint8_t hdr[4] = {0, 0, 0, 0};
    if (!read_exact_fd(fd, hdr, sizeof(hdr), error)) return false;
    const uint32_t len = static_cast<uint32_t>(hdr[0]) | (static_cast<uint32_t>(hdr[1]) << 8) |
                         (static_cast<uint32_t>(hdr[2]) << 16) | (static_cast<uint32_t>(hdr[3]) << 24);
    if (len == 0 || len > kMaxFrameBytes) return set_error(error, "Invalid IPC frame length: " + std::to_string(len)), false;
    out_payload.resize(len);
    if (!read_exact_fd(fd, reinterpret_cast<uint8_t*>(out_payload.data()), len, error)) {
        out_payload.clear();
        return false;
    }
    return true;
}

IpcClient::IpcClient(std::string socket_path, int timeout_ms, int reconnect_cooldown_ms)
    : socket_path_(std::move(socket_path)),
      timeout_ms_(timeout_ms),
      reconnect_cooldown_(reconnect_cooldown_ms > 0 ? reconnect_cooldown_ms : 0) {}

IpcClient::~IpcClient() { disconnect(); }

bool IpcClient::can_attempt_connect() const noexcept {
    if (fd_ >= 0 || !last_connect_failure_.has_value() || reconnect_cooldown_.count() <= 0) {
        return true;
    }
    return (std::chrono::steady_clock::now() - *last_connect_failure_) >= reconnect_cooldown_;
}

bool IpcClient::connect(std::string* error) {
    if (fd_ >= 0) return true;
    if (!can_attempt_connect()) {
        return set_error(error, "Daemon reconnect cooldown active"), false;
    }
    struct sockaddr_un addr {};
    if (socket_path_.empty() || socket_path_.size() >= sizeof(addr.sun_path)) {
        last_connect_failure_ = std::chrono::steady_clock::now();
        return set_error(error, "Invalid Unix socket path length: " + socket_path_), false;
    }

    const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        last_connect_failure_ = std::chrono::steady_clock::now();
        return set_error(error, std::string("socket() failed: ") + std::strerror(errno)), false;
    }

    if (timeout_ms_ > 0) {
        struct timeval tv {};
        tv.tv_sec = timeout_ms_ / 1000;
        tv.tv_usec = static_cast<suseconds_t>((timeout_ms_ % 1000) * 1000);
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
        const std::string err_msg = "Failed to connect to " + socket_path_ + ": " + std::strerror(errno);
        ::close(fd);
        last_connect_failure_ = std::chrono::steady_clock::now();
        return set_error(error, err_msg), false;
    }
    fd_ = fd;
    last_connect_failure_.reset();
    return true;
}

void IpcClient::disconnect() noexcept {
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
}

bool IpcClient::send_once(const std::string& req, std::string& resp, std::string* error) {
    if (!write_frame_fd(fd_, req, error) || !read_frame_fd(fd_, resp, error)) {
        disconnect();
        return false;
    }
    return true;
}

bool IpcClient::send_request(const std::string& req, std::string& resp, std::string* error) {
    const bool was_connected = (fd_ >= 0);
    if (!was_connected && !connect(error)) return false;
    std::string first_err;
    if (send_once(req, resp, &first_err)) return true;
    if (was_connected) return connect(error) && send_once(req, resp, error);
    return set_error(error, first_err), false;
}

bool IpcClient::ping(PongInfo& out, std::string* error) {
    std::string resp;
    return send_request(build_ping_request(), resp, error) && parse_pong_response(resp, out, error);
}

bool IpcClient::create_session(uint64_t& session_id, std::string* error) {
    std::string resp;
    return send_request(build_create_session_request(), resp, error) && parse_session_created_response(resp, session_id, error);
}

bool IpcClient::destroy_session(uint64_t session_id, std::string* error) {
    std::string resp;
    return send_request(build_destroy_session_request(session_id), resp, error) && parse_ok_response(resp, error);
}

bool IpcClient::process_key(uint64_t sid, const KeyAction& action, bool secure_input, ParsedSnapshot& out, std::string* error) {
    std::string resp;
    return send_request(build_process_key_request(sid, action, secure_input), resp, error) && parse_snapshot_response(resp, out, error);
}

bool IpcClient::sync_context(uint64_t sid, const std::string& surrounding_left, std::string* error) {
    std::string resp;
    return send_request(build_sync_context_request(sid, surrounding_left), resp, error) && parse_ok_response(resp, error);
}

}  // namespace tiger
