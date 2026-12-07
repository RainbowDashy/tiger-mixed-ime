#include "ipc_client.h"

#include <atomic>
#include <chrono>
#include <clocale>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace {

int g_tests_run = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " #cond "\n";   \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

#define RUN_TEST(fn) do { fn(); ++g_tests_run; std::cout << "[PASS] " #fn "\n"; } while (0)

void test_default_socket_path() {
    const char* orig = std::getenv("XDG_RUNTIME_DIR");
    const std::string saved = orig ? std::string(orig) : std::string();
    const bool had_orig = (orig != nullptr);

    ::setenv("XDG_RUNTIME_DIR", "/run/user/1000", 1);
    CHECK(tiger::default_socket_path() == "/run/user/1000/tiger-mixed-ime.sock");
    ::setenv("XDG_RUNTIME_DIR", "/run/user/1000///", 1);
    CHECK(tiger::default_socket_path() == "/run/user/1000/tiger-mixed-ime.sock");
    ::setenv("XDG_RUNTIME_DIR", "   ", 1);
    CHECK(tiger::default_socket_path() == "/tmp/tiger-mixed-ime.sock");
    ::unsetenv("XDG_RUNTIME_DIR");
    CHECK(tiger::default_socket_path() == "/tmp/tiger-mixed-ime.sock");

    if (had_orig) ::setenv("XDG_RUNTIME_DIR", saved.c_str(), 1);
    else ::unsetenv("XDG_RUNTIME_DIR");
}

void test_utf8_and_json_escape() {
    CHECK(tiger::codepoint_to_utf8('A') == "A");
    CHECK(tiger::codepoint_to_utf8(0x864E) == "虎");
    CHECK(tiger::codepoint_to_utf8(0x1F680) == "🚀");
    CHECK(tiger::json_escape("hello") == "hello");
    CHECK(tiger::json_escape("a\"b\\c") == "a\\\"b\\\\c");
    CHECK(tiger::json_escape("line1\nline2\t\r\b\f") == "line1\\nline2\\t\\r\\b\\f");
    CHECK(tiger::json_escape(std::string(1, '\x01')) == "\\u0001");
    CHECK(tiger::json_escape("虎码混输 GitHub") == "虎码混输 GitHub");
}

void test_request_builders() {
    CHECK(tiger::build_ping_request() == R"({"op":"ping"})");
    CHECK(tiger::build_create_session_request() == R"({"op":"create_session"})");
    CHECK(tiger::build_destroy_session_request(42) == R"({"op":"destroy_session","session_id":42})");
    CHECK(tiger::build_process_key_request(7, tiger::KeyAction::make_char("a"), false) ==
          R"({"op":"process_key","session_id":7,"action":{"type":"char","ch":"a"},"secure_input":false})");
    CHECK(tiger::build_process_key_request(7, tiger::KeyAction::make_char("\""), true) ==
          R"({"op":"process_key","session_id":7,"action":{"type":"char","ch":"\""},"secure_input":true})");
    CHECK(tiger::build_process_key_request(7, tiger::KeyAction::make_backspace(), false) ==
          R"({"op":"process_key","session_id":7,"action":{"type":"backspace"},"secure_input":false})");
    CHECK(tiger::build_process_key_request(7, tiger::KeyAction::make_space(), false) ==
          R"({"op":"process_key","session_id":7,"action":{"type":"space"},"secure_input":false})");
    CHECK(tiger::build_process_key_request(7, tiger::KeyAction::make_enter(), false) ==
          R"({"op":"process_key","session_id":7,"action":{"type":"enter"},"secure_input":false})");
    CHECK(tiger::build_process_key_request(7, tiger::KeyAction::make_escape(), false) ==
          R"({"op":"process_key","session_id":7,"action":{"type":"escape"},"secure_input":false})");
    CHECK(tiger::build_process_key_request(7, tiger::KeyAction::make_select_candidate(3), false) ==
          R"({"op":"process_key","session_id":7,"action":{"type":"select_candidate","index":3},"secure_input":false})");
    CHECK(tiger::build_process_key_request(7, tiger::KeyAction::make_page_next(), false) ==
          R"({"op":"process_key","session_id":7,"action":{"type":"page_next"},"secure_input":false})");
    CHECK(tiger::build_process_key_request(7, tiger::KeyAction::make_page_prev(), false) ==
          R"({"op":"process_key","session_id":7,"action":{"type":"page_prev"},"secure_input":false})");
    CHECK(tiger::build_sync_context_request(9, "我们用 \"Rust\"") ==
          R"({"op":"sync_context","session_id":9,"surrounding_left":"我们用 \"Rust\""})");
}

void test_response_parsers() {
    std::string err;
    tiger::PongInfo pong;
    CHECK(tiger::parse_pong_response(
        R"({"status":"pong","protocol_version":1,"has_fivegram":true,"active_sessions":3})", pong, &err));
    CHECK(pong.protocol_version == 1 && pong.has_fivegram && pong.active_sessions == 3);

    uint64_t sid = 0;
    CHECK(tiger::parse_session_created_response(R"({"status":"session_created","session_id":99})", sid, &err));
    CHECK(sid == 99);
    CHECK(tiger::parse_ok_response(R"({"status":"ok"})", &err));
    CHECK(!tiger::parse_ok_response(R"({"status":"error","message":"unknown session 99"})", &err));
    CHECK(err.find("unknown session 99") != std::string::npos);

    const std::string snap_json = R"({"status":"snapshot","snapshot":{
        "committed":null,"committed_history":"你好","raw_display":"tuunreview","active_key_count":10,"mode":"dual_track",
        "preedit_segments":[{"display":"tuun","raw":"tuun","frozen":true},{"display":"review","raw":"review","frozen":false}],
        "candidates":[
            {"text":"我的 review","score":-4.25,"confidence":0.91,"comment":"\u26a1\u4e60\u60ef","spans":[{"raw_code":"tu"}]},
            {"text":"我的\uD83D\uDE80","score":-6.10,"confidence":0.09,"comment":null,"spans":[]}
        ],
        "decode_us":142,"page_index":1,"total_pages":3,"last_event_note":"decoded","config":{"beam_width":48,"pangu_spacing":true}
    }})";

    tiger::ParsedSnapshot snap;
    CHECK(tiger::parse_snapshot_response(snap_json, snap, &err));
    CHECK(!snap.committed.has_value() && snap.raw_display == "tuunreview" && snap.mode == "dual_track");
    CHECK(snap.page_index == 1 && snap.total_pages == 3);
    CHECK(snap.preedit_segments.size() == 2);
    CHECK(snap.preedit_segments[0].display == "tuun" && snap.preedit_segments[1].display == "review");
    CHECK(snap.candidates.size() == 2);
    CHECK(snap.candidates[0].text == "我的 review" && snap.candidates[0].comment == "⚡习惯");
    CHECK(snap.candidates[1].text == "我的🚀" && !snap.candidates[1].comment.has_value());
}

void test_comma_locale_floats_and_surrogate_validation() {
    const char* orig_loc = std::setlocale(LC_NUMERIC, nullptr);
    const std::string saved_loc = orig_loc ? std::string(orig_loc) : std::string("C");

    const char* comma_locales[] = {
        "de_DE.UTF-8", "de_DE.utf8", "fr_FR.UTF-8", "fr_FR.utf8",
        "es_ES.UTF-8", "ru_RU.UTF-8", "it_IT.UTF-8", "pt_BR.UTF-8",
    };
    bool activated_comma_locale = false;
    for (const char* loc : comma_locales) {
        if (std::setlocale(LC_NUMERIC, loc) != nullptr) {
            const lconv* lc = std::localeconv();
            if (lc != nullptr && lc->decimal_point != nullptr && lc->decimal_point[0] == ',') {
                activated_comma_locale = true;
                break;
            }
        }
    }

    const std::string float_snap_json = R"({"status":"snapshot","snapshot":{
        "committed":null,"raw_display":"tu","mode":"dual_track",
        "preedit_segments":[{"display":"tu","frozen":false}],
        "candidates":[
            {"text":"虎码","score":-4.25,"confidence":0.91825,"comment":"1.25e-2"},
            {"text":"图","score":0.0,"confidence":8.175e-2,"comment":null}
        ],
        "page_index":0,"total_pages":2,
        "config":{"redundant3_penalty":1.8,"rank_penalty_beta":0.85,"user_learning_scale":1.0}
    }})";

    std::string err;
    tiger::ParsedSnapshot snap;
    CHECK(tiger::parse_snapshot_response(float_snap_json, snap, &err));
    CHECK(snap.candidates.size() == 2 && snap.candidates[0].text == "虎码");
    CHECK(snap.page_index == 0 && snap.total_pages == 2);

    std::setlocale(LC_NUMERIC, saved_loc.c_str());
    if (activated_comma_locale) {
        std::cout << "  (verified under active comma-decimal LC_NUMERIC locale)\n";
    }

    // Unpaired low surrogates (\uDC00..\uDFFF) must be rejected.
    const std::string unpaired_low = R"({"status":"snapshot","snapshot":{
        "committed":"\uDC00","raw_display":"","mode":"idle","preedit_segments":[],"candidates":[]
    }})";
    CHECK(!tiger::parse_snapshot_response(unpaired_low, snap, &err));
    CHECK(err.find("unpaired low surrogate") != std::string::npos);

    const std::string unpaired_low_end = R"({"status":"snapshot","snapshot":{
        "committed":"abc\uDFFF","raw_display":"","mode":"idle","preedit_segments":[],"candidates":[]
    }})";
    CHECK(!tiger::parse_snapshot_response(unpaired_low_end, snap, &err));
    CHECK(err.find("unpaired low surrogate") != std::string::npos);

    // Unpaired high surrogate must also remain rejected.
    const std::string unpaired_high = R"({"status":"snapshot","snapshot":{
        "committed":"\uD83Dx","raw_display":"","mode":"idle","preedit_segments":[],"candidates":[]
    }})";
    CHECK(!tiger::parse_snapshot_response(unpaired_high, snap, &err));
    CHECK(err.find("unpaired high surrogate") != std::string::npos);

    // Leading zeros in JSON numbers must be rejected.
    uint64_t dummy_sid = 0;
    CHECK(!tiger::parse_session_created_response(R"({"status":"session_created","session_id":01})",
                                                 dummy_sid, &err));
}

void test_offline_reconnect_cooldown() {
    const std::string missing_sock = "/tmp/tiger-fcitx5-missing-" + std::to_string(::getpid()) + ".sock";
    ::unlink(missing_sock.c_str());

    tiger::IpcClient client(missing_sock, 500, 150);
    CHECK(client.can_attempt_connect());
    std::string err;
    uint64_t sid = 0;
    CHECK(!client.create_session(sid, &err));
    CHECK(!client.can_attempt_connect());
    CHECK(!client.connect(&err));
    CHECK(err.find("cooldown") != std::string::npos);

    std::this_thread::sleep_for(std::chrono::milliseconds(170));
    CHECK(client.can_attempt_connect());
}

void test_framing_and_guards() {
    int fds[2] = {-1, -1};
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);

    std::string err, received;
    const std::string payload = R"({"op":"ping"})";
    CHECK(tiger::write_frame_fd(fds[0], payload, &err));
    CHECK(tiger::read_frame_fd(fds[1], received, &err) && received == payload);

    const uint8_t zero_hdr[4] = {0, 0, 0, 0};
    CHECK(::write(fds[0], zero_hdr, 4) == 4);
    CHECK(!tiger::read_frame_fd(fds[1], received, &err));
    CHECK(err.find("Invalid IPC frame length") != std::string::npos);

    const uint32_t too_big = static_cast<uint32_t>(tiger::kMaxFrameBytes + 1);
    const uint8_t big_hdr[4] = {
        static_cast<uint8_t>(too_big & 0xFFu), static_cast<uint8_t>((too_big >> 8) & 0xFFu),
        static_cast<uint8_t>((too_big >> 16) & 0xFFu), static_cast<uint8_t>((too_big >> 24) & 0xFFu),
    };
    CHECK(::write(fds[0], big_hdr, 4) == 4);
    CHECK(!tiger::read_frame_fd(fds[1], received, &err));
    CHECK(err.find("Invalid IPC frame length") != std::string::npos);

    const uint8_t trunc_hdr[4] = {16, 0, 0, 0};
    CHECK(::write(fds[0], trunc_hdr, 4) == 4);
    CHECK(::write(fds[0], "short", 5) == 5);
    ::close(fds[0]);
    CHECK(!tiger::read_frame_fd(fds[1], received, &err));
    ::close(fds[1]);
}

void test_live_unix_socket_roundtrip_and_reconnect() {
    const std::string sock_path = "/tmp/tiger-fcitx5-test-" + std::to_string(::getpid()) + ".sock";
    ::unlink(sock_path.c_str());

    const int listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    CHECK(listen_fd >= 0);
    struct sockaddr_un addr {};
    addr.sun_family = AF_UNIX;
    CHECK(sock_path.size() < sizeof(addr.sun_path));
    std::memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    CHECK(::bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0);
    CHECK(::listen(listen_fd, 4) == 0);

    std::atomic<int> accepted_connections{0};
    std::thread server([&]() {
        for (int conn_idx = 0; conn_idx < 2; ++conn_idx) {
            const int client_fd = ::accept(listen_fd, nullptr, nullptr);
            if (client_fd < 0) return;
            ++accepted_connections;
            for (int req_count = 1;; ++req_count) {
                std::string req;
                if (!tiger::read_frame_fd(client_fd, req, nullptr)) break;
                std::string resp = R"({"status":"error","message":"unexpected op"})";
                if (req.find(R"("op":"ping")") != std::string::npos) {
                    resp = R"({"status":"pong","protocol_version":1,"has_fivegram":true,"active_sessions":1})";
                } else if (req.find(R"("op":"create_session")") != std::string::npos) {
                    resp = R"({"status":"session_created","session_id":77})";
                } else if (req.find(R"("op":"sync_context")") != std::string::npos ||
                           req.find(R"("op":"destroy_session")") != std::string::npos) {
                    resp = R"({"status":"ok"})";
                } else if (req.find(R"("type":"space")") != std::string::npos) {
                    resp = R"({"status":"snapshot","snapshot":{"committed":"虎码","raw_display":"","mode":"idle","preedit_segments":[],"candidates":[]}})";
                } else if (req.find(R"("op":"process_key")") != std::string::npos) {
                    resp = R"({"status":"snapshot","snapshot":{"committed":null,"raw_display":"tu","mode":"dual_track","preedit_segments":[{"display":"tu"}],"candidates":[{"text":"虎码","comment":"tu"}]}})";
                }
                if (!tiger::write_frame_fd(client_fd, resp, nullptr)) break;
                if (conn_idx == 0 && req_count == 2) break;
            }
            ::close(client_fd);
        }
    });

    tiger::IpcClient client(sock_path, 2000);
    std::string err;
    tiger::PongInfo pong;
    CHECK(client.ping(pong, &err) && pong.protocol_version == 1 && pong.has_fivegram);

    uint64_t sid = 0;
    CHECK(client.create_session(sid, &err) && sid == 77);
    CHECK(client.sync_context(sid, "测试前缀", &err));

    tiger::ParsedSnapshot snap;
    CHECK(client.process_key(sid, tiger::KeyAction::make_char("t"), false, snap, &err));
    CHECK(!snap.committed.has_value() && snap.raw_display == "tu" && snap.mode == "dual_track");
    CHECK(snap.preedit_segments.size() == 1 && snap.preedit_segments[0].display == "tu");
    CHECK(snap.candidates.size() == 1 && snap.candidates[0].text == "虎码");

    CHECK(client.process_key(sid, tiger::KeyAction::make_space(), false, snap, &err));
    CHECK(snap.committed == "虎码" && snap.mode == "idle" && snap.preedit_segments.empty());
    CHECK(client.destroy_session(sid, &err));
    client.disconnect();

    server.join();
    ::close(listen_fd);
    ::unlink(sock_path.c_str());
    CHECK(accepted_connections.load() == 2);
}

}  // namespace

int main() {
    RUN_TEST(test_default_socket_path);
    RUN_TEST(test_utf8_and_json_escape);
    RUN_TEST(test_request_builders);
    RUN_TEST(test_response_parsers);
    RUN_TEST(test_comma_locale_floats_and_surrogate_validation);
    RUN_TEST(test_offline_reconnect_cooldown);
    RUN_TEST(test_framing_and_guards);
    RUN_TEST(test_live_unix_socket_roundtrip_and_reconnect);
    std::cout << "All " << g_tests_run << " IPC client tests passed.\n";
    return 0;
}
