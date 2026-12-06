#include "ipc_client.h"

#include <atomic>
#include <cassert>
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

#define RUN_TEST(fn)                                                                     \
    do {                                                                                 \
        fn();                                                                            \
        ++g_tests_run;                                                                   \
        std::cout << "[PASS] " #fn "\n";                                                 \
    } while (0)

void test_default_socket_path() {
    const char* orig = std::getenv("XDG_RUNTIME_DIR");
    std::string saved = orig ? std::string(orig) : std::string();
    const bool had_orig = (orig != nullptr);

    ::setenv("XDG_RUNTIME_DIR", "/run/user/1000", 1);
    CHECK(tiger::default_socket_path() == "/run/user/1000/tiger-mixed-ime.sock");

    ::setenv("XDG_RUNTIME_DIR", "/run/user/1000///", 1);
    CHECK(tiger::default_socket_path() == "/run/user/1000/tiger-mixed-ime.sock");

    ::setenv("XDG_RUNTIME_DIR", "   ", 1);
    CHECK(tiger::default_socket_path() == "/tmp/tiger-mixed-ime.sock");

    ::unsetenv("XDG_RUNTIME_DIR");
    CHECK(tiger::default_socket_path() == "/tmp/tiger-mixed-ime.sock");

    if (had_orig) {
        ::setenv("XDG_RUNTIME_DIR", saved.c_str(), 1);
    } else {
        ::unsetenv("XDG_RUNTIME_DIR");
    }
}

void test_json_escape() {
    CHECK(tiger::json_escape("hello") == "hello");
    CHECK(tiger::json_escape("a\"b\\c") == "a\\\"b\\\\c");
    CHECK(tiger::json_escape("line1\nline2\t\r\b\f") == "line1\\nline2\\t\\r\\b\\f");
    std::string ctrl(1, '\x01');
    CHECK(tiger::json_escape(ctrl) == "\\u0001");
    CHECK(tiger::json_escape("虎码混输 GitHub") == "虎码混输 GitHub");
}

void test_request_builders() {
    CHECK(tiger::build_ping_request() == R"({"op":"ping"})");
    CHECK(tiger::build_create_session_request("") ==
          R"({"op":"create_session","app_id":null})");
    CHECK(tiger::build_create_session_request("code") ==
          R"({"op":"create_session","app_id":"code"})");
    CHECK(tiger::build_destroy_session_request(42) ==
          R"({"op":"destroy_session","session_id":42})");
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
    CHECK(tiger::build_process_key_request(
              7, tiger::KeyAction::make_select_candidate(3), false) ==
          R"({"op":"process_key","session_id":7,"action":{"type":"select_candidate","index":3},"secure_input":false})");
    CHECK(tiger::build_sync_context_request(9, "我们用 \"Rust\"") ==
          R"({"op":"sync_context","session_id":9,"surrounding_left":"我们用 \"Rust\""})");
}

void test_response_parsers() {
    std::string err;

    tiger::PongInfo pong;
    CHECK(tiger::parse_pong_response(
        R"({"status":"pong","protocol_version":1,"has_fivegram":true,"active_sessions":3})",
        pong,
        &err));
    CHECK(pong.protocol_version == 1);
    CHECK(pong.has_fivegram == true);
    CHECK(pong.active_sessions == 3);

    uint64_t sid = 0;
    CHECK(tiger::parse_session_created_response(
        R"({"status":"session_created","session_id":99})", sid, &err));
    CHECK(sid == 99);

    CHECK(tiger::parse_ok_response(R"({"status":"ok"})", &err));

    // Error status should return false and surface the daemon message.
    CHECK(!tiger::parse_ok_response(
        R"({"status":"error","message":"unknown session 99"})", &err));
    CHECK(err.find("unknown session 99") != std::string::npos);

    // Full snapshot with nested spans, config, preedit_segments, candidates, unicode escapes.
    const std::string snap_json = R"({
        "status": "snapshot",
        "snapshot": {
            "committed": null,
            "committed_history": "你好",
            "raw_display": "tuunreview",
            "active_key_count": 10,
            "mode": "dual_track",
            "preedit_segments": [
                {"display": "我的", "raw": "tuun", "frozen": true, "style": "frozen_zh", "badge": null},
                {"display": "review", "raw": "review", "frozen": false, "style": "en_auto", "badge": "EN"}
            ],
            "candidates": [
                {
                    "text": "我的 review",
                    "score": -4.25,
                    "confidence": 0.91,
                    "comment": "\u26a1\u4e60\u60ef",
                    "spans": [{"raw_code": "tu", "surface": "我", "dict_rank": 1, "is_frozen": true}]
                },
                {
                    "text": "我的\uD83D\uDE80",
                    "score": -6.10,
                    "confidence": 0.09,
                    "comment": null,
                    "spans": []
                }
            ],
            "decode_us": 142,
            "last_event_note": "decoded",
            "config": {"beam_width": 48, "pangu_spacing": true}
        }
    })";

    tiger::ParsedSnapshot snap;
    CHECK(tiger::parse_snapshot_response(snap_json, snap, &err));
    CHECK(!snap.committed.has_value());
    CHECK(snap.raw_display == "tuunreview");
    CHECK(snap.mode == "dual_track");
    CHECK(snap.preedit_segments.size() == 2);
    CHECK(snap.preedit_segments[0].display == "我的");
    CHECK(snap.preedit_segments[0].frozen == true);
    CHECK(!snap.preedit_segments[0].badge.has_value());
    CHECK(snap.preedit_segments[1].display == "review");
    CHECK(snap.preedit_segments[1].frozen == false);
    CHECK(snap.preedit_segments[1].badge.has_value());
    CHECK(*snap.preedit_segments[1].badge == "EN");

    CHECK(snap.candidates.size() == 2);
    CHECK(snap.candidates[0].text == "我的 review");
    CHECK(snap.candidates[0].comment.has_value());
    CHECK(*snap.candidates[0].comment == "⚡习惯");
    CHECK(snap.candidates[1].text == "我的🚀");
    CHECK(!snap.candidates[1].comment.has_value());
}

void test_framing_and_guards() {
    int fds[2] = {-1, -1};
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);

    // Normal little-endian frame round-trip.
    std::string err;
    const std::string payload = R"({"op":"ping"})";
    CHECK(tiger::write_frame_fd(fds[0], payload, &err));

    std::string received;
    CHECK(tiger::read_frame_fd(fds[1], received, &err));
    CHECK(received == payload);

    // Zero-length frame must be rejected.
    const uint8_t zero_hdr[4] = {0, 0, 0, 0};
    CHECK(::write(fds[0], zero_hdr, 4) == 4);
    CHECK(!tiger::read_frame_fd(fds[1], received, &err));
    CHECK(err.find("Invalid IPC frame length") != std::string::npos);

    // Oversized frame (> 4 MiB) must be rejected without allocating.
    const uint32_t too_big = static_cast<uint32_t>(tiger::kMaxFrameBytes + 1);
    const uint8_t big_hdr[4] = {
        static_cast<uint8_t>(too_big & 0xFFu),
        static_cast<uint8_t>((too_big >> 8) & 0xFFu),
        static_cast<uint8_t>((too_big >> 16) & 0xFFu),
        static_cast<uint8_t>((too_big >> 24) & 0xFFu),
    };
    CHECK(::write(fds[0], big_hdr, 4) == 4);
    CHECK(!tiger::read_frame_fd(fds[1], received, &err));
    CHECK(err.find("Invalid IPC frame length") != std::string::npos);

    // Truncated payload must fail cleanly.
    const uint8_t trunc_hdr[4] = {16, 0, 0, 0};
    CHECK(::write(fds[0], trunc_hdr, 4) == 4);
    CHECK(::write(fds[0], "short", 5) == 5);
    ::close(fds[0]);
    CHECK(!tiger::read_frame_fd(fds[1], received, &err));
    ::close(fds[1]);
}

void test_live_unix_socket_roundtrip_and_reconnect() {
    const std::string sock_path =
        "/tmp/tiger-fcitx5-test-" + std::to_string(::getpid()) + ".sock";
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
        // Accept 2 connections:
        // Connection 1 handles ping + create_session, then closes abruptly to test lazy reconnect.
        // Connection 2 handles sync_context + 2x process_key + destroy_session.
        for (int conn_idx = 0; conn_idx < 2; ++conn_idx) {
            const int client_fd = ::accept(listen_fd, nullptr, nullptr);
            if (client_fd < 0) {
                return;
            }
            ++accepted_connections;

            int req_count = 0;
            while (true) {
                std::string req;
                if (!tiger::read_frame_fd(client_fd, req, nullptr)) {
                    break;
                }
                ++req_count;

                std::string resp;
                if (req.find(R"("op":"ping")") != std::string::npos) {
                    resp = R"({"status":"pong","protocol_version":1,"has_fivegram":true,"active_sessions":1})";
                } else if (req.find(R"("op":"create_session")") != std::string::npos) {
                    resp = R"({"status":"session_created","session_id":77})";
                } else if (req.find(R"("op":"sync_context")") != std::string::npos) {
                    resp = R"({"status":"ok"})";
                } else if (req.find(R"("type":"space")") != std::string::npos) {
                    resp = R"({"status":"snapshot","snapshot":{"committed":"虎码","committed_history":"虎码","raw_display":"","active_key_count":0,"mode":"idle","preedit_segments":[],"candidates":[],"decode_us":50,"last_event_note":"commit","config":{}}})";
                } else if (req.find(R"("op":"process_key")") != std::string::npos) {
                    resp = R"({"status":"snapshot","snapshot":{"committed":null,"committed_history":"","raw_display":"tu","active_key_count":2,"mode":"dual_track","preedit_segments":[{"display":"虎码","raw":"tu","frozen":false,"style":"active_zh","badge":null}],"candidates":[{"text":"虎码","score":-1.0,"confidence":0.95,"comment":"tu","spans":[]}],"decode_us":40,"last_event_note":"decode","config":{}}})";
                } else if (req.find(R"("op":"destroy_session")") != std::string::npos) {
                    resp = R"({"status":"ok"})";
                } else {
                    resp = R"({"status":"error","message":"unexpected op"})";
                }

                if (!tiger::write_frame_fd(client_fd, resp, nullptr)) {
                    break;
                }

                // Drop connection 1 after 2nd response to force lazy reconnect on next call.
                if (conn_idx == 0 && req_count == 2) {
                    break;
                }
            }
            ::close(client_fd);
        }
    });

    tiger::IpcClient client(sock_path, 2000);
    std::string err;

    // 1. Ping (connection 1, req 1)
    tiger::PongInfo pong;
    CHECK(client.ping(pong, &err));
    CHECK(pong.protocol_version == 1);
    CHECK(pong.has_fivegram);
    CHECK(pong.active_sessions == 1);

    // 2. CreateSession (connection 1, req 2 -> server closes right after)
    uint64_t sid = 0;
    CHECK(client.create_session("firefox", sid, &err));
    CHECK(sid == 77);

    // 3. SyncContext -> detects closed socket, transparently reconnects on connection 2!
    CHECK(client.sync_context(sid, "测试前缀", &err));

    // 4. ProcessKey (char) -> composing snapshot
    tiger::ParsedSnapshot snap;
    CHECK(client.process_key(sid, tiger::KeyAction::make_char("t"), false, snap, &err));
    CHECK(!snap.committed.has_value());
    CHECK(snap.raw_display == "tu");
    CHECK(snap.mode == "dual_track");
    CHECK(snap.preedit_segments.size() == 1);
    CHECK(snap.preedit_segments[0].display == "虎码");
    CHECK(snap.candidates.size() == 1);
    CHECK(snap.candidates[0].text == "虎码");
    CHECK(snap.candidates[0].comment.has_value());
    CHECK(*snap.candidates[0].comment == "tu");

    // 5. ProcessKey (space) -> commit snapshot
    CHECK(client.process_key(sid, tiger::KeyAction::make_space(), false, snap, &err));
    CHECK(snap.committed.has_value());
    CHECK(*snap.committed == "虎码");
    CHECK(snap.mode == "idle");
    CHECK(snap.preedit_segments.empty());

    // 6. DestroySession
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
    RUN_TEST(test_json_escape);
    RUN_TEST(test_request_builders);
    RUN_TEST(test_response_parsers);
    RUN_TEST(test_framing_and_guards);
    RUN_TEST(test_live_unix_socket_roundtrip_and_reconnect);
    std::cout << "All " << g_tests_run << " IPC client tests passed.\n";
    return 0;
}
