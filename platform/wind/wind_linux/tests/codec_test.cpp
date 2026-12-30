// 帧编解码单测。字节偏移按 Rust `wind-ipc` 的解码器写死——这里断言的是「服务端按它的
// 布局能不能解出来」，不是「编码再解码回来一样」（后者两边同错也会绿）。

// Modified 2026-12-14 for tiger-mixed-ime: add 32-bit/wraparound length overflow test for `Reader::has`.
#include "Codec.h"
#include "ExtProtocol.h"
#include "Protocol.h"
#include "TestHarness.h"

using namespace windlinux;

namespace {

uint32_t u32At(const Bytes& b, size_t off)
{
    return uint32_t(b[off]) | (uint32_t(b[off + 1]) << 8) | (uint32_t(b[off + 2]) << 16)
        | (uint32_t(b[off + 3]) << 24);
}

uint16_t u16At(const Bytes& b, size_t off)
{
    return uint16_t(b[off] | (b[off + 1] << 8));
}

Bytes le32(uint32_t v)
{
    return {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
}

void append(Bytes& b, const Bytes& more)
{
    b.insert(b.end(), more.begin(), more.end());
}

void append(Bytes& b, const std::string& s)
{
    b.insert(b.end(), s.begin(), s.end());
}

void TestHeader()
{
    CASE("header：版本/cmd/长度小端，async 置最高位");
    Bytes h = encodeHeader(CMD_KEY_EVENT, 18);
    CHECK_EQ(h.size(), size_t(8));
    CHECK_EQ(u16At(h, 0), uint16_t(0x1001));
    CHECK_EQ(u16At(h, 2), uint16_t(0x0101));
    CHECK_EQ(u32At(h, 4), 18u);
    Bytes a = encodeHeader(CMD_IME_ACTIVATED, 8, true);
    CHECK_EQ(u16At(a, 0), uint16_t(0x9001));

    HeaderInfo info;
    CHECK(decodeHeader(a.data(), info) == HeaderError::None);
    CHECK(info.isAsync);
    CHECK_EQ(info.cmd, uint16_t(CMD_IME_ACTIVATED));

    Bytes bad = encodeHeader(CMD_ACK, 0);
    bad[1] = 0x20; // major 2
    CHECK(decodeHeader(bad.data(), info) == HeaderError::VersionMismatch);
    Bytes big = encodeHeader(CMD_ACK, MAX_PAYLOAD_SIZE + 1);
    CHECK(decodeHeader(big.data(), info) == HeaderError::PayloadTooLarge);
}

void TestKeyEvent()
{
    CASE("KeyEvent：20 字节 payload，字段偏移与 KeyPayload 一致");
    KeyEvent e;
    e.keyCode = 0x4E;
    e.modifiers = KEYMOD_SHIFT;
    e.eventType = KEY_EVENT_UP;
    e.toggles = TOGGLE_CAPSLOCK;
    e.eventSeq = 0x1234;
    e.prevChar = 0x33;
    Bytes f = encodeKeyEventFrame(e);
    CHECK_EQ(f.size(), size_t(8 + 20));
    CHECK_EQ(u32At(f, 4), 20u);
    CHECK_EQ(u32At(f, 8), 0x4Eu);
    CHECK_EQ(u32At(f, 12), 0u);
    CHECK_EQ(u32At(f, 16), uint32_t(KEYMOD_SHIFT));
    CHECK_EQ(f[20], uint8_t(KEY_EVENT_UP));
    CHECK_EQ(f[21], uint8_t(TOGGLE_CAPSLOCK));
    CHECK_EQ(u16At(f, 22), uint16_t(0x1234));
    CHECK_EQ(u16At(f, 24), uint16_t(0x33));
    CHECK_EQ(u16At(f, 26), uint16_t(0));
}

void TestFocusGained()
{
    CASE("FocusGained：定长 39 字节 + bundleId 段 + windowClass 段");
    Bytes f = encodeFocusGainedFrame(0x1122334455667788ull, INPUT_SCOPE_PASSWORD_BIT, "gedit", "wc");
    Bytes p(f.begin() + 8, f.end());
    CHECK(p.size() >= 39);
    CHECK_EQ(p.size(), size_t(39 + 4 + 5 + 4 + 2));
    for (int i = 0; i < 20; ++i) {
        CHECK_EQ(p[i], uint8_t(0));
    }
    CHECK_EQ(u32At(p, 20), 0x55667788u);
    CHECK_EQ(u32At(p, 24), 0x11223344u);
    CHECK_EQ(u32At(p, 28), 0x80000000u);
    CHECK_EQ(u32At(p, 32), 0u);
    CHECK_EQ(p[36], uint8_t(0));
    CHECK_EQ(p[37], uint8_t(0));
    CHECK_EQ(p[38], uint8_t(0));
    CHECK_EQ(u32At(p, 39), 5u);
    CHECK(std::string(p.begin() + 43, p.begin() + 48) == "gedit");
    CHECK_EQ(u32At(p, 48), 2u);
    CHECK(std::string(p.begin() + 52, p.end()) == "wc");
}

void TestFocusLostAndToken()
{
    CASE("FocusLost 9 字节同步；IME_ACTIVATED 带 AsyncFlag（服务端从不回响应）");
    Bytes f = encodeFocusLostFrame(0xAABBCCDD00000001ull, FOCUS_LOST_REASON_THREAD);
    CHECK_EQ(u16At(f, 0), uint16_t(0x1001));
    CHECK_EQ(u32At(f, 4), 9u);
    CHECK_EQ(u32At(f, 8), 1u);
    CHECK_EQ(u32At(f, 12), 0xAABBCCDDu);
    CHECK_EQ(f[16], uint8_t(0));

    Bytes a = encodeClientTokenFrame(CMD_IME_ACTIVATED, 7);
    CHECK(u16At(a, 0) & ASYNC_FLAG);
    CHECK_EQ(u32At(a, 4), 8u);
}

void TestSmallUpstream()
{
    CASE("CaretUpdate 12 字节；Select/Hover/Scroll/MenuAction 为 i32");
    Bytes c = encodeCaretUpdateFrame(-5, 300, 18);
    CHECK_EQ(u32At(c, 4), 12u);
    CHECK_EQ(int32_t(u32At(c, 8)), -5);
    CHECK_EQ(u32At(c, 12), 300u);
    CHECK_EQ(u32At(c, 16), 18u);

    CHECK_EQ(u16At(encodeCandidateSelectFrame(2), 2), uint16_t(CMD_CANDIDATE_SELECT));
    CHECK_EQ(int32_t(u32At(encodeCandidateHoverFrame(-1), 8)), INT32_MIN);
    CHECK_EQ(int32_t(u32At(encodeCandidateHoverFrame(3), 8)), 3);
    CHECK_EQ(int32_t(u32At(encodeCandidateScrollFrame(-120), 8)), -120);
    CHECK_EQ(u16At(encodeMenuActionFrame(9), 2), uint16_t(CMD_MENU_ACTION));

    Bytes e = encodeExtFrame("menu.dismiss", "{}");
    CHECK_EQ(u32At(e, 8), 12u);
    CHECK_EQ(u32At(e, 8 + 4 + 12), 2u);
}

void TestDecodeCommit()
{
    CASE("CommitText：flags + 两段长度 + 两段文本；截断返回空");
    Bytes p;
    append(p, le32(COMMIT_FLAG_HAS_NEW_COMPOSITION));
    append(p, le32(6));
    append(p, le32(1));
    append(p, std::string("你好"));
    append(p, std::string("n"));
    auto c = decodeCommitText(p);
    CHECK(c.has_value());
    CHECK(c->text == "你好");
    CHECK(c->newComposition == "n");
    p.pop_back();
    CHECK(!decodeCommitText(p).has_value());

    CASE("Reader::has 溢出回归：接近 0xFFFFFFFF 的长度前缀在非零偏移下不得绕回");
    Bytes wrap;
    append(wrap, le32(0));
    append(wrap, le32(0xFFFFFFFEu));
    append(wrap, le32(0));
    CHECK(!decodeCommitText(wrap).has_value());
}

void TestDecodeComposition()
{
    CASE("UpdateComposition：caret u32 + 剩余字节是文本");
    Bytes p = le32(3);
    append(p, std::string("nih"));
    auto u = decodeUpdateComposition(p);
    CHECK(u.has_value());
    CHECK_EQ(u->caretPos, 3u);
    CHECK(u->text == "nih");
    CHECK(!decodeUpdateComposition(Bytes{1, 2}).has_value());
}

void TestDecodeRender()
{
    CASE("HostRenderFrame 24/28/36 字节；OverlayFrame 68 字节；CandidateRects；Ext 信封");
    Bytes f;
    for (uint32_t v : {7u, uint32_t(-10), 20u, 100u, 50u, 0x9u}) {
        append(f, le32(v));
    }
    auto fr = decodeHostRenderFrame(f);
    CHECK(fr.has_value());
    CHECK_EQ(fr->x, -10);
    CHECK_EQ(fr->scale, 1u);
    CHECK(fr->visible());
    CHECK((fr->flags & FRAME_FLAG_ABSOLUTE_POS) != 0);
    append(f, le32(2));
    CHECK_EQ(decodeHostRenderFrame(f)->scale, 2u);
    CHECK_EQ(decodeHostRenderFrame(f)->contentX, 0);
    CHECK_EQ(decodeHostRenderFrame(f)->contentY, 0);
    append(f, le32(12));
    append(f, le32(uint32_t(-5)));
    CHECK_EQ(decodeHostRenderFrame(f)->contentX, 12);
    CHECK_EQ(decodeHostRenderFrame(f)->contentY, -5);
    append(f, le32(99));
    CHECK(decodeHostRenderFrame(f).has_value());
    for (size_t n : {25u, 26u, 27u, 29u, 32u, 35u}) {
        CHECK(!decodeHostRenderFrame(Bytes(f.begin(), f.begin() + n)).has_value());
    }
    CHECK(decodeHostRenderFrame(Bytes(f.begin(), f.begin() + 24)).has_value());
    CHECK(decodeHostRenderFrame(Bytes(f.begin(), f.begin() + 36)).has_value());
    CHECK(!decodeHostRenderFrame(Bytes(20, 0)).has_value());

    Bytes ov;
    for (uint32_t v : {3u, 9u, 120u, 40u, 0x5u, 3u, uint32_t(-30), 200u, uint32_t(-31), 150u, 7u,
                       16u, 3u, 4u, 110u, 30u, 1500u}) {
        append(ov, le32(v));
    }
    auto od = decodeOverlayFrame(ov);
    CHECK(od.has_value());
    CHECK_EQ(od->kind, 3u);
    CHECK_EQ(od->seq, 9u);
    CHECK_EQ(od->width, 120u);
    CHECK_EQ(od->height, 40u);
    CHECK(od->visible());
    CHECK_EQ(od->place, 3u);
    CHECK_EQ(od->x, -30);
    CHECK_EQ(od->y, 200);
    CHECK_EQ(od->altX, -31);
    CHECK_EQ(od->altY, 150);
    CHECK_EQ(od->anchor, 7u);
    CHECK_EQ(od->margin, 16);
    CHECK_EQ(od->contentX, 3);
    CHECK_EQ(od->contentY, 4);
    CHECK_EQ(od->contentW, 110u);
    CHECK_EQ(od->contentH, 30u);
    CHECK_EQ(od->durationMs, 1500);
    Bytes ov72 = ov;
    append(ov72, le32(0x40000000u)); // 2.0f
    auto od72 = decodeOverlayFrame(ov72);
    CHECK(od72.has_value());
    CHECK_EQ(od72->kind, 3u);
    CHECK_EQ(od72->durationMs, 1500);
    ov.pop_back();
    CHECK(!decodeOverlayFrame(ov).has_value());

    Bytes rects = le32(1);
    for (uint32_t v : {0u, 4u, 5u, 30u, 20u}) {
        append(rects, le32(v));
    }
    auto rd = decodeCandidateRects(rects);
    CHECK(rd && rd->size() == 1);
    CHECK((*rd)[0].contains(4, 5));
    CHECK(!(*rd)[0].contains(34, 5));
    rects.pop_back();
    CHECK(!decodeCandidateRects(rects).has_value());

    Bytes e = le32(4);
    append(e, std::string("shot"));
    append(e, le32(2));
    append(e, std::string("{}"));
    auto ed = decodeExt(e);
    CHECK(ed && ed->kind == "shot" && ed->body.size() == 2);
    e.pop_back();
    CHECK(!decodeExt(e).has_value());
}

void TestStableHash()
{
    CASE("stableHash：空串 0，非空恒非 0 且稳定");
    CHECK_EQ(stableHash(""), 0u);
    CHECK(stableHash("gedit") != 0);
    CHECK_EQ(stableHash("gedit"), stableHash("gedit"));
    CHECK(stableHash("gedit") != stableHash("kate"));
    CHECK_EQ(stableHash("a"), 0xE40C292Cu);
}

} // namespace

int main()
{
    TestHeader();
    TestKeyEvent();
    TestFocusGained();
    TestFocusLostAndToken();
    TestSmallUpstream();
    TestDecodeCommit();
    TestDecodeComposition();
    TestDecodeRender();
    TestStableHash();
    TEST_MAIN_END();
}
