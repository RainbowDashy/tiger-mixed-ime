// 帧编解码单测。字节偏移按 Rust `wind-ipc` 的编解码器写死。

#include "Codec.h"
#include "ExtProtocol.h"
#include "Protocol.h"
#include "TestHarness.h"

#include <climits>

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

void appendLenStr(Bytes& b, const std::string& s)
{
    append(b, le32(uint32_t(s.size())));
    append(b, s);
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
    bad[1] = 0x20;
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
    CASE("FocusLost 9 字节同步；IME_ACTIVATED 带 AsyncFlag");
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

    Bytes e = encodeExtFrame("native.panel", "ok");
    CHECK_EQ(u32At(e, 8), 12u);
    CHECK_EQ(u32At(e, 8 + 4 + 12), 2u);
}

void TestDecodeCommitAndComposition()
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

    CASE("UpdateComposition：caret u32 + 剩余字节是文本");
    Bytes u = le32(3);
    append(u, std::string("nih"));
    auto dec = decodeUpdateComposition(u);
    CHECK(dec.has_value());
    CHECK_EQ(dec->caretPos, 3u);
    CHECK(dec->text == "nih");
    CHECK(!decodeUpdateComposition(Bytes{1, 2}).has_value());
}

void TestDecodeNativePanel()
{
    CASE("Ext 信封 + NativePanel：预编辑、Smart Amend 胶囊与多候选解码");
    Bytes body;
    const uint32_t flags = NATIVE_PANEL_VISIBLE | NATIVE_PANEL_HAS_PREV | NATIVE_PANEL_HAS_NEXT
        | NATIVE_PANEL_VERTICAL | NATIVE_PANEL_IN_AMEND;
    for (uint32_t v : {flags, 1u, 2u, 4u}) {
        append(body, le32(v));
    }
    appendLenStr(body, "wo [shi] hm");
    appendLenStr(body, "[+补码 a_]");
    appendLenStr(body, "选字钉死 · Space 上屏  2/4");
    append(body, le32(2u));
    appendLenStr(body, "1");
    appendLenStr(body, "虎码");
    appendLenStr(body, "hm");
    appendLenStr(body, "2");
    appendLenStr(body, "狐妈");
    appendLenStr(body, "");

    Bytes extPayload;
    appendLenStr(extPayload, EXT_KIND_NATIVE_PANEL);
    append(extPayload, le32(uint32_t(body.size())));
    append(extPayload, body);

    auto env = decodeExt(extPayload);
    CHECK(env.has_value());
    CHECK_EQ(env->kind, std::string(EXT_KIND_NATIVE_PANEL));

    auto panel = decodeNativePanel(env->body);
    CHECK(panel.has_value());
    CHECK(panel->visible());
    CHECK(panel->hasPrev());
    CHECK(panel->hasNext());
    CHECK(panel->vertical());
    CHECK(panel->inAmend());
    CHECK_EQ(panel->selected, 1u);
    CHECK_EQ(panel->page, 2u);
    CHECK_EQ(panel->totalPages, 4u);
    CHECK_EQ(panel->preedit, std::string("wo [shi] hm"));
    CHECK_EQ(panel->auxUp, std::string("[+补码 a_]"));
    CHECK_EQ(panel->auxDown, std::string("选字钉死 · Space 上屏  2/4"));
    CHECK_EQ(panel->candidates.size(), size_t(2));
    CHECK_EQ(panel->candidates[0].label, std::string("1"));
    CHECK_EQ(panel->candidates[0].text, std::string("虎码"));
    CHECK_EQ(panel->candidates[0].comment, std::string("hm"));
    CHECK_EQ(panel->candidates[1].text, std::string("狐妈"));
    CHECK(panel->candidates[1].comment.empty());

    // 截断与超上限候选数拒收
    Bytes trunc = body;
    trunc.pop_back();
    CHECK(!decodeNativePanel(trunc).has_value());
    CHECK(!decodeNativePanel(Bytes{1, 2, 3}).has_value());

    Bytes badCount;
    for (uint32_t v : {1u, 0u, 1u, 1u}) {
        append(badCount, le32(v));
    }
    appendLenStr(badCount, "");
    appendLenStr(badCount, "");
    appendLenStr(badCount, "");
    append(badCount, le32(9999u));
    CHECK(!decodeNativePanel(badCount).has_value());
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
    TestDecodeCommitAndComposition();
    TestDecodeNativePanel();
    TestStableHash();
    TEST_MAIN_END();
}
