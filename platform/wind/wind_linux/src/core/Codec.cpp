// Modified 2026-12-14 for tiger-mixed-ime: fix 32-bit `size_t` unsigned addition
// overflow in `Reader::has(size_t n)`.
#include "Codec.h"

#include "ExtProtocol.h"
#include "Protocol.h"

#include <climits>

namespace windlinux {

namespace {

constexpr uint32_t kMaxNativeCandidates = 200;

void putU16(Bytes& b, uint16_t v)
{
    b.push_back(uint8_t(v & 0xFF));
    b.push_back(uint8_t(v >> 8));
}

void putU32(Bytes& b, uint32_t v)
{
    for (int i = 0; i < 4; ++i) {
        b.push_back(uint8_t((v >> (8 * i)) & 0xFF));
    }
}

void putU64(Bytes& b, uint64_t v)
{
    for (int i = 0; i < 8; ++i) {
        b.push_back(uint8_t((v >> (8 * i)) & 0xFF));
    }
}

void putLenStr(Bytes& b, const std::string& s)
{
    putU32(b, uint32_t(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}

uint32_t getU32(const uint8_t* p)
{
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16)
        | (uint32_t(p[3]) << 24);
}

Bytes frame(uint16_t cmd, const Bytes& payload, bool async = false)
{
    Bytes out = encodeHeader(cmd, uint32_t(payload.size()), async);
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

Bytes i32Frame(uint16_t cmd, int32_t v)
{
    Bytes p;
    putU32(p, static_cast<uint32_t>(v));
    return frame(cmd, p);
}

/// 游标式读取器：越界即置 ok=false，后续读取全部返回空值。
struct Reader {
    const Bytes& b;
    size_t off = 0;
    bool ok = true;

    explicit Reader(const Bytes& bytes) : b(bytes) {}

    bool has(size_t n) const { return ok && off <= b.size() && n <= b.size() - off; }

    uint32_t u32()
    {
        if (!has(4)) {
            ok = false;
            return 0;
        }
        uint32_t v = getU32(b.data() + off);
        off += 4;
        return v;
    }

    std::string str(size_t n)
    {
        if (!has(n)) {
            ok = false;
            return {};
        }
        std::string s(reinterpret_cast<const char*>(b.data() + off), n);
        off += n;
        return s;
    }

    std::string lenStr()
    {
        uint32_t n = u32();
        return str(n);
    }
};

} // namespace

Bytes encodeHeader(uint16_t cmd, uint32_t payloadLen, bool async)
{
    Bytes b;
    b.reserve(HEADER_SIZE + payloadLen);
    uint16_t ver = PROTOCOL_VERSION;
    if (async) {
        ver |= ASYNC_FLAG;
    }
    putU16(b, ver);
    putU16(b, cmd);
    putU32(b, payloadLen);
    return b;
}

HeaderError decodeHeader(const uint8_t* buf, HeaderInfo& out)
{
    uint16_t ver = uint16_t(buf[0] | (buf[1] << 8));
    out.cmd = uint16_t(buf[2] | (buf[3] << 8));
    out.length = getU32(buf + 4);
    out.isAsync = (ver & ASYNC_FLAG) != 0;
    uint16_t base = ver & uint16_t(~ASYNC_FLAG);
    if ((base >> 12) != (PROTOCOL_VERSION >> 12)) {
        return HeaderError::VersionMismatch;
    }
    if (out.length > MAX_PAYLOAD_SIZE) {
        return HeaderError::PayloadTooLarge;
    }
    return HeaderError::None;
}

Bytes encodeEmptyFrame(uint16_t cmd, bool async)
{
    return encodeHeader(cmd, 0, async);
}

Bytes encodeKeyEventFrame(const KeyEvent& e)
{
    Bytes p;
    putU32(p, e.keyCode);
    putU32(p, e.scanCode);
    putU32(p, e.modifiers);
    p.push_back(e.eventType);
    p.push_back(e.toggles);
    putU16(p, e.eventSeq);
    putU16(p, e.prevChar);
    putU16(p, e.seqChar);
    static_assert(sizeof(KeyPayload) == 20, "KeyPayload 布局变了，同步这里");
    return frame(CMD_KEY_EVENT, p);
}

Bytes encodeFocusGainedFrame(uint64_t clientToken, uint64_t inputScopeMask,
                             const std::string& hostName, const std::string& windowClass)
{
    Bytes p(20, 0); // caret 段全 0（height=0 → 服务端忽略）
    putU64(p, clientToken);
    putU64(p, inputScopeMask);
    p.push_back(0); // disabled
    p.push_back(0); // reason
    p.push_back(0); // caretSource = CARET_SRC_UNKNOWN
    static_assert(sizeof(FocusGainedPayload) == 39, "FocusGainedPayload 布局变了，同步这里");
    putLenStr(p, hostName);
    putLenStr(p, windowClass);
    return frame(CMD_FOCUS_GAINED, p);
}

Bytes encodeFocusLostFrame(uint64_t clientToken, uint8_t reason)
{
    Bytes p;
    putU64(p, clientToken);
    p.push_back(reason);
    static_assert(sizeof(FocusLostPayload) == 9, "FocusLostPayload 布局变了，同步这里");
    return frame(CMD_FOCUS_LOST, p);
}

Bytes encodeClientTokenFrame(uint16_t cmd, uint64_t clientToken)
{
    Bytes p;
    putU64(p, clientToken);
    return frame(cmd, p, /*async=*/true);
}

Bytes encodeCaretUpdateFrame(int32_t x, int32_t y, int32_t height)
{
    Bytes p;
    putU32(p, static_cast<uint32_t>(x));
    putU32(p, static_cast<uint32_t>(y));
    putU32(p, static_cast<uint32_t>(height));
    return frame(CMD_CARET_UPDATE, p);
}

Bytes encodeCandidateSelectFrame(int32_t index)
{
    return i32Frame(CMD_CANDIDATE_SELECT, index);
}

Bytes encodeCandidateHoverFrame(int32_t index)
{
    return i32Frame(CMD_CANDIDATE_HOVER, index < 0 ? INT32_MIN : index);
}

Bytes encodeCandidateScrollFrame(int32_t delta)
{
    return i32Frame(CMD_CANDIDATE_SCROLL, delta);
}

Bytes encodeMenuActionFrame(int32_t id)
{
    return i32Frame(CMD_MENU_ACTION, id);
}

Bytes encodeExtFrame(const std::string& kind, const std::string& body)
{
    Bytes p;
    putLenStr(p, kind);
    putLenStr(p, body);
    return frame(CMD_EXT, p);
}

std::optional<CommitTextPayload> decodeCommitText(const Bytes& p)
{
    Reader r(p);
    CommitTextPayload out;
    out.flags = r.u32();
    uint32_t textLen = r.u32();
    uint32_t compLen = r.u32();
    out.text = r.str(textLen);
    out.newComposition = r.str(compLen);
    if (!r.ok) {
        return std::nullopt;
    }
    return out;
}

std::optional<UpdateCompositionPayload> decodeUpdateComposition(const Bytes& p)
{
    Reader r(p);
    UpdateCompositionPayload out;
    out.caretPos = r.u32();
    if (!r.ok) {
        return std::nullopt;
    }
    out.text = r.str(p.size() - r.off);
    return out;
}

std::optional<ExtEnvelope> decodeExt(const Bytes& p)
{
    Reader r(p);
    ExtEnvelope out;
    out.kind = r.lenStr();
    uint32_t bodyLen = r.u32();
    if (!r.ok || !r.has(bodyLen)) {
        return std::nullopt;
    }
    out.body.assign(p.begin() + long(r.off), p.begin() + long(r.off + bodyLen));
    return out;
}

std::optional<NativePanelPayload> decodeNativePanel(const Bytes& body)
{
    Reader r(body);
    NativePanelPayload out;
    out.flags = r.u32();
    out.selected = r.u32();
    out.page = r.u32();
    out.totalPages = r.u32();
    out.preedit = r.lenStr();
    out.auxUp = r.lenStr();
    out.auxDown = r.lenStr();
    uint32_t count = r.u32();
    if (!r.ok || count > kMaxNativeCandidates) {
        return std::nullopt;
    }
    out.candidates.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        NativeCandidate c;
        c.label = r.lenStr();
        c.text = r.lenStr();
        c.comment = r.lenStr();
        if (!r.ok) {
            return std::nullopt;
        }
        out.candidates.push_back(std::move(c));
    }
    return out;
}

uint32_t stableHash(const std::string& s)
{
    if (s.empty()) {
        return 0;
    }
    uint32_t h = 2166136261u;
    for (unsigned char c : s) {
        h = (h ^ c) * 16777619u;
    }
    return h == 0 ? 1 : h;
}

} // namespace windlinux
