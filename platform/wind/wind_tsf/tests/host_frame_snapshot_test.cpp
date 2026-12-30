// HostFrameSnapshot unit tests (seqlock header & payload validation).
// g++ -std=c++17 -Wall -Wextra -I../include -o host_frame_snapshot_test host_frame_snapshot_test.cpp && ./host_frame_snapshot_test

#include "HostFrameSnapshot.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace
{
using namespace wind::hostframe;

struct Header
{
    uint32_t magic, version, sequence, flags;
    int32_t x, y;
    uint32_t width, height, stride, dataSize, rectCount, rectsOffset;
    int32_t renderedHoverIndex;
    uint32_t targetInstanceId, passOffset, reserved;
};
static_assert(sizeof(Header) == 64, "header must be 64 bytes");
static_assert(offsetof(Header, sequence) == 8, "sequence @8");

struct Rect
{
    int32_t index, x, y, w, h;
};
static_assert(sizeof(Rect) == 20, "hit rect must be 20 bytes");

using Snap = FrameSnapshot<Header, Rect>;
constexpr uint32_t kMaxRects = 256;
constexpr uint32_t kMagic = 0x57494E44;
constexpr uint32_t kFlagVisible = 0x0001;
constexpr uint32_t kBuf = 1024;
constexpr uint32_t kData = 16; // 2x2 BGRA

int g_failures = 0;

void Expect(bool cond, const char* what)
{
    if (!cond)
    {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

std::vector<uint8_t> MakeShm(uint32_t seq)
{
    std::vector<uint8_t> shm(kBuf, 0);
    Header h{};
    h.magic = kMagic;
    h.sequence = seq;
    h.flags = kFlagVisible;
    h.width = 2;
    h.height = 2;
    h.stride = 8;
    h.dataSize = kData;
    h.rectCount = 1;
    h.rectsOffset = sizeof(Header) + kData;
    std::memcpy(shm.data(), &h, sizeof(h));
    std::memset(shm.data() + sizeof(h), 0x11, kData);
    Rect r{};
    r.index = 3;
    std::memcpy(shm.data() + h.rectsOffset, &r, sizeof(r));
    return shm;
}

void TestCopiesFrame()
{
    std::vector<uint8_t> shm = MakeShm(5);
    const Header h = CopyHeader<Header>(shm.data());
    Snap s;
    Expect(CopyPayload(shm.data(), kBuf, h, kMaxRects, s), "complete frame copies");
    Expect(s.header.sequence == 5, "header preserved");
    Expect(s.pixels.size() == kData && s.pixels[0] == 0x11 && s.pixels[kData - 1] == 0x11, "pixels copied");
    Expect(s.rects.size() == 1 && s.rects[0].index == 3, "rects copied");
}

void TestUsesHeaderCopy()
{
    std::vector<uint8_t> shm = MakeShm(5);
    const Header h = CopyHeader<Header>(shm.data());
    Header grown = h;
    grown.dataSize = kBuf;
    std::memcpy(shm.data(), &grown, sizeof(grown));
    Snap s;
    Expect(CopyPayload(shm.data(), kBuf, h, kMaxRects, s), "unchanged sequence succeeds");
    Expect(s.pixels.size() == kData, "pixel size uses copied header");
}

void TestTornFrameDropped()
{
    std::vector<uint8_t> shm = MakeShm(5);
    const Header h = CopyHeader<Header>(shm.data());
    Snap s;
    const bool ok = CopyPayload(shm.data(), kBuf, h, kMaxRects, s, [&] {
        const uint32_t next = 6;
        std::memcpy(shm.data() + offsetof(Header, sequence), &next, sizeof(next));
    });
    Expect(!ok, "sequence bump during copy drops frame");

    std::vector<uint8_t> inflight = MakeShm(0);
    Header h0{};
    Expect(!TryCopyHeader(inflight.data(), h0), "sequence == 0 rejected by TryCopyHeader");
    Expect(h0.sequence == 0 && h0.magic == 0, "rejected header zeroed");
    const Header h0Copy = CopyHeader<Header>(inflight.data());
    Expect(h0Copy.sequence == 0 && !CopyPayload(inflight.data(), kBuf, h0Copy, kMaxRects, s),
           "sequence == 0 rejected by CopyPayload");

    std::vector<uint8_t> tornHdr = MakeShm(5);
    Header hTorn{};
    const bool hdrOk = TryCopyHeader(tornHdr.data(), hTorn, [&] {
        const uint32_t next = 6;
        std::memcpy(tornHdr.data() + offsetof(Header, sequence), &next, sizeof(next));
    });
    Expect(!hdrOk, "torn header rejected");
    Expect(hTorn.sequence == 0 && hTorn.magic == 0, "torn header zeroed");

    std::vector<uint8_t> tornZero = MakeShm(7);
    Header hZero{};
    const bool zeroOk = TryCopyHeader(tornZero.data(), hZero, [&] {
        const uint32_t zero = 0;
        std::memcpy(tornZero.data() + offsetof(Header, sequence), &zero, sizeof(zero));
    });
    Expect(!zeroOk, "header cleared to 0 mid-copy rejected");
}

void TestRejectsOversizeAndGeometry()
{
    std::vector<uint8_t> shm = MakeShm(5);
    Header h = CopyHeader<Header>(shm.data());
    Snap s;
    h.dataSize = kBuf;
    Expect(!CopyPayload(shm.data(), kBuf, h, kMaxRects, s), "oversize dataSize rejected");

    h = CopyHeader<Header>(shm.data());
    h.height = 1;
    Expect(!CopyPayload(shm.data(), kBuf, h, kMaxRects, s), "height mismatch rejected");

    h = CopyHeader<Header>(shm.data());
    h.width = 1;
    h.stride = 4;
    Expect(!CopyPayload(shm.data(), kBuf, h, kMaxRects, s), "width/dataSize mismatch rejected");

    h = CopyHeader<Header>(shm.data());
    h.stride = 12;
    Expect(!CopyPayload(shm.data(), kBuf, h, kMaxRects, s), "stride mismatch rejected");

    h = CopyHeader<Header>(shm.data());
    h.width = 0x40000000u;
    h.height = 4;
    h.stride = 0;
    h.dataSize = 0;
    Expect(!CopyPayload(shm.data(), kBuf, h, kMaxRects, s), "64-bit overflow check");
}

void TestReleaseAndRectBounds()
{
    std::vector<uint8_t> shm = MakeShm(5);
    Snap s;
    CopyPayload(shm.data(), kBuf, CopyHeader<Header>(shm.data()), kMaxRects, s);
    ReleaseBuffers(s);
    Expect(s.pixels.capacity() == 0 && s.rects.capacity() == 0, "buffers released");

    Header h = CopyHeader<Header>(shm.data());
    h.rectsOffset = kBuf - 4;
    Expect(CopyPayload(shm.data(), kBuf, h, kMaxRects, s), "valid pixels still copy");
    Expect(s.rects.empty(), "out-of-bounds rect table ignored");
}

void TestMirrorMatchesProtocol()
{
    const std::string self = __FILE__;
    const std::string dir = self.substr(0, self.find_last_of("/\\") + 1);
    std::ifstream f(dir + "../include/BinaryProtocol.h");
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string cpp = ss.str();
    Expect(!cpp.empty(), "BinaryProtocol.h readable");
    const char* fields[] = {"uint32_t magic;", "uint32_t version;", "uint32_t sequence;",
                            "uint32_t flags;", "int32_t  x;", "int32_t  y;", "uint32_t width;",
                            "uint32_t height;", "uint32_t stride;", "uint32_t dataSize;",
                            "uint32_t rectCount;", "uint32_t rectsOffset;",
                            "int32_t  renderedHoverIndex;", "uint32_t targetInstanceId;",
                            "uint32_t passOffset;", "uint32_t reserved;"};
    size_t at = cpp.find("struct SharedRenderHeader");
    Expect(at != std::string::npos, "SharedRenderHeader found");
    for (const char* fd : fields)
    {
        const size_t next = at == std::string::npos ? at : cpp.find(fd, at);
        Expect(next != std::string::npos, fd);
        at = next;
    }
    Expect(cpp.find("SHARED_RENDER_MAGIC   = 0x57494E44") != std::string::npos, "magic matches");
    Expect(cpp.find("MAX_HOST_RENDER_RECTS = 256;") != std::string::npos, "max rects matches");
}

} // namespace

int main()
{
    TestMirrorMatchesProtocol();
    TestCopiesFrame();
    TestUsesHeaderCopy();
    TestTornFrameDropped();
    TestRejectsOversizeAndGeometry();
    TestReleaseAndRectBounds();
    if (g_failures == 0)
        std::printf("host_frame_snapshot: all passed\n");
    return g_failures == 0 ? 0 : 1;
}
