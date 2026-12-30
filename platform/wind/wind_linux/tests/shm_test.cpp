// SHM 帧读端与候选窗落位几何单测。SHM 用本进程建一段假装是服务端写的（布局按 Rust
// `shared_render_frame.rs::encode_frame_into`：64 字节头 + 紧跟像素）。
// Modified 2026-12-14 for tiger-mixed-ime: add seqlock `sequence == 0` in-flight rejection test.

#include "ExtProtocol.h"
#include "Protocol.h"
#include "ShmFrame.h"
#include "TestHarness.h"

#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>

using namespace windlinux;

namespace {

struct FakeServiceShm {
    std::string name;
    int fd = -1;
    uint8_t* p = nullptr;
    size_t size;

    FakeServiceShm(size_t sz) : size(sz)
    {
        name = "/wl_test_" + std::to_string(getpid());
        shm_unlink(name.c_str());
        fd = shm_open(name.c_str(), O_CREAT | O_RDWR | O_EXCL, 0600);
        if (ftruncate(fd, off_t(size)) != 0) {
            std::printf("ftruncate 失败\n");
        }
        p = static_cast<uint8_t*>(mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    }
    ~FakeServiceShm()
    {
        munmap(p, size);
        close(fd);
        shm_unlink(name.c_str());
    }

    void write(uint32_t seq, int32_t x, int32_t y, uint32_t w, uint32_t h, uint8_t fill,
               uint32_t dataSizeOverride = 0)
    {
        SharedRenderHeader hdr{};
        hdr.magic = SHARED_RENDER_MAGIC;
        hdr.version = SHARED_RENDER_VERSION;
        hdr.sequence = seq;
        hdr.flags = SHARED_FLAG_VISIBLE | SHARED_FLAG_CONTENT_READY;
        hdr.x = x;
        hdr.y = y;
        hdr.width = w;
        hdr.height = h;
        hdr.stride = w * 4;
        hdr.dataSize = dataSizeOverride ? dataSizeOverride : w * h * 4;
        size_t pix = size_t(w) * h * 4;
        std::memset(p + 64, fill, pix + 64 <= size ? pix : size - 64);
        std::memcpy(p, &hdr, sizeof(hdr));
    }
};

void TestReadFrame()
{
    CASE("SHM：读出头部字段与像素拷贝");
    FakeServiceShm svc(1 << 20);
    ShmFrameReader r;
    CHECK(r.open(svc.name, svc.size));
    svc.write(5, -3, 40, 10, 4, 0x7F);
    SharedFrame f;
    CHECK(r.snapshot(f));
    CHECK_EQ(f.sequence, 5u);
    CHECK_EQ(f.screenX, -3);
    CHECK_EQ(f.screenY, 40);
    CHECK_EQ(f.width, 10u);
    CHECK_EQ(f.bgra.size(), size_t(10 * 4 * 4));
    CHECK_EQ(f.bgra[0], uint8_t(0x7F));
    CHECK((f.flags & SHARED_FLAG_VISIBLE) != 0);

    CASE("拷贝与 SHM 脱钩：服务端写下一帧不改已取出的像素");
    svc.write(6, 0, 0, 10, 4, 0x11);
    CHECK_EQ(f.bgra[0], uint8_t(0x7F));
    CHECK(r.snapshot(f));
    CHECK_EQ(f.bgra[0], uint8_t(0x11));
}

void TestRejectBad()
{
    CASE("magic 不对 / 尺寸越界 / 头部自相矛盾 → 拒收，不越界读");
    FakeServiceShm svc(4096);
    ShmFrameReader r;
    CHECK(r.open(svc.name, svc.size));
    SharedFrame f;
    CHECK(!r.snapshot(f));
    svc.write(1, 0, 0, 100, 100, 0);
    CHECK(!r.snapshot(f));
    svc.write(1, 0, 0, 4, 4, 0, /*dataSize=*/16);
    CHECK(!r.snapshot(f));

    CASE("宽高超过 16384：拒收");
    {
        FakeServiceShm big(64 + 16385 * 4 + 64);
        ShmFrameReader rb;
        CHECK(rb.open(big.name, big.size));
        big.write(1, 0, 0, 16385, 1, 0x10);
        CHECK(!rb.snapshot(f));
        big.write(2, 0, 0, 16384, 1, 0x10);
        CHECK(rb.snapshot(f));
    }

    CASE("写端进行中（sequence=0）：seqlock 拒收且不覆盖旧帧");
    SharedRenderHeader inflight{};
    inflight.magic = SHARED_RENDER_MAGIC;
    inflight.version = SHARED_RENDER_VERSION;
    inflight.sequence = 0;
    inflight.flags = SHARED_FLAG_VISIBLE;
    std::memcpy(svc.p, &inflight, sizeof(inflight));
    CHECK(!r.snapshot(f));

    CASE("隐藏帧（dataSize=0）：成功、像素为空");
    SharedRenderHeader hdr{};
    hdr.magic = SHARED_RENDER_MAGIC;
    hdr.sequence = 9;
    std::memcpy(svc.p, &hdr, sizeof(hdr));
    CHECK(r.snapshot(f));
    CHECK(f.bgra.empty());
    CHECK_EQ(f.sequence, 9u);
}

void TestOpenMissing()
{
    CASE("服务还没建段：open 失败而不是崩");
    ShmFrameReader r;
    CHECK(!r.open("/wl_definitely_missing_" + std::to_string(getpid())));
    CHECK(!r.isOpen());
    SharedFrame f;
    CHECK(!r.snapshot(f));
}

void TestOpenGuards()
{
    CASE("段还没定长（O_CREAT 与 ftruncate 之间，大小 0）：拒绝映射");
    {
        std::string name = "/wl_zero_" + std::to_string(getpid());
        shm_unlink(name.c_str());
        int fd = shm_open(name.c_str(), O_CREAT | O_RDWR | O_EXCL, 0600);
        CHECK(fd >= 0);
        ShmFrameReader r;
        CHECK(!r.open(name));
        CHECK(!r.isOpen());
        CHECK(r.lastError().find("字节") != std::string::npos);
        CHECK(ftruncate(fd, 4096) == 0);
        CHECK(r.open(name));
        close(fd);
        shm_unlink(name.c_str());
    }

    CASE("段比 4MB 小：只映射实际大小，帧头声称的像素越过段尾时拒收");
    {
        FakeServiceShm svc(4096);
        ShmFrameReader r;
        CHECK(r.open(svc.name));
        svc.write(1, 0, 0, 100, 100, 0);
        SharedFrame f;
        CHECK(!r.snapshot(f));
        svc.write(2, 0, 0, 4, 4, 0x33);
        CHECK(r.snapshot(f));
        CHECK_EQ(f.bgra.size(), size_t(64));
    }

    CASE("段的属主不是本用户：拒绝映射");
    {
        FakeServiceShm svc(4096);
        ShmFrameReader r;
        CHECK(!r.open(svc.name, ShmFrameReader::kDefaultSize, ShmFrameReader::currentUid() + 1));
        CHECK(!r.isOpen());
        CHECK(r.lastError().find("属主") != std::string::npos);
        CHECK(r.open(svc.name, ShmFrameReader::kDefaultSize, ShmFrameReader::currentUid()));
    }
}

void TestPlacement()
{
    const Rect wa{0, 0, 1920, 1080};
    CASE("落位：放得下就照服务端给的点");
    Rect r = placePanel(100, 200, 300, 150, wa, false);
    CHECK(r.x == 100 && r.y == 200);

    CASE("右溢回拉、左溢推回");
    r = placePanel(1800, 200, 300, 150, wa, false);
    CHECK_EQ(r.x, 1620);
    r = placePanel(-50, 200, 300, 150, wa, false);
    CHECK_EQ(r.x, 0);

    CASE("下方放不下 → 翻到光标上方（让出 18px 光标高）");
    r = placePanel(100, 1000, 300, 150, wa, false);
    CHECK_EQ(r.y, 1000 - 18 - 150);

    CASE("固定位置（absolute）只钳制不翻转");
    r = placePanel(100, 1000, 300, 150, wa, true);
    CHECK_EQ(r.y, 1080 - 150);

    CASE("翻转后仍越界 → 夹进工作区");
    r = placePanel(100, 100, 300, 1000, Rect{0, 0, 1920, 1080}, false);
    CHECK(r.y >= 0 && r.y + 1000 <= 1080);

    CASE("候选窗拖动锚：锚 > 固定位置 > 跟随光标；窗口 = 锚 − 内容偏移，只钳制不翻转");
    const std::optional<std::pair<int32_t, int32_t>> none;
    r = placeCandidate(100, 200, 300, 150, wa, false, none, 8, 12);
    CHECK(r.x == 100 && r.y == 200);
    r = placeCandidate(100, 1000, 300, 150, wa, false, none, 8, 12);
    CHECK_EQ(r.y, 1000 - 18 - 150);
    const auto pin = std::make_optional(std::make_pair(int32_t(500), int32_t(400)));
    r = placeCandidate(100, 200, 300, 150, wa, false, pin, 8, 12);
    CHECK(r.x == 492 && r.y == 388);
    r = placeCandidate(640, 480, 300, 150, wa, true, pin, 8, 12);
    CHECK(r.x == 492 && r.y == 388);
    r = placeCandidate(100, 200, 300, 150, wa, false,
                       std::make_optional(std::make_pair(int32_t(500), int32_t(1000))), 0, 0);
    CHECK_EQ(r.y, 1080 - 150);
}

OverlayFramePayload overlay(uint32_t place, int32_t x, int32_t y, int32_t altX, int32_t altY)
{
    OverlayFramePayload p;
    p.flags = 1;
    p.place = place;
    p.x = x;
    p.y = y;
    p.altX = altX;
    p.altY = altY;
    p.width = 120;
    p.height = 40;
    p.contentX = 8;
    p.contentY = 4;
    p.contentW = 100;
    p.contentH = 30;
    return p;
}

void TestOverlayPlacement()
{
    const Rect wa{0, 0, 1920, 1080};
    CASE("浮层 ABSOLUTE：内容盒照搬，窗口 = 内容 − 阴影扩边");
    Rect r = placeOverlay(overlay(OVERLAY_PLACE_ABSOLUTE, 500, 600, 0, 0), wa, 0, 0);
    CHECK(r.x == 492 && r.y == 596 && r.w == 120 && r.h == 40);

    CASE("浮层 ABSOLUTE 越界只夹回");
    r = placeOverlay(overlay(OVERLAY_PLACE_ABSOLUTE, 1900, -20, 0, 0), wa, 0, 0);
    CHECK(r.x == 1920 - 100 - 8 && r.y == -4);

    CASE("浮层 FLIP：放得下用首选点；下溢用备选点；备选越过上沿贴下沿");
    r = placeOverlay(overlay(OVERLAY_PLACE_FLIP, 100, 200, 100, 150), wa, 0, 0);
    CHECK(r.x == 92 && r.y == 196);
    r = placeOverlay(overlay(OVERLAY_PLACE_FLIP, 100, 1070, 100, 1000), wa, 0, 0);
    CHECK_EQ(r.y, 1000 - 4);
    r = placeOverlay(overlay(OVERLAY_PLACE_FLIP, 100, 1070, 100, -10), wa, 0, 0);
    CHECK_EQ(r.y, 1080 - 30 - 4);

    CASE("浮层 ANCHOR：七个锚点 + 留白");
    auto anchored = [&](uint32_t a) {
        OverlayFramePayload p = overlay(OVERLAY_PLACE_ANCHOR, 0, 0, 0, 0);
        p.anchor = a;
        p.margin = 12;
        Rect w = placeOverlay(p, wa, 0, 0);
        return std::make_pair(w.x + 8, w.y + 4);
    };
    CHECK(anchored(OVERLAY_ANCHOR_CENTER) == std::make_pair(960 - 50, 540 - 15));
    CHECK(anchored(OVERLAY_ANCHOR_TOP_LEFT) == std::make_pair(12, 12));
    CHECK(anchored(OVERLAY_ANCHOR_TOP_RIGHT) == std::make_pair(1920 - 12 - 100, 12));
    CHECK(anchored(OVERLAY_ANCHOR_BOTTOM_LEFT) == std::make_pair(12, 1080 - 12 - 30));
    CHECK(anchored(OVERLAY_ANCHOR_BOTTOM_RIGHT) == std::make_pair(1920 - 112, 1080 - 42));
    CHECK(anchored(OVERLAY_ANCHOR_TOP_CENTER) == std::make_pair(910, 12));
    CHECK(anchored(OVERLAY_ANCHOR_BOTTOM_CENTER) == std::make_pair(910, 1038));
}

void TestHitTestAndGeometry()
{
    CASE("命中测试：候选下标 / 翻页 -1 -2 / 未命中");
    std::vector<CandidateHitRect> rects = {{0, 10, 5, 40, 20}, {1, 60, 5, 40, 20}, {-2, 200, 5, 16, 20}};
    CHECK_EQ(hitTest(rects, 12, 6), 0);
    CHECK_EQ(hitTest(rects, 99, 24), 1);
    CHECK_EQ(hitTest(rects, 100, 24), kNoHit);
    CHECK_EQ(hitTest(rects, 205, 10), -2);
    CHECK_EQ(hitTest(rects, 0, 0), kNoHit);

    CASE("位图像素 → 逻辑坐标：向外取整，宽高至少 1");
    Rect a = toLogicalCover(Rect{3, 4, 5, 1}, 2.0);
    CHECK(a.x == 1 && a.y == 2 && a.w == 3 && a.h == 1);
    Rect b = toLogicalCover(Rect{10, 10, 30, 15}, 1.5);
    CHECK(b.x == 6 && b.y == 6 && b.w == 21 && b.h == 11);
    Rect c = toLogicalCover(Rect{7, 8, 9, 10}, 1.0);
    CHECK(c.x == 7 && c.y == 8 && c.w == 9 && c.h == 10);
    Rect d = toLogicalCover(Rect{7, 8, 9, 10}, 0.0);
    CHECK(d.w == 9);

    CASE("内容偏移只取通知与 SHM 同帧时的那份");
    HostRenderFramePayload p;
    p.seq = 7;
    p.contentX = 24;
    p.contentY = -3;
    CHECK(frameContentOffset(p, 7) == std::make_optional(std::make_pair(int32_t(24), int32_t(-3))));
    CHECK(!frameContentOffset(p, 8).has_value());
}

} // namespace

int main()
{
    TestReadFrame();
    TestRejectBad();
    TestOpenMissing();
    TestOpenGuards();
    TestPlacement();
    TestOverlayPlacement();
    TestHitTestAndGeometry();
    TEST_MAIN_END();
}
