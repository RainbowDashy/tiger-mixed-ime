// Toast / 候选窗鼠标交互与输出工作区纯逻辑单测。

#include "ExtProtocol.h"
#include "OverlayInput.h"
#include "ShmFrame.h"
#include "TestHarness.h"

using namespace windlinux;

int main()
{
    CASE("按下动作：Toast 任意鼠标键（不含滚轮）关闭；其余不处理");
    CHECK(overlayPressAction(OVERLAY_KIND_TOAST, 1) == OverlayPress::Close);
    CHECK(overlayPressAction(OVERLAY_KIND_TOAST, 2) == OverlayPress::Close);
    CHECK(overlayPressAction(OVERLAY_KIND_TOAST, 3) == OverlayPress::Close);
    CHECK(overlayPressAction(OVERLAY_KIND_TOAST, 4) == OverlayPress::None);
    CHECK(overlayPressAction(OVERLAY_KIND_TOAST, 5) == OverlayPress::None);
    CHECK(overlayPressAction(OVERLAY_KIND_MENU, 1) == OverlayPress::None);

    CASE("悬停门控：窗口出现在静止指针下不算悬停，指针真动了才算");
    {
        HoverGate g;
        g.rebase(300, 400);
        CHECK(!g.accept(300, 400));
        CHECK(g.accept(301, 400));
        CHECK(!g.accept(301, 400));
        CHECK(g.accept(305, 402));
        HoverGate fresh;
        CHECK(fresh.accept(0, 0));
    }

    CASE("ClickGate：松开仍在同一项才选，且只选一次；移走 / 收起作废");
    {
        ClickGate g;
        g.press(2);
        CHECK_EQ(g.release(2), 2);
        CHECK_EQ(g.release(2), kNoHit);
        g.press(2);
        CHECK_EQ(g.release(3), kNoHit);
        g.press(2);
        CHECK_EQ(g.release(kNoHit), kNoHit);
        g.press(-2);
        CHECK_EQ(g.release(-2), -2);
        CHECK_EQ(g.release(0), kNoHit);
        g.press(1);
        g.cancel();
        CHECK_EQ(g.release(1), kNoHit);
    }

    CASE("CandidateDragGate：挪过阈值才跟随，过了就一直跟；松开丢失时 releaseIfUp 兜底");
    {
        CandidateDragGate g;
        CHECK(!g.move(10, 10).has_value());
        g.press(100, 100, 50, 60);
        CHECK(!g.move(104, 96).has_value());
        CHECK(!g.moving());
        using P = std::optional<std::pair<int32_t, int32_t>>;
        CHECK(g.move(105, 100) == P(std::make_pair(55, 60)));
        CHECK(g.move(100, 101) == P(std::make_pair(50, 61)));
        CHECK(g.release());
        CHECK(!g.release());
        CHECK(!g.move(200, 200).has_value());

        g.press(100, 100, 50, 60);
        g.move(103, 103);
        CHECK(!g.release());

        g.press(100, 100, 50, 60);
        g.move(100, 120);
        g.cancel();
        CHECK(!g.moving());
        CHECK(!g.release());

        CHECK(!g.releaseIfUp(false).has_value());
        g.press(100, 100, 50, 60);
        g.move(120, 100);
        CHECK(!g.releaseIfUp(true).has_value());
        CHECK(g.moving());
        CHECK(g.releaseIfUp(false) == std::optional<bool>(true));
        CHECK(!g.moving());
        CHECK(!g.move(130, 130).has_value());
        g.press(100, 100, 50, 60);
        CHECK(g.releaseIfUp(false) == std::optional<bool>(false));
    }

    CASE("rectContains：半开区间");
    CHECK(rectContains(Rect{10, 20, 5, 5}, 10, 20));
    CHECK(rectContains(Rect{10, 20, 5, 5}, 14, 24));
    CHECK(!rectContains(Rect{10, 20, 5, 5}, 15, 24));
    CHECK(!rectContains(Rect{10, 20, 5, 5}, 9, 20));

    CASE("outputWorkArea：输出矩形 ∩ _NET_WORKAREA；没有或不相交时取整块输出");
    {
        const Rect left{0, 0, 1920, 1080};
        const Rect right{1920, 0, 2560, 1440};
        const Rect net{0, 32, 4480, 1408};
        Rect w = outputWorkArea(left, net);
        CHECK(w.x == 0 && w.y == 32 && w.w == 1920 && w.h == 1048);
        w = outputWorkArea(right, net);
        CHECK(w.x == 1920 && w.y == 32 && w.w == 2560 && w.h == 1408);
        w = outputWorkArea(right, std::nullopt);
        CHECK(w.x == 1920 && w.y == 0 && w.w == 2560 && w.h == 1440);
        w = outputWorkArea(right, Rect{0, 0, 1920, 1080});
        CHECK(w.x == 1920 && w.y == 0 && w.w == 2560 && w.h == 1440);
    }

    CASE("scaleRect：逻辑矩形折成缩放后像素坐标");
    {
        Rect r = scaleRect(Rect{1920, 0, 1280, 720}, 1.5);
        CHECK(r.x == 2880 && r.y == 0 && r.w == 1920 && r.h == 1080);
        r = scaleRect(Rect{-1536, 100, 1536, 864}, 1.25);
        CHECK(r.x == -1920 && r.y == 125 && r.w == 1920 && r.h == 1080);
        r = scaleRect(Rect{10, 20, 30, 40}, 0);
        CHECK(r.x == 10 && r.y == 20 && r.w == 30 && r.h == 40);
    }

    CASE("layerUsableArea：原点取输出原点、尺寸取探测到的可用区；没量到 / 量歪了取整块输出");
    {
        const Rect out{1920, 0, 1280, 720};
        Rect r = layerUsableArea(out, 1280, 680);
        CHECK(r.x == 1920 && r.y == 0 && r.w == 1280 && r.h == 680);
        r = layerUsableArea(out, 0, 0);
        CHECK(r.x == 1920 && r.y == 0 && r.w == 1280 && r.h == 720);
        r = layerUsableArea(out, 1300, 700);
        CHECK(r.w == 1280 && r.h == 700);
        r = layerUsableArea(out, 1240, -5);
        CHECK(r.w == 1240 && r.h == 720);
    }

    TEST_MAIN_END();
}
