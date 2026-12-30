#include "OverlayInput.h"

#include "ExtProtocol.h"

#include <algorithm>
#include <cmath>

namespace windlinux {

OverlayPress overlayPressAction(uint32_t kind, uint8_t button)
{
    if (kind == OVERLAY_KIND_TOAST) {
        // 滚轮（4/5）不算点击：指针停在 Toast 上滚动页面时不该把它关掉。
        return button >= 1 && button <= 3 ? OverlayPress::Close : OverlayPress::None;
    }
    return OverlayPress::None;
}

bool rectContains(const Rect& r, int32_t x, int32_t y)
{
    return x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h;
}

Rect outputWorkArea(const Rect& output, const std::optional<Rect>& net)
{
    if (!net) {
        return output;
    }
    const int32_t l = std::max(output.x, net->x);
    const int32_t t = std::max(output.y, net->y);
    const int32_t r = std::min(output.x + output.w, net->x + net->w);
    const int32_t b = std::min(output.y + output.h, net->y + net->h);
    if (r <= l || b <= t) {
        return output;
    }
    return Rect{l, t, r - l, b - t};
}

Rect scaleRect(const Rect& logical, double scale)
{
    const double s = scale > 0 ? scale : 1.0;
    return Rect{int32_t(std::lround(logical.x * s)), int32_t(std::lround(logical.y * s)),
                int32_t(std::lround(logical.w * s)), int32_t(std::lround(logical.h * s))};
}

Rect layerUsableArea(const Rect& outputLogical, int32_t availW, int32_t availH)
{
    Rect r = outputLogical;
    if (availW > 0 && availW <= outputLogical.w) {
        r.w = availW;
    }
    if (availH > 0 && availH <= outputLogical.h) {
        r.h = availH;
    }
    return r;
}

} // namespace windlinux
