#include "Menu.h"

namespace windlinux {

const std::vector<NativeMenuItem>& nativeMenuItems()
{
    static const std::vector<NativeMenuItem> kItems = {
        {MENU_ID_TOGGLE_MODE, "tigerime-toggle-mode", "中/英切换"},
        {MENU_ID_SCHEME_TIGER, "tigerime-scheme-tiger", "方案：虎码整句"},
        {MENU_ID_SCHEME_MOHU_ZRM, "tigerime-scheme-mohu-zrm", "方案：自然码双拼"},
        {MENU_ID_TOGGLE_TRADITIONAL, "tigerime-toggle-s2t", "简/繁切换"},
        {MENU_ID_TOGGLE_VERTICAL, "tigerime-toggle-vertical", "横/竖排候选"},
        {MENU_ID_RELOAD_ENGINE, "tigerime-reload", "重新加载词库与模型"},
        {MENU_ID_RESTART, "tigerime-restart", "重启服务"},
    };
    return kItems;
}

} // namespace windlinux
