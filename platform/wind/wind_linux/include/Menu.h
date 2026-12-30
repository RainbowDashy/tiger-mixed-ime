// Fcitx5 原生状态区菜单项与服务端 `CMD_MENU_ACTION` ID 映射。
// ID 真源：`platform/wind/crates/tiger-wind-service/src/coordinator.rs` (`MENU_ID_*`)。
#pragma once

#include <cstdint>
#include <vector>

namespace windlinux {

constexpr int32_t MENU_ID_TOGGLE_MODE = 1001;
constexpr int32_t MENU_ID_TOGGLE_TRADITIONAL = 1002;
constexpr int32_t MENU_ID_TOGGLE_VERTICAL = 1003;
constexpr int32_t MENU_ID_RELOAD_ENGINE = 1004;
constexpr int32_t MENU_ID_OPEN_DATA_DIR = 1005;
constexpr int32_t MENU_ID_RESTART = 1006;
constexpr int32_t MENU_ID_SCHEME_TIGER = 1009;
constexpr int32_t MENU_ID_SCHEME_MOHU_ZRM = 1010;

struct NativeMenuItem {
    int32_t id;
    const char* actionName;
    const char* label;
};

/// 挂在 Fcitx5 状态区下拉菜单里的原生条目清单。
const std::vector<NativeMenuItem>& nativeMenuItems();

} // namespace windlinux
