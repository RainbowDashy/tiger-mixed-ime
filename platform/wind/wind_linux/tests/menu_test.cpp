// Fcitx5 原生菜单条目与服务端 `CMD_MENU_ACTION` 编码对齐单测。

#include "Codec.h"
#include "ExtProtocol.h"
#include "Menu.h"
#include "TestHarness.h"

#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_set>

using namespace windlinux;

namespace {

uint32_t u32At(const Bytes& b, size_t off)
{
    uint32_t v = 0;
    std::memcpy(&v, b.data() + off, 4);
    return v;
}

} // namespace

int main()
{
    CASE("原生菜单条目非空且 id / actionName 均唯一");
    const auto& items = nativeMenuItems();
    CHECK(!items.empty());
    std::unordered_set<int32_t> ids;
    std::unordered_set<std::string> names;
    for (const auto& it : items) {
        CHECK(it.id > 0);
        CHECK(it.actionName && *it.actionName);
        CHECK(it.label && *it.label);
        CHECK(ids.insert(it.id).second);
        CHECK(names.insert(it.actionName).second);
    }

    CASE("CMD_MENU_ACTION 编码：8 字节头 + i32 菜单 ID");
    Bytes f = encodeMenuActionFrame(MENU_ID_TOGGLE_MODE);
    CHECK_EQ(f.size(), HEADER_SIZE + 4);
    uint16_t cmd = uint16_t(f[2] | (f[3] << 8));
    CHECK_EQ(cmd, CMD_MENU_ACTION);
    CHECK_EQ(u32At(f, 4), 4u);
    CHECK_EQ(int32_t(u32At(f, HEADER_SIZE)), MENU_ID_TOGGLE_MODE);

    CASE("菜单 ID 与 coordinator.rs 真源一致");
    {
        std::ifstream in(std::string(WIND_REPO_DIR) + "/crates/tiger-wind-service/src/coordinator.rs");
        std::stringstream ss;
        ss << in.rdbuf();
        const std::string rs = ss.str();
        CHECK(!rs.empty());
        CHECK(rs.find("const MENU_ID_TOGGLE_MODE: i32 = 1001;") != std::string::npos);
        CHECK(rs.find("const MENU_ID_TOGGLE_TRADITIONAL: i32 = 1002;") != std::string::npos);
        CHECK(rs.find("const MENU_ID_TOGGLE_VERTICAL: i32 = 1003;") != std::string::npos);
        CHECK(rs.find("const MENU_ID_RELOAD_ENGINE: i32 = 1004;") != std::string::npos);
        CHECK(rs.find("const MENU_ID_RESTART: i32 = 1006;") != std::string::npos);
        CHECK(rs.find("const MENU_ID_SCHEME_TIGER: i32 = 1009;") != std::string::npos);
        CHECK(rs.find("const MENU_ID_SCHEME_MOHU_ZRM: i32 = 1010;") != std::string::npos);
    }

    TEST_MAIN_END();
}
