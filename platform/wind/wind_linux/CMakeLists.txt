# wind_linux：Tiger Mixed IME 的 Fcitx5 原生 UI addon（C++17；新版 Fcitx5 头文件下自动升 C++20）。
#
#   cmake -S platform/wind/wind_linux -B platform/wind/wind_linux/build -G Ninja
#   cmake --build platform/wind/wind_linux/build
#   ctest --test-dir platform/wind/wind_linux/build --output-on-failure
#
# 选项：
#   WIND_BUILD_ADDON   构建 Fcitx5 addon（需 Fcitx5Core 开发包）；关掉则只编纯逻辑库与单测
#   WIND_VARIANT_DEV   编出 dev 变体（运行时目录 TigerMixedIMEDev）
#   WIND_SERVICE_PATH  tiger-wind-service 的默认查找路径
#   WIND_ADDON_VERSION addon 版本（空 = 工程版本）
cmake_minimum_required(VERSION 3.16)
project(wind_linux VERSION 0.1.0 LANGUAGES CXX)

if(NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(WIND_BUILD_ADDON "Build the Fcitx5 addon" ON)
option(WIND_VARIANT_DEV "Build the dev variant" OFF)

set(WIND_SERVICE_PATH "" CACHE STRING "tiger-wind-service 的默认查找路径")
set(WIND_ADDON_VERSION "" CACHE STRING "addon 版本（空 = 工程版本）")
if(NOT WIND_ADDON_VERSION)
    set(WIND_ADDON_VERSION ${PROJECT_VERSION})
endif()

# ── 纯逻辑库（不依赖 Fcitx5，单测直接链接）──
add_library(windcore STATIC
    src/core/Bridge.cpp
    src/core/Codec.cpp
    src/core/HostUi.cpp
    src/core/KeyMap.cpp
    src/core/Menu.cpp
    src/core/ResponseRouter.cpp
    src/core/ServiceLauncher.cpp
    src/core/Utf.cpp
)
target_include_directories(windcore PUBLIC include)
target_compile_options(windcore PRIVATE -Wall -Wextra)
target_compile_definitions(windcore PRIVATE WIND_VARIANT_DEV=$<BOOL:${WIND_VARIANT_DEV}>)
if(WIND_SERVICE_PATH)
    target_compile_definitions(windcore PUBLIC WIND_SERVICE_PATH="${WIND_SERVICE_PATH}")
endif()
find_package(Threads REQUIRED)
target_link_libraries(windcore PUBLIC Threads::Threads)

# ── 单测 ──
enable_testing()
foreach(t codec_test keymap_test router_test bridge_test protocol_sync_test launcher_test
        menu_test host_ui_test eaten_keys_test)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE windcore)
    target_compile_definitions(${t} PRIVATE
        WIND_PROTOCOL_RS="${CMAKE_CURRENT_SOURCE_DIR}/../crates/wind-ipc/src/protocol.rs"
        WIND_REPO_DIR="${CMAKE_CURRENT_SOURCE_DIR}/..")
    add_test(NAME ${t} COMMAND ${t})
endforeach()

# ── Fcitx5 原生 UI addon（纯 Fcitx5::Core + Fcitx5::Utils，零 Wayland/XCB 客户端依赖）──
if(WIND_BUILD_ADDON)
    find_package(Fcitx5Core 5.0 REQUIRED)
    find_package(Fcitx5Utils 5.0 REQUIRED)

    add_library(windinput MODULE
        src/fcitx/WindEngine.cpp
    )
    target_link_libraries(windinput PRIVATE windcore Fcitx5::Core Fcitx5::Utils)

    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_LIBRARIES Fcitx5::Utils)
    check_cxx_source_compiles("
        #include <fcitx-utils/key.h>
        #include <fcitx-utils/log.h>
        FCITX_DEFINE_LOG_CATEGORY(probe_log, \"probe\");
        int main() { FCITX_LOGC(probe_log, Debug) << fcitx::Key(\"a\").toString(); return 0; }
    " WIND_FCITX_HEADERS_OK_AT_DEFAULT_STD)
    unset(CMAKE_REQUIRED_LIBRARIES)
    if(NOT WIND_FCITX_HEADERS_OK_AT_DEFAULT_STD)
        message(STATUS "Fcitx5 头文件需要 C++20，addon 按 C++20 编译")
        target_compile_features(windinput PRIVATE cxx_std_20)
    endif()

    target_compile_options(windinput PRIVATE -Wall -Wextra)
    set_target_properties(windinput PROPERTIES PREFIX "lib")

    configure_file(data/windinput-addon.conf.in
        ${CMAKE_CURRENT_BINARY_DIR}/share/fcitx5/addon/windinput.conf @ONLY)
    configure_file(data/windinput.conf.in
        ${CMAKE_CURRENT_BINARY_DIR}/share/fcitx5/inputmethod/windinput.conf @ONLY)

    include(GNUInstallDirs)
    install(TARGETS windinput DESTINATION ${CMAKE_INSTALL_LIBDIR}/fcitx5)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/share/fcitx5/addon/windinput.conf
        DESTINATION ${CMAKE_INSTALL_DATADIR}/fcitx5/addon)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/share/fcitx5/inputmethod/windinput.conf
        DESTINATION ${CMAKE_INSTALL_DATADIR}/fcitx5/inputmethod)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/icons/hicolor")
        install(DIRECTORY data/icons/hicolor DESTINATION ${CMAKE_INSTALL_DATADIR}/icons)
    endif()
endif()
