cmake_minimum_required(VERSION 3.16)
project(fcitx5-tiger-mixed-ime VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(GNUInstallDirs)
include(CTest)

option(BUILD_FCITX5_ADDON "Build the Fcitx5 engine shared library" ON)

if(BUILD_FCITX5_ADDON)
    find_package(Fcitx5Core REQUIRED)

    add_library(tiger-mixed-ime MODULE
        src/ipc_client.cpp
        src/tiger_engine.cpp
    )

    set_target_properties(tiger-mixed-ime PROPERTIES
        PREFIX ""
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )

    target_include_directories(tiger-mixed-ime PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )

    target_compile_options(tiger-mixed-ime PRIVATE
        -Wall -Wextra -Wpedantic
    )

    target_link_libraries(tiger-mixed-ime PRIVATE
        Fcitx5::Core
    )

    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/data/tiger-mixed-ime-addon.conf.in"
        "${CMAKE_CURRENT_BINARY_DIR}/tiger-mixed-ime-addon.conf"
        @ONLY
    )

    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/data/tiger-mixed-ime.conf.in"
        "${CMAKE_CURRENT_BINARY_DIR}/tiger-mixed-ime.conf"
        @ONLY
    )

    set(TIGER_ADDON_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/fcitx5"
        CACHE PATH "Install directory for Fcitx5 addon shared library")
    set(TIGER_PKGDATA_INSTALL_DIR "${CMAKE_INSTALL_DATADIR}/fcitx5"
        CACHE PATH "Install directory for Fcitx5 addon/inputmethod configs")

    install(TARGETS tiger-mixed-ime
        LIBRARY DESTINATION "${TIGER_ADDON_INSTALL_DIR}"
    )

    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/tiger-mixed-ime-addon.conf"
        DESTINATION "${TIGER_PKGDATA_INSTALL_DIR}/addon"
    )

    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/tiger-mixed-ime.conf"
        DESTINATION "${TIGER_PKGDATA_INSTALL_DIR}/inputmethod"
    )
endif()

if(BUILD_TESTING)
    find_package(Threads REQUIRED)
    add_executable(test_ipc_client
        src/ipc_client.cpp
        tests/test_ipc_client.cpp
    )
    target_include_directories(test_ipc_client PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_compile_options(test_ipc_client PRIVATE
        -Wall -Wextra -Werror
    )
    target_link_libraries(test_ipc_client PRIVATE Threads::Threads)
    add_test(NAME test_ipc_client COMMAND test_ipc_client)
endif()
