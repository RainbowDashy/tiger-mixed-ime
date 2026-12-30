# Modified 2026-12-14 for tiger-mixed-ime: emit `_x86` suffix on Win32 builds so
# CMake (`-A Win32`) matches Makefile (`wind_tsf_x86[_dev].dll`) and the Windows installer.
cmake_minimum_required(VERSION 3.15)
project(WindTsf)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Static MSVC CRT (/MT) so the injected TSF DLL has zero external VC++ runtime dependencies.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

if(MSVC)
    add_compile_options(/MP)
endif()

option(WIND_DEV_VARIANT "Build debug variant with separate CLSID/pipe names" OFF)

if(MSVC_CXX_ARCHITECTURE_ID STREQUAL "ARM64")
    set(WIND_TSF_ARCH_SUFFIX "_arm64")
elseif(MSVC_CXX_ARCHITECTURE_ID STREQUAL "X86" OR CMAKE_SIZEOF_VOID_P EQUAL 4)
    set(WIND_TSF_ARCH_SUFFIX "_x86")
else()
    set(WIND_TSF_ARCH_SUFFIX "")
endif()

if(WIND_DEV_VARIANT)
    add_definitions(-DWIND_DEV_VARIANT)
    set(TSF_TARGET_NAME "wind_tsf${WIND_TSF_ARCH_SUFFIX}_dev")
else()
    set(TSF_TARGET_NAME "wind_tsf${WIND_TSF_ARCH_SUFFIX}")
endif()

if(NOT DEFINED APP_VERSION_MAJOR)
    set(APP_VERSION_MAJOR 0)
endif()
if(NOT DEFINED APP_VERSION_MINOR)
    set(APP_VERSION_MINOR 0)
endif()
if(NOT DEFINED APP_VERSION_PATCH)
    set(APP_VERSION_PATCH 0)
endif()
if(NOT DEFINED APP_VERSION_BUILD)
    set(APP_VERSION_BUILD 0)
endif()
if(NOT DEFINED APP_VERSION_STR)
    set(APP_VERSION_STR "${APP_VERSION_MAJOR}.${APP_VERSION_MINOR}.${APP_VERSION_PATCH}")
endif()

configure_file(
    ${CMAKE_SOURCE_DIR}/res/version.rc.in
    ${CMAKE_BINARY_DIR}/version.rc
    @ONLY
)

if(WIND_DEV_VARIANT)
    set(TSF_OUTPUT_DIR ${CMAKE_SOURCE_DIR}/../build_dev)
else()
    set(TSF_OUTPUT_DIR ${CMAKE_SOURCE_DIR}/../build)
endif()
if(WIND_TSF_OUTPUT_DIR)
    set(TSF_OUTPUT_DIR "${WIND_TSF_OUTPUT_DIR}")
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${TSF_OUTPUT_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${TSF_OUTPUT_DIR})

foreach(CONFIG ${CMAKE_CONFIGURATION_TYPES})
    string(TOUPPER ${CONFIG} CONFIG_UPPER)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CONFIG_UPPER} ${TSF_OUTPUT_DIR})
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${CONFIG_UPPER} ${TSF_OUTPUT_DIR})
endforeach()

include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${CMAKE_SOURCE_DIR}/src)

option(WIND_TSF_BUILD_DLL "Build the wind_tsf DLL target" ON)
if(WIND_TSF_BUILD_DLL)
    set(SOURCES
        src/dllmain.cpp
        src/Globals.cpp
        src/ClassFactory.cpp
        src/Register.cpp
        src/TextService.cpp
        src/KeyEventSink.cpp
        src/IPCClient.cpp
        src/LangBarItemButton.cpp
        src/IconShmReader.cpp
        src/CaretEditSession.cpp
        src/DisplayAttributeInfo.cpp
        src/HotkeyManager.cpp
        src/HostWindow.cpp
        src/FileLogger.cpp
        src/InstallPaths.cpp
    )

    set(RESOURCE_FILES
        ${CMAKE_SOURCE_DIR}/res/resource.rc
        ${CMAKE_BINARY_DIR}/version.rc
    )

    add_library(${TSF_TARGET_NAME} SHARED ${SOURCES} ${RESOURCE_FILES})

    target_compile_definitions(${TSF_TARGET_NAME} PRIVATE
        UNICODE
        _UNICODE
        _WINDOWS
        _USRDLL
    )

    target_compile_options(${TSF_TARGET_NAME} PRIVATE
        /utf-8
        /W4
        /wd4100
    )

    if(MSVC)
        target_compile_options(${TSF_TARGET_NAME} PRIVATE
            $<$<CONFIG:Release>:/O1>
            $<$<CONFIG:Release>:/Gy>
            $<$<CONFIG:Release>:/Gw>
            $<$<CONFIG:Release>:/GL>
        )
        target_link_options(${TSF_TARGET_NAME} PRIVATE
            $<$<CONFIG:Release>:/OPT:REF>
            $<$<CONFIG:Release>:/OPT:ICF>
            $<$<CONFIG:Release>:/LTCG>
        )
    endif()

    configure_file(
        ${CMAKE_SOURCE_DIR}/wind_tsf.def.in
        ${CMAKE_BINARY_DIR}/${TSF_TARGET_NAME}.def
        @ONLY
    )
    target_sources(${TSF_TARGET_NAME} PRIVATE ${CMAKE_BINARY_DIR}/${TSF_TARGET_NAME}.def)
endif()

option(WIND_TSF_TESTS "Build wind_tsf unit tests" OFF)
if(WIND_TSF_TESTS)
    enable_testing()
    function(wind_add_policy_test test_name test_src)
        add_executable(${test_name}_test ${test_src})
        target_include_directories(${test_name}_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
        if(MSVC)
            target_compile_options(${test_name}_test PRIVATE /utf-8 /W4)
        endif()
        add_test(NAME ${test_name} COMMAND ${test_name}_test)
    endfunction()

    wind_add_policy_test(caret_default_pos_policy    tests/caret_default_pos_policy_test.cpp)
    wind_add_policy_test(composition_placeholder     tests/composition_placeholder_test.cpp)
    wind_add_policy_test(composition_recover_policy  tests/composition_recover_policy_test.cpp)
    wind_add_policy_test(ctrl_alt_cleanup_policy     tests/ctrl_alt_cleanup_policy_test.cpp)
    wind_add_policy_test(ctrl_space_policy           tests/ctrl_space_policy_test.cpp)
    wind_add_policy_test(editable_context_policy     tests/editable_context_policy_test.cpp)
    wind_add_policy_test(focus_flip_policy           tests/focus_flip_policy_test.cpp)
    wind_add_policy_test(focus_input_scope_policy    tests/focus_input_scope_policy_test.cpp)
    wind_add_policy_test(host_band_policy            tests/host_band_policy_test.cpp)
    wind_add_policy_test(host_click_policy           tests/host_click_policy_test.cpp)
    wind_add_policy_test(host_frame_snapshot         tests/host_frame_snapshot_test.cpp)
    wind_add_policy_test(host_menu_policy            tests/host_menu_policy_test.cpp)
    wind_add_policy_test(imm_candidate_form_policy   tests/imm_candidate_form_policy_test.cpp)
    wind_add_policy_test(installer_guard             tests/installer_guard_test.cpp)
    wind_add_policy_test(loading_icon                tests/loading_icon_test.cpp)
    wind_add_policy_test(number_key_policy           tests/number_key_policy_test.cpp)
    wind_add_policy_test(service_ready_retry_policy  tests/service_ready_retry_policy_test.cpp)
    wind_add_policy_test(session_key_policy          tests/session_key_policy_test.cpp)
    wind_add_policy_test(skip_key_table              tests/skip_key_table_test.cpp)
    wind_add_policy_test(smart_punct_prev_char       tests/smart_punct_prev_char_test.cpp)
    wind_add_policy_test(space_key_policy            tests/space_key_policy_test.cpp)
    wind_add_policy_test(toggle_tap_policy           tests/toggle_tap_policy_test.cpp)
endif()
