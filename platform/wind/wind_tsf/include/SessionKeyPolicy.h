// 会话专属键（Backspace / Enter / Escape / CursorKey / Tab / PageKey / SelectKey）与 Space 的
// OnTestKeyDown / OnKeyDown 对称吃键判据。
//
// Chrome / Electron / QQ 等宿主在 OnTestKeyDown 返回 *pfEaten = FALSE 后仍可能继续调用 OnKeyDown：
// 若 OnKeyDown 未对 Tab / PageKey / SelectKey / Space 应用与 OnTestKeyDown 相同的 hasInputSession
// 门控，就会在空闲中文模式下把这些键发往服务端并产生 test(FALSE)+down(TRUE) 翻转或吞键。
//
// 本头文件刻意**不含任何 Win32 头**，便于用 g++ 在 Linux 上直接单测（tests/session_key_policy_test.cpp）。
#pragma once

#include <cstdint>

#include "SpaceKeyPolicy.h"

namespace wind
{
namespace sessionkey
{

/// 仅在有输入会话（组合或候选活跃）时吃下的控制/补码/导航/翻页/选词键。
/// 对应 HotkeyType::{Backspace, Enter, Escape, CursorKey, Tab, PageKey, SelectKey}。
inline bool ShouldEatSessionOnlyKey(bool hasInputSession)
{
    return hasInputSession;
}

/// Space 键在 OnTestKeyDown 与 OnKeyDown 共用的吃键判据：
/// - 有输入会话（含正常预编辑与智能隔空补码态）：恒吃，由服务端执行整句上屏或选重；
/// - 空闲中文模式：仅当全角或自定义空格列启用时吃（见 SpaceKeyPolicy.h），其余一律透传。
inline bool ShouldEatSpaceKey(bool hasInputSession, bool chineseMode, bool chinesePunct,
                              bool fullWidth, uint8_t spaceCustomCols)
{
    return hasInputSession ||
           (chineseMode && wind::spacekey::ShouldEatIdleSpace(chinesePunct, fullWidth, spaceCustomCols));
}

} // namespace sessionkey
} // namespace wind
