// SessionKeyPolicy 对称性测试（OnTestKeyDown / OnKeyDown 空闲透传 & 会话吃键）
//
// 跑法（纯 C++17、不含 Win32 头）：
//   g++ -std=c++17 -Wall -Wextra -I../include -o session_key_test session_key_policy_test.cpp && ./session_key_test

#include "SessionKeyPolicy.h"

#include <cstdio>

namespace
{
using wind::sessionkey::ShouldEatSessionOnlyKey;
using wind::sessionkey::ShouldEatSpaceKey;

int g_failures = 0;

void Expect(bool cond, const char* what)
{
    if (!cond)
    {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

void TestSessionOnlyKeysIdleVsActive()
{
    Expect(!ShouldEatSessionOnlyKey(false),
           "无会话时 Tab/CursorKey/PageKey/SelectKey/Backspace/Enter/Escape 必须放行");
    Expect(ShouldEatSessionOnlyKey(true),
           "有会话（含补码态）时 Tab/CursorKey/PageKey/SelectKey/Backspace/Enter/Escape 必须吃下");
}

void TestSpaceKeySymmetry()
{
    Expect(!ShouldEatSpaceKey(false, true, true, false, 0),
           "中文半角无会话且无自定义空格映射时 Space 必须放行");
    Expect(!ShouldEatSpaceKey(false, false, false, false, 0b1111),
           "英文半角无会话时 Space 不经本路径吃下");
    Expect(ShouldEatSpaceKey(true, true, true, false, 0),
           "中文有会话时 Space 恒吃（整句上屏）");
    Expect(ShouldEatSpaceKey(true, false, false, false, 0),
           "任意有输入会话时 Space 恒吃");
    Expect(ShouldEatSpaceKey(false, true, true, true, 0),
           "中文全角无会话时 Space 吃下出 U+3000");
    Expect(ShouldEatSpaceKey(false, true, true, false, 0b0001),
           "中文半角无会话且中半列配自定义映射时 Space 吃下");
}

} // namespace

int main()
{
    TestSessionOnlyKeysIdleVsActive();
    TestSpaceKeySymmetry();
    if (g_failures == 0)
        std::printf("session_key_policy_test: all passed\n");
    return g_failures == 0 ? 0 : 1;
}
