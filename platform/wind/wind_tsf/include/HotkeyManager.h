#pragma once

#include "Globals.h"
#include "BinaryProtocol.h"
#include <vector>
#include <unordered_set>

enum class HotkeyType {
    None,
    ToggleMode,
    Hotkey,
    Letter,
    Number,
    Punctuation,
    Backspace,
    Enter,
    Escape,
    Space,
    Tab,
    PageKey,
    CursorKey,
    SelectKey,
};

class CHotkeyManager
{
public:
    CHotkeyManager() = default;
    ~CHotkeyManager() = default;

    // tiger-wind-service only populates keyUpHotkeys (Shift/Ctrl/CapsLock toggle keys);
    // keyDownHotkeys is always empty.
    void UpdateHotkeys(const std::vector<uint32_t>& keyUpHotkeys);

    BOOL IsKeyUpHotkey(uint32_t keyHash) const;
    BOOL IsKeyUpSessionOnlyHotkey(uint32_t keyHash) const;
    BOOL HasHotkeys() const { return !_keyUpHotkeys.empty(); }

    static BOOL IsToggleModeKeyByVK(WPARAM vk);
    static HotkeyType ClassifyInputKey(WPARAM vk, uint32_t modifiers);
    static BOOL IsPunctuationKey(WPARAM vk);
    static wchar_t VirtualKeyToPunctuation(WPARAM vk, BOOL shiftPressed);
    static uint32_t CalcKeyHash(uint32_t modifiers, uint32_t keyCode);
    static uint32_t GetCurrentModifiers();

    static constexpr uint32_t HOTKEY_POLICY_SESSION = 0x80000000;
    static constexpr uint32_t HOTKEY_POLICY_MASK    = 0xF0000000;

private:
    std::unordered_set<uint32_t> _keyUpHotkeys;
    std::unordered_set<uint32_t> _keyUpSession;
    std::unordered_set<uint32_t> _keyUpNonSession;
};
