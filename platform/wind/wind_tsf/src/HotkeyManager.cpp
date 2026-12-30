#include "HotkeyManager.h"

void CHotkeyManager::UpdateHotkeys(const std::vector<uint32_t>& keyUpHotkeys)
{
    _keyUpHotkeys.clear();
    _keyUpSession.clear();
    _keyUpNonSession.clear();

    for (uint32_t hash : keyUpHotkeys)
    {
        uint32_t rawHash = hash & ~HOTKEY_POLICY_MASK;
        _keyUpHotkeys.insert(rawHash);
        if (hash & HOTKEY_POLICY_SESSION)
            _keyUpSession.insert(rawHash);
        else
            _keyUpNonSession.insert(rawHash);
    }

    WIND_LOG_DEBUG_FMT(L"HotkeyManager::UpdateHotkeys: keyUp=%d", (int)_keyUpHotkeys.size());
}

BOOL CHotkeyManager::IsKeyUpHotkey(uint32_t keyHash) const
{
    return _keyUpHotkeys.find(keyHash) != _keyUpHotkeys.end();
}

BOOL CHotkeyManager::IsKeyUpSessionOnlyHotkey(uint32_t keyHash) const
{
    return _keyUpSession.find(keyHash) != _keyUpSession.end()
        && _keyUpNonSession.find(keyHash) == _keyUpNonSession.end();
}

BOOL CHotkeyManager::IsToggleModeKeyByVK(WPARAM vk)
{
    switch (vk)
    {
    case VK_LSHIFT:
    case VK_RSHIFT:
    case VK_SHIFT:
    case VK_LCONTROL:
    case VK_RCONTROL:
    case VK_CONTROL:
    case VK_CAPITAL:
        return TRUE;
    default:
        return FALSE;
    }
}

HotkeyType CHotkeyManager::ClassifyInputKey(WPARAM vk, uint32_t modifiers)
{
    if (modifiers & (KEYMOD_CTRL | KEYMOD_ALT))
        return HotkeyType::None;

    if (vk >= 'A' && vk <= 'Z')
        return HotkeyType::Letter;

    if (vk >= '0' && vk <= '9')
        return (modifiers & KEYMOD_SHIFT) ? HotkeyType::Punctuation : HotkeyType::Number;

    if ((vk >= VK_NUMPAD0 && vk <= VK_NUMPAD9) ||
        vk == VK_MULTIPLY || vk == VK_ADD || vk == VK_SUBTRACT ||
        vk == VK_DECIMAL || vk == VK_DIVIDE)
        return HotkeyType::Number;

    if (IsPunctuationKey(vk))
        return HotkeyType::Punctuation;

    switch (vk)
    {
    case VK_BACK:   return HotkeyType::Backspace;
    case VK_RETURN: return HotkeyType::Enter;
    case VK_ESCAPE: return HotkeyType::Escape;
    case VK_SPACE:  return HotkeyType::Space;
    case VK_TAB:    return HotkeyType::Tab;
    case VK_PRIOR:
    case VK_NEXT:   return HotkeyType::PageKey;
    case VK_LEFT:
    case VK_RIGHT:
    case VK_UP:
    case VK_DOWN:
    case VK_HOME:
    case VK_END:
    case VK_DELETE:
    case VK_INSERT: return HotkeyType::CursorKey;
    default:        return HotkeyType::None;
    }
}

BOOL CHotkeyManager::IsPunctuationKey(WPARAM vk)
{
    switch (vk)
    {
    case VK_OEM_COMMA:
    case VK_OEM_PERIOD:
    case VK_OEM_1:
    case VK_OEM_2:
    case VK_OEM_3:
    case VK_OEM_4:
    case VK_OEM_5:
    case VK_OEM_6:
    case VK_OEM_7:
    case VK_OEM_MINUS:
    case VK_OEM_PLUS:
        return TRUE;
    default:
        return FALSE;
    }
}

wchar_t CHotkeyManager::VirtualKeyToPunctuation(WPARAM vk, BOOL shiftPressed)
{
    switch (vk)
    {
    case VK_OEM_COMMA:  return shiftPressed ? L'<' : L',';
    case VK_OEM_PERIOD: return shiftPressed ? L'>' : L'.';
    case VK_OEM_1:      return shiftPressed ? L':' : L';';
    case VK_OEM_2:      return shiftPressed ? L'?' : L'/';
    case VK_OEM_3:      return shiftPressed ? L'~' : L'`';
    case VK_OEM_4:      return shiftPressed ? L'{' : L'[';
    case VK_OEM_5:      return shiftPressed ? L'|' : L'\\';
    case VK_OEM_6:      return shiftPressed ? L'}' : L']';
    case VK_OEM_7:      return shiftPressed ? L'"' : L'\'';
    case VK_OEM_MINUS:  return shiftPressed ? L'_' : L'-';
    case VK_OEM_PLUS:   return shiftPressed ? L'+' : L'=';
    default:            return 0;
    }
}

uint32_t CHotkeyManager::CalcKeyHash(uint32_t modifiers, uint32_t keyCode)
{
    return (modifiers << 16) | (keyCode & 0xFFFF);
}

uint32_t CHotkeyManager::GetCurrentModifiers()
{
    auto down = [](int vk) { return (GetAsyncKeyState(vk) & 0x8000) || (GetKeyState(vk) & 0x8000); };
    uint32_t modifiers = 0;
    if (down(VK_SHIFT))   modifiers |= KEYMOD_SHIFT;
    if (down(VK_CONTROL)) modifiers |= KEYMOD_CTRL;
    if (down(VK_MENU))    modifiers |= KEYMOD_ALT;
    if (down(VK_LSHIFT))  modifiers |= (KEYMOD_SHIFT | KEYMOD_LSHIFT);
    if (down(VK_RSHIFT))  modifiers |= (KEYMOD_SHIFT | KEYMOD_RSHIFT);
    if (down(VK_LCONTROL)) modifiers |= (KEYMOD_CTRL | KEYMOD_LCTRL);
    if (down(VK_RCONTROL)) modifiers |= (KEYMOD_CTRL | KEYMOD_RCTRL);
    if (down(VK_LMENU) || down(VK_RMENU)) modifiers |= KEYMOD_ALT;
    return modifiers;
}
