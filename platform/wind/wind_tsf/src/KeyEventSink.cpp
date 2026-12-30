#include "KeyEventSink.h"
#include "BinaryProtocol.h"
#include "CtrlAltCleanupPolicy.h"
#include "HotkeyManager.h"
#include "IPCClient.h"
#include "NumberKeyPolicy.h"
#include "SessionKeyPolicy.h"
#include "SmartPunctPrevChar.h"
#include "SpaceKeyPolicy.h"
#include "TextService.h"
#include <cstring>
#include <cwctype>
#include <utility>

static_assert(wind::ctrlspace::kModShift == KEYMOD_SHIFT, "CtrlSpacePolicy kModShift != KEYMOD_SHIFT");
static_assert(wind::ctrlspace::kModCtrl == KEYMOD_CTRL, "CtrlSpacePolicy kModCtrl != KEYMOD_CTRL");
static_assert(wind::ctrlspace::kModAlt == KEYMOD_ALT, "CtrlSpacePolicy kModAlt != KEYMOD_ALT");
static_assert(wind::ctrlspace::kVkSpace == VK_SPACE, "CtrlSpacePolicy kVkSpace != VK_SPACE");

namespace
{
BOOL IsPureModifierKey(WPARAM vk)
{
    return vk == VK_SHIFT   || vk == VK_LSHIFT   || vk == VK_RSHIFT
        || vk == VK_CONTROL || vk == VK_LCONTROL || vk == VK_RCONTROL
        || vk == VK_MENU    || vk == VK_LMENU    || vk == VK_RMENU;
}

BOOL IsAnyModifierKey(WPARAM vk)
{
    return IsPureModifierKey(vk) || vk == VK_LWIN || vk == VK_RWIN;
}

struct MouseAsyncState
{
    bool down = false;
    bool pressedSinceLastCall = false;
};

MouseAsyncState ReadMouseAsyncState()
{
    const SHORT bits = GetAsyncKeyState(VK_LBUTTON) | GetAsyncKeyState(VK_RBUTTON) | GetAsyncKeyState(VK_MBUTTON);
    return { (bits & 0x8000) != 0, (bits & 0x0001) != 0 };
}

std::set<wchar_t> ParseUtf16CharSet(const std::vector<uint8_t>& value)
{
    std::set<wchar_t> out;
    if (value.empty())
        return out;
    const uint8_t count = value[0];
    for (size_t i = 0; i < count && (1 + i * 2 + 2) <= value.size(); ++i)
    {
        uint16_t ch = 0;
        memcpy(&ch, value.data() + 1 + i * 2, sizeof(ch));
        out.insert(static_cast<wchar_t>(ch));
    }
    return out;
}
} // namespace

CKeyEventSink::CKeyEventSink(CTextService* pTextService)
    : _pTextService(pTextService)
{
    _pTextService->AddRef();
}

CKeyEventSink::~CKeyEventSink()
{
    SafeRelease(_pTextService);
}

STDAPI CKeyEventSink::QueryInterface(REFIID riid, void** ppvObj)
{
    if (ppvObj == nullptr)
        return E_INVALIDARG;
    *ppvObj = nullptr;
    if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_ITfKeyEventSink))
    {
        *ppvObj = static_cast<ITfKeyEventSink*>(this);
        AddRef();
        return S_OK;
    }
    return E_NOINTERFACE;
}

STDAPI_(ULONG) CKeyEventSink::AddRef()  { return InterlockedIncrement(&_refCount); }
STDAPI_(ULONG) CKeyEventSink::Release()
{
    LONG cr = InterlockedDecrement(&_refCount);
    if (cr == 0)
        delete this;
    return cr;
}

BOOL CKeyEventSink::Initialize()
{
    ITfThreadMgr* pThreadMgr = _pTextService->GetThreadMgr();
    if (pThreadMgr == nullptr)
        return FALSE;

    ITfKeystrokeMgr* pKeystrokeMgr = nullptr;
    if (FAILED(pThreadMgr->QueryInterface(IID_ITfKeystrokeMgr, reinterpret_cast<void**>(&pKeystrokeMgr))) ||
        pKeystrokeMgr == nullptr)
        return FALSE;

    HRESULT hr = pKeystrokeMgr->AdviseKeyEventSink(_pTextService->GetClientId(), this, TRUE);
    pKeystrokeMgr->Release();
    return SUCCEEDED(hr);
}

void CKeyEventSink::Uninitialize()
{
    ITfThreadMgr* pThreadMgr = _pTextService->GetThreadMgr();
    if (pThreadMgr == nullptr)
        return;

    ITfKeystrokeMgr* pKeystrokeMgr = nullptr;
    if (SUCCEEDED(pThreadMgr->QueryInterface(IID_ITfKeystrokeMgr, reinterpret_cast<void**>(&pKeystrokeMgr))) &&
        pKeystrokeMgr != nullptr)
    {
        pKeystrokeMgr->UnadviseKeyEventSink(_pTextService->GetClientId());
        pKeystrokeMgr->Release();
    }
}

STDAPI CKeyEventSink::OnSetFocus(BOOL fForeground)
{
    WIND_LOG_INFO_FMT(L"KeyEventSink::OnSetFocus fForeground=%d", fForeground ? 1 : 0);
    return S_OK;
}

STDAPI CKeyEventSink::OnPreservedKey(ITfContext*, REFGUID, BOOL* pfEaten)
{
    *pfEaten = FALSE;
    return S_OK;
}

STDAPI CKeyEventSink::OnTestKeyDown(ITfContext* pContext, WPARAM wParam, LPARAM lParam, BOOL* pfEaten)
{
    return _EvalKeyDown(pContext, wParam, lParam, pfEaten, true);
}

STDAPI CKeyEventSink::OnKeyDown(ITfContext* pContext, WPARAM wParam, LPARAM lParam, BOOL* pfEaten)
{
    return _EvalKeyDown(pContext, wParam, lParam, pfEaten, false);
}

STDAPI CKeyEventSink::OnTestKeyUp(ITfContext* pContext, WPARAM wParam, LPARAM lParam, BOOL* pfEaten)
{
    return _EvalKeyUp(pContext, wParam, lParam, pfEaten, true);
}

STDAPI CKeyEventSink::OnKeyUp(ITfContext* pContext, WPARAM wParam, LPARAM lParam, BOOL* pfEaten)
{
    return _EvalKeyUp(pContext, wParam, lParam, pfEaten, false);
}

// ============================================================================
// Unified KeyDown / KeyUp evaluation (guarantees OnTestKeyDown == OnKeyDown symmetry)
// ============================================================================

HRESULT CKeyEventSink::_EvalKeyDown(ITfContext* pContext, WPARAM wParam, LPARAM lParam,
                                    BOOL* pfEaten, bool dryRun)
{
    *pfEaten = FALSE;

    struct ExitDigitGuard
    {
        CKeyEventSink* sink;
        WPARAM vk;
        BOOL* eaten;
        bool suppressed = false;
        ~ExitDigitGuard()
        {
            if (sink != nullptr && eaten != nullptr)
                sink->_NotePassthroughKeyAtExit(vk, *eaten != FALSE, suppressed);
        }
    } exitGuard{ this, wParam, pfEaten };

    // 1. Synthetic commit trigger key (moves push-pipe commits into synchronous key context).
    if (wParam == VK_ASYNC_COMMIT_TRIGGER && !_pendingAsyncCommits.empty())
    {
        *pfEaten = TRUE;
        if (!dryRun)
        {
            std::wstring text;
            if (_TryConsumeAsyncCommitTrigger(wParam, text))
            {
                _pTextService->CommitText(text, /*nonKeyContext=*/FALSE);
                _TrackCommittedTextForSmartPunct(text);
                _isComposing = FALSE;
                _hasCandidates = FALSE;
                if (!_pendingAsyncCommits.empty() && !_SendAsyncCommitTriggerKey())
                {
                    WIND_LOG_WARN(L"AsyncCommitTrigger: chained injection failed, clearing queue");
                    _pendingAsyncCommits.clear();
                }
            }
        }
        return S_OK;
    }

    // 2. Self-injected key bypass (SkipKeyTable).
    if (dryRun && _TryConsumeSkipKey(wParam, FALSE))
    {
        exitGuard.suppressed = true;
        return S_OK;
    }
    if (wParam == VK_PACKET)
    {
        exitGuard.suppressed = true;
        return S_OK;
    }

    if (dryRun)
        _ctrlSpaceEatenInTest = FALSE;

    // 3. System-disabled, password-field, or read-only context gates.
    if (_pTextService->IsKeyboardDisabled() ||
        _pTextService->IsPasswordSuppressActive() ||
        _IsContextReadOnly(pContext))
    {
        return S_OK;
    }

    const uint32_t modifiers = CHotkeyManager::GetCurrentModifiers();
    CHotkeyManager* pHotkeyMgr = _pTextService->GetHotkeyManager();

    // 4. KeyUp toggle keys (Shift / Ctrl / CapsLock).
    const uint32_t resolvedVK = _ResolveModifierVk(wParam, modifiers);
    const uint32_t keyUpHash = CHotkeyManager::CalcKeyHash(modifiers, resolvedVK);
    BOOL isToggleModeKey = FALSE;
    if (pHotkeyMgr != nullptr && pHotkeyMgr->IsKeyUpHotkey(keyUpHash))
        isToggleModeKey = TRUE;
    else if ((pHotkeyMgr == nullptr || !pHotkeyMgr->HasHotkeys()) && CHotkeyManager::IsToggleModeKeyByVK(wParam))
        isToggleModeKey = TRUE;

    if (isToggleModeKey)
    {
        const BOOL hasSession = _pTextService->HasActiveComposition() || _hasCandidates;
        const BOOL hasTextCtx = _pTextService->RefreshTextInputContext();
        if (!hasSession && !hasTextCtx)
            return S_OK;

        const BOOL eatToggleDown = !IsPureModifierKey(wParam);
        if (dryRun)
        {
            if (!eatToggleDown)
                _MarkPendingToggleKey(wParam, modifiers);
            *pfEaten = eatToggleDown;
            return S_OK;
        }

        if (wParam == VK_CAPITAL)
        {
            _pTextService->NoteCapsLockKeyActivity();
            *pfEaten = TRUE;
            return S_OK;
        }
        if (lParam & 0x40000000)
        {
            *pfEaten = eatToggleDown;
            return S_OK;
        }

        BOOL hasOtherModifier = FALSE;
        if (wParam == VK_SHIFT || wParam == VK_LSHIFT || wParam == VK_RSHIFT)
        {
            hasOtherModifier = (modifiers & (KEYMOD_CTRL | KEYMOD_ALT)) ||
                               (GetAsyncKeyState(VK_CONTROL) & 0x8000) ||
                               (GetAsyncKeyState(VK_MENU) & 0x8000);
        }
        else if (wParam == VK_CONTROL || wParam == VK_LCONTROL || wParam == VK_RCONTROL)
        {
            hasOtherModifier = (modifiers & (KEYMOD_SHIFT | KEYMOD_ALT)) ||
                               (GetAsyncKeyState(VK_SHIFT) & 0x8000) ||
                               (GetAsyncKeyState(VK_MENU) & 0x8000);
        }
        if (hasOtherModifier)
        {
            _CancelPendingToggle();
            return S_OK;
        }

        _MarkPendingToggleKey(wParam, modifiers);
        *pfEaten = eatToggleDown;
        return S_OK;
    }

    // 5. Ctrl+Space system mode switch intercept / fallback.
    if (dryRun && wind::ctrlspace::ShouldInterceptCtrlSpace(
                      wind::ctrlspace::kDefaultEnabled, static_cast<uint32_t>(wParam), modifiers))
    {
        _CancelPendingToggle();
        _ctrlSpaceEatenInTest = TRUE;
        *pfEaten = TRUE;
        return S_OK;
    }
    if (!dryRun && _ctrlSpaceEatenInTest &&
        wind::ctrlspace::IsCtrlSpaceChord(static_cast<uint32_t>(wParam), modifiers))
    {
        *pfEaten = TRUE;
        if (lParam & 0x40000000)
            return S_OK;
        _ctrlSpaceEatenInTest = FALSE;
        _pTextService->ToggleModeFromKey();
        return S_OK;
    }

    // Any non-toggle key cancels pending Shift/Ctrl tap.
    _CancelPendingToggle();

    // 6. Symmetric eat-decision logic (identical for OnTestKeyDown and OnKeyDown).
    const BOOL isChineseMode   = _pTextService->IsChineseMode();
    const BOOL isFullWidth     = _pTextService->IsFullWidth();
    const BOOL hasComposition  = _pTextService->HasActiveComposition();
    const BOOL hasInputSession = _HasInputSession();
    const BOOL capsLockOn      = (GetKeyState(VK_CAPITAL) & 0x0001) != 0;

    BOOL isCtrlAltCleanup = FALSE;
    BOOL shouldEat = FALSE;

    if (hasInputSession || isChineseMode)
    {
        if (hasInputSession && (modifiers & (KEYMOD_CTRL | KEYMOD_ALT)) && !IsPureModifierKey(wParam))
        {
            shouldEat = TRUE;
            isCtrlAltCleanup = TRUE;
        }
        else
        {
            const HotkeyType keyType = CHotkeyManager::ClassifyInputKey(wParam, modifiers);
            switch (keyType)
            {
            case HotkeyType::Backspace:
            case HotkeyType::Enter:
            case HotkeyType::Escape:
            case HotkeyType::CursorKey:
            case HotkeyType::Tab:
            case HotkeyType::PageKey:
            case HotkeyType::SelectKey:
                shouldEat = wind::sessionkey::ShouldEatSessionOnlyKey(hasInputSession != FALSE) ? TRUE : FALSE;
                break;
            case HotkeyType::Space:
                shouldEat = wind::sessionkey::ShouldEatSpaceKey(
                                hasInputSession != FALSE, isChineseMode != FALSE,
                                _pTextService->IsChinesePunct() != FALSE,
                                isFullWidth != FALSE, /*spaceCustomCols=*/0)
                                ? TRUE
                                : FALSE;
                break;
            case HotkeyType::Number:
                shouldEat = wind::numberkey::ShouldEatNumberKey(
                                hasInputSession != FALSE, isChineseMode != FALSE,
                                isFullWidth != FALSE, /*spaceBeforeDigit=*/false)
                                ? TRUE
                                : FALSE;
                break;
            case HotkeyType::Letter:
                shouldEat = (!hasInputSession && !isFullWidth && capsLockOn) ? FALSE : TRUE;
                break;
            case HotkeyType::Punctuation:
                shouldEat = (!hasInputSession && !isFullWidth &&
                             (capsLockOn || _IsPassthroughPunctKey(wParam, modifiers)))
                                ? FALSE
                                : TRUE;
                break;
            default:
                break;
            }
        }
    }
    else if (!isChineseMode && isFullWidth)
    {
        const HotkeyType keyType = CHotkeyManager::ClassifyInputKey(wParam, modifiers);
        if (keyType == HotkeyType::Letter || keyType == HotkeyType::Number ||
            keyType == HotkeyType::Punctuation || keyType == HotkeyType::Space)
        {
            shouldEat = TRUE;
        }
    }

    if (dryRun || !shouldEat)
    {
        *pfEaten = shouldEat;
        return S_OK;
    }

    // 7. KeyDown dispatch to Rust service.
    if (!hasComposition)
        _pTextService->RecheckHostBand(L"key");
    _pTextService->SendCaretPositionUpdate();

    if (!_SendKeyToService(static_cast<uint32_t>(wParam), modifiers, KEY_EVENT_DOWN))
    {
        WIND_LOG_ERROR(L"KeyEventSink: failed to send key to service");
        if (wParam >= 'A' && wParam <= 'Z' && !(modifiers & (KEYMOD_CTRL | KEYMOD_ALT)))
        {
            std::wstring ch(1, (modifiers & KEYMOD_SHIFT) ? static_cast<wchar_t>(wParam)
                                                          : static_cast<wchar_t>(towlower(static_cast<wint_t>(wParam))));
            _pTextService->InsertText(ch);
            *pfEaten = TRUE;
        }
        return S_OK;
    }

    ResponseType keyResponse = ResponseType::Error;
    *pfEaten = _HandleServiceResponse(&keyResponse);
    if (isCtrlAltCleanup && wind::ctrlalt::ShouldReturnToHost(keyResponse))
        *pfEaten = FALSE;
    return S_OK;
}

HRESULT CKeyEventSink::_EvalKeyUp(ITfContext*, WPARAM wParam, LPARAM, BOOL* pfEaten, bool dryRun)
{
    *pfEaten = FALSE;

    if (wParam == VK_ASYNC_COMMIT_TRIGGER)
    {
        *pfEaten = TRUE;
        return S_OK;
    }
    if (dryRun && _TryConsumeSkipKey(wParam, TRUE))
        return S_OK;
    if (_pTextService->IsKeyboardDisabled())
        return S_OK;

    // Dispatch pending Shift/Ctrl toggle in whichever phase arrives first (mintty skips OnKeyUp).
    if (_DispatchPendingToggleKeyUp(wParam))
    {
        *pfEaten = !IsPureModifierKey(wParam);
        return S_OK;
    }

    if (wParam == VK_CAPITAL)
    {
        _pTextService->NoteCapsLockKeyActivity();
        if (!dryRun)
        {
            CHotkeyManager* pHotkeyMgr = _pTextService->GetHotkeyManager();
            const uint32_t keyHash = CHotkeyManager::CalcKeyHash(KEYMOD_CAPSLOCK, VK_CAPITAL);
            const BOOL isToggle = (pHotkeyMgr != nullptr && pHotkeyMgr->IsKeyUpHotkey(keyHash) &&
                                   !pHotkeyMgr->IsKeyUpSessionOnlyHotkey(keyHash));
            const BOOL capsLockOn = (GetKeyState(VK_CAPITAL) & 0x0001) != 0;
            uint32_t mods = KEYMOD_CAPSLOCK | (isToggle ? 0u : 0x8000u);

            _pTextService->SendCaretPositionUpdate();
            if (_SendKeyToService(VK_CAPITAL, mods, KEY_EVENT_UP))
                _HandleServiceResponse();
            else
                _pTextService->UpdateCapsLockState(capsLockOn);
        }
        *pfEaten = TRUE;
    }
    return S_OK;
}

// ============================================================================
// Toggle key tap tracking
// ============================================================================

uint32_t CKeyEventSink::_ResolveModifierVk(WPARAM wParam, uint32_t modifiers)
{
    if (wParam == VK_SHIFT)
    {
        if (modifiers & KEYMOD_LSHIFT) return VK_LSHIFT;
        if (modifiers & KEYMOD_RSHIFT) return VK_RSHIFT;
        if (GetAsyncKeyState(VK_LSHIFT) & 0x8000) return VK_LSHIFT;
        if (GetAsyncKeyState(VK_RSHIFT) & 0x8000) return VK_RSHIFT;
    }
    else if (wParam == VK_CONTROL)
    {
        if (modifiers & KEYMOD_LCTRL) return VK_LCONTROL;
        if (modifiers & KEYMOD_RCTRL) return VK_RCONTROL;
        if (GetAsyncKeyState(VK_LCONTROL) & 0x8000) return VK_LCONTROL;
        if (GetAsyncKeyState(VK_RCONTROL) & 0x8000) return VK_RCONTROL;
    }
    return static_cast<uint32_t>(wParam);
}

void CKeyEventSink::NoteSelectionChangedDuringToggle()
{
    if (_pendingKeyUpKey == 0)
        return;
    const MouseAsyncState mouse = ReadMouseAsyncState();
    if (mouse.pressedSinceLastCall)
        _pendingTapSignals.mousePressedSincePress = true;
    if (mouse.down || mouse.pressedSinceLastCall)
        _pendingTapSignals.selectionChanged = true;
}

void CKeyEventSink::_MarkPendingToggleKey(WPARAM wParam, uint32_t modifiers)
{
    const uint32_t specificKey = _ResolveModifierVk(wParam, modifiers);
    if (_pendingKeyUpKey == specificKey)
        return; // Keep original timestamp across auto-repeat / Test+Down pair.
    _pendingKeyUpKey = specificKey;
    _pendingKeyDownTime = GetTickCount();
    _pendingTapSignals = {};
    _pendingTapSignals.mouseDownAtPress = ReadMouseAsyncState().down;
}

void CKeyEventSink::_CancelPendingToggle()
{
    _pendingKeyUpKey = 0;
    _pendingKeyDownTime = 0;
    _pendingTapSignals = {};
}

BOOL CKeyEventSink::_IsMatchingKeyUp(WPARAM wParam, uint32_t pendingKey)
{
    if (pendingKey == 0)
        return FALSE;
    if (wParam == pendingKey)
        return TRUE;
    if (wParam == VK_SHIFT)
    {
        if (pendingKey == VK_LSHIFT && !(GetAsyncKeyState(VK_LSHIFT) & 0x8000)) return TRUE;
        if (pendingKey == VK_RSHIFT && !(GetAsyncKeyState(VK_RSHIFT) & 0x8000)) return TRUE;
    }
    else if (wParam == VK_CONTROL)
    {
        if (pendingKey == VK_LCONTROL && !(GetAsyncKeyState(VK_LCONTROL) & 0x8000)) return TRUE;
        if (pendingKey == VK_RCONTROL && !(GetAsyncKeyState(VK_RCONTROL) & 0x8000)) return TRUE;
    }
    return FALSE;
}

BOOL CKeyEventSink::_DispatchPendingToggleKeyUp(WPARAM wParam)
{
    if (_pendingKeyUpKey == 0 || !_IsMatchingKeyUp(wParam, _pendingKeyUpKey))
        return FALSE;

    const uint32_t pendingKey = _pendingKeyUpKey;
    const DWORD pressDuration = GetTickCount() - _pendingKeyDownTime;
    wind::toggletap::TapSignals signals = _pendingTapSignals;
    _CancelPendingToggle();

    if (pressDuration > TOGGLE_TAP_THRESHOLD_MS)
        return TRUE;

    const MouseAsyncState mouse = ReadMouseAsyncState();
    signals.mouseDownAtRelease = mouse.down;
    signals.mousePressedSincePress = signals.mousePressedSincePress || mouse.pressedSinceLastCall;
    if (wind::toggletap::IsTapCancelledByMouse(signals))
        return TRUE;

    if (pendingKey != VK_CAPITAL)
    {
        uint32_t mods = 0;
        if (pendingKey == VK_LSHIFT)       mods = KEYMOD_SHIFT | KEYMOD_LSHIFT;
        else if (pendingKey == VK_RSHIFT)  mods = KEYMOD_SHIFT | KEYMOD_RSHIFT;
        else if (pendingKey == VK_LCONTROL) mods = KEYMOD_CTRL | KEYMOD_LCTRL;
        else if (pendingKey == VK_RCONTROL) mods = KEYMOD_CTRL | KEYMOD_RCTRL;

        _pTextService->SendCaretPositionUpdate();
        if (_SendKeyToService(pendingKey, mods, KEY_EVENT_UP))
            _HandleServiceResponse();
        else
            WIND_LOG_ERROR(L"KeyEventSink: IPC failed for toggle key");
    }
    return TRUE;
}

// ============================================================================
// SmartPunctPrevChar input-sequence tracking
// ============================================================================

WCHAR CKeyEventSink::_DigitCharFromVk(WPARAM vk, uint32_t modifiers)
{
    if (modifiers & (KEYMOD_CTRL | KEYMOD_ALT))
        return 0;
    if (vk >= '0' && vk <= '9')
        return (modifiers & KEYMOD_SHIFT) ? 0 : static_cast<WCHAR>(vk);
    if (vk >= VK_NUMPAD0 && vk <= VK_NUMPAD9)
        return static_cast<WCHAR>(L'0' + (vk - VK_NUMPAD0));
    return 0;
}

void CKeyEventSink::_TrackCommittedTextForSmartPunct(const std::wstring& text)
{
    if (text.empty())
        return;
    const WCHAR last = text.back();
    _lastPassthroughDigit = (last >= L'0' && last <= L'9') ? last : 0;
}

void CKeyEventSink::_NotePassthroughKeyAtExit(WPARAM vk, bool eaten, bool suppressed)
{
    if (eaten || suppressed || IsAnyModifierKey(vk) || vk == VK_PACKET || vk == VK_ASYNC_COMMIT_TRIGGER)
        return;

    uint32_t mods = 0;
    if ((GetKeyState(VK_SHIFT) & 0x8000) || (GetKeyState(VK_LSHIFT) & 0x8000) || (GetKeyState(VK_RSHIFT) & 0x8000))
        mods |= KEYMOD_SHIFT;
    if ((GetKeyState(VK_CONTROL) & 0x8000) || (GetKeyState(VK_LCONTROL) & 0x8000) || (GetKeyState(VK_RCONTROL) & 0x8000))
        mods |= KEYMOD_CTRL;
    if ((GetKeyState(VK_MENU) & 0x8000) || (GetKeyState(VK_LMENU) & 0x8000) || (GetKeyState(VK_RMENU) & 0x8000))
        mods |= KEYMOD_ALT;

    _lastPassthroughDigit = _DigitCharFromVk(vk, mods);
    _pTextService->InvalidateCachedPrevChar();
}

// ============================================================================
// IPC send & response handling
// ============================================================================

uint8_t CKeyEventSink::_GetTogglesSnapshot() const
{
    uint8_t toggles = 0;
    if (GetKeyState(VK_CAPITAL) & 0x01) toggles |= TOGGLE_CAPSLOCK;
    if (GetKeyState(VK_NUMLOCK) & 0x01) toggles |= TOGGLE_NUMLOCK;
    if (GetKeyState(VK_SCROLL) & 0x01)  toggles |= TOGGLE_SCROLLLOCK;
    return toggles;
}

BOOL CKeyEventSink::_SendKeyToService(uint32_t keyCode, uint32_t modifiers, uint8_t eventType)
{
    CIPCClient* pIPCClient = _pTextService->GetIPCClient();
    if (pIPCClient == nullptr)
        return FALSE;

    if (pIPCClient->NeedsStateSync())
    {
        if (!pIPCClient->IsConnected() && !pIPCClient->Connect())
            return FALSE;

        if (_pTextService->HasCompositionOrRecover())
        {
            pIPCClient->ClearNeedsSyncFlag();
        }
        else
        {
            if (_pTextService->_DoFullStateSync())
                _pTextService->CancelServiceReadyRetry();
            _pTextService->SendCaretPositionUpdate();
        }
    }

    _pTextService->TryRecoverFocusState();

    const uint32_t scanCode = MapVirtualKeyW(keyCode, MAPVK_VK_TO_VSC);
    const uint8_t toggles = _GetTogglesSnapshot();
    const uint16_t eventSeq = _eventSeq++;

    const bool isKeyDown = (eventType == KEY_EVENT_DOWN);
    const BOOL isPunctKey = (CHotkeyManager::ClassifyInputKey(keyCode, modifiers) == HotkeyType::Punctuation);
    const uint16_t prevChar = WindSmartPunct::ResolvePrevChar(
        static_cast<uint16_t>(_pTextService->ConsumeCachedPrevChar()),
        static_cast<uint16_t>(_lastPassthroughDigit),
        isKeyDown && isPunctKey != FALSE);
    if (isKeyDown && _lastPassthroughDigit != 0)
        _lastPassthroughDigit = 0;

    return pIPCClient->SendKeyEvent(keyCode, scanCode, modifiers, eventType, toggles, eventSeq, prevChar);
}

BOOL CKeyEventSink::_HandleServiceResponse(ResponseType* outType)
{
    CIPCClient* pIPCClient = _pTextService->GetIPCClient();
    if (pIPCClient == nullptr)
        return TRUE;

    ServiceResponse response;
    if (!pIPCClient->ReceiveResponse(response))
    {
        WIND_LOG_ERROR(L"KeyEventSink: ReceiveResponse failed, resetting local composition");
        if (_pTextService->HasActiveComposition())
            _pTextService->EndComposition();
        _isComposing = FALSE;
        _hasCandidates = FALSE;
        _pTextService->NotifyCandidatesVisibilityChanged(FALSE);

        _resyncFailStreak++;
        if (_resyncFailStreak >= RESYNC_MAX_RETRIES)
        {
            _needsCompositionResync = FALSE;
            _resyncDeadline = 0;
        }
        else
        {
            _needsCompositionResync = TRUE;
            _resyncDeadline = GetTickCount() + RESYNC_WINDOW_MS;
        }
        return TRUE;
    }

    if (outType != nullptr)
        *outType = response.type;
    _needsCompositionResync = FALSE;
    _resyncDeadline = 0;
    _resyncFailStreak = 0;

    switch (response.type)
    {
    case ResponseType::Ack:
        return TRUE;

    case ResponseType::PassThrough:
        return FALSE;

    case ResponseType::CommitText:
        if (response.restartComposition)
        {
            _pTextService->InsertTextAndStartComposition(response.text, response.newComposition);
            _isComposing = TRUE;
            _hasCandidates = TRUE;
            _pTextService->NotifyCandidatesVisibilityChanged(TRUE);
            _pTextService->SendCaretPositionUpdate();
        }
        else
        {
            _pTextService->CommitText(response.text, /*nonKeyContext=*/FALSE);
            _TrackCommittedTextForSmartPunct(response.text);
            _isComposing = FALSE;
            _hasCandidates = FALSE;
            _pTextService->NotifyCandidatesVisibilityChanged(FALSE);
        }
        if (response.modeChanged)
            _pTextService->SetInputMode(response.chineseMode);
        return TRUE;

    case ResponseType::UpdateComposition:
        _isComposing = TRUE;
        _hasCandidates = TRUE;
        _pTextService->UpdateComposition(response.composition, response.caretPos);
        _pTextService->NotifyCandidatesVisibilityChanged(TRUE);
        _pTextService->SendCaretPositionUpdate();
        return TRUE;

    case ResponseType::ClearComposition:
        _isComposing = FALSE;
        _hasCandidates = FALSE;
        _pTextService->NotifyCandidatesVisibilityChanged(FALSE);
        _pTextService->EndComposition();
        return TRUE;

    case ResponseType::StatusUpdate:
        _pTextService->UpdateFullStatus(
            response.IsChineseMode(),
            response.IsFullWidth(),
            response.IsChinesePunct(),
            response.IsToolbarVisible(),
            response.IsCapsLock(),
            response.iconLabel.empty() ? nullptr : response.iconLabel.c_str());
        return TRUE;

    case ResponseType::Consumed:
        if (_hasCandidates)
            _pTextService->NotifyCandidatesVisibilityChanged(TRUE);
        return TRUE;

    default:
        return TRUE;
    }
}

// ============================================================================
// Context, passthrough punct, config sync, resync, SkipKeyTable, async commit
// ============================================================================

BOOL CKeyEventSink::_IsContextReadOnly(ITfContext* pContext)
{
    if (!pContext)
        return TRUE;
    TF_STATUS tfStatus = {};
    if (SUCCEEDED(pContext->GetStatus(&tfStatus)))
        return (tfStatus.dwDynamicFlags & (TF_SD_READONLY | TF_SD_LOADING)) != 0;
    return FALSE;
}

BOOL CKeyEventSink::_IsResyncActive()
{
    if (!_needsCompositionResync)
        return FALSE;
    if (GetTickCount() >= _resyncDeadline)
    {
        _needsCompositionResync = FALSE;
        _resyncDeadline = 0;
        return FALSE;
    }
    return TRUE;
}

BOOL CKeyEventSink::_HasInputSession()
{
    return _pTextService->HasCompositionOrRecover() || _hasCandidates || _IsResyncActive();
}

void CKeyEventSink::OnCompositionUnexpectedlyTerminated()
{
    _isComposing = FALSE;
    _hasCandidates = FALSE;
    CIPCClient* pIPCClient = _pTextService->GetIPCClient();
    if (pIPCClient != nullptr && pIPCClient->IsConnected())
        pIPCClient->SendCompositionTerminated();
}

BOOL CKeyEventSink::_IsPassthroughPunctKey(WPARAM vk, uint32_t modifiers) const
{
    if (modifiers & (KEYMOD_CTRL | KEYMOD_ALT))
        return FALSE;
    const BOOL shift = (modifiers & KEYMOD_SHIFT) != 0;
    wchar_t ch = 0;
    if (vk >= L'0' && vk <= L'9')
    {
        if (!shift)
            return FALSE;
        static const wchar_t kShiftedDigits[10] = {
            L')', L'!', L'@', L'#', L'$', L'%', L'^', L'&', L'*', L'('
        };
        ch = kShiftedDigits[vk - L'0'];
    }
    else
    {
        ch = CHotkeyManager::VirtualKeyToPunctuation(vk, shift);
    }
    if (ch == 0)
        return FALSE;

    const BOOL chinesePunct = _pTextService->IsChinesePunct();
    ScopedSrwShared guard(_syncConfigLock);
    const auto& chars = chinesePunct ? _cnPassthroughPunctChars : _enPassthroughPunctChars;
    return !chars.empty() && chars.count(ch) > 0;
}

void CKeyEventSink::OnSyncConfig(const std::string& key, const std::vector<uint8_t>& value)
{
    if (key == CONFIG_KEY_CN_PASSTHROUGH_PUNCT)
    {
        auto next = ParseUtf16CharSet(value);
        ScopedSrwExclusive guard(_syncConfigLock);
        _cnPassthroughPunctChars.swap(next);
    }
    else if (key == CONFIG_KEY_EN_PASSTHROUGH_PUNCT)
    {
        auto next = ParseUtf16CharSet(value);
        ScopedSrwExclusive guard(_syncConfigLock);
        _enPassthroughPunctChars.swap(next);
    }
    else if (key == CONFIG_KEY_LANGBAR_TOOLTIP)
    {
        std::wstring text(reinterpret_cast<const wchar_t*>(value.data()), value.size() / 2);
        _pTextService->SetLangBarTooltip(text);
    }
}

void CKeyEventSink::_LogExpiredSkipKeys()
{
    SkipKeyTable::Entry expired[SkipKeyTable::kExpiredLogCap];
    const int n = _skipKeys.DrainExpired(expired, SkipKeyTable::kExpiredLogCap);
    for (int i = 0; i < n; ++i)
    {
        WIND_LOG_WARN_FMT(L"SkipKey: expired vk=0x%02X forKeyUp=%d (total=%d)",
                          static_cast<uint32_t>(expired[i].vk),
                          static_cast<int>(expired[i].forKeyUp),
                          _skipKeys.ExpiredTotal());
    }
}

void CKeyEventSink::_PushSkipKey(WORD vk, BOOL forKeyUp)
{
    const int droppedBefore = _skipKeys.DroppedTotal();
    _skipKeys.Push(vk, forKeyUp != FALSE, GetTickCount64());
    if (_skipKeys.DroppedTotal() != droppedBefore)
        WIND_LOG_WARN_FMT(L"SkipKey: table full, dropped vk=0x%02X", static_cast<uint32_t>(vk));
    _LogExpiredSkipKeys();
}

BOOL CKeyEventSink::_TryConsumeSkipKey(WPARAM wParam, BOOL forKeyUp)
{
    const bool hit = _skipKeys.TryConsume(static_cast<uint16_t>(wParam), forKeyUp != FALSE, GetTickCount64());
    _LogExpiredSkipKeys();
    return hit ? TRUE : FALSE;
}

BOOL CKeyEventSink::_SendAsyncCommitTriggerKey()
{
    INPUT inputs[2] = {};
    inputs[0].type = INPUT_KEYBOARD;
    inputs[0].ki.wVk = VK_ASYNC_COMMIT_TRIGGER;
    inputs[1].type = INPUT_KEYBOARD;
    inputs[1].ki.wVk = VK_ASYNC_COMMIT_TRIGGER;
    inputs[1].ki.dwFlags = KEYEVENTF_KEYUP;
    if (SendInput(2, inputs, sizeof(INPUT)) != 2)
        return FALSE;
    _lastAsyncTriggerTick = GetTickCount64();
    return TRUE;
}

BOOL CKeyEventSink::QueueAsyncCommitViaSyntheticKey(const std::wstring& text)
{
    if (text.empty())
        return TRUE;
    if (_pendingAsyncCommits.size() >= MAX_PENDING_ASYNC_COMMITS)
    {
        WIND_LOG_WARN(L"AsyncCommit: queue full, dropping pending commits");
        _pendingAsyncCommits.clear();
    }
    const size_t pendingBefore = _pendingAsyncCommits.size();
    _pendingAsyncCommits.push_back(text);

    const ULONGLONG now = GetTickCount64();
    const bool shouldInject = (pendingBefore == 0) ||
                              (_lastAsyncTriggerTick != 0 && (now - _lastAsyncTriggerTick) >= ASYNC_TRIGGER_STALE_MS);
    if (!shouldInject)
        return TRUE;

    if (!_SendAsyncCommitTriggerKey())
    {
        _pendingAsyncCommits.pop_back();
        return FALSE;
    }
    return TRUE;
}

BOOL CKeyEventSink::_TryConsumeAsyncCommitTrigger(WPARAM wParam, std::wstring& outText)
{
    if (wParam != VK_ASYNC_COMMIT_TRIGGER || _pendingAsyncCommits.empty())
        return FALSE;
    outText = std::move(_pendingAsyncCommits.front());
    _pendingAsyncCommits.pop_front();
    return TRUE;
}
