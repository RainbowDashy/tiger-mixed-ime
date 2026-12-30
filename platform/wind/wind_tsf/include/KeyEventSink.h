#pragma once

#include "Globals.h"
#include "IPCClient.h"
#include "SkipKeyTable.h"
#include "ToggleTapPolicy.h"
#include "CtrlSpacePolicy.h"
#include <cstdint>
#include <deque>
#include <set>
#include <string>
#include <vector>

class CTextService;

class CKeyEventSink : public ITfKeyEventSink
{
    struct ScopedSrwShared
    {
        SRWLOCK& lock;
        explicit ScopedSrwShared(SRWLOCK& l) : lock(l) { AcquireSRWLockShared(&lock); }
        ~ScopedSrwShared() { ReleaseSRWLockShared(&lock); }
        ScopedSrwShared(const ScopedSrwShared&) = delete;
        ScopedSrwShared& operator=(const ScopedSrwShared&) = delete;
    };
    struct ScopedSrwExclusive
    {
        SRWLOCK& lock;
        explicit ScopedSrwExclusive(SRWLOCK& l) : lock(l) { AcquireSRWLockExclusive(&lock); }
        ~ScopedSrwExclusive() { ReleaseSRWLockExclusive(&lock); }
        ScopedSrwExclusive(const ScopedSrwExclusive&) = delete;
        ScopedSrwExclusive& operator=(const ScopedSrwExclusive&) = delete;
    };

public:
    explicit CKeyEventSink(CTextService* pTextService);
    ~CKeyEventSink();

    // IUnknown
    STDMETHODIMP QueryInterface(REFIID riid, void** ppvObj);
    STDMETHODIMP_(ULONG) AddRef();
    STDMETHODIMP_(ULONG) Release();

    // ITfKeyEventSink
    STDMETHODIMP OnSetFocus(BOOL fForeground);
    STDMETHODIMP OnTestKeyDown(ITfContext* pContext, WPARAM wParam, LPARAM lParam, BOOL* pfEaten);
    STDMETHODIMP OnKeyDown(ITfContext* pContext, WPARAM wParam, LPARAM lParam, BOOL* pfEaten);
    STDMETHODIMP OnTestKeyUp(ITfContext* pContext, WPARAM wParam, LPARAM lParam, BOOL* pfEaten);
    STDMETHODIMP OnKeyUp(ITfContext* pContext, WPARAM wParam, LPARAM lParam, BOOL* pfEaten);
    STDMETHODIMP OnPreservedKey(ITfContext* pContext, REFGUID rguid, BOOL* pfEaten);

    BOOL Initialize();
    void Uninitialize();

    // Reset composing state (preserves _lastPassthroughDigit for cross-cell smart punct).
    void ResetComposingState()
    {
        _isComposing = FALSE;
        _hasCandidates = FALSE;
        _needsCompositionResync = FALSE;
        _resyncDeadline = 0;
        _resyncFailStreak = 0;
        _skipKeys.Clear();
    }

    // Config push callback from AsyncReader thread (handles live Tiger keys only).
    void OnSyncConfig(const std::string& key, const std::vector<uint8_t>& value);

    // Composition terminated unexpectedly by host app.
    void OnCompositionUnexpectedlyTerminated();

    // Selection change during Shift/Ctrl hold cancels tap-to-toggle when mouse is involved.
    void NoteSelectionChangedDuringToggle();

    // Mark self-injected keys (down + up) so OnTestKeyDown/OnTestKeyUp bypass them.
    void MarkSyntheticKey(WORD vk) { _PushSkipKey(vk, FALSE); _PushSkipKey(vk, TRUE); }

    // Queue a non-key-context commit (e.g. mouse click on candidate) onto OnKeyDown via VK_ASYNC_COMMIT_TRIGGER.
    BOOL QueueAsyncCommitViaSyntheticKey(const std::wstring& text);

private:
    static constexpr DWORD TOGGLE_TAP_THRESHOLD_MS = 500;
    static constexpr DWORD RESYNC_WINDOW_MS = 3000;
    static constexpr int   RESYNC_MAX_RETRIES = 3;
    static constexpr WORD  VK_ASYNC_COMMIT_TRIGGER = 0xE8;
    static constexpr size_t MAX_PENDING_ASYNC_COMMITS = 16;
    static constexpr ULONGLONG ASYNC_TRIGGER_STALE_MS = 1500;

    HRESULT _EvalKeyDown(ITfContext* pContext, WPARAM wParam, LPARAM lParam, BOOL* pfEaten, bool dryRun);
    HRESULT _EvalKeyUp(ITfContext* pContext, WPARAM wParam, LPARAM lParam, BOOL* pfEaten, bool dryRun);

    BOOL _HasInputSession();
    BOOL _IsResyncActive();
    BOOL _IsContextReadOnly(ITfContext* pContext);
    BOOL _IsPassthroughPunctKey(WPARAM vk, uint32_t modifiers) const;

    static uint32_t _ResolveModifierVk(WPARAM wParam, uint32_t modifiers);
    static WCHAR _DigitCharFromVk(WPARAM vk, uint32_t modifiers);
    void _NotePassthroughKeyAtExit(WPARAM vk, bool eaten, bool suppressed);
    void _TrackCommittedTextForSmartPunct(const std::wstring& text);

    void _MarkPendingToggleKey(WPARAM wParam, uint32_t modifiers);
    void _CancelPendingToggle();
    BOOL _IsMatchingKeyUp(WPARAM wParam, uint32_t pendingKey);
    BOOL _DispatchPendingToggleKeyUp(WPARAM wParam);

    uint8_t _GetTogglesSnapshot() const;
    BOOL _SendKeyToService(uint32_t keyCode, uint32_t modifiers, uint8_t eventType);
    BOOL _HandleServiceResponse(ResponseType* outType = nullptr);

    void _PushSkipKey(WORD vk, BOOL forKeyUp);
    BOOL _TryConsumeSkipKey(WPARAM wParam, BOOL forKeyUp);
    void _LogExpiredSkipKeys();

    BOOL _TryConsumeAsyncCommitTrigger(WPARAM wParam, std::wstring& outText);
    BOOL _SendAsyncCommitTriggerKey();

    LONG _refCount = 1;
    CTextService* _pTextService = nullptr;

    BOOL _isComposing = FALSE;
    BOOL _hasCandidates = FALSE;
    BOOL _needsCompositionResync = FALSE;
    DWORD _resyncDeadline = 0;
    int _resyncFailStreak = 0;

    // Input-sequence digit tracker for SmartPunctPrevChar.
    WCHAR _lastPassthroughDigit = 0;

    // Pending KeyUp toggle key (Shift / Ctrl) state.
    uint32_t _pendingKeyUpKey = 0;
    DWORD _pendingKeyDownTime = 0;
    wind::toggletap::TapSignals _pendingTapSignals{};
    BOOL _ctrlSpaceEatenInTest = FALSE;
    uint16_t _eventSeq = 0;

    // Passthrough punctuation sets (pre-seeded with Tiger's 11 idle passthrough chars).
    mutable SRWLOCK _syncConfigLock = SRWLOCK_INIT;
    std::set<wchar_t> _cnPassthroughPunctChars{
        L'#', L'%', L'&', L'*', L'+', L'-', L'=', L'@', L'{', L'|', L'}'
    };
    std::set<wchar_t> _enPassthroughPunctChars{
        L'#', L'%', L'&', L'*', L'+', L'-', L'=', L'@', L'{', L'|', L'}'
    };

    SkipKeyTable _skipKeys;
    std::deque<std::wstring> _pendingAsyncCommits;
    ULONGLONG _lastAsyncTriggerTick = 0;
};
