#pragma once

#include "Globals.h"
#include "BinaryProtocol.h"
#include "CaretEditSession.h"
#include "CaretDefaultPosPolicy.h"
#include "HostBandPolicy.h"
#include <mutex>
#include <string>

class CKeyEventSink;
class CIPCClient;
class CLangBarItemButton;
class CHotkeyManager;
class CHostWindow;
struct ServiceResponse;

class CTextService : public ITfTextInputProcessorEx,
                     public ITfThreadMgrEventSink,
                     public ITfThreadFocusSink,
                     public ITfCompositionSink,
                     public ITfDisplayAttributeProvider,
                     public ITfTextLayoutSink,
                     public ITfTextEditSink,
                     public ITfCompartmentEventSink,
                     // Minimal candidate list UIElement (BeginUIElement/EndUIElement + dummy "…" stub)
                     // and FunctionProvider stub keep Chromium / QQNT on the IME-first key-routing path.
                     public ITfCandidateListUIElement,
                     public ITfFunctionProvider
{
public:
    CTextService();
    ~CTextService();

    // IUnknown
    STDMETHODIMP QueryInterface(REFIID riid, void** ppvObj);
    STDMETHODIMP_(ULONG) AddRef();
    STDMETHODIMP_(ULONG) Release();

    // ITfTextInputProcessor / ITfTextInputProcessorEx
    STDMETHODIMP Activate(ITfThreadMgr* pThreadMgr, TfClientId tfClientId);
    STDMETHODIMP Deactivate();
    STDMETHODIMP ActivateEx(ITfThreadMgr* pThreadMgr, TfClientId tfClientId, DWORD dwFlags);

    // ITfThreadMgrEventSink
    STDMETHODIMP OnInitDocumentMgr(ITfDocumentMgr* pDocMgr);
    STDMETHODIMP OnUninitDocumentMgr(ITfDocumentMgr* pDocMgr);
    STDMETHODIMP OnSetFocus(ITfDocumentMgr* pDocMgrFocus, ITfDocumentMgr* pDocMgrPrevFocus);
    STDMETHODIMP OnPushContext(ITfContext* pContext);
    STDMETHODIMP OnPopContext(ITfContext* pContext);

    // ITfThreadFocusSink
    STDMETHODIMP OnSetThreadFocus();
    STDMETHODIMP OnKillThreadFocus();

    // ITfUIElement / ITfCandidateListUIElement (minimal stub)
    STDMETHODIMP GetDescription(BSTR* pbstrDescription);
    STDMETHODIMP GetGUID(GUID* pguid);
    STDMETHODIMP Show(BOOL bShow);
    STDMETHODIMP IsShown(BOOL* pbShow);
    STDMETHODIMP GetUpdatedFlags(DWORD* pdwFlags);
    STDMETHODIMP GetDocumentMgr(ITfDocumentMgr** ppdim);
    STDMETHODIMP GetCount(UINT* puCount);
    STDMETHODIMP GetSelection(UINT* puIndex);
    STDMETHODIMP GetString(UINT uIndex, BSTR* pstr);
    STDMETHODIMP GetPageIndex(UINT* pIndex, UINT uSize, UINT* puPageCnt);
    STDMETHODIMP SetPageIndex(UINT* pIndex, UINT uPageCnt);
    STDMETHODIMP GetCurrentPage(UINT* puPage);

    void NotifyCandidatesVisibilityChanged(BOOL hasCandidates);

    // ITfFunctionProvider (minimal stub)
    STDMETHODIMP GetType(GUID* pguid);
    STDMETHODIMP GetFunction(REFGUID rguid, REFIID riid, IUnknown** ppunk);

    // ITfCompositionSink
    STDMETHODIMP OnCompositionTerminated(TfEditCookie ecWrite, ITfComposition* pComposition);

    // ITfDisplayAttributeProvider
    STDMETHODIMP EnumDisplayAttributeInfo(IEnumTfDisplayAttributeInfo** ppEnum);
    STDMETHODIMP GetDisplayAttributeInfo(REFGUID guid, ITfDisplayAttributeInfo** ppInfo);

    // ITfTextLayoutSink
    STDMETHODIMP OnLayoutChange(ITfContext* pContext, TfLayoutCode lCode, ITfContextView* pView);

    // ITfTextEditSink
    STDMETHODIMP OnEndEdit(ITfContext* pContext, TfEditCookie ecReadOnly, ITfEditRecord* pEditRecord);

    // ITfCompartmentEventSink
    STDMETHODIMP OnChange(REFGUID rguid);

    // Accessors
    ITfThreadMgr*   GetThreadMgr()     { return _pThreadMgr; }
    TfClientId      GetClientId()      { return _tfClientId; }
    CIPCClient*     GetIPCClient()     { return _pIPCClient; }
    CHotkeyManager* GetHotkeyManager() { return _pHotkeyManager; }
    TfGuidAtom      GetDisplayAttributeInputAtom() { return _gaDisplayAttributeInput; }
    size_t          GetPendingCommitPrefixLength() const { return _pendingCommitPrefix.length(); }

    // Text & composition operations
    BOOL InsertText(const std::wstring& text);
    BOOL UpdateComposition(const std::wstring& text, int caretPos);
    BOOL CommitText(const std::wstring& text, BOOL nonKeyContext = FALSE);
    BOOL CommitTextViaSyntheticKey(const std::wstring& text);
    BOOL InjectUnicodeText(const std::wstring& text);
    void EndComposition(ITfDocumentMgr* pDocMgrHint = nullptr, BOOL nonKeyContext = FALSE);
    void ResetComposingState();
    BOOL InsertTextAndStartComposition(const std::wstring& insertText, const std::wstring& newComposition);

    // SmartPunctPrevChar cache
    WCHAR ConsumeCachedPrevChar() { WCHAR c = _cachedPrevChar; _cachedPrevChar = 0; return c; }
    void  InvalidateCachedPrevChar() { _cachedPrevChar = 0; }

    // Caret queries & async callbacks
    BOOL GetCaretPosition(LONG* px, LONG* py, LONG* pHeight, int* pSource = nullptr,
                          RECT* pCompRect = nullptr, BOOL* pHasCompRect = nullptr,
                          BOOL* pRejectedOutsideView = nullptr,
                          BOOL bAllowSyncTsfSession = TRUE);
    void SendCaretPositionUpdate();
    BOOL RequestCaretPositionUpdateAsync(CaretProbeKind kind = CaretProbeKind::Composition);
    BOOL RequestFocusCaretAsync(ITfDocumentMgr* pDocMgrFocus);
    void OnAsyncCaretRectReady(const AsyncCaretResult& result);

    // Mode, status & focus queries
    void SetInputMode(BOOL bChineseMode);
    BOOL IsChineseMode() const { return _bChineseMode; }
    BOOL IsFullWidth() const { return _bFullWidth; }
    BOOL IsChinesePunct() const { return _bChinesePunct; }
    BOOL IsKeyboardDisabled() const { return _bKeyboardDisabled; }
    BOOL IsPasswordSuppressActive() const;
    BOOL ToggleModeFromKey();
    void NoteCapsLockKeyActivity() { _lastCapsKeyTick = GetTickCount64(); }

    BOOL HasFocus() const { return _hasFocus; }
    BOOL HasThreadFocus() const { return _hasThreadFocus; }
    BOOL RefreshTextInputContext();
    BOOL HasActiveComposition() const { return _pComposition != nullptr; }
    BOOL HasCompositionOrRecover() const { return _pComposition != nullptr || !_recoverLeftover.empty(); }
    void ClearCompositionJustStarted()
    {
        _compositionJustStarted = FALSE;
        _hasCachedCaretPos = FALSE;
        _hasCachedCompStartPos = FALSE;
    }

    void SetLangBarTooltip(const std::wstring& text);
    std::wstring GetLangBarTooltip() const
    {
        std::lock_guard<std::mutex> lk(_langBarTooltipMutex);
        return _langBarTooltip;
    }
    void UpdateCapsLockState(BOOL bCapsLock);
    void SendShowContextMenu(int screenX, int screenY);
    void UpdateFullStatus(BOOL bChineseMode, BOOL bFullWidth, BOOL bChinesePunct,
                          BOOL bToolbarVisible, BOOL bCapsLock, const wchar_t* iconLabel = nullptr);

    // State sync, focus recovery & host-render management
    BOOL _DoFullStateSync(BOOL fromServiceReady = FALSE);
    void CancelServiceReadyRetry();
    void TryRecoverFocusState();
    BOOL RetryFocusRecovery();
    void RecheckHostBand(const wchar_t* why);
    void ApplyActivationStatusResponse(const ServiceResponse& response);

private:
    // Initialization & teardown
    BOOL _InitThreadMgrEventSink();
    void _UninitThreadMgrEventSink();
    BOOL _InitKeyEventSink();
    void _UninitKeyEventSink();
    BOOL _InitIPCClient();
    void _UninitIPCClient();
    BOOL _InitLangBarButton();
    void _UninitLangBarButton();
    BOOL _InitDisplayAttribute();
    void _UninitDisplayAttribute();

    // Unified TSF compartment & context-sink helpers
    BOOL _GetCompartment(REFGUID guid, ITfCompartment** ppComp);
    BOOL _AdviseCompartment(REFGUID guid, DWORD& cookie);
    void _UnadviseCompartment(REFGUID guid, DWORD& cookie);
    BOOL _ReadCompartmentI4(REFGUID guid, LONG& outVal);
    BOOL _WriteCompartmentI4(REFGUID guid, LONG value, BOOL* pGuardFlag);
    BOOL _SetOpenCloseCompartment(BOOL bOpen);
    BOOL _SetConversionMode(BOOL bChinese);
    HRESULT _ApplyModeSwitch(BOOL requestedMode, BOOL openCloseAlreadySet, ModeSwitchSource source);

    void _AdviseContextSink(ITfContext* pContext, REFIID riid, IUnknown* pSink,
                            ITfContext*& slotCtx, DWORD& slotCookie);
    void _UnadviseContextSink(ITfContext*& slotCtx, DWORD& slotCookie);

    // Focus, InputScope & window helpers
    BOOL _DocMgrHasEditableContext(ITfDocumentMgr* pDocMgr, DWORD* pDynFlagsOut = nullptr,
                                   DWORD* pStatFlagsOut = nullptr);
    UINT64 _QueryInputScopeMask(ITfDocumentMgr* pDocMgr);
    BOOL   _RequestInputScopeMaskAsync(ITfDocumentMgr* pDocMgr, ULONGLONG focusSessionId);
    void   _OnInputScopeMaskReady(ULONGLONG sessionTag, UINT64 mask);
    void   _ReportFocusInputStateOnActivate();
    bool   _IsFocusKeyboardDisabled(ITfDocumentMgr* pDocMgr);
    HWND   _ResolveFocusWindow(ITfDocumentMgr* pDocMgr);
    std::wstring _QueryFocusRootWindowClass(ITfDocumentMgr* pDocMgr);
    BOOL   _ResendFocusGained(const wchar_t* why);
    void   _CleanupInputStateForDocChange(ITfDocumentMgr* pDocMgrHint, uint8_t reason, BOOL sendFocusLost = TRUE);
    void   _ReportEditContextLost();

    // FocusFlip defer (brief focus bounce to non-editable doc during composition)
    void _BeginFlipDefer();
    void _CancelFlipDefer();
    void _FinishFlipDefer();
    static VOID CALLBACK FlipTimerProc(HWND, UINT, UINT_PTR idEvent, DWORD);

    // Composition recovery (controlled inputs that terminate composition right after write)
    void _ArmRecover(ITfContext* pContext, ITfRange* pRange, const std::wstring& leftover, LONG acpStart);
    void _ClearRecoverRecord();
    void _DisarmRecover(const wchar_t* why);
    void _PurgeLeftover(TfEditCookie ec, ITfRange* pRange, const std::wstring& text);
    BOOL _LeftoverBeforeCaret(TfEditCookie ec, ITfContext* pContext, ITfRange** ppLeftover);
    void _DropRecoverLeftover(TfEditCookie ec, ITfContext* pContext);
    void _RequestDropLeftover();

    // Caret & display-attribute helpers
    BOOL _GetCaretPositionFromTSF(LONG* px, LONG* py, LONG* pHeight, BOOL* pUsedCompStart = nullptr,
                                  RECT* pCompRect = nullptr, BOOL* pHasCompRect = nullptr,
                                  BOOL* pIsDefaultPos = nullptr, BOOL* pUsedImmCandidateForm = nullptr,
                                  BOOL* pRejectedOutsideView = nullptr);
    BOOL _GetCompositionStartPosition(LONG* px, LONG* py);
    void _CacheCaretPositionInEditSession(ITfContext* pContext, TfEditCookie ec);
    void _SetDisplayAttributeInEditSession(ITfContext* pContext, TfEditCookie ec, ITfRange* pRange);
    void _EmitCaretUpdate(LONG x, LONG y, LONG height, LONG compStartX, LONG compStartY, int source,
                          const RECT* pCompRect = nullptr);

    // State sync & host render windows
    void _SyncStateFromResponse(const ServiceResponse& response);
    void _EnsureHostRenderSetup(const ServiceResponse& response, BOOL forceRefresh);
    void _CreateHostWindows(const wind::hostband::Placement* prev);
    BOOL _HostBandNeedsRebuild();
    void _ReportHostRenderPlaced(const wind::hostband::Placement* prev);
    void _DestroyHostWindow();

    // Core TSF state
    LONG             _refCount = 1;
    ITfThreadMgr*    _pThreadMgr = nullptr;
    TfClientId       _tfClientId = TF_CLIENTID_NULL;
    DWORD            _dwThreadMgrEventSinkCookie = TF_INVALID_COOKIE;
    DWORD            _dwThreadFocusSinkCookie = TF_INVALID_COOKIE;
    ITfUIElementMgr* _pUIElementMgr = nullptr;
    DWORD            _uiElementId = static_cast<DWORD>(-1);
    BOOL             _uiElementShown = FALSE;
    ITfSourceSingle* _pSourceSingle = nullptr;
    BOOL             _funcProviderRegistered = FALSE;

    // Components
    CKeyEventSink*      _pKeyEventSink = nullptr;
    CIPCClient*         _pIPCClient = nullptr;
    CLangBarItemButton* _pLangBarItemButton = nullptr;
    CHotkeyManager*     _pHotkeyManager = nullptr;
    CHostWindow*        _pHostWindow[HOST_WINDOW_KIND_COUNT]{};

    // Mode & focus state
    BOOL      _bChineseMode = TRUE;
    BOOL      _bFullWidth = FALSE;
    BOOL      _bChinesePunct = TRUE;
    BOOL      _bKeyboardDisabled = FALSE;
    BOOL      _hasFocus = FALSE;
    BOOL      _hasThreadFocus = FALSE;
    BOOL      _hasTextInputContext = FALSE;
    bool      _focusIsPassword = false;
    UINT64    _focusInputScopeMask = 0;
    UINT64    _focusRawScopeMask = 0;
    bool      _deferInputScopeReport = false;
    ULONGLONG _focusSessionId = 0;
    ULONGLONG _lastCapsKeyTick = 0;
    ULONGLONG _lastActivateTick = 0;

    ITfDocumentMgr* _pLastActiveDocMgr = nullptr;
    ITfDocumentMgr* _pLastFocusedDocMgr = nullptr;
    BOOL            _focusLostSent = FALSE;
    BOOL            _editCtxReported = FALSE;
    BOOL            _needsFocusRecovery = FALSE;

    // Tooltip text (written on AsyncReader thread, read on TSF thread)
    std::wstring       _langBarTooltip;
    mutable std::mutex _langBarTooltipMutex;

    // Composition & recovery state
    ITfComposition* _pComposition = nullptr;
    std::wstring    _pendingCommitPrefix;
    std::wstring    _lastCompositionText;
    int             _lastCaretPos = -1;
    std::wstring    _recoverLeftover;
    ITfContext*     _recoverContext = nullptr;
    ITfRange*       _recoverRange = nullptr;
    LONG            _recoverAcpStart = 0;
    BOOL            _recoverAfterFlip = FALSE;
    ULONGLONG       _recoverArmTick = 0;
    ULONGLONG       _lastCompositionWriteTick = 0;

    BOOL     _flipPending = FALSE;
    UINT_PTR _hFlipTimer = 0;

    // Caret caches & first-show probe state
    RECT      _cachedCaretRect{};
    RECT      _cachedCompStartRect{};
    RECT      _cachedCompRect{};
    BOOL      _hasCachedCaretPos = FALSE;
    BOOL      _hasCachedCompStartPos = FALSE;
    BOOL      _hasCachedCompRect = FALSE;
    BOOL      _compositionJustStarted = FALSE;
    int       _firstShowProbeSeq = 0;
    BOOL      _caretDefaultPosLatched = FALSE;
    LONG      _lastFocusCaretX = 0;
    LONG      _lastFocusCaretY = 0;
    LONG      _lastFocusCaretHeight = WIND_DEFAULT_CARET_HEIGHT;
    int       _lastFocusCaretSource = CARET_SRC_UNKNOWN;
    ULONGLONG _focusCaretProbedSession = 0;
    ULONGLONG _focusGainedSentForSession = 0;
    BOOL      _hasLastKnownCaretPos = FALSE;
    BOOL      _hostGaveTsfCaret = FALSE;
    LONG      _lastKnownCaretX = 0;
    LONG      _lastKnownCaretY = 0;
    LONG      _lastKnownCaretHeight = WIND_DEFAULT_CARET_HEIGHT;

    // Display attribute, context sinks, compartment cookies
    TfGuidAtom  _gaDisplayAttributeInput = TF_INVALID_GUIDATOM;
    DWORD       _dwLayoutSinkCookie = TF_INVALID_COOKIE;
    ITfContext* _pLayoutSinkContext = nullptr;
    DWORD       _dwTextEditSinkCookie = TF_INVALID_COOKIE;
    ITfContext* _pTextEditSinkContext = nullptr;
    WCHAR       _cachedPrevChar = 0;
    DWORD       _dwOpenCloseSinkCookie = TF_INVALID_COOKIE;
    DWORD       _dwKeyboardDisabledSinkCookie = TF_INVALID_COOKIE;
    DWORD       _dwConversionSinkCookie = TF_INVALID_COOKIE;
    BOOL        _bInCompartmentChange = FALSE;
    BOOL        _bInConversionChange = FALSE;
};
