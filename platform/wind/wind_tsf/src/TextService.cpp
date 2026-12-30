#include "TextService.h"
#include "CaretEditSession.h"
#include "CompositionPlaceholder.h"
#include "CompositionRecoverPolicy.h"
#include "DisplayAttributeInfo.h"
#include "EditableContextPolicy.h"
#include "FocusFlipPolicy.h"
#include "FocusInputScopePolicy.h"
#include "HostMenuPolicy.h"
#include "HostWindow.h"
#include "HotkeyManager.h"
#include "IPCClient.h"
#include "ImmOpenCandidateNudge.h"
#include "KeyEventSink.h"
#include "LangBarItemButton.h"
#include "ServiceReadyRetryPolicy.h"
#include <inputscope.h>
#include <memory>
#include <shellscalingapi.h>
#include <type_traits>
#include <utility>
#include <vector>

static_assert(wind::editable::kEmptyContextHr == static_cast<std::uint32_t>(TF_E_EMPTYCONTEXT),
              "kEmptyContextHr != TF_E_EMPTYCONTEXT");
static_assert(wind::editable::kReadOnlyDynFlag == static_cast<std::uint32_t>(TF_SD_READONLY),
              "kReadOnlyDynFlag != TF_SD_READONLY");

#ifndef IME_CMODE_NATIVE
#define IME_CMODE_NATIVE 0x0001
#endif

namespace
{
// Local GUID definitions avoid pulling <initguid.h> into this TU.
const GUID kGuidPropInputScope =
    { 0x1713dd5a, 0x68e7, 0x4a5b, { 0x9a, 0xf6, 0x59, 0x2a, 0x59, 0x5c, 0x77, 0x8d } };
const GUID kGuidCompartmentKeyboardDisabled =
    { 0x71a5b253, 0x1951, 0x466b, { 0x9f, 0xbc, 0x9c, 0x88, 0x08, 0xfa, 0x84, 0xf2 } };
const GUID kWindCandidateUIElementGuid =
    { 0xb3e54a91, 0x7c20, 0x4b6a, { 0xa1, 0x5e, 0x82, 0x09, 0x77, 0x55, 0x44, 0x33 } };

constexpr UINT64 kScopeBitPassword        = 1ULL << 31; // IS_PASSWORD
constexpr UINT64 kScopeBitNumericPassword = 1ULL << 63; // IS_NUMERIC_PASSWORD
constexpr UINT64 kPasswordScopeBits       = kScopeBitPassword | kScopeBitNumericPassword;

constexpr DWORD kUiIntegrationDynFlag = 0x20; // TS_SD_UIINTEGRATIONENABLE
constexpr DWORD kTransitoryStatFlag   = 0x04; // TS_SS_TRANSITORY
constexpr ULONGLONG kActivateSettleMs = 250;
constexpr LONG DEFAULT_CARET_HEIGHT   = WIND_DEFAULT_CARET_HEIGHT;
constexpr DWORD kUiElementAllFlags =
    TF_CLUIE_DOCUMENTMGR | TF_CLUIE_COUNT | TF_CLUIE_SELECTION |
    TF_CLUIE_STRING | TF_CLUIE_PAGEINDEX | TF_CLUIE_CURRENTPAGE;

// Minimal RAII COM pointer for safe capture inside CLambdaEditSession.
template <typename T>
class ComPtr
{
public:
    ComPtr() = default;
    explicit ComPtr(T* p, bool addRef = true) : _p(p)
    {
        if (_p && addRef) _p->AddRef();
    }
    ComPtr(const ComPtr& o) : _p(o._p) { if (_p) _p->AddRef(); }
    ComPtr(ComPtr&& o) noexcept : _p(o._p) { o._p = nullptr; }
    ~ComPtr() { Reset(); }

    ComPtr& operator=(const ComPtr& o)
    {
        if (this != &o)
        {
            if (o._p) o._p->AddRef();
            Reset();
            _p = o._p;
        }
        return *this;
    }
    ComPtr& operator=(ComPtr&& o) noexcept
    {
        if (this != &o)
        {
            Reset();
            _p = o._p;
            o._p = nullptr;
        }
        return *this;
    }

    static ComPtr Adopt(T* p) { return ComPtr(p, false); }
    void Reset() { if (_p) { _p->Release(); _p = nullptr; } }
    T* Get() const { return _p; }
    T* operator->() const { return _p; }
    explicit operator bool() const { return _p != nullptr; }

private:
    T* _p = nullptr;
};

// Generic ITfEditSession adapter replacing 8 separate COM boilerplate classes.
template <typename Fn>
class CLambdaEditSession : public ITfEditSession
{
public:
    explicit CLambdaEditSession(Fn fn) : _fn(std::move(fn)) {}

    STDMETHODIMP QueryInterface(REFIID riid, void** ppvObj) override
    {
        if (ppvObj == nullptr) return E_INVALIDARG;
        *ppvObj = nullptr;
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_ITfEditSession))
        {
            *ppvObj = static_cast<ITfEditSession*>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }
    STDMETHODIMP_(ULONG) AddRef() override { return InterlockedIncrement(&_refCount); }
    STDMETHODIMP_(ULONG) Release() override
    {
        LONG cr = InterlockedDecrement(&_refCount);
        if (cr == 0) delete this;
        return cr;
    }
    STDMETHODIMP DoEditSession(TfEditCookie ec) override { return _fn(ec); }

private:
    LONG _refCount = 1;
    Fn _fn;
};

template <typename Fn>
ITfEditSession* MakeEditSession(Fn&& fn)
{
    return new CLambdaEditSession<typename std::decay<Fn>::type>(std::forward<Fn>(fn));
}

inline uint8_t ComputeInputReason(bool disabled, UINT64 rawMask, bool ctxDisabled)
{
    if (disabled) return 1;
    if (rawMask & kScopeBitNumericPassword) return 3;
    if (rawMask & kScopeBitPassword) return 2;
    if (ctxDisabled) return 4;
    return 0;
}

inline BOOL IsLockedTransientDocMgr(DWORD dynFlags, DWORD statFlags)
{
    return ((dynFlags & kUiIntegrationDynFlag) != 0 && (statFlags & kTransitoryStatFlag) != 0) ? TRUE : FALSE;
}

bool IsScreenPointOutsideAllMonitors(LONG x, LONG y)
{
    POINT pt = { x, y };
    return MonitorFromPoint(pt, MONITOR_DEFAULTTONULL) == nullptr;
}

bool CtrlHeldNow()
{
    return (GetAsyncKeyState(VK_CONTROL) & 0x8000) != 0 || (GetKeyState(VK_CONTROL) & 0x8000) != 0;
}

UINT64 ReadInputScopeMask(ITfContext* pContext, TfEditCookie ec)
{
    UINT64 mask = 0;
    if (pContext == nullptr)
        return mask;

    ITfReadOnlyProperty* pProp = nullptr;
    if (FAILED(pContext->GetAppProperty(kGuidPropInputScope, &pProp)) || pProp == nullptr)
        return mask;

    ITfRange* ranges[2] = { nullptr, nullptr };
    TF_SELECTION sel = {};
    ULONG fetched = 0;
    if (SUCCEEDED(pContext->GetSelection(ec, TF_DEFAULT_SELECTION, 1, &sel, &fetched)) && fetched > 0)
        ranges[0] = sel.range;
    ITfRange* pStart = nullptr;
    if (SUCCEEDED(pContext->GetStart(ec, &pStart)))
        ranges[1] = pStart;

    for (ITfRange* pRange : ranges)
    {
        if (pRange == nullptr)
            continue;
        VARIANT var;
        VariantInit(&var);
        if (SUCCEEDED(pProp->GetValue(ec, pRange, &var)) && var.vt == VT_UNKNOWN && var.punkVal != nullptr)
        {
            ITfInputScope* pInputScope = nullptr;
            if (SUCCEEDED(var.punkVal->QueryInterface(IID_ITfInputScope, reinterpret_cast<void**>(&pInputScope))) &&
                pInputScope != nullptr)
            {
                InputScope* pScopes = nullptr;
                UINT count = 0;
                if (SUCCEEDED(pInputScope->GetInputScopes(&pScopes, &count)) && pScopes != nullptr)
                {
                    for (UINT i = 0; i < count; ++i)
                    {
                        int v = static_cast<int>(pScopes[i]);
                        if (v >= 0 && v < 64)
                            mask |= (1ULL << v);
                    }
                    CoTaskMemFree(pScopes);
                }
                pInputScope->Release();
            }
        }
        VariantClear(&var);
        pRange->Release();
    }
    pProp->Release();
    return mask;
}

HRESULT InsertTextAtSelectionInSession(ITfContext* pContext, TfEditCookie ec, const std::wstring& text, DWORD flags = 0)
{
    if (text.empty())
        return S_OK;
    ITfInsertAtSelection* pInsert = nullptr;
    if (FAILED(pContext->QueryInterface(IID_ITfInsertAtSelection, reinterpret_cast<void**>(&pInsert))) ||
        pInsert == nullptr)
        return E_FAIL;

    ITfRange* pRange = nullptr;
    HRESULT hr = pInsert->InsertTextAtSelection(ec, flags, text.c_str(), static_cast<LONG>(text.length()), &pRange);
    pInsert->Release();
    if (FAILED(hr))
        return hr;

    if (pRange != nullptr)
    {
        pRange->Collapse(ec, TF_ANCHOR_END);
        TF_SELECTION sel = {};
        sel.range = pRange;
        sel.style.ase = TF_AE_NONE;
        sel.style.fInterimChar = FALSE;
        pContext->SetSelection(ec, 1, &sel);
        pRange->Release();
    }
    return S_OK;
}

std::wstring QueryWindowClass(HWND hwnd)
{
    if (hwnd == nullptr)
        return L"";
    wchar_t buf[256] = {};
    int n = GetClassNameW(hwnd, buf, ARRAYSIZE(buf));
    return n > 0 ? std::wstring(buf, static_cast<size_t>(n)) : L"";
}

BOOL IsConsoleWindow(HWND hwnd)
{
    if (hwnd == nullptr)
        return FALSE;
    const std::wstring cls = QueryWindowClass(hwnd);
    return cls == L"ConsoleWindowClass" || cls == L"CASCADIA_HOSTING_WINDOW_CLASS" ||
           cls.find(L"Console") != std::wstring::npos || cls.find(L"Terminal") != std::wstring::npos;
}

BOOL GetConsoleCaretPosition(HWND hwndConsole, LONG* px, LONG* py, LONG* pHeight)
{
    RECT rcWindow{}, rcClient{};
    if (hwndConsole == nullptr || !GetWindowRect(hwndConsole, &rcWindow) || !GetClientRect(hwndConsole, &rcClient))
        return FALSE;

    DWORD threadId = GetWindowThreadProcessId(hwndConsole, nullptr);
    GUITHREADINFO guiInfo = { sizeof(GUITHREADINFO) };
    if (GetGUIThreadInfo(threadId, &guiInfo) && guiInfo.hwndCaret != nullptr)
    {
        POINT pt = { guiInfo.rcCaret.left, guiInfo.rcCaret.bottom };
        ClientToScreen(guiInfo.hwndCaret, &pt);
        if (pt.x >= rcWindow.left && pt.x <= rcWindow.right && pt.y >= rcWindow.top && pt.y <= rcWindow.bottom)
        {
            *px = pt.x;
            *py = pt.y;
            LONG h = guiInfo.rcCaret.bottom - guiInfo.rcCaret.top;
            *pHeight = (h > 16) ? h : 16;
            return TRUE;
        }
    }

    POINT origin = { 0, 0 };
    ClientToScreen(hwndConsole, &origin);
    *px = origin.x + ((rcClient.right - rcClient.left) * 10 / 100);
    *py = origin.y + ((rcClient.bottom - rcClient.top) * 80 / 100);
    *pHeight = 16;
    return TRUE;
}

struct DpiConverter
{
    using GetAwarenessFn = decltype(&GetProcessDpiAwareness);
    using LogicalToPhysFn = BOOL(WINAPI*)(HWND, LPPOINT);
    using GetDpiForMonFn = decltype(&GetDpiForMonitor);

    GetAwarenessFn getAwareness = nullptr;
    LogicalToPhysFn toPhysical = nullptr;
    GetDpiForMonFn getDpi = nullptr;

    DpiConverter()
    {
        HMODULE hShcore = GetModuleHandleW(L"shcore.dll");
        HMODULE hUser32 = GetModuleHandleW(L"user32.dll");
        if (hShcore)
        {
            getAwareness = reinterpret_cast<GetAwarenessFn>(GetProcAddress(hShcore, "GetProcessDpiAwareness"));
            getDpi = reinterpret_cast<GetDpiForMonFn>(GetProcAddress(hShcore, "GetDpiForMonitor"));
        }
        if (hUser32)
            toPhysical = reinterpret_cast<LogicalToPhysFn>(GetProcAddress(hUser32, "LogicalToPhysicalPointForPerMonitorDPI"));
    }

    bool NeedsConversion(HWND& outHwnd) const
    {
        if (!getAwareness || !toPhysical)
            return false;
        PROCESS_DPI_AWARENESS awareness = PROCESS_PER_MONITOR_DPI_AWARE;
        if (FAILED(getAwareness(nullptr, &awareness)) || awareness == PROCESS_PER_MONITOR_DPI_AWARE)
            return false;
        outHwnd = GetForegroundWindow();
        return outHwnd != nullptr;
    }

    void ConvertPoint(HWND hwnd, LONG& x, LONG& y) const
    {
        POINT pt = { x, y };
        if (toPhysical(hwnd, &pt))
        {
            x = pt.x;
            y = pt.y;
        }
    }

    void ConvertCaretAndRect(LONG& x, LONG& y, LONG& height, LONG& compStartX, LONG& compStartY,
                             RECT* pRect) const
    {
        HWND hwnd = nullptr;
        if (!NeedsConversion(hwnd))
            return;

        POINT ptCaret = { x, y };
        if (!toPhysical(hwnd, &ptCaret))
            return;

        POINT ptTop = { x, y - height };
        if (toPhysical(hwnd, &ptTop))
        {
            height = ptCaret.y - ptTop.y;
        }
        else if (getDpi)
        {
            HMONITOR hMon = MonitorFromPoint(ptCaret, MONITOR_DEFAULTTONEAREST);
            UINT dpiX = 96, dpiY = 96;
            if (hMon && SUCCEEDED(getDpi(hMon, MDT_EFFECTIVE_DPI, &dpiX, &dpiY)))
                height = MulDiv(height, static_cast<int>(dpiX), 96);
        }
        x = ptCaret.x;
        y = ptCaret.y;

        if (compStartX != 0 || compStartY != 0)
            ConvertPoint(hwnd, compStartX, compStartY);
        if (pRect != nullptr)
        {
            ConvertPoint(hwnd, pRect->left, pRect->top);
            ConvertPoint(hwnd, pRect->right, pRect->bottom);
        }
    }
};

const DpiConverter& GetDpiConverter()
{
    static DpiConverter s_conv;
    return s_conv;
}

LONG s_lastCaretX = 0;
LONG s_lastCaretY = 0;
LONG s_lastCaretHeight = 20;
BOOL s_hasLastCaretPos = FALSE;

thread_local CTextService* g_flipTimerInstance = nullptr;
} // namespace

// ============================================================================
// Lifecycle & IUnknown
// ============================================================================

CTextService::CTextService()
{
    DllAddRef();
}

CTextService::~CTextService()
{
    _ClearRecoverRecord();
    SafeRelease(_pLastActiveDocMgr);
    SafeRelease(_pLastFocusedDocMgr);
    DllRelease();
}

STDAPI CTextService::QueryInterface(REFIID riid, void** ppvObj)
{
    if (ppvObj == nullptr)
        return E_INVALIDARG;
    *ppvObj = nullptr;

    if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_ITfTextInputProcessor))
        *ppvObj = static_cast<ITfTextInputProcessor*>(this);
    else if (IsEqualIID(riid, IID_ITfTextInputProcessorEx))
        *ppvObj = static_cast<ITfTextInputProcessorEx*>(this);
    else if (IsEqualIID(riid, IID_ITfThreadMgrEventSink))
        *ppvObj = static_cast<ITfThreadMgrEventSink*>(this);
    else if (IsEqualIID(riid, IID_ITfThreadFocusSink))
        *ppvObj = static_cast<ITfThreadFocusSink*>(this);
    else if (IsEqualIID(riid, IID_ITfCompositionSink))
        *ppvObj = static_cast<ITfCompositionSink*>(this);
    else if (IsEqualIID(riid, IID_ITfDisplayAttributeProvider))
        *ppvObj = static_cast<ITfDisplayAttributeProvider*>(this);
    else if (IsEqualIID(riid, IID_ITfTextLayoutSink))
        *ppvObj = static_cast<ITfTextLayoutSink*>(this);
    else if (IsEqualIID(riid, IID_ITfTextEditSink))
        *ppvObj = static_cast<ITfTextEditSink*>(this);
    else if (IsEqualIID(riid, IID_ITfCompartmentEventSink))
        *ppvObj = static_cast<ITfCompartmentEventSink*>(this);
    else if (IsEqualIID(riid, IID_ITfUIElement))
        *ppvObj = static_cast<ITfUIElement*>(static_cast<ITfCandidateListUIElement*>(this));
    else if (IsEqualIID(riid, IID_ITfCandidateListUIElement))
        *ppvObj = static_cast<ITfCandidateListUIElement*>(this);
    else if (IsEqualIID(riid, IID_ITfFunctionProvider))
        *ppvObj = static_cast<ITfFunctionProvider*>(this);

    if (*ppvObj)
    {
        AddRef();
        return S_OK;
    }
    return E_NOINTERFACE;
}

STDAPI_(ULONG) CTextService::AddRef()  { return InterlockedIncrement(&_refCount); }
STDAPI_(ULONG) CTextService::Release()
{
    LONG cr = InterlockedDecrement(&_refCount);
    if (cr == 0)
        delete this;
    return cr;
}

STDAPI CTextService::Activate(ITfThreadMgr* pThreadMgr, TfClientId tfClientId)
{
    return ActivateEx(pThreadMgr, tfClientId, 0);
}

STDAPI CTextService::ActivateEx(ITfThreadMgr* pThreadMgr, TfClientId tfClientId, DWORD dwFlags)
{
    (void)dwFlags;
    WIND_LOG_INFO_FMT(L"TextService::ActivateEx tfClientId=0x%08X", tfClientId);

    _lastActivateTick = GetTickCount64();
    _pThreadMgr = pThreadMgr;
    _pThreadMgr->AddRef();
    _tfClientId = tfClientId;

    // Seed initial thread focus: OnSetThreadFocus only fires on transitions.
    if (HWND hFg = GetForegroundWindow())
    {
        DWORD fgPid = 0;
        GetWindowThreadProcessId(hFg, &fgPid);
        _hasThreadFocus = (fgPid == GetCurrentProcessId());
    }

    if (!_InitThreadMgrEventSink() || !_InitIPCClient())
    {
        Deactivate();
        return E_FAIL;
    }

    _pHotkeyManager = new CHotkeyManager();
    if (!_InitKeyEventSink())
    {
        Deactivate();
        return E_FAIL;
    }

    _InitDisplayAttribute();
    _InitLangBarButton();

    // Compartment sinks: OPENCLOSE, KEYBOARD_DISABLED, INPUTMODE_CONVERSION.
    _SetOpenCloseCompartment(TRUE);
    _AdviseCompartment(GUID_COMPARTMENT_KEYBOARD_OPENCLOSE, _dwOpenCloseSinkCookie);

    LONG disabledVal = 0;
    if (_ReadCompartmentI4(GUID_COMPARTMENT_KEYBOARD_DISABLED, disabledVal))
        _bKeyboardDisabled = (disabledVal != 0);
    _AdviseCompartment(GUID_COMPARTMENT_KEYBOARD_DISABLED, _dwKeyboardDisabledSinkCookie);

    _SetConversionMode(_bChineseMode);
    _AdviseCompartment(GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION, _dwConversionSinkCookie);

    SendCaretPositionUpdate();
    _DoFullStateSync();
    _ReportFocusInputStateOnActivate();

    if (_pThreadMgr != nullptr && _hasThreadFocus)
    {
        ITfDocumentMgr* pDocMgrFocus = nullptr;
        if (SUCCEEDED(_pThreadMgr->GetFocus(&pDocMgrFocus)) && pDocMgrFocus != nullptr)
        {
            OnSetFocus(pDocMgrFocus, nullptr);
            pDocMgrFocus->Release();
        }
    }
    return S_OK;
}

STDAPI CTextService::Deactivate()
{
    WIND_LOG_INFO(L"TextService::Deactivate");

    // Unadvise compartment sinks FIRST so OS teardown writes cannot pollute mode state.
    _UnadviseCompartment(GUID_COMPARTMENT_KEYBOARD_OPENCLOSE, _dwOpenCloseSinkCookie);
    _UnadviseCompartment(GUID_COMPARTMENT_KEYBOARD_DISABLED, _dwKeyboardDisabledSinkCookie);
    _UnadviseCompartment(GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION, _dwConversionSinkCookie);

    _CancelFlipDefer();
    _DisarmRecover(L"deactivate");
    EndComposition();
    NotifyCandidatesVisibilityChanged(FALSE);

    _UnadviseContextSink(_pLayoutSinkContext, _dwLayoutSinkCookie);
    _UnadviseContextSink(_pTextEditSinkContext, _dwTextEditSinkCookie);

    _UninitLangBarButton();
    _UninitDisplayAttribute();
    _UninitKeyEventSink();

    if (_pIPCClient != nullptr && _pIPCClient->IsConnected())
        _pIPCClient->SendIMEDeactivated();

    _DestroyHostWindow();
    _UninitIPCClient();

    delete _pHotkeyManager;
    _pHotkeyManager = nullptr;

    _UninitThreadMgrEventSink();
    SafeRelease(_pThreadMgr);
    _tfClientId = TF_CLIENTID_NULL;
    return S_OK;
}

// ============================================================================
// Sink & component init / uninit
// ============================================================================

BOOL CTextService::_InitThreadMgrEventSink()
{
    ITfSource* pSource = nullptr;
    HRESULT hr = _pThreadMgr->QueryInterface(IID_ITfSource, reinterpret_cast<void**>(&pSource));
    if (SUCCEEDED(hr) && pSource != nullptr)
    {
        hr = pSource->AdviseSink(IID_ITfThreadMgrEventSink, static_cast<ITfThreadMgrEventSink*>(this),
                                 &_dwThreadMgrEventSinkCookie);
        if (FAILED(pSource->AdviseSink(IID_ITfThreadFocusSink, static_cast<ITfThreadFocusSink*>(this),
                                       &_dwThreadFocusSinkCookie)))
        {
            _dwThreadFocusSinkCookie = TF_INVALID_COOKIE;
        }
        pSource->Release();
    }

    if (_pUIElementMgr == nullptr)
        _pThreadMgr->QueryInterface(IID_ITfUIElementMgr, reinterpret_cast<void**>(&_pUIElementMgr));

    if (_pSourceSingle == nullptr &&
        SUCCEEDED(_pThreadMgr->QueryInterface(IID_ITfSourceSingle, reinterpret_cast<void**>(&_pSourceSingle))) &&
        _pSourceSingle != nullptr)
    {
        if (SUCCEEDED(_pSourceSingle->AdviseSingleSink(_tfClientId, IID_ITfFunctionProvider,
                                                       static_cast<ITfFunctionProvider*>(this))))
            _funcProviderRegistered = TRUE;
    }
    return SUCCEEDED(hr);
}

void CTextService::_UninitThreadMgrEventSink()
{
    if (_pThreadMgr != nullptr &&
        (_dwThreadMgrEventSinkCookie != TF_INVALID_COOKIE || _dwThreadFocusSinkCookie != TF_INVALID_COOKIE))
    {
        ITfSource* pSource = nullptr;
        if (SUCCEEDED(_pThreadMgr->QueryInterface(IID_ITfSource, reinterpret_cast<void**>(&pSource))) && pSource)
        {
            if (_dwThreadMgrEventSinkCookie != TF_INVALID_COOKIE) pSource->UnadviseSink(_dwThreadMgrEventSinkCookie);
            if (_dwThreadFocusSinkCookie != TF_INVALID_COOKIE)    pSource->UnadviseSink(_dwThreadFocusSinkCookie);
            pSource->Release();
        }
        _dwThreadMgrEventSinkCookie = TF_INVALID_COOKIE;
        _dwThreadFocusSinkCookie = TF_INVALID_COOKIE;
    }

    SafeRelease(_pUIElementMgr);

    if (_pSourceSingle != nullptr)
    {
        if (_funcProviderRegistered)
        {
            _pSourceSingle->UnadviseSingleSink(_tfClientId, IID_ITfFunctionProvider);
            _funcProviderRegistered = FALSE;
        }
        SafeRelease(_pSourceSingle);
    }
}

BOOL CTextService::_InitKeyEventSink()
{
    _pKeyEventSink = new CKeyEventSink(this);
    return _pKeyEventSink != nullptr && _pKeyEventSink->Initialize();
}

void CTextService::_UninitKeyEventSink()
{
    if (_pKeyEventSink != nullptr)
    {
        _pKeyEventSink->Uninitialize();
        SafeRelease(_pKeyEventSink);
    }
}

BOOL CTextService::_InitLangBarButton()
{
    _pLangBarItemButton = new CLangBarItemButton(this);
    if (_pLangBarItemButton == nullptr)
        return FALSE;
    if (!_pLangBarItemButton->Initialize())
    {
        SafeRelease(_pLangBarItemButton);
        return FALSE;
    }
    return TRUE;
}

void CTextService::_UninitLangBarButton()
{
    if (_pLangBarItemButton != nullptr)
    {
        _pLangBarItemButton->Uninitialize();
        SafeRelease(_pLangBarItemButton);
    }
}

BOOL CTextService::_InitDisplayAttribute()
{
    ITfCategoryMgr* pCatMgr = nullptr;
    if (FAILED(CoCreateInstance(CLSID_TF_CategoryMgr, nullptr, CLSCTX_INPROC_SERVER,
                                IID_ITfCategoryMgr, reinterpret_cast<void**>(&pCatMgr))) || pCatMgr == nullptr)
        return FALSE;
    HRESULT hr = pCatMgr->RegisterGUID(c_guidDisplayAttributeInput, &_gaDisplayAttributeInput);
    pCatMgr->Release();
    return SUCCEEDED(hr);
}

void CTextService::_UninitDisplayAttribute()
{
    _gaDisplayAttributeInput = TF_INVALID_GUIDATOM;
}

BOOL CTextService::_InitIPCClient()
{
    _pIPCClient = new CIPCClient();
    if (_pIPCClient == nullptr)
        return FALSE;

    _pIPCClient->Connect();
    CTextService* pThis = this;

    _pIPCClient->SetActivationPushCallback([pThis](const ServiceResponse& resp) {
        if (pThis->_pLangBarItemButton != nullptr)
            pThis->_pLangBarItemButton->PostActivationStatus(resp);
    });
    _pIPCClient->SetModePushCallback([pThis](bool chineseMode, bool fullWidth, bool chinesePunct) {
        ::InterlockedExchange(reinterpret_cast<LONG*>(&pThis->_bChineseMode), chineseMode ? TRUE : FALSE);
        ::InterlockedExchange(reinterpret_cast<LONG*>(&pThis->_bFullWidth), fullWidth ? TRUE : FALSE);
        ::InterlockedExchange(reinterpret_cast<LONG*>(&pThis->_bChinesePunct), chinesePunct ? TRUE : FALSE);
    });
    _pIPCClient->SetRefreshIconCallback([pThis]() {
        if (pThis->_pLangBarItemButton != nullptr)
            pThis->_pLangBarItemButton->PostRefreshIcon();
    });
    _pIPCClient->SetStatePushCallback([pThis](const ServiceResponse& resp) {
        pThis->_bChineseMode  = resp.IsChineseMode();
        pThis->_bFullWidth    = resp.IsFullWidth();
        pThis->_bChinesePunct = resp.IsChinesePunct();
        if (pThis->_pLangBarItemButton != nullptr)
        {
            pThis->_pLangBarItemButton->PostUpdateFullStatus(
                resp.IsChineseMode(), resp.IsFullWidth(), resp.IsChinesePunct(),
                resp.IsToolbarVisible(), resp.IsCapsLock(),
                resp.iconLabel.empty() ? nullptr : resp.iconLabel.c_str());
        }
    });
    _pIPCClient->SetCommitTextCallback([pThis](const std::wstring& text) {
        if (pThis->_pLangBarItemButton != nullptr)
            pThis->_pLangBarItemButton->PostCommitText(text);
        else
            pThis->InsertText(text);
    });
    _pIPCClient->SetClearCompositionCallback([pThis]() {
        if (pThis->_pLangBarItemButton != nullptr)
            pThis->_pLangBarItemButton->PostClearComposition();
        else
            pThis->EndComposition();
    });
    _pIPCClient->SetUpdateCompositionCallback([pThis](const std::wstring& text, int caretPos) {
        if (pThis->_pLangBarItemButton != nullptr)
            pThis->_pLangBarItemButton->PostUpdateComposition(text, caretPos);
        else
            pThis->UpdateComposition(text, caretPos);
    });
    _pIPCClient->SetSyncConfigCallback([pThis](const std::string& key, const std::vector<uint8_t>& val) {
        if (pThis->_pKeyEventSink != nullptr)
            pThis->_pKeyEventSink->OnSyncConfig(key, val);
    });
    _pIPCClient->SetServiceReadyCallback([pThis]() {
        if (pThis->_pLangBarItemButton != nullptr)
            pThis->_pLangBarItemButton->PostServiceReady();
    });

    _pIPCClient->StartAsyncReader();
    return TRUE;
}

void CTextService::_UninitIPCClient()
{
    if (_pIPCClient != nullptr)
    {
        _pIPCClient->StopAsyncReader();
        _pIPCClient->Disconnect();
        delete _pIPCClient;
        _pIPCClient = nullptr;
    }
}

void CTextService::_AdviseContextSink(ITfContext* pContext, REFIID riid, IUnknown* pSink,
                                      ITfContext*& slotCtx, DWORD& slotCookie)
{
    _UnadviseContextSink(slotCtx, slotCookie);
    if (pContext == nullptr)
        return;
    ITfSource* pSource = nullptr;
    if (SUCCEEDED(pContext->QueryInterface(IID_ITfSource, reinterpret_cast<void**>(&pSource))) && pSource != nullptr)
    {
        if (SUCCEEDED(pSource->AdviseSink(riid, pSink, &slotCookie)))
        {
            slotCtx = pContext;
            slotCtx->AddRef();
        }
        pSource->Release();
    }
}

void CTextService::_UnadviseContextSink(ITfContext*& slotCtx, DWORD& slotCookie)
{
    if (slotCtx != nullptr && slotCookie != TF_INVALID_COOKIE)
    {
        ITfSource* pSource = nullptr;
        if (SUCCEEDED(slotCtx->QueryInterface(IID_ITfSource, reinterpret_cast<void**>(&pSource))) && pSource != nullptr)
        {
            pSource->UnadviseSink(slotCookie);
            pSource->Release();
        }
        SafeRelease(slotCtx);
        slotCookie = TF_INVALID_COOKIE;
    }
}

// ============================================================================
// Minimal ITfFunctionProvider & ITfCandidateListUIElement stubs
// ============================================================================

STDAPI CTextService::GetType(GUID* pguid)
{
    if (pguid == nullptr) return E_INVALIDARG;
    *pguid = c_clsidTextService;
    return S_OK;
}

STDAPI CTextService::GetFunction(REFGUID, REFIID, IUnknown** ppunk)
{
    if (ppunk == nullptr) return E_INVALIDARG;
    *ppunk = nullptr;
    return E_NOINTERFACE;
}

STDAPI CTextService::GetDescription(BSTR* pbstrDescription)
{
    if (pbstrDescription == nullptr) return E_INVALIDARG;
    *pbstrDescription = SysAllocString(L"TigerMixedIME Candidate List");
    return *pbstrDescription ? S_OK : E_OUTOFMEMORY;
}

STDAPI CTextService::GetGUID(GUID* pguid)
{
    if (pguid == nullptr) return E_INVALIDARG;
    *pguid = kWindCandidateUIElementGuid;
    return S_OK;
}

STDAPI CTextService::Show(BOOL bShow) { _uiElementShown = bShow; return S_OK; }
STDAPI CTextService::IsShown(BOOL* pbShow)
{
    if (pbShow == nullptr) return E_INVALIDARG;
    *pbShow = _uiElementShown;
    return S_OK;
}

STDAPI CTextService::GetUpdatedFlags(DWORD* pdwFlags)
{
    if (pdwFlags == nullptr) return E_INVALIDARG;
    *pdwFlags = kUiElementAllFlags;
    return S_OK;
}

STDAPI CTextService::GetDocumentMgr(ITfDocumentMgr** ppdim)
{
    if (ppdim == nullptr) return E_INVALIDARG;
    *ppdim = nullptr;
    if (_pThreadMgr == nullptr || FAILED(_pThreadMgr->GetFocus(ppdim)) || *ppdim == nullptr)
        return E_FAIL;
    return S_OK;
}

STDAPI CTextService::GetCount(UINT* puCount)
{
    if (puCount == nullptr) return E_INVALIDARG;
    *puCount = 1;
    return S_OK;
}

STDAPI CTextService::GetSelection(UINT* puIndex)
{
    if (puIndex == nullptr) return E_INVALIDARG;
    *puIndex = 0;
    return S_OK;
}

STDAPI CTextService::GetString(UINT, BSTR* pstr)
{
    if (pstr == nullptr) return E_INVALIDARG;
    *pstr = SysAllocString(L"…");
    return *pstr ? S_OK : E_OUTOFMEMORY;
}

STDAPI CTextService::GetPageIndex(UINT* pIndex, UINT uSize, UINT* puPageCnt)
{
    if (puPageCnt == nullptr) return E_INVALIDARG;
    *puPageCnt = 1;
    if (pIndex && uSize >= 1) pIndex[0] = 0;
    return S_OK;
}

STDAPI CTextService::SetPageIndex(UINT*, UINT) { return S_OK; }

STDAPI CTextService::GetCurrentPage(UINT* puPage)
{
    if (puPage == nullptr) return E_INVALIDARG;
    *puPage = 0;
    return S_OK;
}

void CTextService::NotifyCandidatesVisibilityChanged(BOOL hasCandidates)
{
    if (_pUIElementMgr == nullptr)
        return;

    if (hasCandidates && _uiElementId == static_cast<DWORD>(-1))
    {
        BOOL bShow = TRUE;
        if (SUCCEEDED(_pUIElementMgr->BeginUIElement(
                static_cast<ITfUIElement*>(static_cast<ITfCandidateListUIElement*>(this)),
                &bShow, &_uiElementId)))
        {
            _uiElementShown = bShow;
            _pUIElementMgr->UpdateUIElement(_uiElementId);
        }
        else
        {
            _uiElementId = static_cast<DWORD>(-1);
        }
    }
    else if (!hasCandidates && _uiElementId != static_cast<DWORD>(-1))
    {
        _pUIElementMgr->EndUIElement(_uiElementId);
        _uiElementId = static_cast<DWORD>(-1);
        _uiElementShown = FALSE;
    }
    else if (hasCandidates && _uiElementId != static_cast<DWORD>(-1))
    {
        _pUIElementMgr->UpdateUIElement(_uiElementId);
    }
}

// ============================================================================
// Focus & thread-focus events
// ============================================================================

STDAPI CTextService::OnInitDocumentMgr(ITfDocumentMgr*)   { return S_OK; }
STDAPI CTextService::OnUninitDocumentMgr(ITfDocumentMgr*) { return S_OK; }
STDAPI CTextService::OnPushContext(ITfContext*)           { return S_OK; }
STDAPI CTextService::OnPopContext(ITfContext*)            { return S_OK; }

STDAPI CTextService::OnSetThreadFocus()
{
    _hasThreadFocus = TRUE;
    if (_pThreadMgr != nullptr)
    {
        ITfDocumentMgr* pFocusDoc = nullptr;
        if (SUCCEEDED(_pThreadMgr->GetFocus(&pFocusDoc)) && pFocusDoc != nullptr)
        {
            _hasTextInputContext = _DocMgrHasEditableContext(pFocusDoc);
            pFocusDoc->Release();
        }
    }
    return S_OK;
}

STDAPI CTextService::OnKillThreadFocus()
{
    _hasThreadFocus = FALSE;
    _CancelFlipDefer();
    _CleanupInputStateForDocChange(_pLastActiveDocMgr, FOCUS_LOST_REASON_THREAD);
    return S_OK;
}

STDAPI CTextService::OnSetFocus(ITfDocumentMgr* pDocMgrFocus, ITfDocumentMgr*)
{
    _hasFocus = (pDocMgrFocus != nullptr);

    if (pDocMgrFocus != nullptr)
    {
        _focusSessionId++;

        BOOL isSameDocMgr = (_pLastFocusedDocMgr != nullptr && pDocMgrFocus == _pLastFocusedDocMgr);
        if (_flipPending)
        {
            const BOOL returned = wind::focusflip::IsReturnToPending(true, _pLastActiveDocMgr, pDocMgrFocus);
            if (returned && !_recoverLeftover.empty())
                _recoverAfterFlip = TRUE;
            _CancelFlipDefer();
            if (returned)
                isSameDocMgr = TRUE;
        }

        BOOL flipDeferred = FALSE;
        if (!isSameDocMgr && _pLastActiveDocMgr != nullptr)
        {
            DWORD inDyn = 0, inStat = 0;
            const BOOL inEditable = _DocMgrHasEditableContext(pDocMgrFocus, &inDyn, &inStat);
            const BOOL willSkipGained = IsLockedTransientDocMgr(inDyn, inStat);
            if (wind::focusflip::ShouldDefer(false, true, inEditable != FALSE, HasCompositionOrRecover() != FALSE))
            {
                _BeginFlipDefer();
                flipDeferred = TRUE;
            }
            else
            {
                _CleanupInputStateForDocChange(_pLastActiveDocMgr, FOCUS_LOST_REASON_DOC_CHANGED, !willSkipGained);
            }
        }

        ITfContext* pContext = nullptr;
        if (SUCCEEDED(pDocMgrFocus->GetTop(&pContext)) && pContext != nullptr)
        {
            _AdviseContextSink(pContext, IID_ITfTextLayoutSink, static_cast<ITfTextLayoutSink*>(this),
                               _pLayoutSinkContext, _dwLayoutSinkCookie);
            _AdviseContextSink(pContext, IID_ITfTextEditSink, static_cast<ITfTextEditSink*>(this),
                               _pTextEditSinkContext, _dwTextEditSinkCookie);
            pContext->Release();
        }

        if (!isSameDocMgr && !flipDeferred && _pKeyEventSink != nullptr)
            _pKeyEventSink->ResetComposingState();

        DWORD dynFlags = 0, statFlags = 0;
        _hasTextInputContext = _DocMgrHasEditableContext(pDocMgrFocus, &dynFlags, &statFlags);

        _focusIsPassword = (_hasTextInputContext && _IsFocusKeyboardDisabled(pDocMgrFocus));
        _focusInputScopeMask = _focusIsPassword ? kScopeBitPassword : 0;
        _focusRawScopeMask = 0;
        if (_hasTextInputContext)
        {
            _deferInputScopeReport = true;
            _RequestInputScopeMaskAsync(pDocMgrFocus, _focusSessionId);
            _deferInputScopeReport = false;
        }
        const UINT64 rawScopeMask = _focusRawScopeMask;
        const UINT64 inputScopeMask = _focusInputScopeMask;

        if (_pLangBarItemButton != nullptr)
            _pLangBarItemButton->ForceRefresh();

        _lastFocusCaretSource = CARET_SRC_UNKNOWN;
        RequestFocusCaretAsync(pDocMgrFocus);

        LONG caretX = 0, caretY = 0, caretHeight = 0;
        int caretSource = CARET_SRC_UNKNOWN;
        if (_lastFocusCaretSource != CARET_SRC_UNKNOWN)
        {
            caretX = _lastFocusCaretX;
            caretY = _lastFocusCaretY;
            caretHeight = _lastFocusCaretHeight;
            caretSource = _lastFocusCaretSource;
        }
        else if (!GetCaretPosition(&caretX, &caretY, &caretHeight, &caretSource,
                                   nullptr, nullptr, nullptr, /*bAllowSyncTsfSession=*/FALSE) &&
                 _hasLastKnownCaretPos)
        {
            caretX = _lastKnownCaretX;
            caretY = _lastKnownCaretY;
            caretHeight = _lastKnownCaretHeight;
            caretSource = CARET_SRC_LAST_KNOWN;
        }
        _lastFocusCaretX = caretX;
        _lastFocusCaretY = caretY;
        _lastFocusCaretHeight = caretHeight > 0 ? caretHeight : DEFAULT_CARET_HEIGHT;
        _lastFocusCaretSource = caretSource;

        if (IsLockedTransientDocMgr(dynFlags, statFlags))
        {
            // Skip focus_gained on locked/transient containers (e.g. XamlIsland).
        }
        else if (!_hasTextInputContext)
        {
            if (!flipDeferred && _pIPCClient != nullptr && _pIPCClient->IsConnected())
            {
                _pIPCClient->SendFocusLost(FOCUS_LOST_REASON_NO_EDIT_CTX);
                _focusLostSent = TRUE;
                _editCtxReported = FALSE;
            }
            _needsFocusRecovery = FALSE;
        }
        else if (_pIPCClient != nullptr)
        {
            const uint8_t reason = ComputeInputReason(_bKeyboardDisabled != FALSE, rawScopeMask, _focusIsPassword);
            const std::wstring rootClass = _QueryFocusRootWindowClass(pDocMgrFocus);
            const BOOL sent = _pIPCClient->SendFocusGained(
                caretX, caretY, caretHeight, inputScopeMask, _bKeyboardDisabled != FALSE,
                reason, caretSource, rootClass.c_str());
            _focusGainedSentForSession = _focusSessionId;
            if (sent)
            {
                _needsFocusRecovery = FALSE;
                _focusLostSent = FALSE;
                CancelServiceReadyRetry();
                _editCtxReported = TRUE;
                _pIPCClient->ClearNeedsSyncFlag();
            }
            else
            {
                _needsFocusRecovery = TRUE;
                if (_pLangBarItemButton != nullptr)
                    _pLangBarItemButton->ScheduleFocusRecoveryRetry();
            }
        }

        if (!IsLockedTransientDocMgr(dynFlags, statFlags) && !flipDeferred && _pLastActiveDocMgr != pDocMgrFocus)
        {
            SafeRelease(_pLastActiveDocMgr);
            _pLastActiveDocMgr = pDocMgrFocus;
            _pLastActiveDocMgr->AddRef();
        }
        if (_pLastFocusedDocMgr != pDocMgrFocus)
        {
            SafeRelease(_pLastFocusedDocMgr);
            _pLastFocusedDocMgr = pDocMgrFocus;
            _pLastFocusedDocMgr->AddRef();
        }
    }
    else
    {
        // DocMgr-level focus loss is noisy (e.g. Excel cell churn): only notify CTX_LOST for toolbar.
        _ReportEditContextLost();
        _UnadviseContextSink(_pLayoutSinkContext, _dwLayoutSinkCookie);
        _UnadviseContextSink(_pTextEditSinkContext, _dwTextEditSinkCookie);
        _needsFocusRecovery = FALSE;

        if (wind::recover::ShouldAbortOnFocusGap(!_recoverLeftover.empty(), GetTickCount64() - _recoverArmTick))
        {
            _DisarmRecover(L"focus gap");
            if (_pKeyEventSink != nullptr)
                _pKeyEventSink->OnCompositionUnexpectedlyTerminated();
        }

        _hasTextInputContext = FALSE;
        _focusIsPassword = false;
        _focusInputScopeMask = 0;
    }

    return S_OK;
}

void CTextService::_BeginFlipDefer()
{
    _CancelFlipDefer();
    g_flipTimerInstance = this;
    _hFlipTimer = SetTimer(NULL, 0, wind::focusflip::kReturnWindowMs, FlipTimerProc);
    if (_hFlipTimer == 0)
    {
        g_flipTimerInstance = nullptr;
        _CleanupInputStateForDocChange(_pLastActiveDocMgr, FOCUS_LOST_REASON_DOC_CHANGED, TRUE);
        return;
    }
    _flipPending = TRUE;
}

void CTextService::_CancelFlipDefer()
{
    if (_hFlipTimer != 0)
    {
        KillTimer(NULL, _hFlipTimer);
        _hFlipTimer = 0;
    }
    _flipPending = FALSE;
    g_flipTimerInstance = nullptr;
}

void CTextService::_FinishFlipDefer()
{
    if (!_flipPending)
        return;
    _CancelFlipDefer();
    _CleanupInputStateForDocChange(_pLastActiveDocMgr, FOCUS_LOST_REASON_DOC_CHANGED, TRUE);
    if (!_hasTextInputContext && _pIPCClient != nullptr && _pIPCClient->IsConnected())
    {
        _pIPCClient->SendFocusLost(FOCUS_LOST_REASON_NO_EDIT_CTX);
        _focusLostSent = TRUE;
        _editCtxReported = FALSE;
    }
}

VOID CALLBACK CTextService::FlipTimerProc(HWND, UINT, UINT_PTR idEvent, DWORD)
{
    if (g_flipTimerInstance != nullptr && idEvent == g_flipTimerInstance->_hFlipTimer)
        g_flipTimerInstance->_FinishFlipDefer();
}

void CTextService::_CleanupInputStateForDocChange(ITfDocumentMgr* pDocMgrHint, uint8_t reason, BOOL sendFocusLost)
{
    _DisarmRecover(L"doc change");
    EndComposition(pDocMgrHint);

    if (sendFocusLost && !_focusLostSent && _pIPCClient != nullptr && _pIPCClient->IsConnected())
    {
        _pIPCClient->SendFocusLost(reason);
        _focusLostSent = TRUE;
        _editCtxReported = FALSE;
    }
    if (_pKeyEventSink != nullptr)
        _pKeyEventSink->ResetComposingState();
}

void CTextService::_ReportEditContextLost()
{
    if (!_editCtxReported)
        return;
    _editCtxReported = FALSE;
    if (_pIPCClient != nullptr && _pIPCClient->IsConnected())
        _pIPCClient->SendFocusLost(FOCUS_LOST_REASON_CTX_LOST);
}

// ============================================================================
// Compartments & mode switching
// ============================================================================

BOOL CTextService::_GetCompartment(REFGUID guid, ITfCompartment** ppComp)
{
    *ppComp = nullptr;
    if (_pThreadMgr == nullptr)
        return FALSE;
    ITfCompartmentMgr* pCompMgr = nullptr;
    if (FAILED(_pThreadMgr->QueryInterface(IID_ITfCompartmentMgr, reinterpret_cast<void**>(&pCompMgr))) || !pCompMgr)
        return FALSE;
    HRESULT hr = pCompMgr->GetCompartment(guid, ppComp);
    pCompMgr->Release();
    return SUCCEEDED(hr) && *ppComp != nullptr;
}

BOOL CTextService::_AdviseCompartment(REFGUID guid, DWORD& cookie)
{
    ITfCompartment* pComp = nullptr;
    if (!_GetCompartment(guid, &pComp))
        return FALSE;
    ITfSource* pSource = nullptr;
    HRESULT hr = pComp->QueryInterface(IID_ITfSource, reinterpret_cast<void**>(&pSource));
    pComp->Release();
    if (FAILED(hr) || !pSource)
        return FALSE;
    hr = pSource->AdviseSink(IID_ITfCompartmentEventSink, static_cast<ITfCompartmentEventSink*>(this), &cookie);
    pSource->Release();
    if (FAILED(hr))
    {
        cookie = TF_INVALID_COOKIE;
        return FALSE;
    }
    return TRUE;
}

void CTextService::_UnadviseCompartment(REFGUID guid, DWORD& cookie)
{
    if (cookie == TF_INVALID_COOKIE)
        return;
    ITfCompartment* pComp = nullptr;
    if (_GetCompartment(guid, &pComp))
    {
        ITfSource* pSource = nullptr;
        if (SUCCEEDED(pComp->QueryInterface(IID_ITfSource, reinterpret_cast<void**>(&pSource))) && pSource)
        {
            pSource->UnadviseSink(cookie);
            pSource->Release();
        }
        pComp->Release();
    }
    cookie = TF_INVALID_COOKIE;
}

BOOL CTextService::_ReadCompartmentI4(REFGUID guid, LONG& outVal)
{
    ITfCompartment* pComp = nullptr;
    if (!_GetCompartment(guid, &pComp))
        return FALSE;
    VARIANT var;
    VariantInit(&var);
    HRESULT hr = pComp->GetValue(&var);
    pComp->Release();
    if (FAILED(hr) || var.vt != VT_I4)
        return FALSE;
    outVal = var.lVal;
    return TRUE;
}

BOOL CTextService::_WriteCompartmentI4(REFGUID guid, LONG value, BOOL* pGuardFlag)
{
    ITfCompartment* pComp = nullptr;
    if (!_GetCompartment(guid, &pComp))
        return FALSE;

    VARIANT cur;
    VariantInit(&cur);
    if (SUCCEEDED(pComp->GetValue(&cur)) && cur.vt == VT_I4 && cur.lVal == value)
    {
        pComp->Release();
        return TRUE;
    }

    if (pGuardFlag) *pGuardFlag = TRUE;
    VARIANT var;
    var.vt = VT_I4;
    var.lVal = value;
    HRESULT hr = pComp->SetValue(_tfClientId, &var);
    pComp->Release();
    if (pGuardFlag) *pGuardFlag = FALSE;
    return SUCCEEDED(hr);
}

BOOL CTextService::_SetOpenCloseCompartment(BOOL bOpen)
{
    return _WriteCompartmentI4(GUID_COMPARTMENT_KEYBOARD_OPENCLOSE, bOpen ? TRUE : FALSE, &_bInCompartmentChange);
}

BOOL CTextService::_SetConversionMode(BOOL bChinese)
{
    LONG prev = 0;
    _ReadCompartmentI4(GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION, prev);
    const LONG next = bChinese ? (prev | IME_CMODE_NATIVE) : (prev & ~IME_CMODE_NATIVE);
    return _WriteCompartmentI4(GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION, next, &_bInConversionChange);
}

STDAPI CTextService::OnChange(REFGUID rguid)
{
    if (_pThreadMgr == nullptr)
        return S_OK;

    if (IsEqualGUID(rguid, GUID_COMPARTMENT_KEYBOARD_DISABLED))
    {
        LONG val = 0;
        if (!_ReadCompartmentI4(GUID_COMPARTMENT_KEYBOARD_DISABLED, val))
            return S_OK;
        const BOOL bDisabled = (val != 0);
        if (_bKeyboardDisabled == bDisabled)
            return S_OK;
        _bKeyboardDisabled = bDisabled;
        if (bDisabled)
            EndComposition();
        if (_pLangBarItemButton != nullptr)
            _pLangBarItemButton->UpdateKeyboardDisabled(bDisabled);
        if (_pIPCClient != nullptr && _pIPCClient->IsConnected())
        {
            UINT64 curMask = 0;
            ITfDocumentMgr* pDocMgr = nullptr;
            if (SUCCEEDED(_pThreadMgr->GetFocus(&pDocMgr)) && pDocMgr != nullptr)
            {
                curMask = _QueryInputScopeMask(pDocMgr);
                pDocMgr->Release();
            }
            _focusInputScopeMask = curMask;
            _pIPCClient->SendInputStateReport(GetCurrentProcessId(), bDisabled != FALSE,
                                              ComputeInputReason(bDisabled != FALSE, curMask, false), curMask);
        }
        return S_OK;
    }

    if (IsEqualGUID(rguid, GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION))
    {
        if (_bInConversionChange || !_hasThreadFocus || (GetTickCount64() - _lastActivateTick < kActivateSettleMs))
            return S_OK;
        LONG val = 0;
        if (!_ReadCompartmentI4(GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION, val))
            return S_OK;
        return _ApplyModeSwitch((static_cast<DWORD>(val) & IME_CMODE_NATIVE) != 0, FALSE,
                                ModeSwitchSource::CompartmentConversion);
    }

    if (IsEqualGUID(rguid, GUID_COMPARTMENT_KEYBOARD_OPENCLOSE))
    {
        if (_bInCompartmentChange || !_hasThreadFocus || (GetTickCount64() - _lastActivateTick < kActivateSettleMs))
            return S_OK;
        LONG val = 0;
        if (!_ReadCompartmentI4(GUID_COMPARTMENT_KEYBOARD_OPENCLOSE, val))
            return S_OK;
        // Suppress OS OPENCLOSE ripple triggered shortly after CapsLock activity unless Ctrl is held.
        if (GetTickCount64() - _lastCapsKeyTick < 1500 && !CtrlHeldNow())
        {
            _SetOpenCloseCompartment(_bChineseMode);
            return S_OK;
        }
        return _ApplyModeSwitch(val != 0, TRUE, ModeSwitchSource::CompartmentOpenClose);
    }

    return S_OK;
}

HRESULT CTextService::_ApplyModeSwitch(BOOL requestedMode, BOOL openCloseAlreadySet, ModeSwitchSource source)
{
    if (requestedMode == _bChineseMode)
        return S_OK;

    const bool ctrlHeld = CtrlHeldNow();
    EndComposition();
    ResetComposingState();
    NotifyCandidatesVisibilityChanged(FALSE);

    BOOL newChineseMode = requestedMode;
    if (_pIPCClient != nullptr && _pIPCClient->IsConnected())
    {
        ServiceResponse response;
        if (_pIPCClient->SendSystemModeSwitch(newChineseMode != FALSE, source, ctrlHeld, response))
        {
            if (response.type == ResponseType::CommitText && !response.text.empty())
                CommitText(response.text);
            if (response.type == ResponseType::StatusUpdate || response.type == ResponseType::CommitText)
                newChineseMode = response.IsChineseMode() ? TRUE : FALSE;
        }
    }

    _bChineseMode = newChineseMode;
    if (_pLangBarItemButton != nullptr)
        _pLangBarItemButton->UpdateLangBarButton(_bChineseMode);
    if (!openCloseAlreadySet || newChineseMode != requestedMode)
        _SetOpenCloseCompartment(_bChineseMode);
    _SetConversionMode(_bChineseMode);
    return S_OK;
}

BOOL CTextService::ToggleModeFromKey()
{
    return SUCCEEDED(_ApplyModeSwitch(!_bChineseMode, FALSE, ModeSwitchSource::CtrlSpaceKey));
}

void CTextService::SetInputMode(BOOL bChineseMode)
{
    _bChineseMode = bChineseMode;
    _SetOpenCloseCompartment(_bChineseMode);
    _SetConversionMode(_bChineseMode);
    if (_pLangBarItemButton != nullptr)
        _pLangBarItemButton->UpdateLangBarButton(_bChineseMode);
}

void CTextService::UpdateCapsLockState(BOOL bCapsLock)
{
    if (_pLangBarItemButton != nullptr)
        _pLangBarItemButton->UpdateCapsLockState(bCapsLock);
}

void CTextService::UpdateFullStatus(BOOL bChineseMode, BOOL bFullWidth, BOOL bChinesePunct,
                                    BOOL bToolbarVisible, BOOL bCapsLock, const wchar_t* iconLabel)
{
    _bChineseMode = bChineseMode;
    _bFullWidth = bFullWidth;
    _bChinesePunct = bChinesePunct;
    _SetOpenCloseCompartment(_bChineseMode);
    _SetConversionMode(_bChineseMode);
    if (_pLangBarItemButton != nullptr)
        _pLangBarItemButton->UpdateFullStatus(bChineseMode, bFullWidth, bChinesePunct, bToolbarVisible, bCapsLock, iconLabel);
}

void CTextService::SetLangBarTooltip(const std::wstring& text)
{
    bool changed = false;
    {
        std::lock_guard<std::mutex> lk(_langBarTooltipMutex);
        if (_langBarTooltip != text)
        {
            _langBarTooltip = text;
            changed = true;
        }
    }
    if (changed && _pLangBarItemButton != nullptr)
        _pLangBarItemButton->PostRefreshTooltip();
}

void CTextService::SendShowContextMenu(int screenX, int screenY)
{
    CIPCClient* pClient = _pIPCClient;
    CIPCClient* pTemp = nullptr;
    if (pClient == nullptr)
    {
        pTemp = new CIPCClient();
        if (!pTemp->Connect()) { delete pTemp; return; }
        pClient = pTemp;
    }
    else if (!pClient->IsConnected() && !pClient->Connect())
    {
        return;
    }

    int32_t payload[2] = { static_cast<int32_t>(screenX), static_cast<int32_t>(screenY) };
    pClient->SendAsync(CMD_SHOW_CONTEXT_MENU, payload, sizeof(payload));

    if (pTemp != nullptr)
    {
        pTemp->Disconnect();
        delete pTemp;
    }
}

// ============================================================================
// State sync, focus recovery & HostWindow band management
// ============================================================================

void CTextService::_SyncStateFromResponse(const ServiceResponse& response)
{
    if (response.type != ResponseType::StatusUpdate)
        return;

    _bChineseMode = response.IsChineseMode();
    _bFullWidth = response.IsFullWidth();
    _bChinesePunct = response.IsChinesePunct();
    _SetOpenCloseCompartment(_bChineseMode);
    _SetConversionMode(_bChineseMode);

    if (_pLangBarItemButton != nullptr)
    {
        BOOL bCapsLock = (GetKeyState(VK_CAPITAL) & 0x0001) != 0;
        _pLangBarItemButton->UpdateFullStatus(
            response.IsChineseMode(), response.IsFullWidth(), response.IsChinesePunct(),
            response.IsToolbarVisible(), bCapsLock,
            response.iconLabel.empty() ? nullptr : response.iconLabel.c_str());
    }
    if (response.HasHotkeys() && _pHotkeyManager != nullptr)
        _pHotkeyManager->UpdateHotkeys(response.keyUpHotkeys);
}

BOOL CTextService::_DoFullStateSync(BOOL fromServiceReady)
{
    if (_pIPCClient == nullptr)
        return FALSE;

    _pIPCClient->SetPipeBusyExempt(fromServiceReady);
    if (!_pIPCClient->IsConnected() && !_pIPCClient->Connect())
    {
        _pIPCClient->SetPipeBusyExempt(FALSE);
        return FALSE;
    }

    BOOL sent = _pIPCClient->SendIMEActivated();
    if (!sent)
        sent = _pIPCClient->Connect() && _pIPCClient->SendIMEActivated();
    _pIPCClient->SetPipeBusyExempt(FALSE);
    _pIPCClient->ClearNeedsSyncFlag();

    TryRecoverFocusState();
    return sent;
}

void CTextService::CancelServiceReadyRetry()
{
    if (_pLangBarItemButton != nullptr)
        _pLangBarItemButton->CancelServiceReadyRetry();
}

void CTextService::ApplyActivationStatusResponse(const ServiceResponse& response)
{
    _SyncStateFromResponse(response);
    _EnsureHostRenderSetup(response, TRUE);
}

void CTextService::TryRecoverFocusState()
{
    if (!_needsFocusRecovery || _pIPCClient == nullptr || !_pIPCClient->IsConnected())
        return;
    const BOOL ok = _ResendFocusGained(L"recovery");
    _needsFocusRecovery = FALSE;
    if (ok)
    {
        _pIPCClient->ClearNeedsSyncFlag();
        SendCaretPositionUpdate();
    }
}

BOOL CTextService::RetryFocusRecovery()
{
    using wind::svcready::FocusAction;
    if (_pIPCClient == nullptr)
        return TRUE;

    const FocusAction action = wind::svcready::DecideFocusRecovery(
        _needsFocusRecovery != FALSE, _hasFocus != FALSE, _hasThreadFocus != FALSE,
        _pIPCClient->IsConnected() != FALSE, _pIPCClient->StateEstablished() != FALSE);
    if (action == FocusAction::StopNoFocus || action == FocusAction::StopBackground)
    {
        _needsFocusRecovery = FALSE;
        return TRUE;
    }
    if (action != FocusAction::Resend)
        return TRUE;

    if ((!_pIPCClient->IsConnected() && !_pIPCClient->Connect()) || !_ResendFocusGained(L"retry"))
        return FALSE;
    _needsFocusRecovery = FALSE;
    _pIPCClient->ClearNeedsSyncFlag();
    CancelServiceReadyRetry();
    SendCaretPositionUpdate();
    return TRUE;
}

BOOL CTextService::_ResendFocusGained(const wchar_t* why)
{
    (void)why;
    LONG caretX = _lastFocusCaretX, caretY = _lastFocusCaretY;
    LONG caretHeight = _lastFocusCaretHeight > 0 ? _lastFocusCaretHeight : DEFAULT_CARET_HEIGHT;
    int caretSource = _lastFocusCaretSource;

    if (GetCaretPosition(&caretX, &caretY, &caretHeight, &caretSource))
    {
        _lastFocusCaretX = caretX;
        _lastFocusCaretY = caretY;
        _lastFocusCaretHeight = caretHeight > 0 ? caretHeight : DEFAULT_CARET_HEIGHT;
        _lastFocusCaretSource = caretSource;
    }
    else if (_hasLastKnownCaretPos)
    {
        caretX = _lastKnownCaretX;
        caretY = _lastKnownCaretY;
        caretHeight = _lastKnownCaretHeight;
        caretSource = CARET_SRC_LAST_KNOWN;
    }

    UINT64 mask = 0;
    bool ctxDisabled = false;
    std::wstring rootClass;
    ITfDocumentMgr* pDocMgr = nullptr;
    if (_pThreadMgr != nullptr && SUCCEEDED(_pThreadMgr->GetFocus(&pDocMgr)) && pDocMgr != nullptr)
    {
        mask = _QueryInputScopeMask(pDocMgr);
        ctxDisabled = _IsFocusKeyboardDisabled(pDocMgr);
        rootClass = _QueryFocusRootWindowClass(pDocMgr);
        pDocMgr->Release();
    }
    const UINT64 rawMask = mask;
    if (ctxDisabled)
        mask |= kScopeBitPassword;

    return _pIPCClient->SendFocusGained(
        static_cast<int>(caretX), static_cast<int>(caretY), static_cast<int>(caretHeight), mask,
        _bKeyboardDisabled != FALSE, ComputeInputReason(_bKeyboardDisabled != FALSE, rawMask, ctxDisabled),
        caretSource, rootClass.c_str());
}

void CTextService::_DestroyHostWindow()
{
    for (int k = HOST_WINDOW_KIND_COUNT - 1; k >= 0; --k)
    {
        if (_pHostWindow[k] != nullptr)
        {
            _pHostWindow[k]->Uninitialize();
            delete _pHostWindow[k];
            _pHostWindow[k] = nullptr;
        }
    }
}

void CTextService::_EnsureHostRenderSetup(const ServiceResponse& response, BOOL forceRefresh)
{
    if (_pIPCClient == nullptr || !_pIPCClient->IsConnected())
        return;

    const BOOL hadHost = (_pHostWindow[HOST_WINDOW_CANDIDATE] != nullptr);
    const BOOL avail = response.IsHostRenderAvailable();
    if (!avail && !(forceRefresh && hadHost))
    {
        if (forceRefresh && hadHost)
            _DestroyHostWindow();
        return;
    }
    if (hadHost)
        _DestroyHostWindow();
    _CreateHostWindows(nullptr);
}

BOOL CTextService::_HostBandNeedsRebuild()
{
    CHostWindow* candidate = _pHostWindow[HOST_WINDOW_CANDIDATE];
    if (candidate == nullptr)
        return FALSE;
    return wind::hostband::NeedsRebuild(
               candidate->GetForegroundHostBand(), candidate->GetRequestedBand(),
               candidate->HasOwner() != FALSE, IsWindow(candidate->GetHwnd()) != FALSE)
               ? TRUE
               : FALSE;
}

void CTextService::RecheckHostBand(const wchar_t*)
{
    if (!_HostBandNeedsRebuild() || _pIPCClient == nullptr || !_pIPCClient->IsConnected())
        return;
    CHostWindow* candidate = _pHostWindow[HOST_WINDOW_CANDIDATE];
    wind::hostband::Placement prev = {};
    prev.probedBand = candidate->GetProbedHostBand();
    prev.requestedBand = candidate->GetRequestedBand();
    prev.actualBand = candidate->GetCurrentBand();
    prev.hasOwner = candidate->HasOwner() != FALSE;
    _DestroyHostWindow();
    _CreateHostWindows(&prev);
}

void CTextService::_CreateHostWindows(const wind::hostband::Placement* prev)
{
    ServiceResponse hrResponse;
    if (_pIPCClient->SendHostRenderRequest(hrResponse) &&
        hrResponse.type == ResponseType::HostRenderSetup &&
        !hrResponse.hostRenderSetups.empty())
    {
        for (uint32_t kind = 0; kind < HOST_WINDOW_KIND_COUNT; ++kind)
        {
            const HostRenderSetupInfo* found = nullptr;
            for (const auto& entry : hrResponse.hostRenderSetups)
            {
                if (entry.windowKind == kind) { found = &entry; break; }
            }
            if (!found || found->shmName.empty() || found->eventName.empty() || _pHostWindow[kind] != nullptr)
                continue;

            HWND owner = NULL;
            if (kind != HOST_WINDOW_CANDIDATE)
            {
                CHostWindow* ownerWin = _pHostWindow[wind::hostmenu::OwnerKindOf(kind)];
                if (ownerWin != nullptr)
                    owner = ownerWin->GetHwnd();
            }

            CHostWindow* win = new CHostWindow();
            if (!win->Initialize(found->shmName.c_str(), found->eventName.c_str(), found->maxBufferSize,
                                 hrResponse.hostRenderInstanceId, _pIPCClient, static_cast<HostWindowKind>(kind), owner))
            {
                delete win;
                continue;
            }
            _pHostWindow[kind] = win;
        }

        if (_pHostWindow[HOST_WINDOW_CANDIDATE] != nullptr)
        {
            _ReportHostRenderPlaced(prev);
            return;
        }
    }

    uint32_t reason = HOST_RENDER_FAIL_WINDOW_CREATE;
    _pIPCClient->SendAsync(CMD_HOST_RENDER_FAILED, &reason, sizeof(reason));
}

void CTextService::_ReportHostRenderPlaced(const wind::hostband::Placement* prev)
{
    CHostWindow* candidate = _pHostWindow[HOST_WINDOW_CANDIDATE];
    if (candidate == nullptr || _pIPCClient == nullptr)
        return;
    wind::hostband::Placement now = {};
    now.probedBand = candidate->GetProbedHostBand();
    now.requestedBand = candidate->GetRequestedBand();
    now.actualBand = candidate->GetCurrentBand();
    now.hasOwner = candidate->HasOwner() != FALSE;
    now.hasPassWindow = false;
    std::vector<uint8_t> payload = wind::hostband::EncodeExt(
        wind::hostband::kPlacedKind, wind::hostband::PlacedBody(GetCurrentProcessId(), now, prev));
    _pIPCClient->SendAsync(CMD_EXT, payload.data(), static_cast<uint32_t>(payload.size()));
}

// ============================================================================
// Context, InputScope & window helpers
// ============================================================================

BOOL CTextService::RefreshTextInputContext()
{
    if (!_hasTextInputContext && _pThreadMgr != nullptr)
    {
        ITfDocumentMgr* pDocMgr = nullptr;
        if (SUCCEEDED(_pThreadMgr->GetFocus(&pDocMgr)) && pDocMgr != nullptr)
        {
            _hasTextInputContext = _DocMgrHasEditableContext(pDocMgr);
            pDocMgr->Release();
        }
    }
    return _hasTextInputContext;
}

BOOL CTextService::_DocMgrHasEditableContext(ITfDocumentMgr* pDocMgr, DWORD* pDynFlagsOut, DWORD* pStatFlagsOut)
{
    if (pDynFlagsOut)  *pDynFlagsOut = 0;
    if (pStatFlagsOut) *pStatFlagsOut = 0;
    if (pDocMgr == nullptr)
        return FALSE;

    ITfContext* pCtx = nullptr;
    if (FAILED(pDocMgr->GetTop(&pCtx)) || pCtx == nullptr)
        return FALSE;

    TF_STATUS status = {};
    HRESULT hrStatus = pCtx->GetStatus(&status);
    pCtx->Release();

    if (SUCCEEDED(hrStatus))
    {
        if (pDynFlagsOut)  *pDynFlagsOut = status.dwDynamicFlags;
        if (pStatFlagsOut) *pStatFlagsOut = status.dwStaticFlags;
    }
    return wind::editable::ContextIsEditable(static_cast<std::uint32_t>(hrStatus), status.dwDynamicFlags) ? TRUE : FALSE;
}

UINT64 CTextService::_QueryInputScopeMask(ITfDocumentMgr* pDocMgr)
{
    if (pDocMgr == nullptr)
        return 0;
    ITfContext* pCtx = nullptr;
    if (FAILED(pDocMgr->GetTop(&pCtx)) || pCtx == nullptr)
        return 0;

    UINT64 mask = 0;
    ComPtr<ITfContext> ctx(pCtx);
    ITfEditSession* pES = MakeEditSession([ctx, &mask](TfEditCookie ec) -> HRESULT {
        mask = ReadInputScopeMask(ctx.Get(), ec);
        return S_OK;
    });
    HRESULT hrSession = S_OK;
    pCtx->RequestEditSession(_tfClientId, pES, TF_ES_SYNC | TF_ES_READ, &hrSession);
    pES->Release();
    pCtx->Release();
    return mask;
}

BOOL CTextService::_RequestInputScopeMaskAsync(ITfDocumentMgr* pDocMgr, ULONGLONG focusSessionId)
{
    if (pDocMgr == nullptr)
        return FALSE;
    ITfContext* pCtx = nullptr;
    if (FAILED(pDocMgr->GetTop(&pCtx)) || pCtx == nullptr)
        return FALSE;

    ComPtr<ITfContext> ctx(pCtx);
    ComPtr<CTextService> self(this);
    ITfEditSession* pES = MakeEditSession([ctx, self, focusSessionId](TfEditCookie ec) -> HRESULT {
        self->_OnInputScopeMaskReady(focusSessionId, ReadInputScopeMask(ctx.Get(), ec));
        return S_OK;
    });
    HRESULT hrSession = S_OK;
    HRESULT hr = pCtx->RequestEditSession(_tfClientId, pES, TF_ES_READ | TF_ES_ASYNCDONTCARE, &hrSession);
    pES->Release();
    pCtx->Release();
    return SUCCEEDED(hr) && SUCCEEDED(hrSession);
}

void CTextService::_OnInputScopeMaskReady(ULONGLONG sessionTag, UINT64 mask)
{
    const wind::focusscope::Decision d =
        wind::focusscope::Decide(sessionTag, _focusSessionId, mask, _focusIsPassword, kScopeBitPassword);
    if (!d.accept)
        return;
    _focusRawScopeMask = mask;
    _focusInputScopeMask = d.finalMask;
    if (!_deferInputScopeReport && _pIPCClient != nullptr && _pIPCClient->IsConnected())
    {
        _pIPCClient->SendInputStateReport(
            GetCurrentProcessId(), _bKeyboardDisabled != FALSE,
            ComputeInputReason(_bKeyboardDisabled != FALSE, mask, _focusIsPassword), d.finalMask);
    }
}

bool CTextService::_IsFocusKeyboardDisabled(ITfDocumentMgr* pDocMgr)
{
    if (pDocMgr == nullptr)
        return false;
    ITfContext* pCtx = nullptr;
    if (FAILED(pDocMgr->GetTop(&pCtx)) || pCtx == nullptr)
        return false;

    bool disabled = false;
    ITfCompartmentMgr* pCompMgr = nullptr;
    if (SUCCEEDED(pCtx->QueryInterface(IID_ITfCompartmentMgr, reinterpret_cast<void**>(&pCompMgr))) && pCompMgr)
    {
        ITfCompartment* pComp = nullptr;
        if (SUCCEEDED(pCompMgr->GetCompartment(kGuidCompartmentKeyboardDisabled, &pComp)) && pComp)
        {
            VARIANT var;
            VariantInit(&var);
            if (SUCCEEDED(pComp->GetValue(&var)) && var.vt == VT_I4)
                disabled = (var.lVal != 0);
            VariantClear(&var);
            pComp->Release();
        }
        pCompMgr->Release();
    }
    pCtx->Release();
    return disabled;
}

void CTextService::_ReportFocusInputStateOnActivate()
{
    if (_pThreadMgr == nullptr || _pIPCClient == nullptr || !_pIPCClient->IsConnected())
        return;
    ITfDocumentMgr* pDocMgr = nullptr;
    if (FAILED(_pThreadMgr->GetFocus(&pDocMgr)) || pDocMgr == nullptr)
        return;

    UINT64 mask = 0;
    bool ctxDisabled = false;
    if (_DocMgrHasEditableContext(pDocMgr))
    {
        mask = _QueryInputScopeMask(pDocMgr);
        ctxDisabled = _IsFocusKeyboardDisabled(pDocMgr);
    }
    pDocMgr->Release();

    const UINT64 rawMask = mask;
    _focusIsPassword = ctxDisabled;
    if (ctxDisabled)
        mask |= kScopeBitPassword;
    _focusInputScopeMask = mask;
    _pIPCClient->SendInputStateReport(
        GetCurrentProcessId(), _bKeyboardDisabled != FALSE,
        ComputeInputReason(_bKeyboardDisabled != FALSE, rawMask, ctxDisabled), mask);
}

BOOL CTextService::IsPasswordSuppressActive() const
{
    return !_bKeyboardDisabled && (_focusInputScopeMask & kPasswordScopeBits) != 0;
}

HWND CTextService::_ResolveFocusWindow(ITfDocumentMgr* pDocMgr)
{
    HWND hwndFocus = nullptr;
    ITfContext* pContext = nullptr;
    if (pDocMgr != nullptr && SUCCEEDED(pDocMgr->GetTop(&pContext)) && pContext != nullptr)
    {
        ITfContextView* pView = nullptr;
        if (SUCCEEDED(pContext->GetActiveView(&pView)) && pView != nullptr)
        {
            HWND h = nullptr;
            if (SUCCEEDED(pView->GetWnd(&h)) && h != nullptr)
                hwndFocus = h;
            pView->Release();
        }
        pContext->Release();
    }
    if (hwndFocus == nullptr)
    {
        GUITHREADINFO gti = { sizeof(GUITHREADINFO) };
        if (GetGUIThreadInfo(GetCurrentThreadId(), &gti) && gti.hwndFocus != nullptr)
            hwndFocus = gti.hwndFocus;
    }
    return hwndFocus;
}

std::wstring CTextService::_QueryFocusRootWindowClass(ITfDocumentMgr* pDocMgr)
{
    HWND hwndFocus = _ResolveFocusWindow(pDocMgr);
    if (hwndFocus == nullptr)
        return L"";
    HWND hwndRoot = GetAncestor(hwndFocus, GA_ROOT);
    return QueryWindowClass(hwndRoot ? hwndRoot : hwndFocus);
}

// ============================================================================
// Text insertion, composition, commit & recovery (unified via CLambdaEditSession)
// ============================================================================

BOOL CTextService::InjectUnicodeText(const std::wstring& text)
{
    if (text.empty())
        return TRUE;
    std::vector<INPUT> inputs;
    inputs.reserve(text.length() * 2);
    for (wchar_t ch : text)
    {
        if (_pKeyEventSink != nullptr)
            _pKeyEventSink->MarkSyntheticKey(VK_PACKET);
        INPUT down = {};
        down.type = INPUT_KEYBOARD;
        down.ki.wScan = ch;
        down.ki.dwFlags = KEYEVENTF_UNICODE;
        inputs.push_back(down);
        INPUT up = down;
        up.ki.dwFlags = KEYEVENTF_UNICODE | KEYEVENTF_KEYUP;
        inputs.push_back(up);
    }
    return SendInput(static_cast<UINT>(inputs.size()), inputs.data(), sizeof(INPUT)) == inputs.size() ? TRUE : FALSE;
}

BOOL CTextService::InsertText(const std::wstring& text)
{
    if (text.empty())
        return TRUE;

    if (_pThreadMgr != nullptr)
    {
        ITfDocumentMgr* pDocMgr = nullptr;
        if (SUCCEEDED(_pThreadMgr->GetFocus(&pDocMgr)) && pDocMgr != nullptr)
        {
            ITfContext* pContext = nullptr;
            HRESULT hr = pDocMgr->GetTop(&pContext);
            pDocMgr->Release();
            if (SUCCEEDED(hr) && pContext != nullptr)
            {
                auto success = std::make_shared<BOOL>(FALSE);
                ComPtr<CTextService> self(this);
                ComPtr<ITfContext> ctx(pContext);
                ITfEditSession* pES = MakeEditSession([self, ctx, text, success](TfEditCookie ec) -> HRESULT {
                    self->_DropRecoverLeftover(ec, ctx.Get());
                    HRESULT ihr = InsertTextAtSelectionInSession(ctx.Get(), ec, text);
                    if (SUCCEEDED(ihr))
                        *success = TRUE;
                    return ihr;
                });
                HRESULT hrSession = S_OK;
                hr = pContext->RequestEditSession(_tfClientId, pES, TF_ES_SYNC | TF_ES_READWRITE, &hrSession);
                pES->Release();
                pContext->Release();
                if (SUCCEEDED(hr) && SUCCEEDED(hrSession) && *success)
                    return TRUE;
            }
        }
    }

    InjectUnicodeText(text);
    return TRUE;
}

BOOL CTextService::UpdateComposition(const std::wstring& text, int caretPos)
{
    const std::wstring full = _pendingCommitPrefix + text;
    const int fullCaret = (caretPos >= 0) ? static_cast<int>(_pendingCommitPrefix.length() + caretPos) : caretPos;

    if (full == _lastCompositionText && fullCaret == _lastCaretPos && _pComposition != nullptr)
        return TRUE;

    ITfDocumentMgr* pDocMgr = nullptr;
    if (_pThreadMgr == nullptr || FAILED(_pThreadMgr->GetFocus(&pDocMgr)) || pDocMgr == nullptr)
        return FALSE;

    ITfContext* pContext = nullptr;
    HRESULT hr = pDocMgr->GetTop(&pContext);
    pDocMgr->Release();
    if (FAILED(hr) || pContext == nullptr)
        return FALSE;

    ComPtr<CTextService> self(this);
    ComPtr<ITfContext> ctx(pContext);
    ITfEditSession* pES = MakeEditSession([self, ctx, full, fullCaret](TfEditCookie ec) -> HRESULT {
        if (self->_pComposition == nullptr)
        {
            self->_DropRecoverLeftover(ec, ctx.Get());
            TF_SELECTION sel = {};
            ULONG fetched = 0;
            if (FAILED(ctx->GetSelection(ec, TF_DEFAULT_SELECTION, 1, &sel, &fetched)) || fetched != 1)
                return E_FAIL;

            ITfContextComposition* pCtxComp = nullptr;
            if (FAILED(ctx->QueryInterface(IID_ITfContextComposition, reinterpret_cast<void**>(&pCtxComp))))
            {
                sel.range->Release();
                return E_FAIL;
            }
            HRESULT shr = pCtxComp->StartComposition(ec, sel.range, static_cast<ITfCompositionSink*>(self.Get()),
                                                     &self->_pComposition);
            pCtxComp->Release();
            sel.range->Release();
            if (FAILED(shr) || self->_pComposition == nullptr)
                return E_FAIL;

            wind::caret::PostImmOpenCandidateIfHost(L"start");
            self->_compositionJustStarted = TRUE;
            self->_firstShowProbeSeq = 0;
            self->_caretDefaultPosLatched = FALSE;
        }

        ITfRange* pRange = nullptr;
        if (FAILED(self->_pComposition->GetRange(&pRange)) || pRange == nullptr)
            return E_FAIL;

        const BOOL isPlaceholder = full.empty();
        const wchar_t* ptr = isPlaceholder ? wind::placeholder::kSpacePlaceholder : full.c_str();
        const LONG len = isPlaceholder ? 1 : static_cast<LONG>(full.length());
        HRESULT whr = pRange->SetText(ec, TF_ST_CORRECTION, ptr, len);
        if (SUCCEEDED(whr))
        {
            self->_lastCompositionWriteTick = GetTickCount64();
            if (!isPlaceholder && !wind::placeholder::IsPlaceholderText(full))
                self->_SetDisplayAttributeInEditSession(ctx.Get(), ec, pRange);

            ITfRange* pSelRange = nullptr;
            if (SUCCEEDED(self->_pComposition->GetRange(&pSelRange)) && pSelRange != nullptr)
            {
                if (isPlaceholder && len > 0)
                {
                    pSelRange->Collapse(ec, TF_ANCHOR_START);
                }
                else if (fullCaret >= 0 && fullCaret < static_cast<int>(full.length()))
                {
                    LONG shifted = 0;
                    pSelRange->Collapse(ec, TF_ANCHOR_START);
                    pSelRange->ShiftEnd(ec, static_cast<LONG>(fullCaret), &shifted, nullptr);
                    pSelRange->ShiftStart(ec, static_cast<LONG>(fullCaret), &shifted, nullptr);
                }
                else
                {
                    pSelRange->Collapse(ec, TF_ANCHOR_END);
                }
                TF_SELECTION sel = {};
                sel.range = pSelRange;
                sel.style.ase = TF_AE_NONE;
                sel.style.fInterimChar = FALSE;
                ctx->SetSelection(ec, 1, &sel);
                pSelRange->Release();
            }
        }
        pRange->Release();

        if (SUCCEEDED(whr) && !self->_compositionJustStarted)
            self->_CacheCaretPositionInEditSession(ctx.Get(), ec);
        return whr;
    });

    HRESULT hrSession = S_OK;
    hr = pContext->RequestEditSession(_tfClientId, pES, TF_ES_ASYNCDONTCARE | TF_ES_READWRITE, &hrSession);
    pES->Release();
    pContext->Release();

    if (SUCCEEDED(hr))
    {
        _lastCompositionText = full;
        _lastCaretPos = fullCaret;
    }
    return SUCCEEDED(hr);
}

void CTextService::_CacheCaretPositionInEditSession(ITfContext* pContext, TfEditCookie ec)
{
    ITfContextView* pView = nullptr;
    if (FAILED(pContext->GetActiveView(&pView)) || pView == nullptr)
        return;

    TF_SELECTION sel[1] = {};
    ULONG fetched = 0;
    if (SUCCEEDED(pContext->GetSelection(ec, TF_DEFAULT_SELECTION, 1, sel, &fetched)) && fetched > 0 && sel[0].range)
    {
        RECT rc = {};
        BOOL clipped = FALSE;
        if (SUCCEEDED(pView->GetTextExt(ec, sel[0].range, &rc, &clipped)) &&
            (rc.bottom - rc.top) > 0 &&
            !IsScreenPointOutsideAllMonitors(rc.left, rc.top) &&
            !CCaretEditSession::IsOutsideViewExt(pView, rc))
        {
            _cachedCaretRect = rc;
            _hasCachedCaretPos = TRUE;
        }
        sel[0].range->Release();
    }

    if (_pComposition != nullptr)
    {
        ITfRange* pCompRange = nullptr;
        if (SUCCEEDED(_pComposition->GetRange(&pCompRange)) && pCompRange != nullptr)
        {
            ITfRange* pStart = nullptr;
            if (SUCCEEDED(pCompRange->Clone(&pStart)) && pStart != nullptr)
            {
                pStart->Collapse(ec, TF_ANCHOR_START);
                LONG prefixLen = static_cast<LONG>(GetPendingCommitPrefixLength());
                if (prefixLen > 0)
                {
                    LONG moved = 0;
                    pStart->ShiftEnd(ec, prefixLen, &moved, nullptr);
                    pStart->ShiftStart(ec, prefixLen, &moved, nullptr);
                }
                RECT csRc = {};
                BOOL clipped = FALSE;
                if (SUCCEEDED(pView->GetTextExt(ec, pStart, &csRc, &clipped)) && (csRc.bottom - csRc.top) > 0)
                {
                    _cachedCompStartRect = csRc;
                    _hasCachedCompStartPos = TRUE;
                }
                pStart->Release();
            }

            RECT fullRc = {};
            BOOL clipped = FALSE;
            if (SUCCEEDED(pView->GetTextExt(ec, pCompRange, &fullRc, &clipped)) && fullRc.bottom > fullRc.top)
            {
                _cachedCompRect = fullRc;
                _hasCachedCompRect = TRUE;
            }
            pCompRange->Release();
        }
    }
    pView->Release();
}

void CTextService::_SetDisplayAttributeInEditSession(ITfContext* pContext, TfEditCookie ec, ITfRange* pRange)
{
    if (_gaDisplayAttributeInput == TF_INVALID_GUIDATOM)
        return;
    ITfProperty* pProp = nullptr;
    if (FAILED(pContext->GetProperty(GUID_PROP_ATTRIBUTE, &pProp)) || pProp == nullptr)
        return;

    pProp->Clear(ec, pRange);
    LONG prefixLen = static_cast<LONG>(GetPendingCommitPrefixLength());
    ITfRange* pAttrRange = nullptr;
    if (prefixLen > 0)
    {
        if (SUCCEEDED(pRange->Clone(&pAttrRange)) && pAttrRange != nullptr)
        {
            LONG moved = 0;
            pAttrRange->ShiftStart(ec, prefixLen, &moved, nullptr);
        }
    }
    else
    {
        pAttrRange = pRange;
        pAttrRange->AddRef();
    }

    if (pAttrRange != nullptr)
    {
        VARIANT var;
        var.vt = VT_I4;
        var.lVal = _gaDisplayAttributeInput;
        pProp->SetValue(ec, pAttrRange, &var);
        pAttrRange->Release();
    }
    pProp->Release();
}

BOOL CTextService::CommitTextViaSyntheticKey(const std::wstring& text)
{
    if (_pKeyEventSink != nullptr && _pKeyEventSink->QueueAsyncCommitViaSyntheticKey(text))
        return TRUE;
    return CommitText(text, /*nonKeyContext=*/TRUE);
}

BOOL CTextService::CommitText(const std::wstring& text, BOOL nonKeyContext)
{
    const std::wstring full = _pendingCommitPrefix + text;
    _pendingCommitPrefix.clear();
    _lastCompositionText.clear();
    _lastCaretPos = -1;

    ComPtr<ITfComposition> comp = ComPtr<ITfComposition>::Adopt(_pComposition);
    _pComposition = nullptr;

    if (full.empty() && !comp)
    {
        _DisarmRecover(L"empty commit");
        return TRUE;
    }

    ITfDocumentMgr* pDocMgr = nullptr;
    if (_pThreadMgr == nullptr || FAILED(_pThreadMgr->GetFocus(&pDocMgr)) || pDocMgr == nullptr)
    {
        comp.Reset();
        _DisarmRecover(L"commit fallback");
        if (!full.empty()) InjectUnicodeText(full);
        return TRUE;
    }

    ITfContext* pContext = nullptr;
    HRESULT hr = pDocMgr->GetTop(&pContext);
    pDocMgr->Release();
    if (FAILED(hr) || pContext == nullptr)
    {
        comp.Reset();
        _DisarmRecover(L"commit fallback");
        if (!full.empty()) InjectUnicodeText(full);
        return TRUE;
    }

    // Chromium recovery: drop leftover in its own lock before committing.
    BOOL recoverDropped = FALSE;
    if (!comp && !_recoverLeftover.empty() && CCaretEditSession::IsChromiumContext(pContext))
    {
        ComPtr<CTextService> self(this);
        ComPtr<ITfContext> ctx(pContext);
        ITfEditSession* pDrop = MakeEditSession([self, ctx](TfEditCookie ec) -> HRESULT {
            self->_DropRecoverLeftover(ec, ctx.Get());
            return S_OK;
        });
        HRESULT hrDropSession = S_OK;
        recoverDropped = SUCCEEDED(pContext->RequestEditSession(
            _tfClientId, pDrop, (nonKeyContext ? TF_ES_ASYNC : TF_ES_SYNC) | TF_ES_READWRITE, &hrDropSession));
        pDrop->Release();
    }

    struct CommitState
    {
        ComPtr<ITfComposition> comp;
        BOOL recoverDropped = FALSE;
        BOOL executed = FALSE;
        BOOL success = FALSE;
    };
    auto st = std::make_shared<CommitState>();
    st->comp = std::move(comp);
    st->recoverDropped = recoverDropped;

    ComPtr<CTextService> self(this);
    ComPtr<ITfContext> ctx(pContext);
    ITfEditSession* pES = MakeEditSession([self, ctx, full, st](TfEditCookie ec) -> HRESULT {
        st->executed = TRUE;

        BOOL recoverInsert = st->recoverDropped;
        if (!st->comp && !self->_recoverLeftover.empty())
        {
            self->_DropRecoverLeftover(ec, ctx.Get());
            recoverInsert = TRUE;
        }
        if (!st->comp && recoverInsert)
        {
            const DWORD flags = CCaretEditSession::IsChromiumContext(ctx.Get()) ? TF_IAS_NO_DEFAULT_COMPOSITION : 0;
            HRESULT ihr = InsertTextAtSelectionInSession(ctx.Get(), ec, full, flags);
            if (SUCCEEDED(ihr))
                st->success = TRUE;
            return ihr;
        }

        if (st->comp)
        {
            BOOL committedViaComp = FALSE;
            ITfRange* pRange = nullptr;
            if (SUCCEEDED(st->comp->GetRange(&pRange)) && pRange != nullptr)
            {
                ITfProperty* pProp = nullptr;
                if (SUCCEEDED(ctx->GetProperty(GUID_PROP_ATTRIBUTE, &pProp)) && pProp != nullptr)
                    pProp->Clear(ec, pRange);

                pRange->SetText(ec, 0, full.c_str(), static_cast<LONG>(full.length()));

                if (pProp != nullptr)
                {
                    ITfRange* pFresh = nullptr;
                    if (SUCCEEDED(st->comp->GetRange(&pFresh)) && pFresh != nullptr)
                    {
                        pProp->Clear(ec, pFresh);
                        pFresh->Release();
                    }
                    else
                    {
                        pProp->Clear(ec, pRange);
                    }
                    pProp->Release();
                }

                pRange->Collapse(ec, TF_ANCHOR_END);
                TF_SELECTION sel = {};
                sel.range = pRange;
                sel.style.ase = TF_AE_NONE;
                sel.style.fInterimChar = FALSE;
                ctx->SetSelection(ec, 1, &sel);
                pRange->Release();
                committedViaComp = TRUE;
            }
            st->comp->EndComposition(ec);
            st->comp.Reset();
            if (committedViaComp)
            {
                st->success = TRUE;
                wind::caret::PostImmCandidateRefreshIfHost(L"commit");
                return S_OK;
            }
        }

        HRESULT ihr = InsertTextAtSelectionInSession(ctx.Get(), ec, full);
        if (SUCCEEDED(ihr))
            st->success = TRUE;
        return ihr;
    });

    BOOL done = FALSE;
    if (nonKeyContext)
    {
        HRESULT hrSession = S_OK;
        done = SUCCEEDED(pContext->RequestEditSession(_tfClientId, pES, TF_ES_ASYNCDONTCARE | TF_ES_READWRITE, &hrSession));
    }
    else
    {
        HRESULT hrSession = S_OK;
        pContext->RequestEditSession(_tfClientId, pES, TF_ES_SYNC | TF_ES_READWRITE, &hrSession);
        if (st->success)
        {
            done = TRUE;
        }
        else if (!st->executed)
        {
            HRESULT hrAsyncSession = S_OK;
            done = SUCCEEDED(pContext->RequestEditSession(_tfClientId, pES, TF_ES_ASYNCDONTCARE | TF_ES_READWRITE, &hrAsyncSession));
        }
    }

    pES->Release();
    pContext->Release();

    if (!done && !full.empty())
        InjectUnicodeText(full);
    return TRUE;
}

void CTextService::EndComposition(ITfDocumentMgr* pDocMgrHint, BOOL nonKeyContext)
{
    if (!_pendingCommitPrefix.empty() && _pComposition != nullptr)
    {
        CommitText(L"", nonKeyContext);
        return;
    }

    _lastCompositionText.clear();
    _lastCaretPos = -1;
    _pendingCommitPrefix.clear();

    if (_pComposition == nullptr)
    {
        if (!_recoverLeftover.empty())
            _RequestDropLeftover();
        return;
    }

    wind::caret::PostImmCandidateRefreshIfHost(L"end");
    ComPtr<ITfComposition> comp = ComPtr<ITfComposition>::Adopt(_pComposition);
    _pComposition = nullptr;
    _compositionJustStarted = FALSE;

    ITfDocumentMgr* pDocMgr = nullptr;
    if (pDocMgrHint != nullptr)
    {
        pDocMgr = pDocMgrHint;
        pDocMgr->AddRef();
    }
    else if (_pThreadMgr == nullptr || FAILED(_pThreadMgr->GetFocus(&pDocMgr)) || pDocMgr == nullptr)
    {
        return;
    }

    ITfContext* pContext = nullptr;
    HRESULT hr = pDocMgr->GetTop(&pContext);
    pDocMgr->Release();
    if (FAILED(hr) || pContext == nullptr)
        return;

    auto compHolder = std::make_shared<ComPtr<ITfComposition>>(std::move(comp));
    ITfEditSession* pES = MakeEditSession([compHolder](TfEditCookie ec) -> HRESULT {
        if (*compHolder)
        {
            ITfRange* pRange = nullptr;
            if (SUCCEEDED((*compHolder)->GetRange(&pRange)) && pRange != nullptr)
            {
                pRange->SetText(ec, 0, L"", 0);
                pRange->Release();
            }
            (*compHolder)->EndComposition(ec);
            (*compHolder).Reset();
        }
        return S_OK;
    });
    HRESULT hrSession = S_OK;
    pContext->RequestEditSession(_tfClientId, pES, TF_ES_ASYNCDONTCARE | TF_ES_READWRITE, &hrSession);
    pES->Release();
    pContext->Release();
}

void CTextService::ResetComposingState()
{
    if (_pKeyEventSink != nullptr)
        _pKeyEventSink->ResetComposingState();
}

BOOL CTextService::InsertTextAndStartComposition(const std::wstring& insertText, const std::wstring& newComposition)
{
    _pendingCommitPrefix += insertText;
    const int caret = wind::placeholder::IsPlaceholderText(newComposition)
                          ? 0
                          : static_cast<int>(newComposition.length());
    return UpdateComposition(newComposition, caret);
}

// ============================================================================
// Composition termination & recovery (controlled inputs)
// ============================================================================

STDAPI CTextService::OnCompositionTerminated(TfEditCookie ecWrite, ITfComposition* pComposition)
{
    _lastCompositionText.clear();
    _lastCaretPos = -1;

    if (_pComposition == nullptr || _pComposition != pComposition)
        return S_OK;

    std::wstring leftover;
    LONG leftoverAcp = 0;
    ITfContext* pLeftCtx = nullptr;
    ITfRange* pLeftClone = nullptr;
    ITfRange* pLeftRange = nullptr;
    if (SUCCEEDED(pComposition->GetRange(&pLeftRange)) && pLeftRange != nullptr)
    {
        WCHAR buf[wind::recover::kMaxLeftoverLen + 1] = {};
        ULONG got = 0;
        if (SUCCEEDED(pLeftRange->GetText(ecWrite, 0, buf, static_cast<ULONG>(wind::recover::kMaxLeftoverLen + 1), &got)))
            leftover.assign(buf, got);
        ITfRangeACP* pAcp = nullptr;
        LONG acpStart = 0, cch = 0;
        if (FAILED(pLeftRange->QueryInterface(IID_ITfRangeACP, reinterpret_cast<void**>(&pAcp))) || !pAcp ||
            FAILED(pAcp->GetExtent(&acpStart, &cch)) || cch != static_cast<LONG>(leftover.length()))
            leftover.clear();
        SafeRelease(pAcp);
        leftoverAcp = acpStart;
        (void)pLeftRange->GetContext(&pLeftCtx);
        if (FAILED(pLeftRange->Clone(&pLeftClone)))
            pLeftClone = nullptr;
        pLeftRange->Release();
    }

    const ULONGLONG since = GetTickCount64() - _lastCompositionWriteTick;
    if (pLeftCtx != nullptr && pLeftClone != nullptr &&
        wind::recover::ShouldRecover(since, false, _pendingCommitPrefix.length(), leftover.length()))
    {
        _ArmRecover(pLeftCtx, pLeftClone, leftover, leftoverAcp);
        pLeftCtx->Release();
        _hasCachedCaretPos = FALSE;
        SafeRelease(_pComposition);
        _compositionJustStarted = FALSE;
        return S_OK;
    }
    SafeRelease(pLeftCtx);
    SafeRelease(pLeftClone);

    // Unexpected termination: clear composition range to prevent code leakage.
    ITfRange* pRange = nullptr;
    if (SUCCEEDED(pComposition->GetRange(&pRange)) && pRange != nullptr)
    {
        pRange->SetText(ecWrite, 0, L"", 0);
        pRange->Release();
    }
    SafeRelease(_pComposition);
    _compositionJustStarted = FALSE;

    if (_pKeyEventSink != nullptr)
        _pKeyEventSink->OnCompositionUnexpectedlyTerminated();
    return S_OK;
}

void CTextService::_ArmRecover(ITfContext* pContext, ITfRange* pRange, const std::wstring& leftover, LONG acpStart)
{
    _ClearRecoverRecord();
    _recoverLeftover = leftover;
    _recoverAcpStart = acpStart;
    _recoverContext = pContext;
    _recoverContext->AddRef();
    _recoverRange = pRange; // adopts caller ref
    _recoverArmTick = GetTickCount64();
}

void CTextService::_ClearRecoverRecord()
{
    _recoverAfterFlip = FALSE;
    _recoverLeftover.clear();
    SafeRelease(_recoverContext);
    SafeRelease(_recoverRange);
}

void CTextService::_DisarmRecover(const wchar_t*)
{
    if (_recoverLeftover.empty())
        return;
    const std::wstring text = _recoverLeftover;
    ComPtr<ITfContext> ctx(_recoverContext);
    ComPtr<ITfRange> range(_recoverRange);
    _ClearRecoverRecord();

    if (!CCaretEditSession::IsChromiumContext(ctx.Get()))
    {
        ComPtr<CTextService> self(this);
        ITfEditSession* pES = MakeEditSession([self, range, text](TfEditCookie ec) -> HRESULT {
            self->_PurgeLeftover(ec, range.Get(), text);
            return S_OK;
        });
        HRESULT hrSession = S_OK;
        ctx->RequestEditSession(_tfClientId, pES, TF_ES_ASYNCDONTCARE | TF_ES_READWRITE, &hrSession);
        pES->Release();
    }
}

void CTextService::_PurgeLeftover(TfEditCookie ec, ITfRange* pRange, const std::wstring& text)
{
    WCHAR buf[wind::recover::kMaxLeftoverLen + 1] = {};
    ULONG got = 0;
    if (SUCCEEDED(pRange->GetText(ec, 0, buf, static_cast<ULONG>(wind::recover::kMaxLeftoverLen + 1), &got)) &&
        std::wstring(buf, got) == text)
    {
        pRange->SetText(ec, 0, L"", 0);
    }
}

void CTextService::_RequestDropLeftover()
{
    if (_recoverContext == nullptr)
        return;
    ComPtr<CTextService> self(this);
    ComPtr<ITfContext> ctx(_recoverContext);
    ITfEditSession* pES = MakeEditSession([self, ctx](TfEditCookie ec) -> HRESULT {
        self->_DropRecoverLeftover(ec, ctx.Get());
        return S_OK;
    });
    HRESULT hrSession = S_OK;
    HRESULT hr = _recoverContext->RequestEditSession(_tfClientId, pES, TF_ES_ASYNCDONTCARE | TF_ES_READWRITE, &hrSession);
    pES->Release();
    if (FAILED(hr))
        _DisarmRecover(L"edit session refused");
}

BOOL CTextService::_LeftoverBeforeCaret(TfEditCookie ec, ITfContext* pContext, ITfRange** ppLeftover)
{
    *ppLeftover = nullptr;
    if (_recoverLeftover.empty() || pContext == nullptr || pContext != _recoverContext)
        return FALSE;

    TF_SELECTION sel = {};
    ULONG fetched = 0;
    if (FAILED(pContext->GetSelection(ec, TF_DEFAULT_SELECTION, 1, &sel, &fetched)) || fetched == 0 || !sel.range)
        return FALSE;

    ITfRange* pRange = sel.range;
    const LONG len = static_cast<LONG>(_recoverLeftover.length());
    BOOL empty = FALSE;
    LONG caretAcp = -1, cch = 0, shifted = 0;
    ITfRangeACP* pAcp = nullptr;
    if (SUCCEEDED(pRange->QueryInterface(IID_ITfRangeACP, reinterpret_cast<void**>(&pAcp))) && pAcp)
    {
        if (FAILED(pAcp->GetExtent(&caretAcp, &cch)))
            caretAcp = -1;
        pAcp->Release();
    }
    WCHAR buf[wind::recover::kMaxLeftoverLen + 1] = {};
    ULONG got = 0;
    if (FAILED(pRange->IsEmpty(ec, &empty)) || !empty || caretAcp != _recoverAcpStart + len ||
        FAILED(pRange->ShiftStart(ec, -len, &shifted, nullptr)) || shifted != -len ||
        FAILED(pRange->GetText(ec, 0, buf, static_cast<ULONG>(wind::recover::kMaxLeftoverLen + 1), &got)) ||
        std::wstring(buf, got) != _recoverLeftover)
    {
        pRange->Release();
        return FALSE;
    }
    *ppLeftover = pRange;
    return TRUE;
}

void CTextService::_DropRecoverLeftover(TfEditCookie ec, ITfContext* pContext)
{
    if (_recoverLeftover.empty() || pContext == nullptr)
        return;
    if (_recoverAfterFlip)
    {
        _ClearRecoverRecord();
        return;
    }
    ITfRange* pRange = nullptr;
    if (!_LeftoverBeforeCaret(ec, pContext, &pRange))
    {
        _DisarmRecover(L"leftover not before caret");
        return;
    }
    _ClearRecoverRecord();
    if (SUCCEEDED(pRange->SetText(ec, 0, L"", 0)))
    {
        pRange->Collapse(ec, TF_ANCHOR_START);
        TF_SELECTION sel = {};
        sel.range = pRange;
        sel.style.ase = TF_AE_NONE;
        sel.style.fInterimChar = FALSE;
        pContext->SetSelection(ec, 1, &sel);
    }
    pRange->Release();
}

// ============================================================================
// Layout & edit sinks
// ============================================================================

STDAPI CTextService::OnLayoutChange(ITfContext* pContext, TfLayoutCode lCode, ITfContextView*)
{
    if (lCode != TF_LC_CHANGE || _pComposition == nullptr)
        return S_OK;

    if (_compositionJustStarted)
    {
        _hasCachedCaretPos = FALSE;
        _hasCachedCompStartPos = FALSE;
        if (_pLangBarItemButton != nullptr)
            _pLangBarItemButton->PostDelayedCaretPositionUpdate();

        if (++_firstShowProbeSeq <= 5 && _pIPCClient != nullptr && _pIPCClient->IsConnected())
        {
            RECT probeCaret{}, probeCs{};
            BOOL probeHasCs = FALSE, probeUsedCs = FALSE, probeUsedImm = FALSE;
            if (CCaretEditSession::GetCaretAndCompositionStartRect(
                    pContext, _tfClientId, _pComposition, &probeCaret, &probeCs, &probeHasCs,
                    0, &probeUsedCs, nullptr, nullptr, &probeUsedImm))
            {
                LONG px = probeCaret.left, py = probeCaret.bottom, ph = probeCaret.bottom - probeCaret.top;
                LONG csx = probeHasCs ? probeCs.left : 0, csy = probeHasCs ? probeCs.bottom : 0;
                GetDpiConverter().ConvertCaretAndRect(px, py, ph, csx, csy, nullptr);
                const int src = probeUsedImm ? CARET_SRC_IMM_CANDIDATE_FORM
                                             : probeUsedCs ? CARET_SRC_TSF_COMPOSITION : CARET_SRC_TSF_SELECTION;
                _pIPCClient->SendCaretProbe(px, py, ph, csx, csy, src);
            }
        }
        return S_OK;
    }

    SendCaretPositionUpdate();
    return S_OK;
}

STDAPI CTextService::OnEndEdit(ITfContext* pContext, TfEditCookie ecReadOnly, ITfEditRecord* pEditRecord)
{
    WCHAR prevChar = 0;
    TF_SELECTION sel[1] = {};
    ULONG fetched = 0;
    if (SUCCEEDED(pContext->GetSelection(ecReadOnly, TF_DEFAULT_SELECTION, 1, sel, &fetched)) &&
        fetched > 0 && sel[0].range != nullptr)
    {
        ITfRange* pRange = nullptr;
        if (SUCCEEDED(sel[0].range->Clone(&pRange)) && pRange != nullptr)
        {
            LONG shifted = 0;
            if (SUCCEEDED(pRange->ShiftStart(ecReadOnly, -1, &shifted, nullptr)) && shifted == -1)
            {
                WCHAR buf[2] = {};
                ULONG count = 0;
                if (SUCCEEDED(pRange->GetText(ecReadOnly, 0, buf, 1, &count)) && count > 0)
                    prevChar = buf[0];
            }
            pRange->Release();
        }
        sel[0].range->Release();
    }
    _cachedPrevChar = prevChar;

    BOOL selChanged = FALSE;
    pEditRecord->GetSelectionStatus(&selChanged);

    if (selChanged && !_recoverLeftover.empty())
    {
        ITfRange* pLeft = nullptr;
        if (_LeftoverBeforeCaret(ecReadOnly, pContext, &pLeft))
        {
            pLeft->Release();
        }
        else
        {
            _DisarmRecover(L"caret moved");
            if (_pKeyEventSink != nullptr)
                _pKeyEventSink->OnCompositionUnexpectedlyTerminated();
        }
    }

    if (selChanged && _pKeyEventSink != nullptr)
        _pKeyEventSink->NoteSelectionChangedDuringToggle();

    if (selChanged && _pComposition == nullptr && _pIPCClient != nullptr && _pIPCClient->IsConnected())
        _pIPCClient->SendSelectionChanged(static_cast<uint16_t>(prevChar));

    return S_OK;
}

// ============================================================================
// Caret positioning (TSF sync/async + console + GUI fallback + DPI normalization)
// ============================================================================

BOOL CTextService::_GetCaretPositionFromTSF(LONG* px, LONG* py, LONG* pHeight, BOOL* pUsedCompStart,
                                            RECT* pCompRect, BOOL* pHasCompRect, BOOL* pIsDefaultPos,
                                            BOOL* pUsedImmCandidateForm, BOOL* pRejectedOutsideView)
{
    if (pRejectedOutsideView) *pRejectedOutsideView = FALSE;
    if (pUsedCompStart) *pUsedCompStart = FALSE;
    if (pIsDefaultPos) *pIsDefaultPos = FALSE;
    if (pUsedImmCandidateForm) *pUsedImmCandidateForm = FALSE;
    if (_pThreadMgr == nullptr)
        return FALSE;

    ITfDocumentMgr* pDocMgr = nullptr;
    if (FAILED(_pThreadMgr->GetFocus(&pDocMgr)) || pDocMgr == nullptr)
        return FALSE;
    ITfContext* pContext = nullptr;
    HRESULT hr = pDocMgr->GetTop(&pContext);
    pDocMgr->Release();
    if (FAILED(hr) || pContext == nullptr)
        return FALSE;

    RECT rc{}, rcCompStart{};
    BOOL hasCompStart = FALSE, usedCompStart = FALSE, usedImm = FALSE;
    BOOL ok = CCaretEditSession::GetCaretAndCompositionStartRect(
        pContext, _tfClientId, _pComposition, &rc, &rcCompStart, &hasCompStart,
        static_cast<LONG>(GetPendingCommitPrefixLength()), &usedCompStart, pCompRect, pHasCompRect,
        &usedImm, pRejectedOutsideView);
    pContext->Release();

    if (pUsedCompStart) *pUsedCompStart = usedCompStart;
    if (pUsedImmCandidateForm) *pUsedImmCandidateForm = usedImm;
    if (!ok)
        return FALSE;

    *px = rc.left;
    *py = rc.bottom;
    *pHeight = rc.bottom - rc.top;

    if (*pHeight <= 0)
    {
        if (!wind::caret::LatchApplies(_caretDefaultPosLatched, _pComposition != nullptr))
            return FALSE;
        *pHeight = DEFAULT_CARET_HEIGHT;
        if (pIsDefaultPos) *pIsDefaultPos = TRUE;
    }
    else if (_caretDefaultPosLatched)
    {
        _caretDefaultPosLatched = FALSE;
    }

    if (IsScreenPointOutsideAllMonitors(rc.left, rc.top))
        return FALSE;

    s_lastCaretX = *px;
    s_lastCaretY = *py;
    s_lastCaretHeight = *pHeight;
    s_hasLastCaretPos = TRUE;
    return TRUE;
}

BOOL CTextService::GetCaretPosition(LONG* px, LONG* py, LONG* pHeight, int* pSource,
                                    RECT* pCompRect, BOOL* pHasCompRect, BOOL* pRejectedOutsideView,
                                    BOOL bAllowSyncTsfSession)
{
    if (pSource) *pSource = CARET_SRC_UNKNOWN;
    HWND hwndForeground = GetForegroundWindow();
    const BOOL isConsole = IsConsoleWindow(hwndForeground);

    BOOL usedCompStart = FALSE, isDefaultPos = FALSE, usedImm = FALSE, rejectedLocal = FALSE;
    BOOL* pRejected = pRejectedOutsideView ? pRejectedOutsideView : &rejectedLocal;
    if (bAllowSyncTsfSession &&
        _GetCaretPositionFromTSF(px, py, pHeight, &usedCompStart, pCompRect, pHasCompRect,
                                 &isDefaultPos, &usedImm, pRejected))
    {
        if (pSource)
        {
            *pSource = isDefaultPos  ? CARET_SRC_TSF_DEFAULT_POS
                       : usedImm     ? CARET_SRC_IMM_CANDIDATE_FORM
                       : usedCompStart ? CARET_SRC_TSF_COMPOSITION
                                       : CARET_SRC_TSF_SELECTION;
        }
        return TRUE;
    }
    if (*pRejected)
        return FALSE;

    if (isConsole && GetConsoleCaretPosition(hwndForeground, px, py, pHeight))
    {
        s_lastCaretX = *px; s_lastCaretY = *py; s_lastCaretHeight = *pHeight; s_hasLastCaretPos = TRUE;
        if (pSource) *pSource = CARET_SRC_CONSOLE;
        return TRUE;
    }
    if (wind::caret::IsGuiCaretUnreliable())
        return FALSE;

    GUITHREADINFO guiInfo = { sizeof(GUITHREADINFO) };
    if (GetGUIThreadInfo(0, &guiInfo) && guiInfo.hwndCaret != nullptr)
    {
        POINT pt = { guiInfo.rcCaret.left, guiInfo.rcCaret.bottom };
        ClientToScreen(guiInfo.hwndCaret, &pt);
        if (pt.x > 0 || pt.y > 0)
        {
            *px = pt.x;
            *py = pt.y;
            *pHeight = (guiInfo.rcCaret.bottom - guiInfo.rcCaret.top > 0) ? (guiInfo.rcCaret.bottom - guiInfo.rcCaret.top) : 20;
            s_lastCaretX = *px; s_lastCaretY = *py; s_lastCaretHeight = *pHeight; s_hasLastCaretPos = TRUE;
            if (pSource) *pSource = CARET_SRC_GUI_CARET;
            return TRUE;
        }
    }

    POINT pt{};
    if (GetCaretPos(&pt) && hwndForeground != nullptr)
    {
        ClientToScreen(hwndForeground, &pt);
        if (pt.x > 0 || pt.y > 0)
        {
            *px = pt.x; *py = pt.y + 20; *pHeight = 20;
            s_lastCaretX = *px; s_lastCaretY = *py; s_lastCaretHeight = 20; s_hasLastCaretPos = TRUE;
            if (pSource) *pSource = CARET_SRC_GUI_CARET;
            return TRUE;
        }
    }

    if (hwndForeground != nullptr)
    {
        RECT rc{};
        if (GetWindowRect(hwndForeground, &rc))
        {
            if (s_hasLastCaretPos && s_lastCaretX >= rc.left && s_lastCaretX <= rc.right &&
                s_lastCaretY >= rc.top && s_lastCaretY <= rc.bottom)
            {
                *px = s_lastCaretX; *py = s_lastCaretY; *pHeight = s_lastCaretHeight;
            }
            else
            {
                *px = rc.left + 100;
                *py = rc.top + (rc.bottom - rc.top) / 2;
                *pHeight = 20;
            }
            if (pSource) *pSource = CARET_SRC_LAST_KNOWN;
            return TRUE;
        }
    }

    if (s_hasLastCaretPos)
    {
        *px = s_lastCaretX; *py = s_lastCaretY; *pHeight = s_lastCaretHeight;
        return TRUE;
    }
    return FALSE;
}

void CTextService::_EmitCaretUpdate(LONG x, LONG y, LONG height, LONG compStartX, LONG compStartY, int source,
                                    const RECT* pCompRect)
{
    RECT rect = {};
    const bool hasRect = (pCompRect != nullptr) &&
                         (pCompRect->left != 0 || pCompRect->top != 0 ||
                          pCompRect->right != 0 || pCompRect->bottom != 0);
    if (hasRect)
        rect = *pCompRect;

    GetDpiConverter().ConvertCaretAndRect(x, y, height, compStartX, compStartY, hasRect ? &rect : nullptr);

    if (source == CARET_SRC_TSF_SELECTION || source == CARET_SRC_TSF_COMPOSITION || source == CARET_SRC_TSF_CACHED)
        _hostGaveTsfCaret = TRUE;
    _hasLastKnownCaretPos = TRUE;
    _lastKnownCaretX = x;
    _lastKnownCaretY = y;
    _lastKnownCaretHeight = height > 0 ? height : DEFAULT_CARET_HEIGHT;

    if (_pIPCClient != nullptr && _pIPCClient->IsConnected())
    {
        _pIPCClient->SendCaretUpdate(
            static_cast<int>(x), static_cast<int>(y), static_cast<int>(height),
            static_cast<int>(compStartX), static_cast<int>(compStartY), source,
            static_cast<int>(rect.left), static_cast<int>(rect.top),
            static_cast<int>(rect.right), static_cast<int>(rect.bottom));
    }
}

BOOL CTextService::RequestCaretPositionUpdateAsync(CaretProbeKind kind)
{
    if (_pThreadMgr == nullptr || !HasCompositionOrRecover())
        return FALSE;
    ITfDocumentMgr* pDocMgr = nullptr;
    if (FAILED(_pThreadMgr->GetFocus(&pDocMgr)) || pDocMgr == nullptr)
        return FALSE;
    ITfContext* pContext = nullptr;
    HRESULT hr = pDocMgr->GetTop(&pContext);
    pDocMgr->Release();
    if (FAILED(hr) || pContext == nullptr)
        return FALSE;

    BOOL requested = CCaretEditSession::RequestCaretRectAsync(
        pContext, _tfClientId, _pComposition, static_cast<LONG>(GetPendingCommitPrefixLength()), this, kind, 0);
    pContext->Release();
    return requested;
}

BOOL CTextService::RequestFocusCaretAsync(ITfDocumentMgr* pDocMgrFocus)
{
    if (pDocMgrFocus == nullptr || _focusCaretProbedSession == _focusSessionId)
        return FALSE;
    _focusCaretProbedSession = _focusSessionId;

    ITfContext* pContext = nullptr;
    if (FAILED(pDocMgrFocus->GetTop(&pContext)) || pContext == nullptr)
        return FALSE;

    BOOL requested = CCaretEditSession::RequestCaretRectAsync(
        pContext, _tfClientId, nullptr, 0, this, CaretProbeKind::Focus, _focusSessionId);
    pContext->Release();
    return requested;
}

void CTextService::OnAsyncCaretRectReady(const AsyncCaretResult& result)
{
    const BOOL isFocusProbe = (result.kind == CaretProbeKind::Focus);
    if (isFocusProbe)
    {
        if (result.sessionTag != _focusSessionId)
            return;
    }
    else if (!HasCompositionOrRecover())
    {
        return;
    }

    LONG height = result.caretRect.bottom - result.caretRect.top;
    BOOL isDefaultPos = FALSE;
    if (height <= 0)
    {
        const BOOL fp = wind::caret::IsHostDefaultPosition(
            result.caretRect, result.hasCompStart, result.compStartRect, result.hasCompRect, result.compRect);
        if (result.kind != CaretProbeKind::RetryDeadline || !fp)
            return;
        isDefaultPos = TRUE;
        height = DEFAULT_CARET_HEIGHT;
        _caretDefaultPosLatched = TRUE;
    }
    else if (result.kind == CaretProbeKind::Composition || result.kind == CaretProbeKind::RetryDeadline)
    {
        _caretDefaultPosLatched = FALSE;
    }

    if (IsScreenPointOutsideAllMonitors(result.caretRect.left, result.caretRect.top))
        return;

    const LONG compStartX = result.hasCompStart ? result.compStartRect.left : 0;
    const LONG compStartY = result.hasCompStart ? result.compStartRect.bottom : 0;
    const int source = isDefaultPos                  ? CARET_SRC_TSF_DEFAULT_POS
                       : result.usedImmCandidateForm ? CARET_SRC_IMM_CANDIDATE_FORM
                       : result.usedCompStartAsCaret ? CARET_SRC_TSF_COMPOSITION
                                                     : CARET_SRC_TSF_SELECTION;
    const RECT* pCompRect = result.hasCompRect ? &result.compRect : nullptr;

    if (result.kind == CaretProbeKind::FirstShowProbe)
    {
        if (_pIPCClient != nullptr && _pIPCClient->IsConnected())
            _pIPCClient->SendCaretProbe(result.caretRect.left, result.caretRect.bottom, height,
                                        compStartX, compStartY, CARET_SRC_PRE_REFLOW);
        return;
    }

    if (isFocusProbe)
    {
        _lastFocusCaretX = result.caretRect.left;
        _lastFocusCaretY = result.caretRect.bottom;
        _lastFocusCaretHeight = height;
        _lastFocusCaretSource = source;
        if (_focusGainedSentForSession == _focusSessionId)
            _EmitCaretUpdate(result.caretRect.left, result.caretRect.bottom, height, compStartX, compStartY, source, pCompRect);
        return;
    }

    _EmitCaretUpdate(result.caretRect.left, result.caretRect.bottom, height, compStartX, compStartY, source, pCompRect);
}

void CTextService::SendCaretPositionUpdate()
{
    if (_compositionJustStarted && _pComposition != nullptr)
    {
        if (_pLangBarItemButton != nullptr)
            _pLangBarItemButton->PostDelayedCaretPositionUpdate();
        RequestCaretPositionUpdateAsync(CaretProbeKind::FirstShowProbe);
        if (_pIPCClient != nullptr && _pIPCClient->IsConnected())
            _pIPCClient->SendCaretPending();
        return;
    }

    LONG x = 0, y = 0, height = 0, compStartX = 0, compStartY = 0;
    int source = CARET_SRC_UNKNOWN;
    RECT compRect = {};
    BOOL hasCompRect = FALSE;

    if (_hasCachedCaretPos)
    {
        x = _cachedCaretRect.left;
        y = _cachedCaretRect.bottom;
        height = _cachedCaretRect.bottom - _cachedCaretRect.top;
        source = CARET_SRC_TSF_CACHED;
        if (_hasCachedCompStartPos) { compStartX = _cachedCompStartRect.left; compStartY = _cachedCompStartRect.bottom; }
        if (_hasCachedCompRect)     { compRect = _cachedCompRect; hasCompRect = TRUE; }
        _hasCachedCaretPos = FALSE;
        _hasCachedCompStartPos = FALSE;
        _hasCachedCompRect = FALSE;
    }
    else
    {
        BOOL rejectedOutsideView = FALSE;
        if (!GetCaretPosition(&x, &y, &height, &source, &compRect, &hasCompRect, &rejectedOutsideView))
        {
            if (rejectedOutsideView || !_hasLastKnownCaretPos)
                return;
            x = _lastKnownCaretX; y = _lastKnownCaretY; height = _lastKnownCaretHeight;
            source = CARET_SRC_LAST_KNOWN;
        }
        if (source == CARET_SRC_GUI_CARET && _hostGaveTsfCaret)
            return;
        if (_pComposition != nullptr)
            _GetCompositionStartPosition(&compStartX, &compStartY);
    }

    _EmitCaretUpdate(x, y, height, compStartX, compStartY, source, hasCompRect ? &compRect : nullptr);
}

BOOL CTextService::_GetCompositionStartPosition(LONG* px, LONG* py)
{
    if (_pComposition == nullptr || _pThreadMgr == nullptr)
        return FALSE;
    ITfDocumentMgr* pDocMgr = nullptr;
    if (FAILED(_pThreadMgr->GetFocus(&pDocMgr)) || pDocMgr == nullptr)
        return FALSE;
    ITfContext* pContext = nullptr;
    HRESULT hr = pDocMgr->GetTop(&pContext);
    pDocMgr->Release();
    if (FAILED(hr) || pContext == nullptr)
        return FALSE;

    RECT caretRect{}, compStartRect{};
    BOOL hasCompStart = FALSE;
    BOOL ok = CCaretEditSession::GetCaretAndCompositionStartRect(
        pContext, _tfClientId, _pComposition, &caretRect, &compStartRect, &hasCompStart,
        static_cast<LONG>(GetPendingCommitPrefixLength()));
    pContext->Release();
    if (ok && hasCompStart)
    {
        *px = compStartRect.left;
        *py = compStartRect.bottom;
        return TRUE;
    }
    return FALSE;
}

// ============================================================================
// ITfDisplayAttributeProvider
// ============================================================================

STDAPI CTextService::EnumDisplayAttributeInfo(IEnumTfDisplayAttributeInfo** ppEnum)
{
    if (ppEnum == nullptr) return E_INVALIDARG;
    *ppEnum = new CEnumDisplayAttributeInfo();
    return (*ppEnum != nullptr) ? S_OK : E_OUTOFMEMORY;
}

STDAPI CTextService::GetDisplayAttributeInfo(REFGUID guid, ITfDisplayAttributeInfo** ppInfo)
{
    if (ppInfo == nullptr) return E_INVALIDARG;
    *ppInfo = nullptr;
    if (IsEqualGUID(guid, c_guidDisplayAttributeInput))
    {
        *ppInfo = new CDisplayAttributeInfoInput();
        return (*ppInfo != nullptr) ? S_OK : E_OUTOFMEMORY;
    }
    return E_INVALIDARG;
}
