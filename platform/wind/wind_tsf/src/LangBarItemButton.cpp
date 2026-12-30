// Modified 2026-12-14 for tiger-mixed-ime: isolate message window class name,
// rebrand fallback tooltips/default label to TigerMixedIME, and refresh taskbar dark mode on WM_REFRESH_ICON.
#include "LangBarItemButton.h"
#include "TextService.h"
#include "IPCClient.h"
#include "Globals.h"
#include "LoadingIcon.h"
#include "ServiceReadyRetryPolicy.h"
#include <olectl.h>
#include <shellscalingapi.h>
#include <cstring>
#include <cwchar>
#include <vector>

#pragma comment(lib, "advapi32.lib")

static bool IsSystemDarkMode()
{
    DWORD value = 1;
    DWORD size = sizeof(value);
    RegGetValueW(
        HKEY_CURRENT_USER,
        L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
        L"SystemUsesLightTheme",
        RRF_RT_REG_DWORD, nullptr, &value, &size);
    return value == 0;
}

DEFINE_GUID(GUID_LBI_INPUTMODE,
    0x2C77A81E, 0x41CC, 0x4178, 0xA3, 0xA7, 0x5F, 0x8A, 0x98, 0x75, 0x68, 0xE1);

const GUID CLangBarItemButton::_guidLangBarItemButton = GUID_LBI_INPUTMODE;

static const UINT_PTR TIMER_ID_CARET_RETRY    = 0xC401;
static const UINT_PTR TIMER_ID_SERVICE_READY  = 0xC402;
static const UINT_PTR TIMER_ID_FOCUS_RECOVERY = 0xC403;
static const wchar_t* MSG_WND_CLASS           = L"TigerIMELangBarMsgWnd";
static ATOM s_msgWndClass = 0;

CLangBarItemButton::CLangBarItemButton(CTextService* pTextService)
    : _pTextService(pTextService)
    , _bCapsLock((GetKeyState(VK_CAPITAL) & 0x0001) != 0)
    , _bDarkMode(IsSystemDarkMode() ? TRUE : FALSE)
{
    wcscpy_s(_inputTypeLabel, L"虎");
    DllAddRef();
}

CLangBarItemButton::~CLangBarItemButton()
{
    DllRelease();
}

STDAPI CLangBarItemButton::QueryInterface(REFIID riid, void** ppvObj)
{
    if (ppvObj == nullptr)
        return E_INVALIDARG;
    *ppvObj = nullptr;

    if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_ITfLangBarItem) || IsEqualIID(riid, IID_ITfLangBarItemButton))
        *ppvObj = static_cast<ITfLangBarItemButton*>(this);
    else if (IsEqualIID(riid, IID_ITfSource))
        *ppvObj = static_cast<ITfSource*>(this);

    if (*ppvObj)
    {
        AddRef();
        return S_OK;
    }
    return E_NOINTERFACE;
}

STDAPI_(ULONG) CLangBarItemButton::AddRef() { return InterlockedIncrement(&_refCount); }

STDAPI_(ULONG) CLangBarItemButton::Release()
{
    LONG cr = InterlockedDecrement(&_refCount);
    if (cr == 0) delete this;
    return cr;
}

STDAPI CLangBarItemButton::GetInfo(TF_LANGBARITEMINFO* pInfo)
{
    if (!pInfo) return E_INVALIDARG;
    pInfo->clsidService = c_clsidTextService;
    pInfo->guidItem = _guidLangBarItemButton;
    pInfo->dwStyle = TF_LBI_STYLE_BTN_BUTTON | TF_LBI_STYLE_BTN_MENU |
                     TF_LBI_STYLE_SHOWNINTRAY | TF_LBI_STYLE_TEXTCOLORICON;
    pInfo->ulSort = 0;
    wcscpy_s(pInfo->szDescription, TEXTSERVICE_NAME);
    return S_OK;
}

STDAPI CLangBarItemButton::GetStatus(DWORD* pdwStatus)
{
    if (!pdwStatus) return E_INVALIDARG;
    *pdwStatus = 0;
    return S_OK;
}

STDAPI CLangBarItemButton::Show(BOOL /*fShow*/) { return E_NOTIMPL; }

STDAPI CLangBarItemButton::GetTooltipString(BSTR* pbstrToolTip)
{
    if (!pbstrToolTip) return E_INVALIDARG;

    if (_bIconLoading)
    {
        *pbstrToolTip = SysAllocString(TEXTSERVICE_NAME L"：正在加载…");
        return (*pbstrToolTip != nullptr) ? S_OK : E_OUTOFMEMORY;
    }
    if (_pTextService != nullptr)
    {
        const std::wstring text = _pTextService->GetLangBarTooltip();
        if (!text.empty())
        {
            *pbstrToolTip = SysAllocString(text.c_str());
            return (*pbstrToolTip != nullptr) ? S_OK : E_OUTOFMEMORY;
        }
    }
    *pbstrToolTip = SysAllocString(TEXTSERVICE_NAME);
    return (*pbstrToolTip != nullptr) ? S_OK : E_OUTOFMEMORY;
}

STDAPI CLangBarItemButton::OnClick(TfLBIClick click, POINT pt, const RECT* /*prcArea*/)
{
    if (click == TF_LBI_CLK_RIGHT)
    {
        if (_pTextService != nullptr)
            _pTextService->SendShowContextMenu(pt.x, pt.y);
        return S_OK;
    }

    if (_bKeyboardDisabled || _pTextService == nullptr)
        return S_OK;

    CIPCClient* pIPCClient = _pTextService->GetIPCClient();
    if (pIPCClient != nullptr && pIPCClient->IsConnected())
    {
        ServiceResponse response;
        if (pIPCClient->SendToggleMode(response))
        {
            if (response.type == ResponseType::CommitText && !response.text.empty())
            {
                _pTextService->CommitText(response.text, TRUE);
                _pTextService->SetInputMode(response.IsChineseMode());
            }
            else
            {
                _pTextService->EndComposition(nullptr, TRUE);
            }
            _pTextService->ResetComposingState();

            if (response.type == ResponseType::StatusUpdate)
            {
                _pTextService->UpdateFullStatus(
                    response.IsChineseMode(), response.IsFullWidth(), response.IsChinesePunct(),
                    response.IsToolbarVisible(), response.IsCapsLock(),
                    response.iconLabel.empty() ? nullptr : response.iconLabel.c_str());
            }
        }
    }
    return S_OK;
}

// Unified menu is rendered by the service; native TSF menu stays empty.
STDAPI CLangBarItemButton::InitMenu(ITfMenu* pMenu) { return pMenu ? S_OK : E_INVALIDARG; }
STDAPI CLangBarItemButton::OnMenuSelect(UINT /*wID*/) { return E_NOTIMPL; }

static HICON _CreateIconFromBgra(const BYTE* bgra, int size)
{
    HDC hdcScreen = GetDC(NULL);
    if (!hdcScreen) return NULL;
    HDC hdcMem = CreateCompatibleDC(hdcScreen);
    ReleaseDC(NULL, hdcScreen);
    if (!hdcMem) return NULL;

    BITMAPINFO bmi = {};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = size;
    bmi.bmiHeader.biHeight = -size;
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    void* pBits = nullptr;
    HBITMAP hColor = CreateDIBSection(hdcMem, &bmi, DIB_RGB_COLORS, &pBits, NULL, 0);
    if (!hColor || !pBits)
    {
        if (hColor) DeleteObject(hColor);
        DeleteDC(hdcMem);
        return NULL;
    }
    memcpy(pBits, bgra, static_cast<size_t>(size) * size * 4);

    BITMAPINFO bmiMask = {};
    bmiMask.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmiMask.bmiHeader.biWidth = size;
    bmiMask.bmiHeader.biHeight = size;
    bmiMask.bmiHeader.biPlanes = 1;
    bmiMask.bmiHeader.biBitCount = 1;
    bmiMask.bmiHeader.biCompression = BI_RGB;

    void* pMaskBits = nullptr;
    HBITMAP hMask = CreateDIBSection(hdcMem, &bmiMask, DIB_RGB_COLORS, &pMaskBits, NULL, 0);
    if (!hMask || !pMaskBits)
    {
        if (hMask) DeleteObject(hMask);
        DeleteObject(hColor);
        DeleteDC(hdcMem);
        return NULL;
    }
    const int maskRowBytes = ((size + 31) / 32) * 4;
    memset(pMaskBits, 0, static_cast<size_t>(maskRowBytes) * size);

    ICONINFO iconInfo = { TRUE, 0, 0, hMask, hColor };
    HICON hIcon = CreateIconIndirect(&iconInfo);
    DeleteObject(hColor);
    DeleteObject(hMask);
    DeleteDC(hdcMem);
    return hIcon;
}

static int _LangBarIconSizePx()
{
    using SetThreadDpiAwarenessContextFn = DPI_AWARENESS_CONTEXT(WINAPI*)(DPI_AWARENESS_CONTEXT);
    static auto pSetThreadDpiAwarenessContext =
        reinterpret_cast<SetThreadDpiAwarenessContextFn>(
            GetProcAddress(GetModuleHandleW(L"user32.dll"), "SetThreadDpiAwarenessContext"));
    static auto pGetDpiForMonitor =
        reinterpret_cast<decltype(&GetDpiForMonitor)>(
            GetProcAddress(GetModuleHandleW(L"shcore.dll"), "GetDpiForMonitor"));

    UINT dpi = 0;
    if (pGetDpiForMonitor != nullptr)
    {
        DPI_AWARENESS_CONTEXT prevCtx = pSetThreadDpiAwarenessContext
            ? pSetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
            : nullptr;

        POINT origin = { 0, 0 };
        HMONITOR hMon = MonitorFromPoint(origin, MONITOR_DEFAULTTOPRIMARY);
        UINT dpiX = 0, dpiY = 0;
        if (hMon && SUCCEEDED(pGetDpiForMonitor(hMon, MDT_EFFECTIVE_DPI, &dpiX, &dpiY)))
            dpi = dpiX;

        if (prevCtx != nullptr)
            pSetThreadDpiAwarenessContext(prevCtx);
    }
    if (dpi == 0)
    {
        HDC hdc = GetDC(NULL);
        if (hdc)
        {
            dpi = (UINT)GetDeviceCaps(hdc, LOGPIXELSX);
            ReleaseDC(NULL, hdc);
        }
    }
    if (dpi == 0) dpi = 96;

    int iconSize = MulDiv(16, (int)dpi, 96);
    if (iconSize < 16) iconSize = 16;
    if (iconSize > 48) iconSize = 48;
    return iconSize;
}

STDAPI CLangBarItemButton::GetIcon(HICON* phIcon)
{
    if (!phIcon) return E_INVALIDARG;
    *phIcon = nullptr;

    const int iconSize = _LangBarIconSizePx();
    std::vector<BYTE> shmPixels;
    int shmSize = 0;
    uint32_t shmSeq = 0;
    if (_iconShm.ReadVariant(iconSize, _bDarkMode != FALSE, shmPixels, shmSize, &shmSeq))
    {
        HICON hIcon = _CreateIconFromBgra(shmPixels.data(), shmSize);
        if (hIcon != NULL)
        {
            _bIconLoading = FALSE;
            *phIcon = hIcon;
            return S_OK;
        }
    }

    const std::vector<uint8_t> loadingPixels = loading_icon::RenderBgra(iconSize, _bDarkMode != FALSE);
    HICON hIcon = _CreateIconFromBgra(loadingPixels.data(), iconSize);
    if (!hIcon)
        return E_FAIL;

    if (!_bIconLoading || !_bLoggedLoading)
    {
        _bLoggedLoading = TRUE;
        WIND_LOG_INFO_FMT(L"GetIcon: icon SHM unavailable, showing loading icon size=%d", iconSize);
    }
    _bIconLoading = TRUE;
    *phIcon = hIcon;
    return S_OK;
}

STDAPI CLangBarItemButton::GetText(BSTR* pbstrText)
{
    if (!pbstrText) return E_INVALIDARG;
    *pbstrText = SysAllocString(_inputTypeLabel);
    return (*pbstrText != nullptr) ? S_OK : E_OUTOFMEMORY;
}

STDAPI CLangBarItemButton::AdviseSink(REFIID riid, IUnknown* punk, DWORD* pdwCookie)
{
    if (!IsEqualIID(riid, IID_ITfLangBarItemSink)) return CONNECT_E_CANNOTCONNECT;
    if (_pLangBarItemSink != nullptr)              return CONNECT_E_ADVISELIMIT;
    if (!punk || !pdwCookie)                       return E_INVALIDARG;
    if (FAILED(punk->QueryInterface(IID_ITfLangBarItemSink, (void**)&_pLangBarItemSink)))
        return E_NOINTERFACE;
    *pdwCookie = ++_dwCookie;
    return S_OK;
}

STDAPI CLangBarItemButton::UnadviseSink(DWORD dwCookie)
{
    if (dwCookie != _dwCookie || !_pLangBarItemSink)
        return CONNECT_E_NOCONNECTION;
    SafeRelease(_pLangBarItemSink);
    return S_OK;
}

LRESULT CALLBACK CLangBarItemButton::_MsgWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
    auto* pThis = reinterpret_cast<CLangBarItemButton*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));

    switch (msg)
    {
    case WM_UPDATE_STATUS:
        {
            auto* pData = reinterpret_cast<StatusUpdateData*>(lParam);
            if (pThis && pData)
            {
                const wchar_t* label = pData->iconLabel[0] != L'\0' ? pData->iconLabel : nullptr;
                if (pThis->_pTextService)
                    pThis->_pTextService->UpdateFullStatus(pData->bChineseMode, pData->bFullWidth,
                                                           pData->bChinesePunct, pData->bToolbarVisible,
                                                           pData->bCapsLock, label);
                else
                    pThis->UpdateFullStatus(pData->bChineseMode, pData->bFullWidth,
                                            pData->bChinesePunct, pData->bToolbarVisible,
                                            pData->bCapsLock, label);
            }
            delete pData;
            return 0;
        }
    case WM_COMMIT_TEXT:
        {
            auto* pText = reinterpret_cast<std::wstring*>(lParam);
            if (pThis && pText && pThis->_pTextService)
            {
                pThis->_pTextService->CommitTextViaSyntheticKey(*pText);
                pThis->_pTextService->ResetComposingState();
            }
            delete pText;
            return 0;
        }
    case WM_CLEAR_COMPOSITION:
        if (pThis && pThis->_pTextService)
        {
            pThis->_pTextService->EndComposition();
            pThis->_pTextService->ResetComposingState();
        }
        return 0;
    case WM_UPDATE_COMPOSITION:
        {
            auto* pData = reinterpret_cast<UpdateCompositionData*>(lParam);
            if (pThis && pData && pThis->_pTextService)
                pThis->_pTextService->UpdateComposition(pData->text, pData->caretPos);
            delete pData;
            return 0;
        }
    case WM_ACTIVATION_STATUS:
        {
            auto* pResp = reinterpret_cast<ServiceResponse*>(lParam);
            if (pThis && pResp && pThis->_pTextService)
                pThis->_pTextService->ApplyActivationStatusResponse(*pResp);
            delete pResp;
            return 0;
        }
    case WM_SERVICE_READY:
        if (pThis && pThis->_pTextService)
        {
            if (CIPCClient* pIPC = pThis->_pTextService->GetIPCClient())
            {
                pIPC->ResetCircuitBreaker();
                pIPC->DiscardStaleConnection();
            }
            pThis->_serviceReadyFailures = 0;
            pThis->_RunServiceReadySync(hwnd);
        }
        return 0;
    case WM_REFRESH_ICON:
        {
            MSG discarded;
            while (PeekMessageW(&discarded, hwnd, WM_REFRESH_ICON, WM_REFRESH_ICON, PM_REMOVE)) {}
            if (pThis)
            {
                pThis->_bDarkMode = IsSystemDarkMode() ? TRUE : FALSE;
                pThis->_NotifySink(TF_LBI_ICON | (pThis->_bIconLoading ? TF_LBI_TOOLTIP : 0));
            }
            return 0;
        }
    case WM_REFRESH_TOOLTIP:
        {
            MSG discarded;
            while (PeekMessageW(&discarded, hwnd, WM_REFRESH_TOOLTIP, WM_REFRESH_TOOLTIP, PM_REMOVE)) {}
            if (pThis)
                pThis->_NotifySink(TF_LBI_TOOLTIP);
            return 0;
        }
    case WM_TIMER:
        if (wParam == TIMER_ID_FOCUS_RECOVERY)
        {
            KillTimer(hwnd, wParam);
            if (pThis && pThis->_pTextService)
                pThis->_RunFocusRecoveryRetry(hwnd);
            return 0;
        }
        if (wParam == TIMER_ID_SERVICE_READY)
        {
            if (pThis && pThis->_pTextService)
                pThis->_RunServiceReadySync(hwnd);
            else
                KillTimer(hwnd, wParam);
            return 0;
        }
        if (wParam == TIMER_ID_CARET_RETRY)
        {
            KillTimer(hwnd, wParam);
            if (pThis && pThis->_pTextService && pThis->_pTextService->HasCompositionOrRecover())
            {
                pThis->_pTextService->ClearCompositionJustStarted();
                if (!pThis->_pTextService->RequestCaretPositionUpdateAsync(CaretProbeKind::RetryDeadline))
                    pThis->_pTextService->SendCaretPositionUpdate();
            }
            return 0;
        }
        break;
    }

    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

BOOL CLangBarItemButton::Initialize()
{
    if (!_pTextService) return FALSE;

    if (s_msgWndClass == 0)
    {
        WNDCLASSEXW wc = { sizeof(WNDCLASSEXW) };
        wc.lpfnWndProc = _MsgWndProc;
        wc.hInstance = g_hInstance;
        wc.lpszClassName = MSG_WND_CLASS;
        s_msgWndClass = RegisterClassExW(&wc);
    }

    if (s_msgWndClass != 0)
    {
        _hMsgWnd = CreateWindowExW(0, MSG_WND_CLASS, L"", 0, 0, 0, 0, 0,
                                   HWND_MESSAGE, NULL, g_hInstance, NULL);
        if (_hMsgWnd != NULL)
            SetWindowLongPtrW(_hMsgWnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));
    }

    ITfThreadMgr* pThreadMgr = _pTextService->GetThreadMgr();
    if (!pThreadMgr) return FALSE;

    ITfLangBarItemMgr* pLangBarItemMgr = nullptr;
    HRESULT hr = pThreadMgr->QueryInterface(IID_ITfLangBarItemMgr, (void**)&pLangBarItemMgr);
    if (FAILED(hr) || !pLangBarItemMgr)
        return FALSE;

    hr = pLangBarItemMgr->AddItem(this);
    pLangBarItemMgr->Release();
    return SUCCEEDED(hr);
}

void CLangBarItemButton::Uninitialize()
{
    if (_hMsgWnd != NULL)
    {
        KillTimer(_hMsgWnd, TIMER_ID_CARET_RETRY);
        DestroyWindow(_hMsgWnd);
        _hMsgWnd = NULL;
    }
    if (!_pTextService) return;

    ITfThreadMgr* pThreadMgr = _pTextService->GetThreadMgr();
    if (!pThreadMgr) return;

    ITfLangBarItemMgr* pLangBarItemMgr = nullptr;
    if (SUCCEEDED(pThreadMgr->QueryInterface(IID_ITfLangBarItemMgr, (void**)&pLangBarItemMgr)))
    {
        pLangBarItemMgr->RemoveItem(this);
        pLangBarItemMgr->Release();
    }
}

void CLangBarItemButton::_NotifySink(DWORD flags)
{
    if (_pLangBarItemSink != nullptr)
        _pLangBarItemSink->OnUpdate(flags);
}

void CLangBarItemButton::UpdateLangBarButton(BOOL bChineseMode)
{
    _bChineseMode = bChineseMode;
    _NotifySink(TF_LBI_ICON | TF_LBI_TEXT | TF_LBI_TOOLTIP);
}

void CLangBarItemButton::UpdateCapsLockState(BOOL bCapsLock)
{
    if (_bCapsLock == bCapsLock) return;
    _bCapsLock = bCapsLock;
    if (!_bChineseMode)
        _NotifySink(TF_LBI_ICON | TF_LBI_TEXT | TF_LBI_TOOLTIP);
}

void CLangBarItemButton::UpdateKeyboardDisabled(BOOL bDisabled)
{
    if (_bKeyboardDisabled == bDisabled) return;
    _bKeyboardDisabled = bDisabled;
    _NotifySink(TF_LBI_ICON | TF_LBI_TEXT | TF_LBI_TOOLTIP);
}

void CLangBarItemButton::UpdateFullStatus(BOOL bChineseMode, BOOL bFullWidth, BOOL bChinesePunct,
                                          BOOL bToolbarVisible, BOOL bCapsLock, const wchar_t* iconLabel)
{
    BOOL labelChanged = FALSE;
    if (iconLabel && iconLabel[0] != L'\0' && wcscmp(_inputTypeLabel, iconLabel) != 0)
    {
        wcsncpy_s(_inputTypeLabel, iconLabel, _TRUNCATE);
        labelChanged = TRUE;
    }

    const BOOL bDarkMode = IsSystemDarkMode() ? TRUE : FALSE;
    const BOOL needUpdate = (_bChineseMode != bChineseMode) || (_bFullWidth != bFullWidth) ||
                            (_bChinesePunct != bChinesePunct) || (_bToolbarVisible != bToolbarVisible) ||
                            (_bCapsLock != bCapsLock) || (_bDarkMode != bDarkMode) || labelChanged;

    _bChineseMode = bChineseMode;
    _bFullWidth = bFullWidth;
    _bChinesePunct = bChinesePunct;
    _bToolbarVisible = bToolbarVisible;
    _bCapsLock = bCapsLock;
    _bDarkMode = bDarkMode;

    if (needUpdate)
        _NotifySink(TF_LBI_ICON | TF_LBI_TEXT | TF_LBI_TOOLTIP);
}

void CLangBarItemButton::PostUpdateFullStatus(BOOL bChineseMode, BOOL bFullWidth, BOOL bChinesePunct,
                                              BOOL bToolbarVisible, BOOL bCapsLock, const wchar_t* iconLabel)
{
    auto* pData = new StatusUpdateData{ bChineseMode, bFullWidth, bChinesePunct, bToolbarVisible, bCapsLock, {} };
    if (iconLabel && iconLabel[0] != L'\0')
        wcsncpy_s(pData->iconLabel, iconLabel, _TRUNCATE);
    if (!_PostOwned(WM_UPDATE_STATUS, pData))
        UpdateFullStatus(bChineseMode, bFullWidth, bChinesePunct, bToolbarVisible, bCapsLock, iconLabel);
}

void CLangBarItemButton::PostCommitText(const std::wstring& text)
{
    if (!_PostOwned(WM_COMMIT_TEXT, new std::wstring(text)) && _pTextService)
        _pTextService->InsertText(text);
}

void CLangBarItemButton::PostClearComposition()
{
    if ((!_hMsgWnd || !PostMessageW(_hMsgWnd, WM_CLEAR_COMPOSITION, 0, 0)) && _pTextService)
        _pTextService->EndComposition();
}

void CLangBarItemButton::PostUpdateComposition(const std::wstring& text, int caretPos)
{
    if (!_PostOwned(WM_UPDATE_COMPOSITION, new UpdateCompositionData{ text, caretPos }) && _pTextService)
        _pTextService->UpdateComposition(text, caretPos);
}

void CLangBarItemButton::PostServiceReady()
{
    if (_hMsgWnd) PostMessageW(_hMsgWnd, WM_SERVICE_READY, 0, 0);
}

void CLangBarItemButton::PostActivationStatus(const ServiceResponse& response)
{
    _PostOwned(WM_ACTIVATION_STATUS, new ServiceResponse(response));
}

void CLangBarItemButton::PostRefreshIcon()
{
    if (_hMsgWnd) PostMessageW(_hMsgWnd, WM_REFRESH_ICON, 0, 0);
}

void CLangBarItemButton::PostRefreshTooltip()
{
    if (_hMsgWnd) PostMessageW(_hMsgWnd, WM_REFRESH_TOOLTIP, 0, 0);
}

void CLangBarItemButton::_RunServiceReadySync(HWND hwnd)
{
    using wind::svcready::Action;

    KillTimer(hwnd, TIMER_ID_SERVICE_READY);
    const BOOL isRetry = _serviceReadyFailures > 0;
    CIPCClient* pIPC = _pTextService->GetIPCClient();
    const Action action = wind::svcready::Decide(
        isRetry != FALSE, _pTextService->HasFocus() != FALSE, _pTextService->HasThreadFocus() != FALSE,
        _pTextService->HasCompositionOrRecover() != FALSE, pIPC != nullptr && pIPC->IsConnected(),
        pIPC != nullptr && pIPC->StateEstablished());

    if (action == Action::DeferComposition)
    {
        SetTimer(hwnd, TIMER_ID_SERVICE_READY, 500, nullptr);
        return;
    }
    if (action != Action::Sync)
    {
        _serviceReadyFailures = 0;
        return;
    }

    if (_pTextService->_DoFullStateSync(TRUE))
    {
        _serviceReadyFailures = 0;
        return;
    }

    ++_serviceReadyFailures;
    if (wind::svcready::ShouldRetry(_serviceReadyFailures))
    {
        SetTimer(hwnd, TIMER_ID_SERVICE_READY,
                 wind::svcready::RetryDelayMs(GetCurrentThreadId(), _serviceReadyFailures), nullptr);
        return;
    }
    _serviceReadyFailures = 0;
}

void CLangBarItemButton::CancelServiceReadyRetry()
{
    if (!_hMsgWnd) return;
    KillTimer(_hMsgWnd, TIMER_ID_SERVICE_READY);
    _serviceReadyFailures = 0;
    KillTimer(_hMsgWnd, TIMER_ID_FOCUS_RECOVERY);
    _focusRecoveryFailures = 0;
}

void CLangBarItemButton::ScheduleFocusRecoveryRetry()
{
    if (!_hMsgWnd) return;
    _focusRecoveryFailures = 1;
    SetTimer(_hMsgWnd, TIMER_ID_FOCUS_RECOVERY,
             wind::svcready::RetryDelayMs(GetCurrentThreadId(), _focusRecoveryFailures), nullptr);
}

void CLangBarItemButton::_RunFocusRecoveryRetry(HWND hwnd)
{
    if (_pTextService->RetryFocusRecovery())
    {
        _focusRecoveryFailures = 0;
        return;
    }
    ++_focusRecoveryFailures;
    if (wind::svcready::ShouldRetry(_focusRecoveryFailures))
    {
        SetTimer(hwnd, TIMER_ID_FOCUS_RECOVERY,
                 wind::svcready::RetryDelayMs(GetCurrentThreadId(), _focusRecoveryFailures), nullptr);
        return;
    }
    _focusRecoveryFailures = 0;
}

void CLangBarItemButton::PostDelayedCaretPositionUpdate()
{
    if (!_hMsgWnd) return;
    KillTimer(_hMsgWnd, TIMER_ID_CARET_RETRY);
    SetTimer(_hMsgWnd, TIMER_ID_CARET_RETRY, 50, nullptr);
}

void CLangBarItemButton::CancelDelayedCaretPositionUpdate()
{
    if (_hMsgWnd) KillTimer(_hMsgWnd, TIMER_ID_CARET_RETRY);
}

void CLangBarItemButton::ForceRefresh()
{
    _bCapsLock = (GetKeyState(VK_CAPITAL) & 0x0001) != 0;
    _NotifySink(TF_LBI_ICON | TF_LBI_TEXT | TF_LBI_TOOLTIP | TF_LBI_STATUS);
}
