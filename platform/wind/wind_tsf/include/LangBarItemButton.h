#pragma once

#include <msctf.h>
#include <ctfutb.h>
#include <string>

#include "IconShmReader.h"

class CTextService;
struct ServiceResponse;

class CLangBarItemButton : public ITfLangBarItemButton,
                           public ITfSource
{
public:
    CLangBarItemButton(CTextService* pTextService);
    ~CLangBarItemButton();

    // IUnknown
    STDMETHODIMP QueryInterface(REFIID riid, void** ppvObj);
    STDMETHODIMP_(ULONG) AddRef();
    STDMETHODIMP_(ULONG) Release();

    // ITfLangBarItem
    STDMETHODIMP GetInfo(TF_LANGBARITEMINFO* pInfo);
    STDMETHODIMP GetStatus(DWORD* pdwStatus);
    STDMETHODIMP Show(BOOL fShow);
    STDMETHODIMP GetTooltipString(BSTR* pbstrToolTip);

    // ITfLangBarItemButton
    STDMETHODIMP OnClick(TfLBIClick click, POINT pt, const RECT* prcArea);
    STDMETHODIMP InitMenu(ITfMenu* pMenu);
    STDMETHODIMP OnMenuSelect(UINT wID);
    STDMETHODIMP GetIcon(HICON* phIcon);
    STDMETHODIMP GetText(BSTR* pbstrText);

    // ITfSource
    STDMETHODIMP AdviseSink(REFIID riid, IUnknown* punk, DWORD* pdwCookie);
    STDMETHODIMP UnadviseSink(DWORD dwCookie);

    BOOL Initialize();
    void Uninitialize();

    void UpdateLangBarButton(BOOL bChineseMode);
    void UpdateCapsLockState(BOOL bCapsLock);
    void UpdateKeyboardDisabled(BOOL bDisabled);
    void UpdateFullStatus(BOOL bChineseMode, BOOL bFullWidth, BOOL bChinesePunct,
                          BOOL bToolbarVisible, BOOL bCapsLock, const wchar_t* iconLabel = nullptr);

    // Cross-thread posting helpers (async reader -> TSF UI thread)
    void PostUpdateFullStatus(BOOL bChineseMode, BOOL bFullWidth, BOOL bChinesePunct,
                              BOOL bToolbarVisible, BOOL bCapsLock, const wchar_t* iconLabel = nullptr);
    void PostCommitText(const std::wstring& text);
    void PostClearComposition();
    void PostUpdateComposition(const std::wstring& text, int caretPos);
    void PostServiceReady();
    void PostActivationStatus(const ServiceResponse& response);
    void PostRefreshIcon();
    void PostRefreshTooltip();

    void CancelServiceReadyRetry();
    void ScheduleFocusRecoveryRetry();
    void PostDelayedCaretPositionUpdate();
    void CancelDelayedCaretPositionUpdate();
    void ForceRefresh();

private:
    HWND _hMsgWnd = NULL;
    static LRESULT CALLBACK _MsgWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);
    void _RunServiceReadySync(HWND hwnd);
    void _RunFocusRecoveryRetry(HWND hwnd);
    void _NotifySink(DWORD flags);

    template <typename T>
    BOOL _PostOwned(UINT msg, T* data)
    {
        if (_hMsgWnd != NULL && PostMessageW(_hMsgWnd, msg, 0, reinterpret_cast<LPARAM>(data)))
            return TRUE;
        delete data;
        return FALSE;
    }

    static constexpr UINT WM_UPDATE_STATUS      = WM_USER + 100;
    static constexpr UINT WM_COMMIT_TEXT        = WM_USER + 101;
    static constexpr UINT WM_CLEAR_COMPOSITION  = WM_USER + 102;
    static constexpr UINT WM_UPDATE_COMPOSITION = WM_USER + 103;
    static constexpr UINT WM_SERVICE_READY      = WM_USER + 104;
    static constexpr UINT WM_ACTIVATION_STATUS  = WM_USER + 105;
    static constexpr UINT WM_REFRESH_ICON       = WM_USER + 108;
    static constexpr UINT WM_REFRESH_TOOLTIP    = WM_USER + 110;

    struct StatusUpdateData {
        BOOL bChineseMode;
        BOOL bFullWidth;
        BOOL bChinesePunct;
        BOOL bToolbarVisible;
        BOOL bCapsLock;
        wchar_t iconLabel[8];
    };

    struct UpdateCompositionData {
        std::wstring text;
        int caretPos;
    };

    LONG _refCount = 1;
    CTextService* _pTextService = nullptr;
    ITfLangBarItemSink* _pLangBarItemSink = nullptr;
    DWORD _dwCookie = 0;
    BOOL _bChineseMode = TRUE;
    BOOL _bCapsLock = FALSE;
    BOOL _bFullWidth = FALSE;
    BOOL _bChinesePunct = TRUE;
    BOOL _bToolbarVisible = FALSE;
    BOOL _bKeyboardDisabled = FALSE;
    BOOL _bDarkMode = FALSE;
    BOOL _bIconLoading = TRUE;
    BOOL _bLoggedLoading = FALSE;
    UINT _serviceReadyFailures = 0;
    UINT _focusRecoveryFailures = 0;
    wchar_t _inputTypeLabel[8]{};
    CIconShmReader _iconShm;

    static const GUID _guidLangBarItemButton;
};
