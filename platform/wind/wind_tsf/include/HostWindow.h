#pragma once

#include "Globals.h"
#include "BinaryProtocol.h"
#include "HostFrameSnapshot.h"
#include <vector>

class CIPCClient;

// Manages a layered window created via CreateWindowInBand inside the host process
// (e.g. SearchHost.exe / Start Menu / UWP) for z-order above high-band windows.
class CHostWindow
{
public:
    CHostWindow();
    ~CHostWindow();

    BOOL Initialize(const wchar_t* shmName, const wchar_t* eventName, DWORD maxBufferSize,
                    uint32_t instanceId, CIPCClient* ipcClient, HostWindowKind kind, HWND ownerOverride);
    void Uninitialize();

    HWND  GetHwnd() const { return _hwnd; }
    BOOL  IsActive() const { return _active; }
    DWORD GetCurrentBand() const { return _currentBand; }
    DWORD GetHostBand();
    DWORD GetForegroundHostBand();
    DWORD GetProbedHostBand() const { return _probedHostBand; }
    DWORD GetRequestedBand() const { return _requestedBand; }
    BOOL  HasOwner() const { return _hasOwner; }

private:
    static DWORD WINAPI _RenderThread(LPVOID param);
    void _RenderLoop();

    using FrameSnapshot = wind::hostframe::FrameSnapshot<SharedRenderHeader, HostRenderHitRect>;

    void _RenderFrame(const FrameSnapshot& frame);
    void _HideWindow();
    BOOL _BlitLayered(HWND hwnd, const SharedRenderHeader* header, const void* pixels);
    BOOL _ResolveAPIs();
    BOOL _CreateBandWindow(DWORD band);

    // Mouse interaction (UI thread, HOST_WINDOW_CANDIDATE only)
    int  _HitTest(int clientX, int clientY);
    void _OnMouseDown(int clientX, int clientY);
    void _OnMouseUp(int clientX, int clientY);
    void _OnMouseMove(int clientX, int clientY);
    void _OnMouseLeave();
    void _OnMouseWheel(int delta);
    void _OnRightClick(int clientX, int clientY);
    void _SendHover(int index);
    void _UpdateHitRects(const FrameSnapshot& frame);

    HWND  _hwnd = NULL;
    ATOM  _wndClassAtom = 0;
    BOOL  _active = FALSE;
    DWORD _currentBand = 0;
    DWORD _probedHostBand = 0;
    DWORD _requestedBand = 0;
    BOOL  _hasOwner = FALSE;

    HANDLE _hSharedMem = NULL;
    void*  _pSharedMem = nullptr;
    DWORD  _maxBufferSize = 0;
    HANDLE _hEvent = NULL;
    HANDLE _hThread = NULL;
    HANDLE _hStopEvent = NULL;
    UINT32 _lastSequence = 0;
    FrameSnapshot _frame;

    typedef HWND (WINAPI* CreateWindowInBand_t)(
        DWORD dwExStyle, ATOM atom, LPCWSTR lpWindowName, DWORD dwStyle,
        int X, int Y, int nWidth, int nHeight,
        HWND hWndParent, HMENU hMenu, HINSTANCE hInstance, LPVOID lpParam, DWORD dwBand);
    typedef BOOL (WINAPI* GetWindowBand_t)(HWND hwnd, DWORD* pdwBand);

    CreateWindowInBand_t _pfnCreateWindowInBand = nullptr;
    GetWindowBand_t      _pfnGetWindowBand = nullptr;

    HostWindowKind _windowKind = HOST_WINDOW_CANDIDATE;
    uint32_t _instanceId = 0;
    HWND _ownerOverride = NULL;
    CIPCClient* _pIPCClient = nullptr;

    CRITICAL_SECTION _rectLock{};
    std::vector<HostRenderHitRect> _hitRects;
    int32_t _frameX = 0;
    int32_t _frameY = 0;
    BOOL    _rectLockInit = FALSE;

    int  _lastHoverIndex = 0;
    BOOL _trackingMouse = FALSE;
    int  _pressedHit = 0;
    int  _lastScreenX = 0;
    int  _lastScreenY = 0;
    BOOL _hasScreenPos = FALSE;

    static LRESULT CALLBACK _WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);
};
