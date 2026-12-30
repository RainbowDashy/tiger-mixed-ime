// Modified 2026-12-14 for tiger-mixed-ime: isolate host window class name and
// skip sequence == 0 in-flight seqlock marker.
#include "HostWindow.h"
#include "FileLogger.h"
#include "HostBandPolicy.h"
#include "HostClickPolicy.h"
#include "HostMenuPolicy.h"
#include "IPCClient.h"
#include <climits>
#include <cstring>

#ifndef WHEEL_DELTA
#define WHEEL_DELTA 120
#endif
#ifndef WS_EX_LAYERED
#define WS_EX_LAYERED     0x00080000
#endif
#ifndef WS_EX_TOPMOST
#define WS_EX_TOPMOST     0x00000008
#endif
#ifndef WS_EX_TOOLWINDOW
#define WS_EX_TOOLWINDOW  0x00000080
#endif
#ifndef WS_EX_NOACTIVATE
#define WS_EX_NOACTIVATE  0x08000000
#endif

static_assert(wind::hostmenu::kCandidate == HOST_WINDOW_CANDIDATE, "HostMenuPolicy kind drift");
static_assert(wind::hostmenu::kMenuBase == HOST_WINDOW_MENU, "HostMenuPolicy kind drift");
static_assert(wind::hostmenu::kMenuLevels == HOST_MENU_LEVELS, "HostMenuPolicy kind drift");
static_assert(HOST_WINDOW_KIND_COUNT == HOST_WINDOW_MENU + HOST_MENU_LEVELS, "kind count drift");

static const wchar_t* HOST_WND_CLASS = L"TigerIMEHostCandidateWnd";
static ATOM s_hostWndClassAtom = 0;

CHostWindow::CHostWindow()
    : _lastHoverIndex(INT_MIN)
    , _pressedHit(INT_MIN)
{
    InitializeCriticalSection(&_rectLock);
    _rectLockInit = TRUE;
}

CHostWindow::~CHostWindow()
{
    Uninitialize();
    if (_rectLockInit)
    {
        DeleteCriticalSection(&_rectLock);
        _rectLockInit = FALSE;
    }
}

BOOL CHostWindow::_ResolveAPIs()
{
    HMODULE hUser32 = GetModuleHandleW(L"user32.dll");
    if (!hUser32)
        return FALSE;

    _pfnCreateWindowInBand = (CreateWindowInBand_t)GetProcAddress(hUser32, "CreateWindowInBand");
    _pfnGetWindowBand = (GetWindowBand_t)GetProcAddress(hUser32, "GetWindowBand");
    if (!_pfnCreateWindowInBand || !_pfnGetWindowBand)
    {
        WIND_LOG_WARN(L"HostWindow: CreateWindowInBand or GetWindowBand not found");
        return FALSE;
    }
    return TRUE;
}

namespace {
typedef BOOL (WINAPI* PfnGetWindowBand)(HWND hwnd, DWORD* pdwBand);

struct BandEnumData
{
    DWORD targetPID;
    PfnGetWindowBand pfnGetWindowBand;
    DWORD bestBand;
};

// Free CALLBACK function required for x86 stdcall WNDENUMPROC compatibility.
BOOL CALLBACK BandEnumProc(HWND hwnd, LPARAM lParam)
{
    auto* data = reinterpret_cast<BandEnumData*>(lParam);
    DWORD pid = 0;
    GetWindowThreadProcessId(hwnd, &pid);
    RECT rc = {};
    GetWindowRect(hwnd, &rc);
    if (pid == data->targetPID &&
        wind::hostband::CountsForHostBand(IsWindowVisible(hwnd) != FALSE, rc.right - rc.left, rc.bottom - rc.top))
    {
        DWORD b = 0;
        if (data->pfnGetWindowBand(hwnd, &b) && b > data->bestBand)
            data->bestBand = b;
    }
    return TRUE;
}
} // namespace

DWORD CHostWindow::GetForegroundHostBand()
{
    if (!_pfnGetWindowBand)
        return 0;
    HWND hwndFg = GetForegroundWindow();
    if (!hwndFg)
        return 0;
    DWORD fgPID = 0;
    GetWindowThreadProcessId(hwndFg, &fgPID);
    if (fgPID != GetCurrentProcessId())
        return 0;
    DWORD band = 0;
    return _pfnGetWindowBand(hwndFg, &band) ? band : 0;
}

DWORD CHostWindow::GetHostBand()
{
    DWORD fgBand = GetForegroundHostBand();
    if (fgBand > 1)
        return fgBand;

    DWORD focusRootBand = 0;
    if (_pfnGetWindowBand)
    {
        GUITHREADINFO gti = {};
        gti.cbSize = sizeof(gti);
        if (GetGUIThreadInfo(GetCurrentThreadId(), &gti))
        {
            HWND h = gti.hwndFocus ? gti.hwndFocus : gti.hwndActive;
            HWND root = h ? GetAncestor(h, GA_ROOT) : nullptr;
            DWORD b = 0;
            if (root && _pfnGetWindowBand(root, &b))
                focusRootBand = b;
        }
    }
    if (focusRootBand > 1)
        return wind::hostband::PickHostBand(fgBand, focusRootBand, 0);

    BandEnumData enumData = { GetCurrentProcessId(), _pfnGetWindowBand, 0 };
    EnumWindows(BandEnumProc, (LPARAM)&enumData);
    return wind::hostband::PickHostBand(fgBand, focusRootBand, enumData.bestBand);
}

LRESULT CALLBACK CHostWindow::_WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
    if (msg == WM_MOUSEACTIVATE)
        return MA_NOACTIVATE;

    CHostWindow* self = reinterpret_cast<CHostWindow*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (self != nullptr && self->_windowKind == HOST_WINDOW_CANDIDATE)
    {
        switch (msg)
        {
        case WM_LBUTTONDOWN:
            self->_OnMouseDown((int)(short)LOWORD(lParam), (int)(short)HIWORD(lParam));
            return 0;
        case WM_RBUTTONDOWN:
            self->_OnRightClick((int)(short)LOWORD(lParam), (int)(short)HIWORD(lParam));
            return 0;
        case WM_LBUTTONUP:
            self->_OnMouseUp((int)(short)LOWORD(lParam), (int)(short)HIWORD(lParam));
            return 0;
        case WM_CAPTURECHANGED:
            self->_pressedHit = INT_MIN;
            return 0;
        case WM_MOUSEMOVE:
            self->_OnMouseMove((int)(short)LOWORD(lParam), (int)(short)HIWORD(lParam));
            return 0;
        case WM_MOUSELEAVE:
            self->_OnMouseLeave();
            return 0;
        case WM_MOUSEWHEEL:
            self->_OnMouseWheel((int)(short)HIWORD(wParam));
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

void CHostWindow::_UpdateHitRects(const FrameSnapshot& frame)
{
    if (!_rectLockInit)
        return;

    EnterCriticalSection(&_rectLock);
    _frameX = frame.header.x;
    _frameY = frame.header.y;
    _hitRects = frame.rects;
    _lastHoverIndex = frame.header.renderedHoverIndex;
    LeaveCriticalSection(&_rectLock);
}

int CHostWindow::_HitTest(int clientX, int clientY)
{
    if (!_rectLockInit)
        return INT_MIN;

    int candidateHit = INT_MIN;
    int pageHit = INT_MIN;

    EnterCriticalSection(&_rectLock);
    for (const HostRenderHitRect& r : _hitRects)
    {
        if (clientX >= r.x && clientX < r.x + r.w &&
            clientY >= r.y && clientY < r.y + r.h)
        {
            if (r.index >= 0)
            {
                candidateHit = r.index;
                break;
            }
            if (pageHit == INT_MIN)
                pageHit = r.index;
        }
    }
    LeaveCriticalSection(&_rectLock);

    return (candidateHit != INT_MIN) ? candidateHit : pageHit;
}

void CHostWindow::_OnMouseDown(int clientX, int clientY)
{
    _pressedHit = _HitTest(clientX, clientY);
    if (_pressedHit != INT_MIN)
        SetCapture(_hwnd);
}

void CHostWindow::_OnMouseUp(int clientX, int clientY)
{
    const int pressed = _pressedHit;
    _pressedHit = INT_MIN;
    if (GetCapture() == _hwnd)
        ReleaseCapture();
    if (!IsWindowVisible(_hwnd))
        return;

    int hit = _HitTest(clientX, clientY);
    if (!wind::hostclick::SelectsOnRelease(pressed, hit) || _pIPCClient == nullptr)
        return;

    int32_t idx = (int32_t)hit;
    _pIPCClient->SendAsync(CMD_CANDIDATE_SELECT, &idx, sizeof(idx));
}

void CHostWindow::_OnRightClick(int clientX, int clientY)
{
    if (_pIPCClient == nullptr || !IsWindowVisible(_hwnd))
        return;
    POINT pt = { clientX, clientY };
    ClientToScreen(_hwnd, &pt);
    std::vector<uint8_t> payload = wind::hostband::EncodeExt(
        wind::hostmenu::kMenuOpenKind,
        wind::hostmenu::MenuOpenBody(_HitTest(clientX, clientY), pt.x, pt.y));
    _pIPCClient->SendAsync(CMD_EXT, payload.data(), (uint32_t)payload.size());
}

void CHostWindow::_OnMouseMove(int clientX, int clientY)
{
    if (!_trackingMouse)
    {
        TRACKMOUSEEVENT tme = { sizeof(TRACKMOUSEEVENT), TME_LEAVE, _hwnd, 0 };
        if (TrackMouseEvent(&tme))
            _trackingMouse = TRUE;
    }

    POINT pt = { clientX, clientY };
    ClientToScreen(_hwnd, &pt);
    if (_hasScreenPos && pt.x == _lastScreenX && pt.y == _lastScreenY)
        return;
    _lastScreenX = pt.x;
    _lastScreenY = pt.y;
    _hasScreenPos = TRUE;

    int hit = _HitTest(clientX, clientY);
    int hoverIndex = (hit >= 0) ? hit : (hit == -1 ? -2 : (hit == -2 ? -3 : -1));

    BOOL changed = TRUE;
    if (_rectLockInit) EnterCriticalSection(&_rectLock);
    if (hoverIndex == _lastHoverIndex)
        changed = FALSE;
    else
        _lastHoverIndex = hoverIndex;
    if (_rectLockInit) LeaveCriticalSection(&_rectLock);

    if (changed)
        _SendHover(hoverIndex);
}

void CHostWindow::_OnMouseLeave()
{
    _trackingMouse = FALSE;
    BOOL doSend = FALSE;
    if (_rectLockInit) EnterCriticalSection(&_rectLock);
    if (_lastHoverIndex != -1)
    {
        _lastHoverIndex = -1;
        doSend = TRUE;
    }
    if (_rectLockInit) LeaveCriticalSection(&_rectLock);
    if (doSend)
        _SendHover(-1);
}

void CHostWindow::_OnMouseWheel(int delta)
{
    if (delta == 0 || _pIPCClient == nullptr)
        return;
    int32_t raw = (int32_t)delta;
    _pIPCClient->SendAsync(CMD_CANDIDATE_SCROLL, &raw, sizeof(raw));
}

void CHostWindow::_SendHover(int index)
{
    if (_pIPCClient == nullptr)
        return;

    int32_t payload[4] = { (int32_t)index, 0, 0, 0 };
    if (index >= 0 && _rectLockInit)
    {
        EnterCriticalSection(&_rectLock);
        for (const HostRenderHitRect& r : _hitRects)
        {
            if (r.index == index)
            {
                payload[1] = _frameX + r.x + r.w / 2;
                payload[2] = _frameY + r.y + r.h + 2;
                payload[3] = _frameY + r.y - 2;
                break;
            }
        }
        LeaveCriticalSection(&_rectLock);
    }
    _pIPCClient->SendAsync(CMD_CANDIDATE_HOVER, payload, sizeof(payload));
}

BOOL CHostWindow::_CreateBandWindow(DWORD band)
{
    if (s_hostWndClassAtom == 0)
    {
        WNDCLASSEXW wc = { sizeof(WNDCLASSEXW) };
        wc.lpfnWndProc = _WndProc;
        wc.hInstance = g_hInstance;
        wc.lpszClassName = HOST_WND_CLASS;
        wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
        s_hostWndClassAtom = RegisterClassExW(&wc);
        if (s_hostWndClassAtom == 0)
        {
            WIND_LOG_ERROR_FMT(L"HostWindow: RegisterClassExW failed, err=%u", GetLastError());
            return FALSE;
        }
    }

    _wndClassAtom = s_hostWndClassAtom;
    const DWORD exStyle = WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
    const DWORD style = WS_POPUP;

    HWND owner = _ownerOverride;
    if (owner == NULL)
    {
        HWND hwndFg = GetForegroundWindow();
        if (hwndFg)
        {
            DWORD fgPID = 0;
            GetWindowThreadProcessId(hwndFg, &fgPID);
            if (fgPID == GetCurrentProcessId())
                owner = hwndFg;
        }
    }
    _hasOwner = (owner != NULL);

    _hwnd = _pfnCreateWindowInBand(
        exStyle, _wndClassAtom, L"", style, 0, 0, 1, 1,
        owner, NULL, g_hInstance, NULL, band);

    if (!_hwnd && band != 0)
    {
        WIND_LOG_WARN_FMT(L"HostWindow: CreateWindowInBand band=%u err=%u, retrying band=0",
                          band, GetLastError());
        band = 0;
        _hwnd = _pfnCreateWindowInBand(
            exStyle, _wndClassAtom, L"", style, 0, 0, 1, 1,
            owner, NULL, g_hInstance, NULL, band);
    }

    if (!_hwnd)
    {
        WIND_LOG_ERROR_FMT(L"HostWindow: CreateWindowInBand failed, band=%u, err=%u", band, GetLastError());
        return FALSE;
    }

    SetWindowLongPtrW(_hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));

    DWORD actualBand = 0;
    _pfnGetWindowBand(_hwnd, &actualBand);
    _currentBand = actualBand;
    WIND_LOG_INFO_FMT(L"HostWindow: Created Band window, hwnd=0x%p, band=%u, actual=%u",
                      _hwnd, band, actualBand);

    ShowWindow(_hwnd, SW_SHOWNA);
    return TRUE;
}

BOOL CHostWindow::Initialize(const wchar_t* shmName, const wchar_t* eventName, DWORD maxBufferSize,
                             uint32_t instanceId, CIPCClient* ipcClient, HostWindowKind kind, HWND ownerOverride)
{
    _windowKind = kind;
    _instanceId = instanceId;
    _ownerOverride = ownerOverride;
    _pIPCClient = ipcClient;

    if (!_ResolveAPIs())
        return FALSE;

    DWORD hostBand = GetHostBand();
    DWORD targetBand = (hostBand > 1) ? hostBand : 1;
    _probedHostBand = hostBand;
    _requestedBand = targetBand;

    _hSharedMem = OpenFileMappingW(FILE_MAP_READ, FALSE, shmName);
    if (!_hSharedMem)
    {
        WIND_LOG_ERROR_FMT(L"HostWindow: OpenFileMapping failed, err=%u", GetLastError());
        return FALSE;
    }

    _pSharedMem = MapViewOfFile(_hSharedMem, FILE_MAP_READ, 0, 0, maxBufferSize);
    if (!_pSharedMem)
    {
        WIND_LOG_ERROR_FMT(L"HostWindow: MapViewOfFile failed, err=%u", GetLastError());
        Uninitialize();
        return FALSE;
    }
    _maxBufferSize = maxBufferSize;

    _hEvent = OpenEventW(SYNCHRONIZE, FALSE, eventName);
    if (!_hEvent || !_CreateBandWindow(targetBand))
    {
        Uninitialize();
        return FALSE;
    }

    _hStopEvent = CreateEventW(NULL, TRUE, FALSE, NULL);
    _hThread = CreateThread(NULL, 0, _RenderThread, this, 0, NULL);
    if (!_hThread)
    {
        WIND_LOG_ERROR_FMT(L"HostWindow: CreateThread failed, err=%u", GetLastError());
        Uninitialize();
        return FALSE;
    }

    _active = TRUE;
    return TRUE;
}

void CHostWindow::Uninitialize()
{
    _active = FALSE;
    if (_hStopEvent) SetEvent(_hStopEvent);
    if (_hThread)
    {
        WaitForSingleObject(_hThread, 2000);
        CloseHandle(_hThread);
        _hThread = NULL;
    }
    if (_hStopEvent) { CloseHandle(_hStopEvent); _hStopEvent = NULL; }
    if (_hwnd)       { DestroyWindow(_hwnd);     _hwnd = NULL; }
    if (_pSharedMem) { UnmapViewOfFile(_pSharedMem); _pSharedMem = nullptr; }
    if (_hSharedMem) { CloseHandle(_hSharedMem); _hSharedMem = NULL; }
    if (_hEvent)     { CloseHandle(_hEvent);     _hEvent = NULL; }
    _wndClassAtom = 0;
    _lastSequence = 0;
}

DWORD WINAPI CHostWindow::_RenderThread(LPVOID param)
{
    static_cast<CHostWindow*>(param)->_RenderLoop();
    return 0;
}

void CHostWindow::_RenderLoop()
{
    HANDLE waitHandles[2] = { _hStopEvent, _hEvent };
    while (true)
    {
        DWORD result = WaitForMultipleObjects(2, waitHandles, FALSE, INFINITE);
        if (result != WAIT_OBJECT_0 + 1)
            break;

        if (!_pSharedMem || !_hwnd)
            continue;

        const uint8_t* shm = static_cast<const uint8_t*>(_pSharedMem);
        SharedRenderHeader hdr{};
        if (!wind::hostframe::TryCopyHeader(shm, hdr))
            continue;
        if (hdr.magic != SHARED_RENDER_MAGIC || hdr.sequence == 0 || hdr.sequence == _lastSequence)
            continue;

        const BOOL visible = (hdr.flags & SHARED_FLAG_VISIBLE) != 0;
        const BOOL forMe = (hdr.targetInstanceId == _instanceId);
        if (!visible || !forMe)
        {
            _lastSequence = hdr.sequence;
            _HideWindow();
            continue;
        }

        if (sizeof(SharedRenderHeader) + hdr.dataSize > _maxBufferSize || hdr.width == 0 || hdr.height == 0)
            continue;

        if (!wind::hostframe::CopyPayload(shm, _maxBufferSize, hdr, MAX_HOST_RENDER_RECTS, _frame))
            continue;

        _lastSequence = hdr.sequence;
        _RenderFrame(_frame);
    }
}

void CHostWindow::_RenderFrame(const FrameSnapshot& frame)
{
    _UpdateHitRects(frame);
    if (!_BlitLayered(_hwnd, &frame.header, frame.pixels.data()))
        return;

    const UINT flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW;
    SetWindowPos(_hwnd, HWND_TOPMOST, 0, 0, 0, 0, flags);
}

BOOL CHostWindow::_BlitLayered(HWND hwnd, const SharedRenderHeader* header, const void* pixels)
{
    HDC hdcScreen = GetDC(NULL);
    if (!hdcScreen) return FALSE;

    HDC hdcMem = CreateCompatibleDC(hdcScreen);
    if (!hdcMem)
    {
        ReleaseDC(NULL, hdcScreen);
        return FALSE;
    }

    BITMAPINFO bi = {};
    bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bi.bmiHeader.biWidth = (LONG)header->width;
    bi.bmiHeader.biHeight = -(LONG)header->height;
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;

    void* bits = nullptr;
    HBITMAP hBitmap = CreateDIBSection(hdcMem, &bi, DIB_RGB_COLORS, &bits, NULL, 0);
    if (!hBitmap || !bits)
    {
        if (hBitmap) DeleteObject(hBitmap);
        DeleteDC(hdcMem);
        ReleaseDC(NULL, hdcScreen);
        return FALSE;
    }

    HGDIOBJ oldBmp = SelectObject(hdcMem, hBitmap);
    memcpy(bits, pixels, header->dataSize);

    POINT ptSrc = { 0, 0 };
    POINT ptDst = { header->x, header->y };
    SIZE size = { (LONG)header->width, (LONG)header->height };
    BLENDFUNCTION blend = { AC_SRC_OVER, 0, 255, AC_SRC_ALPHA };

    BOOL ok = UpdateLayeredWindow(hwnd, hdcScreen, &ptDst, &size, hdcMem, &ptSrc, 0, &blend, ULW_ALPHA);
    if (!ok)
        WIND_LOG_WARN_FMT(L"HostWindow: UpdateLayeredWindow failed, err=%u", GetLastError());

    SelectObject(hdcMem, oldBmp);
    DeleteObject(hBitmap);
    DeleteDC(hdcMem);
    ReleaseDC(NULL, hdcScreen);
    return ok;
}

void CHostWindow::_HideWindow()
{
    if (_rectLockInit)
    {
        EnterCriticalSection(&_rectLock);
        _hitRects.clear();
        _lastHoverIndex = INT_MIN;
        LeaveCriticalSection(&_rectLock);
    }
    else
    {
        _lastHoverIndex = INT_MIN;
    }

    if (_hwnd && IsWindowVisible(_hwnd))
        ShowWindow(_hwnd, SW_HIDE);

    wind::hostframe::ReleaseBuffers(_frame);
}
