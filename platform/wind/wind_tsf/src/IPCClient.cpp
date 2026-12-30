#include "IPCClient.h"
#include "FileLogger.h"
#include "InstallPaths.h"
#include "InstallerGuard.h"
#include <cstdio>
#include <cstring>
#include <cwchar>

#pragma comment(lib, "advapi32.lib")

std::atomic<uint32_t> CIPCClient::s_instanceCounter{0};

namespace
{
// Bounds-checked little-endian binary reader (uses subtraction checks to prevent 32-bit wrap).
struct SpanReader
{
    const uint8_t* ptr = nullptr;
    size_t rem = 0;

    SpanReader(const uint8_t* data, size_t size) : ptr(data), rem(size) {}

    template <typename T>
    bool Read(T& out)
    {
        if (sizeof(T) > rem)
            return false;
        memcpy(&out, ptr, sizeof(T));
        ptr += sizeof(T);
        rem -= sizeof(T);
        return true;
    }

    bool Skip(size_t n)
    {
        if (n > rem)
            return false;
        ptr += n;
        rem -= n;
        return true;
    }

    bool ReadBytes(size_t n, const uint8_t*& outPtr)
    {
        if (n > rem)
            return false;
        outPtr = ptr;
        ptr += n;
        rem -= n;
        return true;
    }
};

uint64_t FiletimeToU64(const FILETIME& ft)
{
    return (static_cast<uint64_t>(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
}

bool IsOwnerAlive(const InstallerGuard::Owner& owner)
{
    HANDLE hProc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, owner.pid);
    if (hProc == NULL)
        return GetLastError() != ERROR_INVALID_PARAMETER;

    FILETIME create{}, exitTime{}, kernelTime{}, userTime{};
    const BOOL gotTimes = GetProcessTimes(hProc, &create, &exitTime, &kernelTime, &userTime);
    DWORD exitCode = 0;
    const BOOL gotCode = GetExitCodeProcess(hProc, &exitCode);
    CloseHandle(hProc);

    if (gotCode && exitCode != STILL_ACTIVE)
        return false;
    if (!gotTimes)
        return true;
    return FiletimeToU64(create) == owner.createTime;
}

bool IsPeerGoneError(DWORD error)
{
    return error == ERROR_NO_DATA || error == ERROR_BROKEN_PIPE || error == ERROR_PIPE_NOT_CONNECTED;
}

void AppendU32(std::vector<uint8_t>& frame, uint32_t value)
{
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&value);
    frame.insert(frame.end(), p, p + sizeof(value));
}

void AppendUtf8Section(std::vector<uint8_t>& frame, const wchar_t* text)
{
    std::string utf8;
    if (text != nullptr && text[0] != L'\0')
    {
        int n = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
        if (n > 1)
        {
            utf8.resize(static_cast<size_t>(n - 1));
            WideCharToMultiByte(CP_UTF8, 0, text, -1, &utf8[0], n, nullptr, nullptr);
        }
    }
    AppendU32(frame, static_cast<uint32_t>(utf8.size()));
    frame.insert(frame.end(), utf8.begin(), utf8.end());
}

void LogConnectHostDiag(const wchar_t* tag)
{
    WindHostProcessInfo currentHost;
    std::wstring curPrefix = std::wstring(tag) + L".current_host";
    std::wstring fgPrefix  = std::wstring(tag) + L".foreground_host";
    if (WindQueryCurrentProcessInfo(&currentHost))
        WindLogHostProcessInfo(4, curPrefix.c_str(), currentHost);
    WindLogForegroundProcessInfo(4, fgPrefix.c_str());
}
} // namespace

CIPCClient::CIPCClient()
    : _clientToken((static_cast<uint64_t>(GetCurrentProcessId()) << 32) | static_cast<uint32_t>(++s_instanceCounter))
{
    _hEvent = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (_hEvent == NULL)
        WIND_LOG_ERROR_FMT(L"IPC: CreateEvent(overlapped) failed: %lu", GetLastError());

    InitializeCriticalSection(&_asyncLock);

    _hStopEvent = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (_hStopEvent == NULL)
        WIND_LOG_ERROR_FMT(L"IPC: CreateEvent(stop) failed: %lu", GetLastError());
}

CIPCClient::~CIPCClient()
{
    StopAsyncReader();
    Disconnect();

    if (_hEvent != NULL)
    {
        CloseHandle(_hEvent);
        _hEvent = NULL;
    }
    if (_hStopEvent != NULL)
    {
        CloseHandle(_hStopEvent);
        _hStopEvent = NULL;
    }
    DeleteCriticalSection(&_asyncLock);
}

std::wstring CIPCClient::_Utf8ToWide(const char* utf8, size_t length)
{
    if (length == 0 || utf8 == nullptr)
        return L"";
    int wideSize = MultiByteToWideChar(CP_UTF8, 0, utf8, static_cast<int>(length), nullptr, 0);
    if (wideSize <= 0)
        return L"";
    std::wstring result(static_cast<size_t>(wideSize), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8, static_cast<int>(length), &result[0], wideSize);
    return result;
}

// ============================================================================
// Circuit breaker
// ============================================================================

void CIPCClient::_RecordSuccess()
{
    _consecutiveFailures = 0;
    if (_circuitState != CircuitState::Closed)
    {
        WIND_LOG_INFO(L"IPC: circuit breaker closed (service recovered)");
        _circuitState = CircuitState::Closed;
    }
}

void CIPCClient::_RecordFailure()
{
    _consecutiveFailures++;
    _lastFailureTime = GetTickCount();
    if (_consecutiveFailures >= IPCConfig::MAX_CONSECUTIVE_FAILURES && _circuitState != CircuitState::Open)
    {
        WIND_LOG_ERROR_FMT(L"IPC: circuit breaker OPEN after %d failures", _consecutiveFailures);
        _circuitState = CircuitState::Open;
    }
}

BOOL CIPCClient::_ShouldAttemptOperation()
{
    if (_circuitState == CircuitState::Open)
    {
        if (GetTickCount() - _lastFailureTime < IPCConfig::CIRCUIT_RESET_INTERVAL_MS)
            return FALSE;
        WIND_LOG_INFO(L"IPC: circuit breaker half-open, retrying");
        _circuitState = CircuitState::HalfOpen;
        _serviceStartAttempted = FALSE;
    }
    return TRUE;
}

void CIPCClient::ResetCircuitBreaker()
{
    _consecutiveFailures = 0;
    _circuitState = CircuitState::Closed;
    _serviceStartAttempted = FALSE;
}

BOOL CIPCClient::_EnsureConnected()
{
    return _ShouldAttemptOperation() && (IsConnected() || Connect());
}

BOOL CIPCClient::IsServiceAvailable()
{
    return _EnsureConnected();
}

// ============================================================================
// Overlapped I/O helpers
// ============================================================================

BOOL CIPCClient::_WriteWithTimeout(const void* data, DWORD size, DWORD timeoutMs)
{
    if (_hPipe == INVALID_HANDLE_VALUE || _hEvent == NULL)
        return FALSE;

    OVERLAPPED overlapped = {};
    overlapped.hEvent = _hEvent;
    ResetEvent(_hEvent);

    DWORD bytesWritten = 0;
    _lastWriteError = ERROR_SUCCESS;
    if (WriteFile(_hPipe, data, size, &bytesWritten, &overlapped))
        return bytesWritten == size;

    DWORD error = GetLastError();
    if (error != ERROR_IO_PENDING)
    {
        _lastWriteError = error;
        WIND_LOG_ERROR_FMT(L"IPC: WriteFile failed: %lu", error);
        return FALSE;
    }

    DWORD waitResult = WaitForSingleObject(_hEvent, timeoutMs);
    if (waitResult != WAIT_OBJECT_0)
    {
        _lastWriteError = (waitResult == WAIT_TIMEOUT) ? ERROR_TIMEOUT : GetLastError();
        WIND_LOG_ERROR_FMT(L"IPC: Write wait failed: %lu", _lastWriteError);
        CancelIo(_hPipe);
        return FALSE;
    }

    if (!GetOverlappedResult(_hPipe, &overlapped, &bytesWritten, FALSE))
    {
        _lastWriteError = GetLastError();
        WIND_LOG_ERROR_FMT(L"IPC: Write GetOverlappedResult failed: %lu", _lastWriteError);
        return FALSE;
    }

    return bytesWritten == size;
}

BOOL CIPCClient::_ReadWithTimeout(void* buffer, DWORD size, DWORD* bytesRead, DWORD timeoutMs)
{
    if (_hPipe == INVALID_HANDLE_VALUE || _hEvent == NULL)
        return FALSE;

    OVERLAPPED overlapped = {};
    overlapped.hEvent = _hEvent;
    ResetEvent(_hEvent);

    *bytesRead = 0;
    if (ReadFile(_hPipe, buffer, size, bytesRead, &overlapped))
        return TRUE;

    DWORD error = GetLastError();
    if (error != ERROR_IO_PENDING)
    {
        WIND_LOG_DEBUG_FMT(L"IPC: ReadFile failed: %lu", error);
        return FALSE;
    }

    DWORD waitResult = WaitForSingleObject(_hEvent, timeoutMs);
    if (waitResult != WAIT_OBJECT_0)
    {
        WIND_LOG_ERROR_FMT(L"IPC: Read wait failed: %lu", waitResult == WAIT_TIMEOUT ? ERROR_TIMEOUT : GetLastError());
        CancelIo(_hPipe);
        return FALSE;
    }

    if (!GetOverlappedResult(_hPipe, &overlapped, bytesRead, FALSE))
    {
        WIND_LOG_ERROR_FMT(L"IPC: Read GetOverlappedResult failed: %lu", GetLastError());
        return FALSE;
    }

    return TRUE;
}

// ============================================================================
// Service launch & installer guard
// ============================================================================

bool CIPCClient::_InstallerGuardBlocks()
{
    HKEY hKey = NULL;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, WIND_APP_REGKEY, 0, KEY_READ | KEY_WOW64_64KEY, &hKey) != ERROR_SUCCESS)
        return false;

    WCHAR flag[8] = {};
    DWORD flagSize = sizeof(flag);
    DWORD flagType = REG_SZ;
    const LSTATUS flagStatus = RegQueryValueExW(
        hKey, L"InstallerRunning", nullptr, &flagType, reinterpret_cast<LPBYTE>(flag), &flagSize);
    const bool hasFlag = (flagStatus == ERROR_SUCCESS && flag[0] == L'1') || flagStatus == ERROR_MORE_DATA;

    InstallerGuard::Owner owner;
    bool hasOwner = false;
    uint64_t keyWriteFt = 0;
    if (hasFlag)
    {
        WCHAR ownerBuf[64] = {};
        DWORD ownerSize = sizeof(ownerBuf) - sizeof(WCHAR);
        DWORD ownerType = REG_SZ;
        if (RegQueryValueExW(hKey, L"InstallerRunningOwner", nullptr, &ownerType,
                             reinterpret_cast<LPBYTE>(ownerBuf), &ownerSize) == ERROR_SUCCESS)
        {
            ownerBuf[ARRAYSIZE(ownerBuf) - 1] = L'\0';
            hasOwner = InstallerGuard::ParseOwner(ownerBuf, &owner);
        }
        if (!hasOwner)
        {
            FILETIME ftWrite{};
            if (RegQueryInfoKeyW(hKey, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, nullptr, nullptr, &ftWrite) == ERROR_SUCCESS)
                keyWriteFt = FiletimeToU64(ftWrite);
        }
    }
    RegCloseKey(hKey);

    if (!hasFlag)
        return false;

    FILETIME nowRaw{};
    GetSystemTimeAsFileTime(&nowRaw);
    const uint64_t nowFt = FiletimeToU64(nowRaw);

    bool ownerAlive = false;
    bool staleByAge = false;
    bool ownerHardStale = false;
    if (hasOwner)
    {
        ownerHardStale = InstallerGuard::IsOwnerHardStale(owner.createTime, nowFt);
        ownerAlive = IsOwnerAlive(owner);
    }
    else
    {
        staleByAge = keyWriteFt != 0 && InstallerGuard::IsStaleByAge(keyWriteFt, nowFt);
    }

    return InstallerGuard::ShouldBlockStart(true, hasOwner, ownerAlive, staleByAge, ownerHardStale);
}

BOOL CIPCClient::_StartService()
{
    WIND_LOG_INFO(L"IPC: attempting to start service");
    if (_InstallerGuardBlocks())
    {
        WIND_LOG_INFO(L"IPC: InstallerRunning guard active, skipping launch");
        return FALSE;
    }

    WCHAR baseDir[MAX_PATH];
    if (!WindResolveInstallRoot(baseDir, ARRAYSIZE(baseDir)))
    {
        WIND_LOG_ERROR(L"IPC: failed to resolve app base dir");
        return FALSE;
    }

    // Portable mode stopped=1 marker guard.
    static const WCHAR* const kMarkerNames[] = { L"portable_mode", L"wind_portable_mode" };
    for (size_t i = 0; i < ARRAYSIZE(kMarkerNames); ++i)
    {
        WCHAR markerPath[MAX_PATH];
        _snwprintf_s(markerPath, _countof(markerPath), _TRUNCATE, L"%ls\\%ls", baseDir, kMarkerNames[i]);
        HANDLE hFile = CreateFileW(markerPath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE)
            continue;
        char buf[256] = {};
        DWORD bytesRead = 0;
        ReadFile(hFile, buf, sizeof(buf) - 1, &bytesRead, nullptr);
        CloseHandle(hFile);
        buf[bytesRead] = '\0';
        if (strstr(buf, "stopped=1") != nullptr)
        {
            WIND_LOG_INFO(L"IPC: portable stopped=1 marker present, skipping launch");
            return FALSE;
        }
        break;
    }

    WCHAR exePath[MAX_PATH];
    _snwprintf_s(exePath, _countof(exePath), _TRUNCATE, L"%ls\\%ls", baseDir, WIND_SERVICE_EXE);

    WCHAR cmdLine[MAX_PATH + 32];
#ifdef WIND_DEV_VARIANT
    _snwprintf_s(cmdLine, _countof(cmdLine), _TRUNCATE, L"\"%ls\" --dev", exePath);
#else
    _snwprintf_s(cmdLine, _countof(cmdLine), _TRUNCATE, L"\"%ls\"", exePath);
#endif

    STARTUPINFOW si = { sizeof(STARTUPINFOW) };
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi = {};
    const DWORD flags = CREATE_NEW_CONSOLE | CREATE_DEFAULT_ERROR_MODE;

    WCHAR cmdFirst[MAX_PATH + 32];
    wcscpy_s(cmdFirst, cmdLine);
    if (!CreateProcessW(exePath, cmdFirst, nullptr, nullptr, FALSE,
                        flags | CREATE_BREAKAWAY_FROM_JOB, nullptr, baseDir, &si, &pi))
    {
        WCHAR cmdRetry[MAX_PATH + 32];
        wcscpy_s(cmdRetry, cmdLine);
        if (!CreateProcessW(exePath, cmdRetry, nullptr, nullptr, FALSE,
                            flags, nullptr, baseDir, &si, &pi))
        {
            WIND_LOG_ERROR_FMT(L"IPC: CreateProcessW failed: %lu", GetLastError());
            return FALSE;
        }
    }

    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    WIND_LOG_INFO(L"IPC: service started");
    return TRUE;
}

// ============================================================================
// Connection management
// ============================================================================

BOOL CIPCClient::Connect()
{
    if (_hPipe != INVALID_HANDLE_VALUE)
        return TRUE;
    if (!_ShouldAttemptOperation())
        return FALSE;

    DWORD lastError = ERROR_SUCCESS;
    for (int attempt = 0; attempt < 3; ++attempt)
    {
        if (!WaitNamedPipeW(PIPE_NAME, IPCConfig::CONNECT_TIMEOUT_MS))
        {
            lastError = GetLastError();
            if (lastError == ERROR_FILE_NOT_FOUND)
            {
                if (!_serviceStartAttempted)
                {
                    _serviceStartAttempted = TRUE;
                    if (_StartService())
                    {
                        Sleep(500);
                        continue;
                    }
                }
                break;
            }
            if (lastError == ERROR_SEM_TIMEOUT)
                continue;
        }

        _hPipe = CreateFileW(PIPE_NAME, GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                             OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
        if (_hPipe != INVALID_HANDLE_VALUE)
        {
            DWORD mode = PIPE_READMODE_MESSAGE;
            SetNamedPipeHandleState(_hPipe, &mode, nullptr, nullptr);
            WIND_LOG_INFO_FMT(L"IPC: connected (v%d.%d)", PROTOCOL_VERSION >> 12, PROTOCOL_VERSION & 0xFFF);
            _RecordSuccess();
            _needsStateSync = TRUE;
            _stateEstablished = FALSE;
            _pipeWritten = FALSE;
            return TRUE;
        }

        lastError = GetLastError();
        if (lastError == ERROR_ACCESS_DENIED)
            LogConnectHostDiag(L"compat.ipc_connect_access_denied");
        if (lastError == ERROR_PIPE_BUSY)
        {
            Sleep(50);
            continue;
        }
        break;
    }

    if (lastError == ERROR_PIPE_BUSY)
        WIND_LOG_INFO_FMT(L"IPC: connect busy (pipe=%ls)", PIPE_NAME);
    else
        WIND_LOG_ERROR_FMT(L"IPC: connect failed (pipe=%ls, err=%lu)", PIPE_NAME, lastError);
    LogConnectHostDiag(L"compat.ipc_connect_failed");

    if (!(_pipeBusyExempt && lastError == ERROR_PIPE_BUSY))
        _RecordFailure();
    return FALSE;
}

void CIPCClient::Disconnect()
{
    if (_hPipe != INVALID_HANDLE_VALUE)
    {
        CancelIo(_hPipe);
        CloseHandle(_hPipe);
        _hPipe = INVALID_HANDLE_VALUE;
        _stateEstablished = FALSE;
    }
}

BOOL CIPCClient::DiscardStaleConnection()
{
    if (_hPipe == INVALID_HANDLE_VALUE)
        return FALSE;
    DWORD avail = 0;
    if (PeekNamedPipe(_hPipe, nullptr, 0, nullptr, &avail, nullptr))
        return FALSE;
    WIND_LOG_INFO_FMT(L"IPC: stale main pipe (peek err=%lu), dropping", GetLastError());
    Disconnect();
    return TRUE;
}

void CIPCClient::_DrainStaleData()
{
    if (_hPipe == INVALID_HANDLE_VALUE)
        return;
    DWORD avail = 0;
    if (!PeekNamedPipe(_hPipe, nullptr, 0, nullptr, &avail, nullptr) || avail == 0)
        return;

    WIND_LOG_ERROR_FMT(L"IPC: draining %lu stale bytes before send", avail);
    std::vector<uint8_t> discard(IPCConfig::PIPE_BUFFER_SIZE);
    for (int i = 0; i < 16; ++i)
    {
        DWORD bytesRead = 0;
        if (!_ReadWithTimeout(discard.data(), static_cast<DWORD>(discard.size()), &bytesRead, 50) ||
            !PeekNamedPipe(_hPipe, nullptr, 0, nullptr, &avail, nullptr))
        {
            Disconnect();
            return;
        }
        if (avail == 0)
            return;
    }
    Disconnect();
}

// ============================================================================
// Binary framing & sending
// ============================================================================

BOOL CIPCClient::_SendBinaryMessage(uint16_t command, const void* payload, uint32_t payloadSize, bool async)
{
    _DrainStaleData();
    if (_hPipe == INVALID_HANDLE_VALUE && !Connect())
        return FALSE;

    IpcHeader header;
    header.version = async ? (PROTOCOL_VERSION | ASYNC_FLAG) : PROTOCOL_VERSION;
    header.command = command;
    header.length = payloadSize;

    std::vector<uint8_t> buffer(sizeof(header) + payloadSize);
    memcpy(buffer.data(), &header, sizeof(header));
    if (payloadSize > 0 && payload != nullptr)
        memcpy(buffer.data() + sizeof(header), payload, payloadSize);

    const BOOL reusedPipe = _pipeWritten;
    BOOL written = _WriteWithTimeout(buffer.data(), static_cast<DWORD>(buffer.size()), IPCConfig::WRITE_TIMEOUT_MS);

    // Self-heal a stale handle left over after service restart (not counted against circuit breaker).
    if (!written && reusedPipe && IsPeerGoneError(_lastWriteError))
    {
        const DWORD staleErr = _lastWriteError;
        Disconnect();
        if (!Connect())
        {
            WIND_LOG_WARN_FMT(L"IPC: stale pipe (err=%lu), reconnect failed cmd=0x%04X", staleErr, command);
            return FALSE;
        }
        written = _WriteWithTimeout(buffer.data(), static_cast<DWORD>(buffer.size()), IPCConfig::WRITE_TIMEOUT_MS);
        if (written)
            WIND_LOG_INFO_FMT(L"IPC: stale pipe (err=%lu), reconnected & resent cmd=0x%04X", staleErr, command);
        else
            WIND_LOG_WARN_FMT(L"IPC: stale pipe (err=%lu), resend failed cmd=0x%04X", staleErr, command);
    }

    if (!written)
    {
        _RecordFailure();
        Disconnect();
        return FALSE;
    }

    _pipeWritten = TRUE;
    _RecordSuccess();
    return TRUE;
}

BOOL CIPCClient::SendAsync(uint16_t command, const void* payload, uint32_t size)
{
    return _EnsureConnected() && _SendBinaryMessage(command, payload, size, true);
}

BOOL CIPCClient::SendKeyEvent(uint32_t keyCode, uint32_t scanCode, uint32_t modifiers, uint8_t eventType,
                              uint8_t toggles, uint16_t eventSeq, uint16_t prevChar)
{
    if (!_EnsureConnected())
        return FALSE;

    KeyPayload payload = {};
    payload.keyCode = keyCode;
    payload.scanCode = scanCode;
    payload.modifiers = modifiers;
    payload.eventType = eventType;
    payload.toggles = toggles;
    payload.eventSeq = eventSeq;
    payload.prevChar = prevChar;
    payload.seqChar = 0;

    if (!_SendBinaryMessage(CMD_KEY_EVENT, &payload, sizeof(payload)))
        return FALSE;
    _stateEstablished = TRUE;
    return TRUE;
}

BOOL CIPCClient::SendCaretUpdate(int x, int y, int height, int compositionStartX, int compositionStartY,
                                 int source,
                                 int compRectLeft, int compRectTop, int compRectRight, int compRectBottom)
{
    if (!_EnsureConnected())
        return FALSE;

    CaretPayloadV3 payload = {};
    payload.caret.x = x;
    payload.caret.y = y;
    payload.caret.height = height;
    payload.caret.compositionStartX = compositionStartX;
    payload.caret.compositionStartY = compositionStartY;
    payload.source = source;
    payload.compRectLeft = compRectLeft;
    payload.compRectTop = compRectTop;
    payload.compRectRight = compRectRight;
    payload.compRectBottom = compRectBottom;

    return _SendBinaryMessage(CMD_CARET_UPDATE, &payload, sizeof(payload), true);
}

BOOL CIPCClient::SendCaretPending()
{
    return _EnsureConnected() && _SendBinaryMessage(CMD_CARET_PENDING, nullptr, 0, true);
}

BOOL CIPCClient::SendCaretProbe(int x, int y, int height, int compositionStartX, int compositionStartY,
                                int source)
{
    if (!_EnsureConnected())
        return FALSE;

    CaretPayloadV2 payload = {};
    payload.caret.x = x;
    payload.caret.y = y;
    payload.caret.height = height;
    payload.caret.compositionStartX = compositionStartX;
    payload.caret.compositionStartY = compositionStartY;
    payload.source = source;

    return _SendBinaryMessage(CMD_CARET_PROBE, &payload, sizeof(payload), true);
}

BOOL CIPCClient::SendSelectionChanged(uint16_t prevChar)
{
    if (!_EnsureConnected())
        return FALSE;
    SelectionChangedPayload payload = { prevChar, 0 };
    return _SendBinaryMessage(CMD_SELECTION_CHANGED, &payload, sizeof(payload), true);
}

BOOL CIPCClient::SendFocusLost(uint8_t reason)
{
    if (!IsConnected())
        return FALSE;
    FocusLostPayload payload = { _clientToken, reason };
    return _SendBinaryMessage(CMD_FOCUS_LOST, &payload, sizeof(payload), true);
}

BOOL CIPCClient::SendFocusGained(int caretX, int caretY, int caretHeight, UINT64 inputScopeMask,
                                 bool disabled, uint8_t reason, int caretSource,
                                 const wchar_t* windowClass)
{
    if (!_EnsureConnected())
        return FALSE;

    FocusGainedPayload payload = {};
    payload.caret.x = caretX;
    payload.caret.y = caretY;
    payload.caret.height = caretHeight;
    payload.clientToken = _clientToken;
    payload.inputScopeMask = inputScopeMask;
    payload.disabled = disabled ? 1 : 0;
    payload.reason = reason;
    payload.caretSource = (caretSource >= 0 && caretSource <= CARET_SRC_IMM_CANDIDATE_FORM)
                              ? static_cast<uint8_t>(caretSource)
                              : static_cast<uint8_t>(CARET_SRC_UNKNOWN);

    // Wire layout: [FocusGainedPayload 39B][bundleIdLen=0][windowClassLen + utf8][windowTitleLen=0].
    std::vector<uint8_t> frame(sizeof(payload));
    memcpy(frame.data(), &payload, sizeof(payload));
    AppendU32(frame, 0); // bundleId (macOS only)
    AppendUtf8Section(frame, windowClass);
    AppendU32(frame, 0); // windowTitle (unused)

    if (!_SendBinaryMessage(CMD_FOCUS_GAINED, frame.data(), static_cast<uint32_t>(frame.size()), false))
        return FALSE;
    _stateEstablished = TRUE;

    ServiceResponse response;
    if (ReceiveResponse(response) && response.type == ResponseType::StatusUpdate)
    {
        if (auto mpCb = _CopyCb(_modePushCallback))
            mpCb(response.IsChineseMode(), response.IsFullWidth(), response.IsChinesePunct());
    }
    return TRUE;
}

BOOL CIPCClient::SendInputStateReport(uint32_t pid, bool disabled, uint8_t reason, uint64_t inputScopeMask)
{
    if (!IsConnected())
        return FALSE;
    InputStateReportPayload payload = {};
    payload.pid = pid;
    payload.disabled = disabled ? 1 : 0;
    payload.reason = reason;
    payload.inputScopeMask = inputScopeMask;
    return _SendBinaryMessage(CMD_INPUT_STATE_REPORT, &payload, sizeof(payload), true);
}

BOOL CIPCClient::SendCompositionTerminated()
{
    return IsConnected() && _SendBinaryMessage(CMD_COMPOSITION_TERMINATED, nullptr, 0, true);
}

BOOL CIPCClient::SendIMEDeactivated()
{
    if (!IsConnected())
        return FALSE;
    ClientTokenPayload payload = { _clientToken };
    return _SendBinaryMessage(CMD_IME_DEACTIVATED, &payload, sizeof(payload), true);
}

BOOL CIPCClient::SendIMEActivated()
{
    if (!_EnsureConnected())
        return FALSE;
    IMEActivatedPayload payload = { _clientToken };
    if (!_SendBinaryMessage(CMD_IME_ACTIVATED, &payload, sizeof(payload), true))
        return FALSE;
    _stateEstablished = TRUE;
    return TRUE;
}

BOOL CIPCClient::SendHostRenderRequest(ServiceResponse& response)
{
    if (!_ShouldAttemptOperation() || !IsConnected())
        return FALSE;
    const uint32_t caps = 0; // pass-through decor layer removed
    return _SendBinaryMessage(CMD_HOST_RENDER_REQUEST, &caps, sizeof(caps)) && ReceiveResponse(response);
}

BOOL CIPCClient::SendSystemModeSwitch(bool chineseMode, ModeSwitchSource source, bool ctrlHeld,
                                      ServiceResponse& response)
{
    if (!_EnsureConnected())
        return FALSE;
    uint32_t flags = static_cast<uint32_t>(source) << MODE_SWITCH_SOURCE_SHIFT;
    if (chineseMode) flags |= STATUS_CHINESE_MODE;
    if (ctrlHeld)    flags |= MODE_SWITCH_CTRL_HELD;
    return _SendBinaryMessage(CMD_SYSTEM_MODE_SWITCH, &flags, sizeof(flags)) && ReceiveResponse(response);
}

BOOL CIPCClient::SendToggleMode(ServiceResponse& response)
{
    return _EnsureConnected() && _SendBinaryMessage(CMD_TOGGLE_MODE, nullptr, 0) && ReceiveResponse(response);
}

// ============================================================================
// Binary receiving & parsing
// ============================================================================

BOOL CIPCClient::_ReceiveBinaryMessage(IpcHeader& header, std::vector<uint8_t>& payload)
{
    std::vector<uint8_t> messageBuffer(IPCConfig::PIPE_BUFFER_SIZE);
    DWORD bytesRead = 0;
    if (!_ReadWithTimeout(messageBuffer.data(), static_cast<DWORD>(messageBuffer.size()),
                          &bytesRead, IPCConfig::READ_TIMEOUT_MS) ||
        bytesRead < sizeof(IpcHeader))
    {
        _RecordFailure();
        Disconnect();
        return FALSE;
    }

    memcpy(&header, messageBuffer.data(), sizeof(IpcHeader));
    if ((header.version >> 12) != (PROTOCOL_VERSION >> 12) ||
        header.length > IPCConfig::MAX_MESSAGE_SIZE ||
        header.length > bytesRead - sizeof(IpcHeader))
    {
        WIND_LOG_ERROR_FMT(L"IPC: invalid reply header ver=0x%04X cmd=0x%04X len=%u got=%lu",
                           header.version, header.command, header.length, bytesRead);
        _RecordFailure();
        Disconnect();
        return FALSE;
    }

    if (header.length > 0)
        payload.assign(messageBuffer.begin() + sizeof(IpcHeader),
                       messageBuffer.begin() + sizeof(IpcHeader) + header.length);
    else
        payload.clear();

    _RecordSuccess();
    return TRUE;
}

BOOL CIPCClient::ReceiveResponse(ServiceResponse& response)
{
    IpcHeader header;
    std::vector<uint8_t> payload;
    return _ReceiveBinaryMessage(header, payload) && _ParseResponse(header, payload, response);
}

BOOL CIPCClient::_ParseResponse(const IpcHeader& header, const std::vector<uint8_t>& payload,
                                ServiceResponse& response)
{
    response = ServiceResponse();
    SpanReader r(payload.data(), payload.size());

    switch (header.command)
    {
    case CMD_ACK:
        response.type = ResponseType::Ack;
        return TRUE;

    case CMD_PASS_THROUGH:
        response.type = ResponseType::PassThrough;
        return TRUE;

    case CMD_CONSUMED:
        response.type = ResponseType::Consumed;
        return TRUE;

    case CMD_CLEAR_COMPOSITION:
        response.type = ResponseType::ClearComposition;
        return TRUE;

    case CMD_MODE_PUSH:
    {
        response.type = ResponseType::StatusUpdate;
        uint32_t flags = 0;
        if (r.Read(flags))
        {
            response.statusFlags = flags;
            response.chineseMode = (flags & STATUS_CHINESE_MODE) != 0;
        }
        return TRUE;
    }

    case CMD_COMMIT_TEXT:
    {
        CommitTextHeader h = {};
        if (!r.Read(h))
            return FALSE;
        response.type = ResponseType::CommitText;
        response.modeChanged = (h.flags & COMMIT_FLAG_MODE_CHANGED) != 0;
        response.chineseMode = (h.flags & COMMIT_FLAG_CHINESE_MODE) != 0;
        response.restartComposition = (h.flags & COMMIT_FLAG_HAS_NEW_COMPOSITION) != 0;

        const uint8_t* textPtr = nullptr;
        if (r.ReadBytes(h.textLength, textPtr))
        {
            if (h.textLength > 0)
                response.text = _Utf8ToWide(reinterpret_cast<const char*>(textPtr), h.textLength);
            const uint8_t* compPtr = nullptr;
            if (response.restartComposition && h.compositionLength > 0 && r.ReadBytes(h.compositionLength, compPtr))
                response.newComposition = _Utf8ToWide(reinterpret_cast<const char*>(compPtr), h.compositionLength);
        }
        return TRUE;
    }

    case CMD_UPDATE_COMPOSITION:
    {
        CompositionHeader h = {};
        if (!r.Read(h))
            return FALSE;
        response.type = ResponseType::UpdateComposition;
        response.caretPos = h.caretPos;
        if (r.rem > 0)
            response.composition = _Utf8ToWide(reinterpret_cast<const char*>(r.ptr), r.rem);
        return TRUE;
    }

    case CMD_STATUS_UPDATE:
    case CMD_ACTIVATION_STATUS_PUSH:
    case CMD_STATE_PUSH:
    {
        StatusHeader h = {};
        if (!r.Read(h))
            return FALSE;
        response.type = ResponseType::StatusUpdate;
        response.statusFlags = h.flags;
        response.chineseMode = (h.flags & STATUS_CHINESE_MODE) != 0;

        const uint64_t totalHotkeys = static_cast<uint64_t>(h.keyDownCount) + h.keyUpCount;
        if (totalHotkeys <= r.rem / sizeof(uint32_t))
        {
            r.Skip(static_cast<size_t>(h.keyDownCount) * sizeof(uint32_t));
            if (header.command != CMD_STATE_PUSH && h.keyUpCount > 0)
            {
                response.keyUpHotkeys.resize(h.keyUpCount);
                memcpy(response.keyUpHotkeys.data(), r.ptr, static_cast<size_t>(h.keyUpCount) * sizeof(uint32_t));
            }
            r.Skip(static_cast<size_t>(h.keyUpCount) * sizeof(uint32_t));
            if (r.rem > 0)
                response.iconLabel = _Utf8ToWide(reinterpret_cast<const char*>(r.ptr), r.rem);
        }
        return TRUE;
    }

    case CMD_HOST_RENDER_SETUP:
    {
        uint32_t instanceId = 0, entryCount = 0;
        if (!r.Read(instanceId) || !r.Read(entryCount))
            return FALSE;
        response.type = ResponseType::HostRenderSetup;
        response.hostRenderInstanceId = instanceId;

        for (uint32_t i = 0; i < entryCount; ++i)
        {
            HostRenderSetupEntryHeader eh = {};
            if (!r.Read(eh))
                return FALSE;
            HostRenderSetupInfo info;
            info.windowKind = eh.windowKind;
            info.maxBufferSize = eh.maxBufferSize;
            const uint8_t* p = nullptr;
            if (eh.shmNameLen > 0 && r.ReadBytes(eh.shmNameLen, p))
                info.shmName = _Utf8ToWide(reinterpret_cast<const char*>(p), eh.shmNameLen);
            if (eh.eventNameLen > 0 && r.ReadBytes(eh.eventNameLen, p))
                info.eventName = _Utf8ToWide(reinterpret_cast<const char*>(p), eh.eventNameLen);
            response.hostRenderSetups.push_back(info);
            if (info.windowKind == HOST_WINDOW_CANDIDATE)
            {
                response.shmName = info.shmName;
                response.eventName = info.eventName;
                response.maxBufferSize = info.maxBufferSize;
            }
        }
        return TRUE;
    }

    default:
        WIND_LOG_ERROR_FMT(L"IPC: unknown response cmd=0x%04X", header.command);
        response.type = ResponseType::Error;
        return FALSE;
    }
}

// ============================================================================
// Push pipe & async reader thread
// ============================================================================

BOOL CIPCClient::_ConnectPushPipe(DWORD waitTimeoutMs, bool checkStopEvent)
{
    for (int attempt = 0; attempt < 3; ++attempt)
    {
        if (checkStopEvent && WaitForSingleObject(_hStopEvent, 0) == WAIT_OBJECT_0)
            return FALSE;

        if (!WaitNamedPipeW(PUSH_PIPE_NAME, waitTimeoutMs))
        {
            DWORD err = GetLastError();
            if (err == ERROR_FILE_NOT_FOUND)
                Sleep(200);
            continue;
        }

        _hReadPipe = CreateFileW(PUSH_PIPE_NAME, GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                                 OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
        if (_hReadPipe != INVALID_HANDLE_VALUE)
        {
            DWORD mode = PIPE_READMODE_MESSAGE;
            SetNamedPipeHandleState(_hReadPipe, &mode, nullptr, nullptr);

            // Send 8-byte little-endian clientToken handshake.
            PushTokenHandshake hs = { _clientToken };
            HANDLE hEv = CreateEventW(NULL, TRUE, FALSE, NULL);
            if (hEv != NULL)
            {
                OVERLAPPED ov = {};
                ov.hEvent = hEv;
                DWORD written = 0;
                if (!WriteFile(_hReadPipe, &hs, sizeof(hs), &written, &ov) && GetLastError() == ERROR_IO_PENDING)
                {
                    WaitForSingleObject(hEv, 500);
                    GetOverlappedResult(_hReadPipe, &ov, &written, FALSE);
                }
                CloseHandle(hEv);
            }
            WIND_LOG_INFO_FMT(L"IPC: push pipe connected, token=0x%016llX",
                              static_cast<unsigned long long>(_clientToken));
            return TRUE;
        }

        DWORD err = GetLastError();
        if (!checkStopEvent && err == ERROR_ACCESS_DENIED)
            LogConnectHostDiag(L"compat.push_connect_access_denied");
        Sleep(err == ERROR_PIPE_BUSY ? 50 : 200);
    }
    return FALSE;
}

BOOL CIPCClient::StartAsyncReader()
{
    if (_asyncReaderRunning)
        return TRUE;

    ResetEvent(_hStopEvent);
    if (!_ConnectPushPipe(IPCConfig::CONNECT_TIMEOUT_MS, false))
        WIND_LOG_ERROR(L"IPC: initial push pipe connect failed; async reader will keep retrying");

    _hAsyncThread = CreateThread(NULL, 0, _AsyncReaderThread, this, 0, NULL);
    if (_hAsyncThread == NULL)
    {
        WIND_LOG_ERROR_FMT(L"IPC: CreateThread(async reader) failed: %lu", GetLastError());
        if (_hReadPipe != INVALID_HANDLE_VALUE)
        {
            CloseHandle(_hReadPipe);
            _hReadPipe = INVALID_HANDLE_VALUE;
        }
        return FALSE;
    }

    _asyncReaderRunning = TRUE;
    return TRUE;
}

void CIPCClient::StopAsyncReader()
{
    if (!_asyncReaderRunning)
        return;

    SetEvent(_hStopEvent);
    if (_hAsyncThread != NULL)
    {
        if (WaitForSingleObject(_hAsyncThread, 2000) == WAIT_TIMEOUT)
        {
            WIND_LOG_ERROR(L"IPC: async reader did not exit in time, terminating");
            TerminateThread(_hAsyncThread, 0);
        }
        CloseHandle(_hAsyncThread);
        _hAsyncThread = NULL;
    }

    if (_hReadPipe != INVALID_HANDLE_VALUE)
    {
        CancelIo(_hReadPipe);
        CloseHandle(_hReadPipe);
        _hReadPipe = INVALID_HANDLE_VALUE;
    }
    _asyncReaderRunning = FALSE;
}

DWORD WINAPI CIPCClient::_AsyncReaderThread(LPVOID lpParam)
{
    static_cast<CIPCClient*>(lpParam)->_AsyncReaderLoop();
    return 0;
}

void CIPCClient::_AsyncReaderLoop()
{
    HANDLE hReadEvent = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (hReadEvent == NULL)
        return;

    std::vector<uint8_t> buffer(IPCConfig::PIPE_BUFFER_SIZE);
    HANDLE waitHandles[2] = { _hStopEvent, hReadEvent };

    while (true)
    {
        if (_hReadPipe == INVALID_HANDLE_VALUE)
        {
            if (WaitForSingleObject(_hStopEvent, 1000) == WAIT_OBJECT_0)
                break;
            if (!_ConnectPushPipe(500, true))
                continue;
        }

        OVERLAPPED overlapped = {};
        overlapped.hEvent = hReadEvent;
        ResetEvent(hReadEvent);

        DWORD bytesRead = 0;
        if (!ReadFile(_hReadPipe, buffer.data(), static_cast<DWORD>(buffer.size()), &bytesRead, &overlapped))
        {
            DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING)
            {
                CloseHandle(_hReadPipe);
                _hReadPipe = INVALID_HANDLE_VALUE;
                continue;
            }
            DWORD waitResult = WaitForMultipleObjects(2, waitHandles, FALSE, INFINITE);
            if (waitResult == WAIT_OBJECT_0)
            {
                CancelIo(_hReadPipe);
                break;
            }
            if (waitResult != WAIT_OBJECT_0 + 1 || !GetOverlappedResult(_hReadPipe, &overlapped, &bytesRead, FALSE))
            {
                DWORD ovlErr = GetLastError();
                if (waitResult != WAIT_OBJECT_0 + 1 ||
                    ovlErr == ERROR_BROKEN_PIPE || ovlErr == ERROR_PIPE_NOT_CONNECTED)
                {
                    CloseHandle(_hReadPipe);
                    _hReadPipe = INVALID_HANDLE_VALUE;
                }
                continue;
            }
        }

        if (bytesRead < sizeof(IpcHeader))
            continue;

        IpcHeader header;
        memcpy(&header, buffer.data(), sizeof(IpcHeader));
        if (header.length > bytesRead - sizeof(IpcHeader))
            continue;

        std::vector<uint8_t> payload;
        if (header.length > 0)
            payload.assign(buffer.begin() + sizeof(IpcHeader),
                           buffer.begin() + sizeof(IpcHeader) + header.length);

        switch (header.command)
        {
        case CMD_STATE_PUSH:
        {
            ServiceResponse resp;
            if (_ParseResponse(header, payload, resp))
                if (auto cb = _CopyCb(_statePushCallback))
                    cb(resp);
            break;
        }
        case CMD_ACTIVATION_STATUS_PUSH:
        {
            ServiceResponse resp;
            if (_ParseResponse(header, payload, resp))
                if (auto cb = _CopyCb(_activationPushCallback))
                    cb(resp);
            break;
        }
        case CMD_MODE_PUSH:
        {
            ServiceResponse resp;
            if (payload.size() >= 4 && _ParseResponse(header, payload, resp))
                if (auto cb = _CopyCb(_modePushCallback))
                    cb(resp.IsChineseMode(), resp.IsFullWidth(), resp.IsChinesePunct());
            break;
        }
        case CMD_REFRESH_ICON:
            if (auto cb = _CopyCb(_refreshIconCallback))
                cb();
            break;
        case CMD_SERVICE_READY:
            if (auto cb = _CopyCb(_serviceReadyCallback))
                cb();
            break;
        case CMD_COMMIT_TEXT:
        {
            ServiceResponse resp;
            if (_ParseResponse(header, payload, resp) && !resp.text.empty())
                if (auto cb = _CopyCb(_commitTextCallback))
                    cb(resp.text);
            break;
        }
        case CMD_CLEAR_COMPOSITION:
            if (auto cb = _CopyCb(_clearCompositionCallback))
                cb();
            break;
        case CMD_UPDATE_COMPOSITION:
        {
            ServiceResponse resp;
            if (_ParseResponse(header, payload, resp))
                if (auto cb = _CopyCb(_updateCompositionCallback))
                    cb(resp.composition, resp.caretPos);
            break;
        }
        case CMD_SYNC_CONFIG:
        {
            SpanReader r(payload.data(), payload.size());
            uint16_t keyLen = 0;
            uint32_t valueLen = 0;
            const uint8_t* keyPtr = nullptr;
            const uint8_t* valPtr = nullptr;
            if (r.Read(keyLen) && r.Read(valueLen) &&
                r.ReadBytes(keyLen, keyPtr) && r.ReadBytes(valueLen, valPtr))
            {
                std::string key(reinterpret_cast<const char*>(keyPtr), keyLen);
                std::vector<uint8_t> val(valPtr, valPtr + valueLen);
                if (auto cb = _CopyCb(_syncConfigCallback))
                    cb(key, val);
            }
            break;
        }
        default:
            break;
        }
    }

    CloseHandle(hReadEvent);
}
