#pragma once

#include "Globals.h"
#include "BinaryProtocol.h"
#include <atomic>
#include <functional>
#include <string>
#include <vector>

namespace IPCConfig
{
    // Fuse timeouts to prevent freezing host apps (not latency budgets).
    constexpr DWORD CONNECT_TIMEOUT_MS = 500;
    constexpr DWORD WRITE_TIMEOUT_MS = 300;
    constexpr DWORD READ_TIMEOUT_MS = 1500;

    constexpr int MAX_CONSECUTIVE_FAILURES = 3;
    constexpr DWORD CIRCUIT_RESET_INTERVAL_MS = 3000;

    constexpr DWORD PIPE_BUFFER_SIZE = 64 * 1024;
    constexpr DWORD MAX_MESSAGE_SIZE = 1024 * 1024;
}

// One parsed CMD_HOST_RENDER_SETUP entry: an SHM channel for one host window kind.
struct HostRenderSetupInfo
{
    uint32_t windowKind = 0;    // HostWindowKind
    uint32_t maxBufferSize = 0;
    std::wstring shmName;
    std::wstring eventName;
};

// Parsed response from the Rust service.
struct ServiceResponse
{
    ResponseType type = ResponseType::Error;

    // CommitText
    std::wstring text;
    std::wstring newComposition;
    bool modeChanged = false;
    bool chineseMode = false;
    bool restartComposition = false;

    // UpdateComposition
    std::wstring composition;
    int caretPos = 0;

    // StatusUpdate / ActivationStatusPush / StatePush / ModePush
    uint32_t statusFlags = 0;
    std::wstring iconLabel;
    std::vector<uint32_t> keyUpHotkeys;

    // HostRenderSetup
    std::vector<HostRenderSetupInfo> hostRenderSetups;
    std::wstring shmName;
    std::wstring eventName;
    uint32_t maxBufferSize = 0;
    uint32_t hostRenderInstanceId = 0;

    std::wstring error;

    bool IsHostRenderAvailable() const { return (statusFlags & STATUS_HOST_RENDER_AVAIL) != 0; }
    bool IsChineseMode() const { return (statusFlags & STATUS_CHINESE_MODE) != 0 || chineseMode; }
    bool IsFullWidth() const { return (statusFlags & STATUS_FULL_WIDTH) != 0; }
    bool IsChinesePunct() const { return (statusFlags & STATUS_CHINESE_PUNCT) != 0; }
    bool IsToolbarVisible() const { return (statusFlags & STATUS_TOOLBAR_VISIBLE) != 0; }
    bool IsCapsLock() const { return (statusFlags & STATUS_CAPS_LOCK) != 0; }
    bool HasHotkeys() const { return !keyUpHotkeys.empty(); }
};

enum class CircuitState
{
    Closed,
    Open,
    HalfOpen
};

class CIPCClient
{
public:
    using StatePushCallback         = std::function<void(const ServiceResponse&)>;
    using ActivationPushCallback    = std::function<void(const ServiceResponse&)>;
    using CommitTextCallback        = std::function<void(const std::wstring&)>;
    using ClearCompositionCallback  = std::function<void()>;
    using UpdateCompositionCallback = std::function<void(const std::wstring&, int)>;
    using SyncConfigCallback        = std::function<void(const std::string&, const std::vector<uint8_t>&)>;
    using ServiceReadyCallback      = std::function<void()>;
    using ModePushCallback          = std::function<void(bool, bool, bool)>;
    using RefreshIconCallback       = std::function<void()>;

    CIPCClient();
    ~CIPCClient();

    BOOL Connect();
    void Disconnect();
    BOOL IsServiceAvailable();
    BOOL IsConnected() const { return _hPipe != INVALID_HANDLE_VALUE; }
    BOOL DiscardStaleConnection();
    BOOL ReceiveResponse(ServiceResponse& response);

    // Upstream requests
    BOOL SendKeyEvent(uint32_t keyCode, uint32_t scanCode, uint32_t modifiers, uint8_t eventType,
                      uint8_t toggles = 0, uint16_t eventSeq = 0, uint16_t prevChar = 0);
    BOOL SendCaretUpdate(int x, int y, int height, int compositionStartX = 0, int compositionStartY = 0,
                         int source = CARET_SRC_UNKNOWN,
                         int compRectLeft = 0, int compRectTop = 0,
                         int compRectRight = 0, int compRectBottom = 0);
    BOOL SendCaretPending();
    BOOL SendCaretProbe(int x, int y, int height, int compositionStartX, int compositionStartY,
                        int source = CARET_SRC_UNKNOWN);
    BOOL SendSelectionChanged(uint16_t prevChar = 0);
    BOOL SendFocusLost(uint8_t reason = FOCUS_LOST_REASON_THREAD);
    BOOL SendFocusGained(int caretX = 0, int caretY = 0, int caretHeight = 0, UINT64 inputScopeMask = 0,
                         bool disabled = false, uint8_t reason = 0,
                         int caretSource = CARET_SRC_UNKNOWN,
                         const wchar_t* windowClass = nullptr);
    BOOL SendInputStateReport(uint32_t pid, bool disabled, uint8_t reason, uint64_t inputScopeMask);
    BOOL SendCompositionTerminated();
    BOOL SendIMEDeactivated();
    BOOL SendIMEActivated();
    BOOL SendHostRenderRequest(ServiceResponse& response);
    BOOL SendToggleMode(ServiceResponse& response);
    BOOL SendSystemModeSwitch(bool chineseMode, ModeSwitchSource source, bool ctrlHeld,
                              ServiceResponse& response);
    BOOL SendAsync(uint16_t command, const void* payload, uint32_t size);

    // Push pipe reader callbacks (invoked on AsyncReader thread)
    void SetStatePushCallback(StatePushCallback cb)                 { _SetCb(_statePushCallback, std::move(cb)); }
    void SetActivationPushCallback(ActivationPushCallback cb)       { _SetCb(_activationPushCallback, std::move(cb)); }
    void SetCommitTextCallback(CommitTextCallback cb)               { _SetCb(_commitTextCallback, std::move(cb)); }
    void SetClearCompositionCallback(ClearCompositionCallback cb)   { _SetCb(_clearCompositionCallback, std::move(cb)); }
    void SetUpdateCompositionCallback(UpdateCompositionCallback cb) { _SetCb(_updateCompositionCallback, std::move(cb)); }
    void SetSyncConfigCallback(SyncConfigCallback cb)               { _SetCb(_syncConfigCallback, std::move(cb)); }
    void SetServiceReadyCallback(ServiceReadyCallback cb)           { _SetCb(_serviceReadyCallback, std::move(cb)); }
    void SetModePushCallback(ModePushCallback cb)                   { _SetCb(_modePushCallback, std::move(cb)); }
    void SetRefreshIconCallback(RefreshIconCallback cb)             { _SetCb(_refreshIconCallback, std::move(cb)); }

    BOOL StartAsyncReader();
    void StopAsyncReader();
    BOOL IsAsyncReaderRunning() const { return _asyncReaderRunning; }

    CircuitState GetCircuitState() const { return _circuitState; }
    void ResetCircuitBreaker();

    BOOL NeedsStateSync() const { return _needsStateSync; }
    void ClearNeedsSyncFlag() { _needsStateSync = FALSE; }
    BOOL StateEstablished() const { return _stateEstablished; }
    void SetPipeBusyExempt(BOOL exempt) { _pipeBusyExempt = exempt; }

private:
    template <typename Fn>
    void _SetCb(Fn& slot, Fn cb)
    {
        EnterCriticalSection(&_asyncLock);
        slot = std::move(cb);
        LeaveCriticalSection(&_asyncLock);
    }

    template <typename Fn>
    Fn _CopyCb(const Fn& slot)
    {
        EnterCriticalSection(&_asyncLock);
        Fn copy = slot;
        LeaveCriticalSection(&_asyncLock);
        return copy;
    }

    BOOL _EnsureConnected();
    BOOL _StartService();
    static bool _InstallerGuardBlocks();

    BOOL _SendBinaryMessage(uint16_t command, const void* payload, uint32_t payloadSize, bool async = false);
    BOOL _ReceiveBinaryMessage(IpcHeader& header, std::vector<uint8_t>& payload);
    BOOL _ParseResponse(const IpcHeader& header, const std::vector<uint8_t>& payload, ServiceResponse& response);

    BOOL _WriteWithTimeout(const void* data, DWORD size, DWORD timeoutMs);
    BOOL _ReadWithTimeout(void* buffer, DWORD size, DWORD* bytesRead, DWORD timeoutMs);
    void _DrainStaleData();

    void _RecordSuccess();
    void _RecordFailure();
    BOOL _ShouldAttemptOperation();

    BOOL _ConnectPushPipe(DWORD waitTimeoutMs, bool checkStopEvent);
    static DWORD WINAPI _AsyncReaderThread(LPVOID lpParam);
    void _AsyncReaderLoop();

    static std::wstring _Utf8ToWide(const char* utf8, size_t length);

    HANDLE _hPipe = INVALID_HANDLE_VALUE;
    HANDLE _hEvent = NULL;
    BOOL _serviceStartAttempted = FALSE;
    BOOL _needsStateSync = TRUE;
    BOOL _stateEstablished = FALSE;
    BOOL _pipeBusyExempt = FALSE;
    BOOL _pipeWritten = FALSE;
    DWORD _lastWriteError = ERROR_SUCCESS;

    CircuitState _circuitState = CircuitState::Closed;
    int _consecutiveFailures = 0;
    DWORD _lastFailureTime = 0;

    uint64_t _clientToken = 0;
    static std::atomic<uint32_t> s_instanceCounter;

    HANDLE _hAsyncThread = NULL;
    HANDLE _hStopEvent = NULL;
    HANDLE _hReadPipe = INVALID_HANDLE_VALUE;
    volatile BOOL _asyncReaderRunning = FALSE;
    CRITICAL_SECTION _asyncLock{};

    StatePushCallback _statePushCallback;
    ActivationPushCallback _activationPushCallback;
    CommitTextCallback _commitTextCallback;
    ClearCompositionCallback _clearCompositionCallback;
    UpdateCompositionCallback _updateCompositionCallback;
    SyncConfigCallback _syncConfigCallback;
    ServiceReadyCallback _serviceReadyCallback;
    ModePushCallback _modePushCallback;
    RefreshIconCallback _refreshIconCallback;
};
