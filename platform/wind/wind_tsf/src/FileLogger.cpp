// Minimal OutputDebugStringW + optional file-append logger for wind_tsf.
#include "FileLogger.h"
#include "InstallPaths.h"
#include <shlobj.h>
#include <cstdio>
#include <cstring>

CFileLogger::CFileLogger()
{
    InitializeCriticalSection(&_fileLock);
}

CFileLogger::~CFileLogger()
{
    Shutdown();
    DeleteCriticalSection(&_fileLock);
}

CFileLogger& CFileLogger::Instance()
{
    static CFileLogger instance;
    return instance;
}

void CFileLogger::Init()
{
    if (_initialized)
        return;
    _initialized = true;
    _pid = GetCurrentProcessId();

    wchar_t root[MAX_PATH];
    if (WindResolveInstallRoot(root, _countof(root)) && WindIsPortableRoot(root))
    {
        _snwprintf_s(_logDir, _countof(_logDir), _TRUNCATE, L"%ls\\localdata\\logs", root);
    }
    else
    {
        wchar_t appData[MAX_PATH];
        if (FAILED(SHGetFolderPathW(nullptr, CSIDL_LOCAL_APPDATA, nullptr, 0, appData)))
            return;
        _snwprintf_s(_logDir, _countof(_logDir), _TRUNCATE, L"%ls\\" WIND_LOG_DIR_NAME L"\\logs", appData);
    }

    _snwprintf_s(_fileDir, _countof(_fileDir), _TRUNCATE, L"%ls\\" WIND_LOG_SUBDIR_NAME, _logDir);
    _snwprintf_s(_configPath, _countof(_configPath), _TRUNCATE, L"%ls\\" WIND_LOG_CONFIG_NAME, _logDir);
    _snwprintf_s(_logPath, _countof(_logPath), _TRUNCATE, L"%ls\\" WIND_LOG_FILE_PREFIX L".%lu.log", _fileDir, _pid);

    _ReadConfig();
    if (_mode == LogMode::File || _mode == LogMode::All)
    {
        CreateDirectoryW(_logDir, nullptr);
        CreateDirectoryW(_fileDir, nullptr);
        EnterCriticalSection(&_fileLock);
        _hFile = CreateFileW(_logPath, FILE_APPEND_DATA,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (_hFile == INVALID_HANDLE_VALUE)
        {
            _hFile = nullptr;
            _mode = (_mode == LogMode::All) ? LogMode::DebugString : LogMode::None;
        }
        LeaveCriticalSection(&_fileLock);
    }
}

void CFileLogger::Shutdown()
{
    if (!_initialized)
        return;
    EnterCriticalSection(&_fileLock);
    if (_hFile != nullptr)
    {
        CloseHandle(_hFile);
        _hFile = nullptr;
    }
    LeaveCriticalSection(&_fileLock);
    _mode = LogMode::None;
    _initialized = false;
}

void CFileLogger::Write(LogLevel level, const wchar_t* message)
{
    if (!IsEnabled(level) || message == nullptr)
        return;

    if (_mode == LogMode::DebugString || _mode == LogMode::All)
    {
        WCHAR buf[600];
        _snwprintf_s(buf, _countof(buf), _TRUNCATE, L"[TigerMixedIME][%ls] %ls\n", _LevelStr(level), message);
        OutputDebugStringW(buf);
    }

    if ((_mode == LogMode::File || _mode == LogMode::All) && _hFile != nullptr)
    {
        SYSTEMTIME st;
        GetLocalTime(&st);
        wchar_t line[1200];
        int len = _snwprintf_s(line, _countof(line), _TRUNCATE,
            L"%04d-%02d-%02d %02d:%02d:%02d.%03d [%-5ls] [PID:%5lu] %ls\r\n",
            st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond, st.wMilliseconds,
            _LevelStr(level), _pid, message);
        if (len <= 0)
            return;

        char utf8[2400];
        int utf8Len = WideCharToMultiByte(CP_UTF8, 0, line, len, utf8, sizeof(utf8) - 1, nullptr, nullptr);
        if (utf8Len <= 0)
            return;

        EnterCriticalSection(&_fileLock);
        if (_hFile != nullptr)
        {
            DWORD written = 0;
            WriteFile(_hFile, utf8, (DWORD)utf8Len, &written, nullptr);
        }
        LeaveCriticalSection(&_fileLock);
    }
}

void CFileLogger::_ReadConfig()
{
    _mode = LogMode::None;
    _level = LogLevel::Info;

    HANDLE h = CreateFileW(_configPath, GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE)
        return;

    char buf[1024] = {};
    DWORD bytesRead = 0;
    ReadFile(h, buf, sizeof(buf) - 1, &bytesRead, nullptr);
    CloseHandle(h);

    char* ctx = nullptr;
    for (char* line = strtok_s(buf, "\r\n", &ctx); line != nullptr; line = strtok_s(nullptr, "\r\n", &ctx))
    {
        while (*line == ' ' || *line == '\t') line++;
        if (*line == '#' || *line == '\0') continue;
        char* eq = strchr(line, '=');
        if (!eq) continue;
        *eq = '\0';
        char* key = line;
        char* val = eq + 1;
        for (char* p = eq - 1; p > key && (*p == ' ' || *p == '\t'); --p) *p = '\0';
        while (*val == ' ' || *val == '\t') val++;
        for (char* p = val + strlen(val) - 1; p > val && (*p == ' ' || *p == '\t'); --p) *p = '\0';

        if (_stricmp(key, "mode") == 0)
        {
            if (_stricmp(val, "file") == 0) _mode = LogMode::File;
            else if (_stricmp(val, "debugstring") == 0 || _stricmp(val, "debug_string") == 0) _mode = LogMode::DebugString;
            else if (_stricmp(val, "all") == 0) _mode = LogMode::All;
        }
        else if (_stricmp(key, "level") == 0)
        {
            if (_stricmp(val, "off") == 0) _level = LogLevel::Off;
            else if (_stricmp(val, "error") == 0) _level = LogLevel::Error;
            else if (_stricmp(val, "warn") == 0) _level = LogLevel::Warn;
            else if (_stricmp(val, "info") == 0) _level = LogLevel::Info;
            else if (_stricmp(val, "debug") == 0) _level = LogLevel::Debug;
            else if (_stricmp(val, "trace") == 0) _level = LogLevel::Trace;
        }
    }
}

const wchar_t* CFileLogger::_LevelStr(LogLevel level)
{
    switch (level)
    {
    case LogLevel::Error: return L"ERROR";
    case LogLevel::Warn:  return L"WARN";
    case LogLevel::Info:  return L"INFO";
    case LogLevel::Debug: return L"DEBUG";
    case LogLevel::Trace: return L"TRACE";
    default:              return L"?????";
    }
}
