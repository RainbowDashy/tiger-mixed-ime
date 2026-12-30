#pragma once

// Minimal runtime-configured logger for wind_tsf: OutputDebugStringW + optional per-PID file append.

#include <windows.h>

#ifdef WIND_DEV_VARIANT
#define WIND_LOG_DIR_NAME       L"TigerMixedIMEDev"
#else
#define WIND_LOG_DIR_NAME       L"TigerMixedIME"
#endif
#define WIND_LOG_FILE_PREFIX    L"wind_tsf"
#define WIND_LOG_SUBDIR_NAME    L"tsf_log"
#define WIND_LOG_CONFIG_NAME    L"tsf_log_config"

class CFileLogger
{
public:
    enum class LogLevel : int { Off = 0, Error = 1, Warn = 2, Info = 3, Debug = 4, Trace = 5 };
    enum class LogMode  : int { None = 0, File = 1, DebugString = 2, All = 3 };

    static CFileLogger& Instance();

    void Init();
    void Shutdown();
    void Write(LogLevel level, const wchar_t* message);

    bool IsEnabled(LogLevel level) const
    {
        return _mode != LogMode::None && level != LogLevel::Off && level <= _level;
    }

    LogLevel GetLevel() const { return _level; }
    LogMode  GetMode()  const { return _mode; }
    void SetLevel(LogLevel level) { _level = level; }
    void SetMode(LogMode mode)    { _mode = mode; }

private:
    CFileLogger();
    ~CFileLogger();
    CFileLogger(const CFileLogger&) = delete;
    CFileLogger& operator=(const CFileLogger&) = delete;

    void _ReadConfig();
    static const wchar_t* _LevelStr(LogLevel level);

    LogMode  _mode = LogMode::None;
    LogLevel _level = LogLevel::Info;
    bool     _initialized = false;
    HANDLE   _hFile = nullptr;
    DWORD    _pid = 0;
    CRITICAL_SECTION _fileLock{};
    wchar_t  _logDir[MAX_PATH]{};
    wchar_t  _fileDir[MAX_PATH]{};
    wchar_t  _logPath[MAX_PATH]{};
    wchar_t  _configPath[MAX_PATH]{};
};
