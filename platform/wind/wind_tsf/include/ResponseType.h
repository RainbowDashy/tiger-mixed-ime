// Decoded service response type (no Win32 headers so pure-C++ policy tests run on Linux).
#pragma once

enum class ResponseType
{
    Ack,
    PassThrough,
    CommitText,
    UpdateComposition,
    ClearComposition,
    StatusUpdate,
    Consumed,
    HostRenderSetup,
    Error
};
