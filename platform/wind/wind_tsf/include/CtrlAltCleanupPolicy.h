// Ctrl/Alt combinations during an active session return to the host only on explicit PassThrough.
#pragma once

#include "ResponseType.h"

namespace wind
{
namespace ctrlalt
{

inline bool ShouldReturnToHost(ResponseType type)
{
    return type == ResponseType::PassThrough;
}

} // namespace ctrlalt
} // namespace wind
