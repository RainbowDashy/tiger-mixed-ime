// g++ -std=c++17 -Wall -Wextra -Iwind_tsf/include wind_tsf/tests/ctrl_alt_cleanup_policy_test.cpp -o /tmp/ctrl_alt_cleanup_test
#include "CtrlAltCleanupPolicy.h"
#include <cstdio>
#include <initializer_list>

int main()
{
    using wind::ctrlalt::ShouldReturnToHost;
    int failures = 0;
    if (!ShouldReturnToHost(ResponseType::PassThrough)) ++failures;
    for (auto type : {ResponseType::ClearComposition, ResponseType::Consumed, ResponseType::Ack,
                      ResponseType::UpdateComposition, ResponseType::CommitText,
                      ResponseType::StatusUpdate, ResponseType::HostRenderSetup, ResponseType::Error})
        if (ShouldReturnToHost(type)) ++failures;
    std::printf("ctrl_alt_cleanup_policy_test: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
