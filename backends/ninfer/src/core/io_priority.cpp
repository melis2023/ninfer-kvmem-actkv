#include "core/io_priority.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <mutex>
#endif

namespace ninfer {

std::optional<IoPriorityRaise> raise_low_io_priority() noexcept {
#if defined(_WIN32)
    static std::once_flag once;
    static std::optional<IoPriorityRaise> raised;
    try {
        std::call_once(once, [] {
            // ProcessIoPriority (PROCESSINFOCLASS 33) through ntdll, which every process has
            // loaded. A process sets its own I/O priority up to normal without a privilege.
            using Query = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
            using Set   = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG);
            constexpr ULONG kProcessIoPriority = 33;
            const HMODULE ntdll                = GetModuleHandleW(L"ntdll.dll");
            if (ntdll == nullptr) { return; }
            const auto query = reinterpret_cast<Query>(
                reinterpret_cast<void*>(GetProcAddress(ntdll, "NtQueryInformationProcess")));
            const auto set = reinterpret_cast<Set>(
                reinterpret_cast<void*>(GetProcAddress(ntdll, "NtSetInformationProcess")));
            ULONG priority = 0;
            if (query == nullptr || set == nullptr ||
                query(GetCurrentProcess(), kProcessIoPriority, &priority, sizeof(priority),
                      nullptr) < 0 ||
                priority >= static_cast<ULONG>(kIoPriorityNormal)) {
                return;
            }
            IoPriorityRaise out{.before = static_cast<int>(priority),
                                .after  = static_cast<int>(priority)};
            ULONG normal = kIoPriorityNormal;
            if (set(GetCurrentProcess(), kProcessIoPriority, &normal, sizeof(normal)) >= 0 &&
                query(GetCurrentProcess(), kProcessIoPriority, &priority, sizeof(priority),
                      nullptr) >= 0) {
                out.after = static_cast<int>(priority);
            }
            raised = out;
        });
    } catch (...) {}
    return raised;
#else
    return std::nullopt;
#endif
}

bool disable_power_throttling() noexcept {
#if defined(_WIN32)
    static std::once_flag once;
    static bool disabled = false;
    try {
        std::call_once(once, [] {
#ifndef PROCESS_POWER_THROTTLING_EXECUTION_SPEED
            constexpr ULONG kExecutionSpeed = 0x1U;
#else
            constexpr ULONG kExecutionSpeed = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
#endif
#ifndef PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION
            constexpr ULONG kIgnoreTimerResolution = 0x4U;
#else
            constexpr ULONG kIgnoreTimerResolution =
                PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
#endif
            PROCESS_POWER_THROTTLING_STATE state{};
            state.Version     = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
            state.ControlMask = kExecutionSpeed | kIgnoreTimerResolution;
            state.StateMask   = 0;
            if (::SetProcessInformation(::GetCurrentProcess(), ProcessPowerThrottling, &state,
                                        sizeof(state)) != 0) {
                disabled = true;
                return;
            }
            // Older Windows 10 builds reject IGNORE_TIMER_RESOLUTION (introduced in Win11):
            // retry with EXECUTION_SPEED alone.
            state.ControlMask = kExecutionSpeed;
            state.StateMask   = 0;
            disabled          = ::SetProcessInformation(::GetCurrentProcess(),
                                                        ProcessPowerThrottling, &state,
                                                        sizeof(state)) != 0;
        });
    } catch (...) {}
    return disabled;
#else
    return false;
#endif
}

} // namespace ninfer
