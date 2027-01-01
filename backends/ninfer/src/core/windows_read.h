#pragma once

// Positioned reads of one file by several threads on Windows, as POSIX pread() runs them. The system
// runs the reads of a synchronous handle one after another, so a file that several threads read is
// opened with FILE_FLAG_OVERLAPPED. Each thread waits on an event of its own: any request that ends
// signals the handle itself, and a thread that waited on the handle could leave while its own read
// still wrote.

#ifdef _WIN32

#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>

#    include <algorithm>
#    include <cstddef>
#    include <cstdint>
#    include <optional>

namespace ninfer {

// Reads up to `bytes` (at most 1 GiB a call) at `offset` of a handle opened with
// FILE_FLAG_OVERLAPPED and waits for them. Returns the bytes read, 0 at the end of the file, or
// nothing when the read failed (GetLastError() tells why).
[[nodiscard]] inline std::optional<std::size_t> read_overlapped(HANDLE file, std::uint64_t offset,
                                                                void* destination,
                                                                std::size_t bytes) {
    struct Event {
        HANDLE handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        Event()       = default;
        ~Event() {
            if (handle != nullptr) { CloseHandle(handle); }
        }
        Event(const Event&)            = delete;
        Event& operator=(const Event&) = delete;
    };
    static thread_local const Event event;
    if (event.handle == nullptr) {
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
        return std::nullopt;
    }
    OVERLAPPED position{};
    position.Offset     = static_cast<DWORD>(offset & 0xffffffffULL);
    position.OffsetHigh = static_cast<DWORD>(offset >> 32U);
    position.hEvent     = event.handle;
    const auto request  = static_cast<DWORD>(std::min<std::size_t>(bytes, 1U << 30U));
    if (!ReadFile(file, destination, request, nullptr, &position)) {
        const DWORD error = GetLastError();
        if (error == ERROR_HANDLE_EOF) { return 0; }
        if (error != ERROR_IO_PENDING) { return std::nullopt; }
    }
    DWORD done = 0;
    if (!GetOverlappedResult(file, &position, &done, TRUE)) {
        if (GetLastError() == ERROR_HANDLE_EOF) { return 0; }
        return std::nullopt;
    }
    return done;
}

} // namespace ninfer

#endif
