#include "artifact/file_io.h"

#include "artifact/framing.h"
#include "artifact/schema.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#    ifdef __linux__
#        include <sys/mman.h>
#    endif
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace ninfer::artifact {
namespace {

bool aligned_block(std::uint64_t offset, std::span<std::byte> destination) noexcept {
    return offset % kPayloadAlignment == 0 && destination.size() % kPayloadAlignment == 0 &&
           reinterpret_cast<std::uintptr_t>(destination.data()) % kPayloadAlignment == 0;
}

#ifdef _WIN32

[[noreturn]] void fail(const std::filesystem::path& path, const char* operation, DWORD error) {
    throw ArtifactError(path.string() + ": " + operation + ": Win32 error " +
                        std::to_string(static_cast<unsigned long>(error)));
}

HANDLE handle(void* value) noexcept { return static_cast<HANDLE>(value); }

// POSIX open() does not stop another process or handle from replacing, renaming or deleting the
// file; share every access so a Reader behaves the same way on Windows.
constexpr DWORD kShareMode = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

struct EventHandle {
    HANDLE value = nullptr;
    ~EventHandle() {
        if (value != nullptr) { ::CloseHandle(value); }
    }
};

// One manual-reset event per calling thread so overlapped reads never pay CreateEventW/CloseHandle
// per call while still isolating each thread's in-flight request from every other thread's.
HANDLE thread_read_event(const std::filesystem::path& path) {
    thread_local EventHandle event;
    if (event.value == nullptr) {
        event.value = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (event.value == nullptr) { fail(path, "CreateEventW", ::GetLastError()); }
    } else if (!::ResetEvent(event.value)) {
        fail(path, "ResetEvent", ::GetLastError());
    }
    return event.value;
}

// One positional overlapped read. Overlapped I/O carries the offset and does not take the kernel
// file-object lock, so concurrent reads on the same handle run in parallel like POSIX pread().
// Each call waits on its calling thread's own event: without one GetOverlappedResult waits on the
// file handle, which any completed request on it signals, so a thread whose read was still in
// flight while another thread's finished would take 0 bytes and leave the read writing into a dead
// OVERLAPPED.
DWORD positional_read(HANDLE file, std::uint64_t offset, std::byte* destination, DWORD count,
                      const std::filesystem::path& path, const char* operation) {
    OVERLAPPED request{};
    request.Offset     = static_cast<DWORD>(offset & 0xffffffffULL);
    request.OffsetHigh = static_cast<DWORD>(offset >> 32U);
    request.hEvent     = thread_read_event(path);
    DWORD read         = 0;
    if (!::ReadFile(file, destination, count, &read, &request)) {
        const DWORD error = ::GetLastError();
        if (error == ERROR_HANDLE_EOF) { return 0; }
        if (error != ERROR_IO_PENDING) { fail(path, operation, error); }
        if (!::GetOverlappedResult(file, &request, &read, TRUE)) {
            const DWORD final_error = ::GetLastError();
            if (final_error == ERROR_HANDLE_EOF) { return 0; }
            fail(path, operation, final_error);
        }
    }
    return read;
}

#else

[[noreturn]] void fail(const std::filesystem::path& path, const char* operation) {
    throw ArtifactError(path.string() + ": " + operation + ": " + std::strerror(errno));
}

off_t file_offset(std::uint64_t offset) {
    if (offset > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
        throw ArtifactError("file offset exceeds positional I/O range");
    }
    return static_cast<off_t>(offset);
}

#endif

#ifdef __linux__
// Probe a staging block without faulting in any pages or touching the mapped bytes.
// A failed probe, a cold page or an unsupported page size keeps the direct path.
bool resident_block(int fd, std::uint64_t offset, std::size_t bytes) {
    static const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0 || offset % page != 0) { return false; }
    std::array<unsigned char, 2048> state; // 8 MiB with 4 KiB pages
    const auto pages = 1 + (bytes - 1) / std::size_t(page);
    if (pages > state.size()) { return false; }
    void* view = ::mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE, fd, file_offset(offset));
    if (view == MAP_FAILED) { return false; }
    const int result = ::mincore(view, bytes, state.data());
    ::munmap(view, bytes);
    return result == 0 && std::all_of(state.begin(), state.begin() + pages,
                                      [](unsigned char bit) { return (bit & 1) != 0; });
}
#endif

} // namespace

std::size_t InputFile::read_upload(std::uint64_t offset, std::span<std::byte> destination) const {
#ifdef __linux__
    if (can_probe_ && offset < bytes_ && !destination.empty() &&
        aligned_block(offset, destination)) {
        const auto count = std::min<std::uint64_t>(destination.size(), bytes_ - offset);
        if (resident_block(fd_, offset, count)) {
            read_exact(offset, destination.first(count));
            return count;
        }
    }
#endif
    return read_direct(offset, destination);
}

#ifdef _WIN32

InputFile::InputFile(std::filesystem::path path, Access access) : path_(std::move(path)) {
    const HANDLE file =
        ::CreateFileW(path_.c_str(), GENERIC_READ, kShareMode, nullptr, OPEN_EXISTING,
                      FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED |
                          (access == Access::Random ? FILE_FLAG_RANDOM_ACCESS : 0),
                      nullptr);
    if (file == INVALID_HANDLE_VALUE) { fail(path_, "CreateFileW", ::GetLastError()); }
    file_ = file;
    BY_HANDLE_FILE_INFORMATION information{};
    if (!::GetFileInformationByHandle(file, &information)) {
        const DWORD error = ::GetLastError();
        ::CloseHandle(file);
        file_ = nullptr;
        fail(path_, "GetFileInformationByHandle", error);
    }
    if ((information.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        ::CloseHandle(file);
        file_ = nullptr;
        throw ArtifactError(path_.string() + ": expected a regular file");
    }
    bytes_ = (static_cast<std::uint64_t>(information.nFileSizeHigh) << 32U) |
             information.nFileSizeLow;
}

InputFile::~InputFile() {
    if (direct_file_ != nullptr) { ::CloseHandle(handle(direct_file_)); }
    if (file_ != nullptr) { ::CloseHandle(handle(file_)); }
}

void InputFile::read_exact(std::uint64_t offset, std::span<std::byte> destination) const {
    if (offset > bytes_ || destination.size() > bytes_ - offset) {
        throw ArtifactError(path_.string() + ": read exceeds file length");
    }
    while (!destination.empty()) {
        const auto count =
            static_cast<DWORD>(std::min<std::size_t>(destination.size(), 64ULL * 1024 * 1024));
        const DWORD read =
            positional_read(handle(file_), offset, destination.data(), count, path_, "ReadFile");
        if (read == 0) { throw ArtifactError(path_.string() + ": unexpected EOF"); }
        offset += read;
        destination = destination.subspan(read);
    }
}

std::size_t InputFile::read_direct(std::uint64_t offset, std::span<std::byte> destination) const {
    if (!aligned_block(offset, destination)) {
        throw ArtifactError(path_.string() + ": unaligned direct read");
    }
    if (destination.empty()) { return 0; }
    std::unique_lock lock(direct_open_);
    if (direct_file_ == nullptr) {
        // FILE_FLAG_NO_BUFFERING is the Windows O_DIRECT: sector-aligned offsets, sizes and
        // buffers, which the checks above already guarantee for the 4096-byte payload alignment.
        const HANDLE file = ::CreateFileW(
            path_.c_str(), GENERIC_READ, kShareMode, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED |
                FILE_FLAG_SEQUENTIAL_SCAN,
            nullptr);
        if (file == INVALID_HANDLE_VALUE) { fail(path_, "CreateFileW direct", ::GetLastError()); }
        direct_file_ = file;
    }
    lock.unlock();
    // ReadFile takes a DWORD count; stay a whole number of aligned blocks below 4 GiB.
    constexpr std::size_t kMaximumRequest = 1ULL << 30U;
    std::size_t total                     = 0;
    while (total < destination.size()) {
        const auto count =
            static_cast<DWORD>(std::min<std::size_t>(destination.size() - total, kMaximumRequest));
        const DWORD read = positional_read(handle(direct_file_), offset + total,
                                           destination.data() + total, count, path_,
                                           "direct ReadFile");
        total += read;
        if (read != count) { break; }
    }
    return total;
}

#else

InputFile::InputFile(std::filesystem::path path, Access access) : path_(std::move(path)) {
    fd_ = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) { fail(path_, "open"); }

    struct stat status {};

    if (::fstat(fd_, &status) != 0) {
        const auto error = errno;
        ::close(fd_);
        fd_   = -1;
        errno = error;
        fail(path_, "fstat");
    }
    if (status.st_size < 0 || !S_ISREG(status.st_mode)) {
        ::close(fd_);
        fd_ = -1;
        throw ArtifactError(path_.string() + ": expected a regular file");
    }
#    ifdef POSIX_FADV_RANDOM
    if (access == Access::Random) { (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM); }
#    else
    (void)access;
#    endif
#    ifdef __linux__
    // Linux may report every page resident when the caller lacks permission to inspect it.
    can_probe_ = status.st_uid == ::geteuid();
#    endif
    bytes_ = static_cast<std::uint64_t>(status.st_size);
}

InputFile::~InputFile() {
    if (direct_fd_ >= 0) { ::close(direct_fd_); }
    if (fd_ >= 0) { ::close(fd_); }
}

void InputFile::read_exact(std::uint64_t offset, std::span<std::byte> destination) const {
    if (offset > bytes_ || destination.size() > bytes_ - offset) {
        throw ArtifactError(path_.string() + ": read exceeds file length");
    }
    while (!destination.empty()) {
        const auto count = std::min<std::size_t>(destination.size(), 64ULL * 1024 * 1024);
        const auto read  = ::pread(fd_, destination.data(), count, file_offset(offset));
        if (read < 0) {
            if (errno == EINTR) { continue; }
            fail(path_, "pread");
        }
        if (!read) { throw ArtifactError(path_.string() + ": unexpected EOF"); }
        offset += static_cast<std::uint64_t>(read);
        destination = destination.subspan(static_cast<std::size_t>(read));
    }
}

std::size_t InputFile::read_direct(std::uint64_t offset, std::span<std::byte> destination) const {
    if (!aligned_block(offset, destination) ||
        destination.size() > static_cast<std::size_t>(std::numeric_limits<ssize_t>::max())) {
        throw ArtifactError(path_.string() + ": unaligned or oversized direct read");
    }
    if (destination.empty()) { return 0; }
    {
        const std::lock_guard lock(direct_open_);
        if (direct_fd_ < 0) {
            int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            // A filesystem without O_DIRECT (tmpfs, a RAM disk) reads the same bytes through the
            // page cache.
            if (fd < 0 && errno == EINVAL) { fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC); }
            if (fd < 0) { fail(path_, "open direct"); }
            direct_fd_ = fd;
        }
    }
    ssize_t read;
    do {
        read = ::pread(direct_fd_, destination.data(), destination.size(), file_offset(offset));
    } while (read < 0 && errno == EINTR);
    if (read < 0) { fail(path_, "direct pread"); }
    return static_cast<std::size_t>(read);
}

#endif

} // namespace ninfer::artifact
