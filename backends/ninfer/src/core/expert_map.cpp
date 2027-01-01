#include "core/expert_map.h"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ninfer {

#if defined(_WIN32)

struct ExpertMap::File {
    std::filesystem::path path;
    void* view = nullptr;
    // Held open sharing only reads: while it is, no one writes, replaces or removes the file.
    HANDLE handle = INVALID_HANDLE_VALUE;

    [[nodiscard]] static std::uint32_t pid() noexcept { return ::GetCurrentProcessId(); }

    // Whether the path is free, or held a map that is now removed.
    [[nodiscard]] bool clear() const {
        // A link is opened itself and holds no magic, so it stays.
        const HANDLE old = ::CreateFileW(path.c_str(), GENERIC_READ,
                                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                         nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (old == INVALID_HANDLE_VALUE) { return ::GetLastError() == ERROR_FILE_NOT_FOUND; }
        char magic[8]{};
        DWORD got       = 0;
        const bool ours = ::ReadFile(old, magic, sizeof(magic), &got, nullptr) != 0 &&
                          got == sizeof(magic) && std::memcmp(magic, kMagic, sizeof(magic)) == 0;
        ::CloseHandle(old);
        return ours && ::DeleteFileW(path.c_str()) != 0;
    }

    [[nodiscard]] bool make(std::uint64_t bytes) {
        // Temporary: the counts stay in memory rather than being written to the drive.
        handle = ::CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                               CREATE_NEW, FILE_ATTRIBUTE_TEMPORARY, nullptr);
        if (handle == INVALID_HANDLE_VALUE) { return false; }
        // Extends the file to `bytes` zeros, or fails when the volume has no room for them.
        const HANDLE mapping =
            ::CreateFileMappingW(handle, nullptr, PAGE_READWRITE, static_cast<DWORD>(bytes >> 32),
                                 static_cast<DWORD>(bytes & 0xffffffffU), nullptr);
        if (mapping == nullptr) { return false; }
        view = ::MapViewOfFile(mapping, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, 0);
        ::CloseHandle(mapping); // the view keeps it
        return view != nullptr;
    }

    ~File() {
        if (view != nullptr) { ::UnmapViewOfFile(view); }
        if (handle == INVALID_HANDLE_VALUE) { return; }
        ::CloseHandle(handle);
        ::DeleteFileW(path.c_str());
    }
};

#else

struct ExpertMap::File {
    std::filesystem::path path;
    void* view        = nullptr;
    std::size_t bytes = 0;
    bool made         = false;
    struct stat identity {};

    [[nodiscard]] static std::uint32_t pid() noexcept { return std::uint32_t(::getpid()); }

    // Whether the path is free, or held a map that is now removed.
    [[nodiscard]] bool clear() const {
        // Never through a link. O_NONBLOCK: a FIFO there must not hold the start.
        const int old = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        if (old < 0) { return errno == ENOENT; }
        char magic[8]{};
        struct stat type {};
        const bool ours = ::fstat(old, &type) == 0 && S_ISREG(type.st_mode) &&
                          ::read(old, magic, sizeof(magic)) == ssize_t(sizeof(magic)) &&
                          std::memcmp(magic, kMagic, sizeof(magic)) == 0;
        ::close(old);
        return ours && ::unlink(path.c_str()) == 0;
    }

    [[nodiscard]] bool make(std::uint64_t size) {
        const int file = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (file < 0) { return false; }
        bytes = std::size_t(size);
        made  = ::fstat(file, &identity) == 0;
        // The pages are taken now, so a full file system fails here and not under a later count.
        void* at = made && ::posix_fallocate(file, 0, off_t(size)) == 0
                       ? ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0)
                       : MAP_FAILED;
        ::close(file);
        if (at == MAP_FAILED) { return false; }
        view = at;
        return true;
    }

    ~File() {
        if (view != nullptr) { ::munmap(view, bytes); }
        struct stat now {};
        if (made && ::lstat(path.c_str(), &now) == 0 && now.st_dev == identity.st_dev &&
            now.st_ino == identity.st_ino) {
            ::unlink(path.c_str());
        }
    }
};

#endif

std::filesystem::path ExpertMap::path_of(std::filesystem::path file, std::size_t rank) {
    if (rank != 0) { file += "." + std::to_string(rank); }
    return file;
}

std::unique_ptr<ExpertMap> ExpertMap::create(const std::filesystem::path& file, std::size_t rank,
                                             std::size_t layers, std::size_t experts) {
    auto made  = std::make_unique<File>();
    made->path = path_of(file, rank);
    const std::uint64_t bytes =
        sizeof(Header) + std::uint64_t(layers) * experts * kServed * sizeof(std::uint64_t);
    if (!made->clear() || !made->make(bytes)) {
        // UTF-8: string() throws under Windows for a name outside the active code page.
        const std::u8string name = made->path.u8string();
        std::fprintf(stderr, "ninfer: --expert-map cannot use %s; running without it\n",
                     reinterpret_cast<const char*>(name.c_str()));
        return nullptr;
    }
    std::unique_ptr<ExpertMap> map(new ExpertMap(std::move(made), layers, experts));
    Header& header = *map->header_;
    header.version = kVersion;
    header.layers  = std::uint32_t(layers);
    header.experts = std::uint32_t(experts);
    header.pid     = File::pid();
    header.rank    = std::uint32_t(rank);
    std::uint64_t magic = 0;
    std::memcpy(&magic, kMagic, sizeof(magic));
    std::atomic_ref(*reinterpret_cast<std::uint64_t*>(header.magic))
        .store(magic, std::memory_order_release);
    return map;
}

ExpertMap::ExpertMap(std::unique_ptr<File> made, std::size_t layers, std::size_t experts)
    : file_(std::move(made)), header_(static_cast<Header*>(file_->view)),
      counts_(reinterpret_cast<std::uint64_t*>(header_ + 1)), layers_(layers), experts_(experts) {}

ExpertMap::~ExpertMap() = default;

void ExpertMap::reset() noexcept {
    for (std::size_t at = 0; at < layers_ * experts_ * kServed; ++at) {
        std::atomic_ref(counts_[at]).store(0, std::memory_order_relaxed);
    }
    std::atomic_ref(header_->calls).store(0, std::memory_order_release);
}

void ExpertMap::add(std::size_t layer, std::size_t expert, Served by, std::uint32_t routes) noexcept {
    const std::size_t at = (layer * experts_ + expert) * kServed + std::size_t(by);
    std::atomic_ref(counts_[at]).fetch_add(routes, std::memory_order_relaxed);
}

void ExpertMap::end_call() noexcept {
    std::atomic_ref(header_->calls).fetch_add(1, std::memory_order_release);
}

} // namespace ninfer
