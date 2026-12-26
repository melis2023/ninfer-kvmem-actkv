#include "core/file_read_pool.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
void require(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}
template<class Error, class F> void refused(F&& call) {
    try { call(); } catch (const Error&) { return; }
    throw std::runtime_error("the file read pool accepted an invalid batch");
}
struct Fixture {
    std::array<std::filesystem::path, 2> paths;
    std::array<std::vector<std::uint8_t>, 2> bytes;
    Fixture() {
        std::mt19937 random(8173);
        const auto prefix = std::filesystem::current_path() /
            ("ninfer_read_pool_" + std::to_string(std::random_device{}()));
        for (std::size_t i = 0; i < paths.size(); ++i) {
            bytes[i].resize(5 * 1024 * 1024 + 53 + i);
            for (auto& byte : bytes[i]) { byte = static_cast<std::uint8_t>(random()); }
            paths[i] = prefix.string() + "." + std::to_string(i);
            std::ofstream file(paths[i], std::ios::binary);
            file.write(reinterpret_cast<const char*>(bytes[i].data()),
                       static_cast<std::streamsize>(bytes[i].size()));
            require(bool(file), "cannot write the fixture");
        }
    }
    ~Fixture() {
        for (const auto& path : paths) {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    }
};

// Extra threads take reads while the pool is wide, and only then: `threads` reads that wait for one
// another end only if that many threads run them.
void widening() {
    ninfer::ReadPool pool(2, "widening", 1, 3);
    const auto together = [&](std::size_t threads) {
        std::atomic<std::size_t> running{0};
        std::atomic<bool> met{false};
        pool.start(threads, [&](std::size_t) {
            const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
            if (++running == threads) { met = true; }
            while (!met && std::chrono::steady_clock::now() < end) { std::this_thread::yield(); }
            --running;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(400)); // finish() reads along
        pool.finish();
        return met.load();
    };
    require(together(2) && !together(3), "a narrow pool's threads are not two");
    pool.widen(true);
    require(together(5), "the extra threads of a wide pool take no reads");
    pool.widen(false);
    require(together(2) && !together(3), "the extra threads stayed");
}

void run() {
    Fixture fixture;
    ninfer::FileReadPool pool(fixture.paths);
    // Reads of one byte to several parts, from offsets inside a page, two files in turn, an empty
    // read and one that ends with its file.
    constexpr std::size_t count = 97;
    std::vector<std::vector<std::uint8_t>> outputs(count);
    std::vector<ninfer::FileRead> reads;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t size = i % 13 == 0 ? 3'300'017 : i % 5 == 0 ? 0 : 1 + i * 7919 % 700'000;
        const auto whole       = fixture.bytes[i % 2].size();
        outputs[i].resize(size);
        reads.push_back({i % 2, i == 90 ? whole - size : i * 104'729 % (whole - size), outputs[i]});
    }
    const auto same = [&](std::size_t i) {
        const auto& read = reads[i];
        return std::equal(read.destination.begin(), read.destination.end(),
                          fixture.bytes[read.file].begin() + std::ptrdiff_t(read.offset));
    };
    const auto clear = [&] {
        for (auto& output : outputs) { std::fill(output.begin(), output.end(), 0); }
    };
    for (int repeat = 0; repeat < 20; ++repeat) {
        clear();
        std::vector<std::size_t> landings;
        pool.read(reads, [&](std::size_t i) {
            require(same(i), "a read landed before its bytes");
            landings.push_back(i);
        });
        std::size_t next = 0;
        for (std::size_t i = 0; i < count; ++i) {
            require(same(i), "the read bytes differ");
            if (outputs[i].empty()) { continue; }
            require(next < landings.size() && landings[next++] == i,
                    "the reads did not land once each, in turn");
        }
        require(next == landings.size(), "an empty read landed");
        clear();
        pool.read(reads);
        for (std::size_t i = 0; i < count; ++i) { require(same(i), "the read bytes differ"); }
    }
    pool.read({});
    // A read past a file's end and a landing that throws end the batch; the pool takes the next.
    auto past = reads;
    past[40]  = {0, fixture.bytes[0].size() - 5, outputs[39]};
    past[39]  = {1, 0, {}};
    refused<std::runtime_error>([&] { pool.read(past); });
    std::size_t landed = 0;
    refused<std::runtime_error>([&] { pool.read(past, [&](std::size_t i) { landed = i; }); });
    require(landed < 40, "a read behind a failed one landed");
    refused<std::logic_error>([&] {
        pool.read(reads, [](std::size_t i) {
            if (i == 3) { throw std::logic_error("landing"); }
        });
    });
    const ninfer::FileRead unknown{2, 0, outputs[0]};
    refused<std::invalid_argument>([&] { pool.read(std::span(&unknown, 1)); });
    clear();
    pool.read(reads);
    for (std::size_t i = 0; i < count; ++i) { require(same(i), "a failed batch spoiled the next"); }
    refused<std::runtime_error>([&] {
        const std::array<std::filesystem::path, 1> missing{fixture.paths[0].string() + ".missing"};
        ninfer::FileReadPool none(missing);
    });
    // Reads whose bytes host memory already holds copy them from there, beside file reads of the
    // same batch, and land in turn; their file index is not checked.
    {
        std::vector<std::uint8_t> held(1'200'003);
        for (std::size_t i = 0; i < held.size(); ++i) { held[i] = std::uint8_t(i * 131 + 7); }
        auto mixed = reads;
        for (std::size_t i = 1; i < count; i += 3) {
            const std::size_t size = std::min<std::size_t>(outputs[i].size(), held.size());
            mixed[i] = {7, 0, {outputs[i].data(), size}, held.data() + (held.size() - size) / 2};
        }
        clear();
        std::size_t landings = 0;
        pool.read(mixed, [&](std::size_t) { ++landings; });
        for (std::size_t i = 0; i < count; ++i) {
            const auto& read = mixed[i];
            require(read.source == nullptr
                        ? same(i)
                        : std::equal(read.destination.begin(), read.destination.end(), read.source),
                    "a read from host memory or a file beside it holds other bytes");
        }
        require(landings == std::size_t(std::count_if(mixed.begin(), mixed.end(), [](const auto& r) {
                                return !r.destination.empty();
                            })),
                "reads from host memory did not land once each");
    }
    // Batches overlap: as many as the pool takes are read in turn, each lands its own reads in
    // order, and new ones begin behind those under way.
    {
        constexpr std::size_t batches = ninfer::FileReadPool::kBatches;
        constexpr std::size_t each    = 8;
        clear();
        const auto batch = [&](std::size_t b) {
            return std::span<const ninfer::FileRead>(reads).subspan(b * each, each);
        };
        std::size_t begun = 0, next = 0;
        while (begun < batches) { pool.begin(batch(begun++)); }
        refused<std::logic_error>([&] { pool.begin(batch(begun)); });
        refused<std::logic_error>([&] { pool.read(batch(begun)); });
        for (std::size_t b = 0; b < 3 * batches; ++b) {
            pool.land([&](std::size_t i) {
                const std::size_t read = b * each + i;
                require(read >= next, "a batch's reads landed out of turn");
                next = read + 1;
                require(same(read), "an overlapping batch landed before its bytes");
            });
            require(next > b * each, "a batch landed no read");
            if (begun < 3 * batches) { pool.begin(batch(begun++)); }
        }
        refused<std::logic_error>([&] { pool.land(); });
        for (std::size_t i = 0; i < 3 * batches * each; ++i) {
            require(same(i), "overlapping batches read other bytes");
        }
        // A failed batch leaves the next one alone, and drop() ends those under way.
        clear();
        std::vector<ninfer::FileRead> failing(past.begin(), past.end());
        std::vector<std::vector<std::uint8_t>> elsewhere;
        for (auto& read : failing) {
            elsewhere.emplace_back(read.destination.size());
            read.destination = elsewhere.back();
        }
        pool.begin(failing);
        pool.begin(batch(5));
        refused<std::runtime_error>([&] { pool.land(); });
        pool.land();
        for (std::size_t i = 5 * each; i < 6 * each; ++i) {
            require(same(i), "a failed batch spoiled the one behind it");
        }
        pool.begin(reads);
        pool.begin(failing);
        pool.begin({});
        pool.drop();
        pool.drop();
        for (auto& output : outputs) { std::fill(output.begin(), output.end(), 0xa5); }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        for (const auto& output : outputs) {
            require(std::all_of(output.begin(), output.end(), [](auto v) { return v == 0xa5; }),
                    "a dropped batch wrote to its outputs");
        }
        clear();
        pool.read(reads);
        for (std::size_t i = 0; i < count; ++i) {
            require(same(i), "a drop spoiled the next batch");
        }
    }
    std::cout << "file read pool PASS\n";
}
} // namespace

int main() {
    try {
        widening();
        run();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
