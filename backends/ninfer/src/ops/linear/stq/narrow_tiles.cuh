// Device functions of the narrow STQ products, whose time is that of decoding: a tile is decoded
// for one to eight columns. The codes are OrbitQuant's (orbitquant/stq_tile.cuh); its decoder is
// made for products of many columns.
#pragma once

#include <orbitquant/stq_tile.cuh>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::detail {

// OrbitQuant's LaneWindow, or its WarpWindow with kTensor, in fewer instructions. A window is moved
// to the top of its register and then to the bottom. Written in C++, both steps become a shift and
// a mask in the logic units; as they stand here, the multiply-add units take the first one.
template <int kBits, bool kTensor>
struct NarrowWindow : std::conditional_t<kTensor, orbitquant::stq::cuda::WarpWindow<kBits>,
                                         orbitquant::stq::cuda::LaneWindow<kBits>> {
    using Base = std::conditional_t<kTensor, orbitquant::stq::cuda::WarpWindow<kBits>,
                                    orbitquant::stq::cuda::LaneWindow<kBits>>;

    __device__ __forceinline__ explicit NarrowWindow(int lane) : Base(lane) {}

    __device__ __forceinline__ uint2 codes(const std::uint32_t* tile) const {
        return codes(this->words(tile));
    }

    __device__ __forceinline__ uint2 codes(uint2 words) const {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
        return Base::codes(words);
#else
        std::uint32_t low[4], high[4];
        if constexpr (kBits == 4) { // the offset is 16
            hashes<0>(__funnelshift_l(words.y, words.x, 16), low);
            hashes<0>(words.y, high);
        } else {
            const std::uint32_t bits = __funnelshift_l(words.y, words.x, this->offset);
            hashes<32 - kSpan + kRate / 4>(bits, low);
            if constexpr (kSpan > 32) {
                hashes<0>(__funnelshift_lc(words.y, words.x, this->offset + kSpan - 32), high);
            } else {
                hashes<0>(bits, high);
            }
        }
        return make_uint2(four_codes(low), four_codes(high));
#endif
    }

private:
    static constexpr auto kFormat = orbitquant::stq::format(kBits);
    static constexpr int kRate    = kFormat.rate();
    // The bits that the windows of a lane's eight slots take from Base::offset on (LaneWindow).
    static constexpr int kSpan = kBits == 3 ? 39 : kBits == 4 ? 48 : kBits == 5 ? 50 : 32;

    // The window that ends kShift bits before the end of `bits`.
    template <int kShift>
    __device__ __forceinline__ static std::uint32_t window_at(std::uint32_t bits) {
        constexpr int kUnused = 32 - kFormat.window_bits;
        if constexpr (kShift == 0) {
            return bits & (0xFFFFFFFFU >> kUnused);
        } else {
            std::uint32_t top = bits, window;
            if constexpr (kShift != kUnused) {
                asm("shl.b32 %0, %1, %2;" : "=r"(top) : "r"(bits), "n"(kUnused - kShift));
            }
            asm("shr.u32 %0, %1, %2;" : "=r"(window) : "r"(top), "n"(kUnused));
            return window;
        }
    }

    // LaneWindow's slot_hashes: the masked hashes of four slots, the last window ending kLate bits
    // before `bits` does.
    template <int kLate, int kSlot = 0>
    __device__ __forceinline__ static void hashes(std::uint32_t bits, std::uint32_t (&out)[4]) {
        if constexpr (kSlot < 4) {
            constexpr auto kCodebook = orbitquant::stq::codebook_constants(kBits);
            constexpr int kValues    = kFormat.values_per_window;
            const std::uint32_t hash =
                window_at<(3 - kSlot) / kValues * kFormat.fresh_bits(1) + kLate>(bits) *
                kCodebook.multiplier;
            out[kSlot] = hash & kCodebook.masks[0];
            if constexpr (kValues == 2) {
                out[kSlot + 1] = __funnelshift_l(hash, hash, kCodebook.turn) & kCodebook.masks[1];
            }
            hashes<kLate, kSlot + kValues>(bits, out);
        }
    }

    // The codes of four masked hashes, one byte each.
    __device__ __forceinline__ std::uint32_t four_codes(const std::uint32_t (&hashes)[4]) const {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
        if constexpr (kTensor) {
            constexpr std::uint32_t kRound = 0x5E005E00, kAdd = Base::kScaleLater ? 0 : kRound;
            std::uint32_t first, second;
#    if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
            asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, "
                "{%6, %7}, {%8, %8};"
                : "=r"(first), "=r"(second)
                : "r"(hashes[0]), "r"(hashes[2]), "r"(hashes[1]), "r"(hashes[3]), "r"(this->even),
                  "r"(this->odd), "r"(kAdd));
#    else
            asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, "
                "{%5, %5};"
                : "=r"(first), "=r"(second)
                : "r"(hashes[0]), "r"(hashes[2]), "r"(this->even), "r"(kAdd));
            asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, "
                "{%0, %1};"
                : "+r"(first), "+r"(second)
                : "r"(hashes[1]), "r"(hashes[3]), "r"(this->odd));
#    endif
            if constexpr (Base::kScaleLater) {
                constexpr std::uint32_t kFactor =
                    0x10001U * orbitquant::stq::cuda::code_factor(kBits);
                asm("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(first) : "r"(kFactor), "r"(kRound));
                asm("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(second) : "r"(kFactor), "r"(kRound));
            }
            return __byte_perm(first, second, 0x6420);
        }
#endif
        return __byte_perm(orbitquant::stq::cuda::two_codes<kBits>(hashes[0], hashes[1]),
                           orbitquant::stq::cuda::two_codes<kBits>(hashes[2], hashes[3]), 0x6420);
    }
};

// The words that a lane reads of the tiles of a band, at a place that moves by whole groups of
// tiles: the loads of a group then differ by constants and their addresses take no instructions.
template <int kBits, class Window>
class TileCursor {
public:
    static constexpr int kWords = orbitquant::stq::format(kBits).tile_words();

    TileCursor() = default;

    __device__ __forceinline__ TileCursor(const Window& window, const std::uint32_t* tile)
        : first_(tile + window.first), second_(tile + window.second) {
        if constexpr (kBits == 5) { third_ = tile + window.third; }
    }

    // Window::words of the tile `ahead` tiles on.
    __device__ __forceinline__ uint2 words(const Window& window, int ahead) const {
        return words_at(window, ahead * kWords);
    }

    // The same `at` words on.
    __device__ __forceinline__ uint2 words_at(const Window& window, int at) const {
        const uint2 pair = make_uint2(first_[at], second_[at]);
        if constexpr (kBits == 5) {
            return make_uint2(__funnelshift_l(pair.y, pair.x, window.half),
                              __funnelshift_l(third_[at], pair.y, window.half));
        }
        return pair;
    }

    __device__ __forceinline__ void move(const Window&, int tiles) { move(tiles); }

    __device__ __forceinline__ void move(int tiles) {
        const std::ptrdiff_t by = std::ptrdiff_t(tiles) * kWords;
        first_ += by;
        second_ += by;
        if constexpr (kBits == 5) { third_ += by; }
    }

private:
    const std::uint32_t* first_  = nullptr;
    const std::uint32_t* second_ = nullptr;
    const std::uint32_t* third_  = nullptr; // only at 5 bits
};

} // namespace ninfer::ops::detail
