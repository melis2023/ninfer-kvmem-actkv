#pragma once

// Mistral 5 Nano's cache rows (--kv-dtype): one position of one attention layer, its 256 keys, 256
// values and 128 index keys. The model rounds all three to E4M3 over one power of two a 128
// (kernels.cu round_fp8). `Exact` keeps those codes and powers, the rounded values without loss;
// the engine's row codings (ops/kv_cache/kv_row.h) keep the keys and values at eight or four bits,
// the keys of the rk formats Hadamard-rotated (ops/kv_cache/row128.h), while the index keys stay
// exact. A row holds the key codes, the value codes, the index keys' 128 codes, the key scales, the
// value scales and the index keys' exponent byte, padded to 16 bytes. Under the sealed formats
// (sk4v4, sk4v2, sk2v2) a layer keeps its keys and values in sealed pages (core/sealed_kv.h) and its
// rows hold only the index keys (`Index`).

#include "ops/kv_cache/kv_row.h"
#include "ops/kv_cache/row128.h"

#include <cstdint>
#include <type_traits>

namespace ninfer::models::mistral5 {

// A plane's coding. Exact: a 128's E4M3 codes and one exponent byte, an FP32's exponent field (0
// for a zero 128). The others are the engine's codings of the same names.
enum class Coding : std::uint8_t { Exact, Int8G64, Int4G32, Lloyd4, Nvfp4G16, Int4E8, RootE8 };

// An attention layer's rows: BF16 (the MTP layer's, and the target layers' under --kv-dtype bf16),
// a key and a value coding, or the index keys alone (`Index`, beside sealed pages).
enum class KvForm : std::uint8_t { Bf16, Exact, K8v4, Nvfp4, Rk8v4, Rk4v4, Rk4v4E8, Rk2v4E8, Index };

NINFER_KV_ROW_HOST_DEVICE constexpr Coding key_coding(KvForm f) {
    switch (f) {
    case KvForm::Nvfp4: return Coding::Nvfp4G16;
    case KvForm::Rk8v4: return Coding::Int8G64;
    case KvForm::Rk4v4: return Coding::Lloyd4;
    case KvForm::Rk4v4E8: return Coding::Int4E8;
    case KvForm::Rk2v4E8: return Coding::RootE8;
    default: return Coding::Exact;
    }
}

NINFER_KV_ROW_HOST_DEVICE constexpr Coding value_coding(KvForm f) {
    switch (f) {
    case KvForm::K8v4:
    case KvForm::Nvfp4: return Coding::Nvfp4G16;
    case KvForm::Rk8v4:
    case KvForm::Rk4v4:
    case KvForm::Rk4v4E8:
    case KvForm::Rk2v4E8: return Coding::Int4G32;
    default: return Coding::Exact;
    }
}

// The rk formats store each 128 of keys as H k / 8 and turn the queries by H / 16 (row128.h).
NINFER_KV_ROW_HOST_DEVICE constexpr bool rotated(KvForm f) {
    return f == KvForm::Rk8v4 || f == KvForm::Rk4v4 || f == KvForm::Rk4v4E8 ||
           f == KvForm::Rk2v4E8;
}

NINFER_KV_ROW_HOST_DEVICE constexpr ops::kv_row::KvCoding engine_coding(Coding c) {
    using ops::kv_row::KvCoding;
    switch (c) {
    case Coding::Int8G64: return KvCoding::Int8G64;
    case Coding::Int4G32: return KvCoding::Int4G32;
    case Coding::Lloyd4: return KvCoding::Lloyd4;
    case Coding::Nvfp4G16: return KvCoding::Nvfp4G16;
    case Coding::Int4E8: return KvCoding::Int4E8;
    case Coding::RootE8: return KvCoding::RootE8;
    default: return KvCoding::Mxfp8; // E4M3 codes, one byte a code
    }
}

// The bytes of 256 values' codes and of their scales.
NINFER_KV_ROW_HOST_DEVICE constexpr int code_bytes(Coding c) {
    return ops::kv_row::code_bytes(engine_coding(c), 256);
}

NINFER_KV_ROW_HOST_DEVICE constexpr int scale_bytes(Coding c) {
    return c == Coding::Exact ? 2 : ops::kv_row::scale_bytes(engine_coding(c), 256);
}

// Where a row's parts begin, the keys' codes at 0, and its bytes.
struct RowLayout {
    int values, index, key_scales, value_scales, index_scale, bytes;
};

NINFER_KV_ROW_HOST_DEVICE constexpr RowLayout row_layout(KvForm f) {
    if (f == KvForm::Bf16) { return {512, 1024, 1280, 1280, 1280, 1280}; }
    if (f == KvForm::Index) { return {0, 0, 128, 128, 128, 144}; }
    RowLayout r{};
    r.values       = code_bytes(key_coding(f));
    r.index        = r.values + code_bytes(value_coding(f));
    r.key_scales   = r.index + 128;
    r.value_scales = r.key_scales + scale_bytes(key_coding(f));
    r.index_scale  = r.value_scales + scale_bytes(value_coding(f));
    r.bytes        = (r.index_scale + 1 + 15) / 16 * 16;
    return r;
}

static_assert(row_layout(KvForm::Exact).bytes == 656 &&
              row_layout(KvForm::Exact).index_scale == 644);

// fn(std::integral_constant<KvForm, f>{}): a kernel's instance for a form of keys and values known
// at run time (not `Index`, whose rows hold none).
template <typename Fn>
decltype(auto) with_form(KvForm f, Fn&& fn) {
    using F = KvForm;
    switch (f) {
    case F::Exact: return fn(std::integral_constant<F, F::Exact>{});
    case F::K8v4: return fn(std::integral_constant<F, F::K8v4>{});
    case F::Nvfp4: return fn(std::integral_constant<F, F::Nvfp4>{});
    case F::Rk8v4: return fn(std::integral_constant<F, F::Rk8v4>{});
    case F::Rk4v4: return fn(std::integral_constant<F, F::Rk4v4>{});
    case F::Rk4v4E8: return fn(std::integral_constant<F, F::Rk4v4E8>{});
    case F::Rk2v4E8: return fn(std::integral_constant<F, F::Rk2v4E8>{});
    default: return fn(std::integral_constant<F, F::Bf16>{});
    }
}

} // namespace ninfer::models::mistral5
