#pragma once

#include "core/hadamard_signs.h"
#include "core/weight.h"

#include <variant>

namespace ninfer {

// A normalized Walsh-Hadamard transform of FP32-scaled channels. A forward
// projection applies output[N] after the product when present. A token table
// has no output factors and applies input[K] after the inverse transform.
struct ScaledHadamard {
    const float* input                                                   = nullptr;
    const float* output                                                  = nullptr;
    int block                                                            = 0;
    friend bool operator==(const ScaledHadamard&, const ScaledHadamard&) = default;
};

// The basis in which a stored matrix takes its input. A matrix has one of them at most.
//
//   none            the input as it is
//   HadamardSigns   hadamard_transform(input, signs): the caller rotates, and no Op reads the signs
//                   from a prepared weight
//   ScaledHadamard  scaled_project applies both channel vectors and keeps the rotation FP32
//   RpbhInput       OrbitQuant's rotations and activation codes: the matrix's own Op applies them
//                   (Weight::rpbh), so the caller passes the input as it is
//
// One RPBH round with the identity permutation is hadamard_transform with the same signs and block,
// bit for bit (tests/ops/test_hadamard_rpbh.cpp). What follows the rotation differs: the caller's
// rotation is rounded to BF16, and RPBH quantizes the FP32 values.
using MatrixBasis = std::variant<std::monostate, HadamardSigns, RpbhInput, ScaledHadamard>;

} // namespace ninfer
