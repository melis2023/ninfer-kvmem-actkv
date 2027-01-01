#pragma once

namespace ninfer::ops {

// ptxas runs another scheduling pass over a kernel whose mangled name holds "cutlass": the PTX and
// the bits of the results stay the same, the registers and the order of the instructions change.
// A kernel takes that pass through a last template parameter `class Schedule`, which puts this type's
// name into its own. Most kernels lose by it, so name only one measured faster on every generation
// that launches it (docs/maintainer/op-development.md, "ptxas' other schedule").
struct cutlass_schedule {};

} // namespace ninfer::ops
