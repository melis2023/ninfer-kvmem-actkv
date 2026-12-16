#pragma once

namespace ninfer {

// Raises `kernel`'s dynamic shared memory limit on the current device to at least `bytes`, once per
// device and kernel. Function attributes belong to one device context, so each GPU needs its own
// call. The key is the host stub the calling translation unit launches: CUDA 13's nvcc gives a
// template kernel's stub internal linkage in every translation unit that instantiates it
// (-static-global-template-stub, on by default), and each stub launches its own copy of the device
// function, with attributes of its own. A cache keyed by a type or by a function-local static in a
// header is merged across translation units by the linker, so it would configure only the first
// copy and leave the next launch of another to fail with cudaErrorInvalidValue.
void raise_dynamic_shared_memory(const void* kernel, int bytes);

template <class... Args>
void raise_dynamic_shared_memory(void (*kernel)(Args...), int bytes) {
    raise_dynamic_shared_memory(reinterpret_cast<const void*>(kernel), bytes);
}

} // namespace ninfer
