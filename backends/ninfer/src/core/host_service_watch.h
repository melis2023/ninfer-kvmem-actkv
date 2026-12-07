#pragma once

#include <functional>
#include <string>

namespace ninfer {

// A host service of CUDA device `device` that a device stall message (core/device_wait.h) names.
// The message also lists every wait in progress, so that it tells a device that never asked the
// service from a service that never answered and from an answer the device never saw. `describe`
// returns one line; it runs on the monitoring thread while the message is written and takes no lock
// the service may hold. `key` is any address unique to the service while it is watched.
void watch_host_service(int device, const void* key, std::function<std::string()> describe);
void unwatch_host_service(const void* key) noexcept;

} // namespace ninfer
