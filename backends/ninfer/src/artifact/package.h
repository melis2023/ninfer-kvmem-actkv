#pragma once

#include "artifact/schema.h"

namespace ninfer::artifact {

[[nodiscard]] Directory parse_package(std::string_view bytes, std::string_view name,
                                      DirectoryRole role);

} // namespace ninfer::artifact
