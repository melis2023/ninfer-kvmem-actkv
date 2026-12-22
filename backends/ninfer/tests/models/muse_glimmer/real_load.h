#pragma once

// Loads a Muse Glimmer artifact for the tests on real artifacts: the text model (no vision tower;
// the DFlash2 drafter with `dflash2`), with the artifact's ablation when it carries one.
#include "artifact/reader.h"
#include "core/device.h"
#include "models/muse_glimmer/model.h"

#include <memory>

namespace ninfer::test {

inline std::unique_ptr<models::muse_glimmer::Model> load_muse(const artifact::Reader& reader,
                                                              const char* path,
                                                              DeviceContext& device,
                                                              bool dflash2 = false) {
    models::muse_glimmer::LoadOptions load;
    load.artifact = path;
    load.dflash2  = dflash2;
    return models::muse_glimmer::load_model(reader, load, device);
}

} // namespace ninfer::test
