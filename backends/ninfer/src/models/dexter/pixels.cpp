#include "models/dexter/pixels.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer::models::dexter {

// PyTorch's antialiased bilinear weights (a triangle as wide as the scale), normalized in double
// precision and rounded to 16 bits at the largest precision the greatest weight allows.
ResizeAxis resize_axis(int inputs, int outputs) {
    if (inputs < 1 || outputs < 1) { throw std::invalid_argument("resize: empty axis"); }
    const double scale   = double(inputs) / outputs;
    const double support = std::max(scale, 1.0);
    const double inverse = scale >= 1.0 ? 1.0 / scale : 1.0;
    ResizeAxis out;
    out.inputs  = inputs;
    out.outputs = outputs;
    out.taps    = int(std::ceil(support)) * 2 + 1;
    out.first.resize(outputs);
    std::vector<double> weights(std::size_t(outputs) * out.taps, 0.0);
    double greatest = 0;
    int used        = 1;
    for (int i = 0; i < outputs; ++i) {
        const double center = scale * (i + 0.5);
        const int low       = std::max(int(center - support + 0.5), 0);
        const int count =
            std::clamp(std::min(int(center + support + 0.5), inputs) - low, 0, out.taps);
        double total = 0;
        double* row  = weights.data() + std::size_t(i) * out.taps;
        for (int j = 0; j < count; ++j) {
            const double at = std::abs((j + low - center + 0.5) * inverse);
            row[j]          = at < 1.0 ? 1.0 - at : 0.0;
            total += row[j];
        }
        for (int j = 0; j < count; ++j) {
            if (total != 0) { row[j] /= total; }
            greatest = std::max(greatest, row[j]);
        }
        out.first[i] = low;
        used         = std::max(used, count);
    }
    while (out.precision < 22 &&
           int(0.5 + greatest * double(1 << (out.precision + 1))) < (1 << 15)) {
        ++out.precision;
    }
    out.weights.assign(std::size_t(outputs) * used, 0);
    for (int i = 0; i < outputs; ++i) {
        for (int j = 0; j < used; ++j) {
            out.weights[std::size_t(i) * used + j] = static_cast<std::int16_t>(
                int(0.5 + weights[std::size_t(i) * out.taps + j] * double(1 << out.precision)));
        }
    }
    out.taps = used;
    return out;
}

} // namespace ninfer::models::dexter
