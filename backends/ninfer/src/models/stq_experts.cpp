#include "models/stq_experts.h"

#include "models/qwen3_5/load/bindings.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models {

std::optional<StqExpertUses>
stq_expert_uses(qwen3_5::loading::Bindings& bindings, const std::string& prefix,
                const std::string& product_input, const std::string& down_input,
                std::uint64_t hidden, std::uint64_t width) {
    if (!bindings.binder.contains(prefix + "gate_up")) { return std::nullopt; }
    auto gate_up = bindings.input_basis(prefix + "gate_up", product_input, hidden);
    auto down    = bindings.input_basis(prefix + "down", down_input, width);
    if (gate_up.has_value() != down.has_value()) {
        throw artifact::ArtifactError(prefix +
                                      ": one of a layer's expert banks has the tables of an STQ "
                                      "input basis, the other has none");
    }
    if (!gate_up) { return std::nullopt; }
    return StqExpertUses{*gate_up, *down};
}

StqExperts::StqExperts(std::span<const QType> gate_up, std::span<const QType> down,
                       const RpbhInput& gate_up_basis, const RpbhInput& down_basis)
    : gate_up_(gate_up), down_(down), gate_up_basis_(gate_up_basis), down_basis_(down_basis) {
    if (gate_up_basis.permutation == nullptr || down_basis.permutation == nullptr) {
        throw std::invalid_argument("STQ experts need the tables of their input basis");
    }
}

std::size_t StqExperts::scratch_bytes(int hidden, int width, int tokens, int pairs, int experts) {
    RpbhInput widest; // two rounds need the most
    widest.rounds    = 2;
    const int narrow = std::min(tokens, ops::kStqProductTokens);
    return std::max({ops::stq_expert_input_bytes(tokens, hidden, widest),
                     ops::stq_expert_input_bytes(pairs, width, widest),
                     ops::stq_expert_input_bytes(narrow, hidden, widest) +
                         ops::stq_products_bytes(hidden, width, narrow, pairs / tokens, experts)});
}

ops::StqProductBanks StqExperts::decode_banks(const DecodeCall& call) const {
    const auto e = std::ptrdiff_t(call.experts);
    ops::StqProductBanks out;
    out.first      = {call.tables + 2 * e, call.tables, &gate_up_};
    out.down       = {call.tables + 3 * e, call.tables + e, &down_};
    out.input      = gate_up_basis_;
    out.middle     = down_basis_;
    out.activation = call.activation;
    out.hidden     = call.hidden;
    out.width      = call.width;
    out.top        = call.top_k;
    out.experts    = call.experts;
    return out;
}

bool StqExperts::decodes(int hidden, int width, int tokens, int top_k) const {
    DecodeCall call;
    call.width  = width;
    call.hidden = hidden;
    call.top_k  = top_k;
    return ops::stq_products_supported(decode_banks(call), tokens);
}

void StqExperts::decode(const DecodeCall& call, const __nv_bfloat16* x,
                        const ops::StqProductPairs& pairs, const ops::StqProductOut& out,
                        WorkspaceArena& space, cudaStream_t stream) const {
    auto scope       = space.scope();
    const auto banks = decode_banks(call);
    void* const own =
        space.alloc_bytes(ops::stq_expert_input_bytes(call.tokens, call.hidden, banks.input)).data;
    void* const products = space
                               .alloc_bytes(ops::stq_products_bytes(
                                   call.hidden, call.width, call.tokens, call.top_k, call.experts))
                               .data;
    const auto input = ops::stq_expert_input(x, call.tokens, call.hidden, banks.input, own, stream);
    ops::stq_products(banks, call.tokens, input, pairs, out, products, stream);
}

void StqExperts::gate_up_rows(const Call& call, const __nv_bfloat16* x, int top_k, float* out,
                              void* scratch, cudaStream_t stream) const {
    const auto e = std::ptrdiff_t(call.experts);
    const ops::StqExpertBank bank{call.tables + 2 * e, call.tables, &gate_up_};
    const auto input = ops::stq_expert_input(x, call.pairs / top_k, call.hidden, gate_up_basis_,
                                             scratch, stream);
    ops::stq_expert_rows(bank, 2 * call.width, call.hidden, gate_up_basis_, call.routing,
                         call.max_active, call.pairs, input, top_k, out, ops::StqRowsOut::Fp32,
                         stream);
}

void StqExperts::down_rows(const Call& call, const __nv_bfloat16* middle, float* out,
                           void* scratch, cudaStream_t stream) const {
    const auto e = std::ptrdiff_t(call.experts);
    const ops::StqExpertBank bank{call.tables + 3 * e, call.tables + e, &down_};
    const auto input =
        ops::stq_expert_input(middle, call.pairs, call.width, down_basis_, scratch, stream);
    ops::stq_expert_rows(bank, call.hidden, call.width, down_basis_, call.routing, call.max_active,
                         call.pairs, input, 1, out, ops::StqRowsOut::Fp32, stream);
}

StqExpertPlan::StqExpertPlan(const StqBank& gate_up_bank, const StqBank& down_bank,
                             const RpbhInput& input, const RpbhInput& middle)
    : gate_up(gate_up_bank.formats), down(down_bank.formats),
      gate_up_norms(gate_up_bank.norms.size() * sizeof(std::uint64_t)),
      down_norms(down_bank.norms.size() * sizeof(std::uint64_t)) {
    static_assert(sizeof(std::uint64_t) == sizeof(void*));
    gate_up_norms.copy_from_host(gate_up_bank.norms.data(), gate_up_norms.bytes);
    down_norms.copy_from_host(down_bank.norms.data(), down_norms.bytes);
    weights = {.gate_up       = &gate_up,
               .down          = &down,
               .gate_up_norms = static_cast<const void* const*>(gate_up_norms.p),
               .down_norms    = static_cast<const void* const*>(down_norms.p),
               .input         = input,
               .middle        = middle};
}

void StqExpertPlan::share(const Weight& gate, const Weight& up, const Weight& down_rows) {
    shared              = {gate, up, down_rows};
    weights.shared_gate = &shared[0];
    weights.shared_up   = &shared[1];
    weights.shared_down = &shared[2];
}

} // namespace ninfer::models
