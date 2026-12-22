#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_parallel.h"
#include "core/gpu_socket.h"
#include "core/tensor_parallel.h"
#include "core/tensor_split.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer {

std::vector<double> rank_delivery_shares(const DeviceContext& device, std::span<const double> room,
                                         double bytes) {
    return delivery_shares(room, bytes, [&](DeliveryBandwidth kind) {
        return kind == DeliveryBandwidth::Bus ? rank_host_copy_bandwidth(device)
                                               : rank_copy_bandwidth(device);
    });
}

namespace {

void create_fence(cudaEvent_t& event) {
    const auto error = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("expert exchange fence: ") +
                                 cudaGetErrorString(error));
    }
}

unsigned long long stream_capture_id(cudaStream_t stream) {
    unsigned long long id          = 0;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, &id));
    return status == cudaStreamCaptureStatusActive ? id : 0;
}

void destroy_ev(cudaEvent_t& ev) noexcept {
    if (ev != nullptr) {
        (void)cudaEventDestroy(ev);
        ev = nullptr;
    }
}

} // namespace

ExpertParallelExchange::ExpertParallelExchange(const DeviceContext& context,
                                               std::size_t input_bytes, std::size_t part_bytes,
                                               bool force_staged)
    : root_device_(context.size() > 0 ? context.rank(0).device : 0), input_bytes_(input_bytes),
      part_bytes_(part_bytes) {
    if (context.size() < 2) {
        throw std::invalid_argument("expert parallelism needs at least two ranks");
    }
    if (input_bytes == 0 || part_bytes == 0) {
        throw std::invalid_argument(
            "an expert-parallel exchange carries a positive input and part");
    }
    std::vector<int> devices(context.size());
    for (std::size_t r = 0; r < devices.size(); ++r) { devices[r] = context.rank(r).device; }
    shared_ = force_staged ? devices.size() > 2 : share_expert_input(devices);
    // Rank 0 writes every input and reads every part, so the staging buffers sit beside it.
    const GpuSocketScope beside_root(root_device_);
    peers_.resize(context.size());
    for (std::size_t r = 1; r < context.size(); ++r) {
        Peer& peer  = peers_[r];
        peer.device = devices[r];
        if (!shared_ || (devices[r] == root_device_ && !force_staged)) {
            peer.down = std::make_unique<StageLink>(context, 0, r,
                                                    StageLinkOptions{.slot_bytes   = input_bytes,
                                                                     .slots        = 2,
                                                                     .force_staged = force_staged});
        }
        peer.up = std::make_unique<StageLink>(
            context, r, 0,
            StageLinkOptions{.slot_bytes = part_bytes, .slots = 2, .force_staged = force_staged});
        {
            RankBinding bind(context, r);
            peer.input = DeviceBuffer(input_bytes);
            peer.part  = DeviceBuffer(part_bytes);
        }
        RankBinding bind(context, 0);
        peer.received = DeviceBuffer(part_bytes);
    }
    if (!shared_) { return; }
    try {
        DeviceBinding root(root_device_);
        for (DownSlot& slot : down_slots_) {
            const auto error = cudaHostAlloc(&slot.host, input_bytes, cudaHostAllocPortable);
            if (error != cudaSuccess) {
                throw std::runtime_error(std::string("expert exchange slot: ") +
                                         cudaGetErrorString(error));
            }
            for (auto& event : slot.filled) { create_fence(event); }
        }
        for (std::size_t r = 1; r < peers_.size(); ++r) {
            if (peers_[r].down) { continue; }
            DeviceBinding bind(peers_[r].device);
            for (auto& slot : peers_[r].drained) {
                for (auto& event : slot) { create_fence(event); }
            }
        }
    } catch (...) {
        release_download();
        throw;
    }
}

ExpertParallelExchange::~ExpertParallelExchange() {
    if (shared_) { release_download(); }
}

void ExpertParallelExchange::release_download() noexcept {
    for (std::size_t r = 1; r < peers_.size(); ++r) {
        DeviceBinding bind(peers_[r].device);
        for (std::size_t s = 0; s < 2; ++s) {
            for (cudaEvent_t& ev : peers_[r].drained[s]) { destroy_ev(ev); }
        }
    }
    for (DownSlot& slot : down_slots_) {
        {
            DeviceBinding bind(root_device_);
            for (cudaEvent_t& ev : slot.filled) { destroy_ev(ev); }
        }
        if (slot.host != nullptr) {
            (void)ninfer::free_host_memory(slot.host);
            slot.host = nullptr;
        }
    }
}

std::size_t ExpertParallelExchange::send(const void* source, std::size_t bytes,
                                         cudaStream_t stream) {
    if (bytes > input_bytes_) {
        throw std::invalid_argument("expert-parallel input exceeds its slot");
    }
    const std::size_t slot = next_slot_;
    next_slot_             = (next_slot_ + 1) % 2;
    for (std::size_t r = 1; r < peers_.size(); ++r) {
        if (peers_[r].down) { peers_[r].down->send(source, bytes, slot, stream); }
    }
    if (!shared_) { return slot; }
    DownSlot& target = down_slots_[slot];
    DeviceBinding bind(root_device_);
    const unsigned long long capture = stream_capture_id(stream);
    for (std::size_t r = 1; r < peers_.size(); ++r) {
        if (peers_[r].down) { continue; }
        for (std::size_t piece = 0; piece < target.pieces; ++piece) {
            if (peers_[r].drained_capture[slot][piece] != capture) { continue; }
            CUDA_CHECK(cudaStreamWaitEvent(stream, peers_[r].drained[slot][piece], 0));
        }
    }
    const std::size_t pieces      = bytes < kLinkMinimumPipelinedBytes ? 1 : kLinkPipelineDepth;
    target.pieces                 = pieces;
    const std::size_t piece_bytes = (bytes + pieces - 1) / pieces;
    for (std::size_t piece = 0; piece < pieces; ++piece) {
        const std::size_t offset = std::min(piece * piece_bytes, bytes);
        const std::size_t length = std::min(piece_bytes, bytes - offset);
        if (length != 0) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(target.host) + offset,
                                       static_cast<const std::byte*>(source) + offset, length,
                                       cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaEventRecord(target.filled[piece], stream));
    }
    return slot;
}

void* ExpertParallelExchange::receive(std::size_t rank, std::size_t bytes, std::size_t slot,
                                      cudaStream_t stream) {
    if (rank == 0 || bytes > input_bytes_) {
        throw std::invalid_argument("invalid expert-parallel receiver or input size");
    }
    Peer& peer = peers_.at(rank);
    if (peer.down) {
        peer.down->recv(peer.input.p, bytes, slot, stream);
        return peer.input.p;
    }
    const DownSlot& source        = down_slots_.at(slot);
    const std::size_t pieces      = source.pieces;
    const std::size_t piece_bytes = (bytes + pieces - 1) / pieces;
    DeviceBinding bind(peer.device);
    for (std::size_t piece = 0; piece < pieces; ++piece) {
        const std::size_t offset = std::min(piece * piece_bytes, bytes);
        const std::size_t length = std::min(piece_bytes, bytes - offset);
        CUDA_CHECK(cudaStreamWaitEvent(stream, source.filled[piece], 0));
        const unsigned long long capture = stream_capture_id(stream);
        if (length != 0) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(peer.input.p) + offset,
                                       static_cast<const std::byte*>(source.host) + offset, length,
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaEventRecord(peer.drained[slot][piece], stream));
        peer.drained_capture[slot][piece] = capture;
    }
    return peer.input.p;
}

void* ExpertParallelExchange::part(std::size_t rank) const { return peers_.at(rank).part.p; }

void ExpertParallelExchange::reply(std::size_t rank, std::size_t bytes, std::size_t slot,
                                   cudaStream_t stream) {
    if (bytes > part_bytes_) {
        throw std::invalid_argument("expert-parallel part exceeds its slot");
    }
    Peer& peer = peers_.at(rank);
    peer.up->send(peer.part.p, bytes, slot, stream);
}

std::vector<void*> ExpertParallelExchange::collect(std::size_t bytes, std::size_t slot,
                                                   cudaStream_t stream) {
    const std::vector<std::size_t> each(peers_.size() - 1, bytes);
    return collect(each, slot, stream);
}

std::vector<void*> ExpertParallelExchange::collect(std::span<const std::size_t> bytes,
                                                   std::size_t slot, cudaStream_t stream) {
    if (bytes.size() + 1 != peers_.size()) {
        throw std::invalid_argument("expert-parallel collect needs a size per peer");
    }
    std::vector<void*> out;
    for (std::size_t r = 1; r < peers_.size(); ++r) {
        if (bytes[r - 1] > part_bytes_) {
            throw std::invalid_argument("expert-parallel part exceeds its slot");
        }
        peers_[r].up->recv(peers_[r].received.p, bytes[r - 1], slot, stream);
        out.push_back(peers_[r].received.p);
    }
    return out;
}

std::size_t ExpertParallelExchange::device_bytes(std::size_t rank) const {
    if (rank == 0) { return (peers_.size() - 1) * part_bytes_; }
    return input_bytes_ + part_bytes_;
}

} // namespace ninfer
