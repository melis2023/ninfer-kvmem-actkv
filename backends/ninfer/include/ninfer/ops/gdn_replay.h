#pragma once

#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops {

struct GdnReplayFoldRow {
    std::int32_t source_state_slot;
    std::int32_t destination_state_slot;
    std::int32_t commit_columns;
    // The row's first column in each layer's record block; negative where the rows lie
    // active_width apart (GdnReplayRecords::layer).
    std::int32_t first_column = -1;
};

/**
 * Prepared Op: gdn_replay_fold
 *
 * Replays each row's [0,commit_columns) record prefix across every registered GDN layer and
 * updates the caller-selected absolute linear-attention destination state slot. rows[b] maps to the
 * record columns from its first_column, or from b * active_width; rows are not filtered,
 * compressed, or reordered. The active row count is rows.size() and must be in [1,8], every row's
 * columns lie in the layer's block of record_capacity * width columns, and the rows' columns do not
 * overlap. Record width is 2..64.
 *
 * source_state_slot and destination_state_slot are in [0,states.spec.slot_count). A row may be
 * in-place. Destinations are distinct and cannot overwrite another active row's source.
 * source_state_slot is the absolute slot used to produce that row's records. commit_columns is in
 * [0,T]. Zero is a
 * strict no-op for the row: no record or state is read and neither recurrent state nor convolution
 * history is written. For a positive extent, the Op consumes raw key/value/{g,beta} records in
 * order, writes the final FP32 recurrent state, and sets convolution history to
 * tail_3(old_history || conv_record[0:commit_columns]). Both state regions must be bit-identical
 * to the corresponding Nth snapshot of the same full physical record-producing block, with the
 * same initial state and represented inputs. Projection is not re-evaluated at the commit width.
 *
 * Construction validates the immutable record/state geometry, layout, address ranges and
 * disjointness once. execute() validates only active rows, state selectors and commit extents.
 * The bound record/state addresses must remain stable for the plan lifetime. CUDA Graph capture
 * copies row descriptors by value; replay consumes record/state contents at the bound addresses,
 * while changing host row descriptors requires a new capture.
 *
 * The Op admits the two registered all-layer geometries only, owns no workspace or device
 * allocation, and does not read query or generate token output. The four record planes are
 * read-only, disjoint, and do not overlap either state region.
 */
class GdnReplayFoldPlan {
public:
    GdnReplayFoldPlan(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states);

    // active_width is the widest row the round recorded, at most the block's columns; rows without
    // a first_column must have been written through GdnReplayRecords::layer at that width, the
    // others through GdnReplayRecords::columns.
    void execute(std::span<const GdnReplayFoldRow> rows, std::int32_t active_width,
                 cudaStream_t stream) const;

private:
    GdnReplayRecords records_;
    LinearAttentionStateAllLayersView states_;
};

} // namespace ninfer::ops
