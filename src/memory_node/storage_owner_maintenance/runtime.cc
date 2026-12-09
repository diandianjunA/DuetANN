#include "memory_node/storage_owner_maintenance/detail.hh"
#include "memory_node/storage_owner_maintenance/admission_policy.hh"
#include "memory_node/storage_owner_maintenance/search_lane_pool.hh"
#include "memory_node/storage_owner_cpu_plan.hh"
#include "memory_node/storage_owner_index/graph_pointer_validation.hh"
#include "gpu_search/maintenance_telemetry.hh"

using namespace memory_node_storage_owner_maintenance_detail;

bool MemoryNode::storage_owner_maintenance_enabled(const Configuration& config) {
  return !config.synchronous_exact_updates_enabled() &&
    config.storage_owner_maintenance_workers > 0;
}

void MemoryNode::start_storage_owner_maintenance_runtime(const Configuration& config) {
  auto* control = reinterpret_cast<gpu_search::format::StorageControlBlock*>(
    index_buffer_.get_full_buffer() + gpu_storage_control_offset_);
  lib_assert(control->magic == gpu_search::format::kStorageControlMagic &&
               control->version == gpu_search::format::kStorageControlVersion,
             "storage-owner maintenance control block is not initialized");
  std::atomic_ref<u64> next(control->next_maintenance_sequence);
  std::atomic_ref<u64> durable(control->durable_maintenance_sequence);
  const u64 initial_next = next.load(std::memory_order_acquire);
  const u64 initial_durable = durable.load(std::memory_order_acquire);
  lib_assert(initial_next == initial_durable + 1,
             "storage-owner cannot restart with unfinished in-memory maintenance");
  if (config.synchronous_exact_updates_enabled()) {
    // Coupled mode accepts only fresh inserts and owns no Stage1/Stage2
    // descriptors, completion ring, executor, tombstone cleanup, or reclaim
    // debt. Its storage-control next/durable watermarks therefore remain
    // unchanged.
    storage_owner_maintenance_completion_ring_.reset();
    storage_owner_maintenance_admission_limit_ = 0;
    storage_owner_maintenance_shutdown_.store(
      false, std::memory_order_release);
    storage_owner_maintenance_active_workers_.store(
      0, std::memory_order_relaxed);
    storage_owner_maintenance_enqueued_.store(0, std::memory_order_relaxed);
    storage_owner_maintenance_finalize_enqueued_.store(
      0, std::memory_order_relaxed);
    storage_owner_maintenance_cleanup_enqueued_.store(
      0, std::memory_order_relaxed);
    storage_owner_maintenance_wake_worker_count_.store(
      0, std::memory_order_release);
    storage_owner_search_lane_lease_limit_.store(
      0, std::memory_order_release);
    storage_owner_maintenance_started_ns_.store(0, std::memory_order_release);
    exact_insert_items_.store(0, std::memory_order_relaxed);
    exact_insert_total_ns_.store(0, std::memory_order_relaxed);
    exact_insert_remote_read_ns_.store(0, std::memory_order_relaxed);
    exact_insert_remote_reverse_ns_.store(0, std::memory_order_relaxed);
    exact_insert_search_ns_.store(0, std::memory_order_relaxed);
    exact_insert_prune_ns_.store(0, std::memory_order_relaxed);
    exact_insert_allocate_write_ns_.store(0, std::memory_order_relaxed);
    exact_insert_local_reverse_ns_.store(0, std::memory_order_relaxed);
    exact_insert_stage1_local_search_ns_.store(0, std::memory_order_relaxed);
    exact_insert_stage2_global_continuation_ns_.store(
      0, std::memory_order_relaxed);
    exact_insert_final_candidate_snapshot_ns_.store(
      0, std::memory_order_relaxed);
    exact_insert_rdma_wait_ns_.store(0, std::memory_order_relaxed);
    gpu_search::maintenance_telemetry::publish(
      reinterpret_cast<byte_t*>(control),
      gpu_search::maintenance_telemetry::Snapshot{
        .shard_id = storage_id_,
        .published_steady_ns = steady_now_ns(),
        .admission_window = 0,
        .active_stage2_context_limit = 0,
      });
    print_status(
      "storage-owner Stage2 maintenance executor: disabled "
      "(synchronous-exact; no descriptor ring or public debt)");
    return;
  }
  lib_assert(storage_owner_maintenance_enabled(config),
             "the two-stage update protocol requires a Stage2 executor");
  storage_owner_certificate_leases_ = std::make_unique<
    memory_node_storage_owner_maintenance_detail::CertificateLeaseTable>(
      config.R);
  storage_owner_maintenance_dependencies_.clear();
  const u32 rpc_parallelism = std::max<u32>(
    1, static_cast<u32>(num_clients_) *
       std::max<u32>(1, config.storage_owner_rpc_depth));
  const auto cpu_plan = memory_node_detail::derive_storage_owner_cpu_plan(
    core_assignment_.available_core_count(), num_compute_threads_,
    rpc_parallelism, config.storage_owner_maintenance_workers,
    num_storage_nodes_ > 0 ? num_storage_nodes_ - 1 : 0);
  const u32 worker_count = cpu_plan.maintenance_workers;
  lib_assert(worker_count != 0,
             "two-stage maintenance CPU plan produced no executor");
  lib_assert(worker_count <= storage_owner_maintenance_wake_channels_.size(),
             "maintenance worker count exceeds stable wake-channel capacity");
  lib_assert(storage_owner_maintenance_wake_worker_count_.load(
               std::memory_order_acquire) == 0,
             "maintenance wake channels are already active");
  for (u32 worker_id = 0; worker_id < worker_count; ++worker_id) {
    storage_owner_refinement_backpressure_[worker_id].store(
      0, std::memory_order_relaxed);
    auto& channel = storage_owner_maintenance_wake_channels_[worker_id];
    lib_assert(channel.waiters.load(std::memory_order_acquire) == 0,
               "maintenance wake channel retained a waiter across restart");
    channel.epoch.store(0, std::memory_order_relaxed);
    channel.context_scan_requested.store(false, std::memory_order_relaxed);
  }
  const size_t contexts_per_worker =
    stage2_worker_context_admission_limit(
      config.storage_owner_rpc_depth);
  const size_t snapshot_batch =
    std::max<u32>(1, config.storage_owner_search_snapshot_batch);
  const auto& peer_credit_plan = peer_rdma_read_credit_plan();
  const size_t ordinary_wave_limit = std::min<size_t>(
    peer_credit_plan.per_peer, peer_credit_plan.global);
  const size_t ordered_pair_wave_limit =
    memory_node_detail::peer_rdma_read_pair_wave_limit(peer_credit_plan);
  const size_t per_lane_peak_rdma_wrs =
    stage2_search_lane_peak_rdma_wrs(
      snapshot_batch, ordinary_wave_limit, ordered_pair_wave_limit);
  const size_t useful_lane_wave_rdma_wrs =
    std::max<size_t>(1, per_lane_peak_rdma_wrs);
  const size_t global_search_lane_count =
    stage2_global_search_lane_count(
      worker_count, contexts_per_worker,
      useful_lane_wave_rdma_wrs,
      peer_credit_plan.global);
  lib_assert(global_search_lane_count != 0,
             "global Stage2 lane allocation produced no runnable lane");
  // Allocate the registered substrate from the configured context pool, then
  // derive the active lease from the actual worker/lane geometry.  This is a
  // machine-independent bound; posted RDMA work remains gated by the existing
  // per-QP, per-peer, and global credit counters.
  constexpr size_t kMaxPhysicalSearchLanesPerWorker = 16;
  const size_t physical_lanes_per_worker = std::min<size_t>(
    contexts_per_worker, kMaxPhysicalSearchLanesPerWorker);
  lib_assert(physical_lanes_per_worker != 0 &&
               physical_lanes_per_worker <=
                 std::numeric_limits<u32>::max(),
             "Stage2 per-worker physical lane count exceeds u32 transport index");
  lib_assert(static_cast<size_t>(worker_count) <=
               std::numeric_limits<size_t>::max() /
                 physical_lanes_per_worker,
             "Stage2 aggregate physical lane count overflow");
  const size_t global_search_lane_lease_limit =
    stage2_global_search_lane_lease_limit(
      worker_count, physical_lanes_per_worker,
      global_search_lane_count);
  lib_assert(global_search_lane_lease_limit != 0 &&
               global_search_lane_lease_limit <=
                 std::numeric_limits<u32>::max(),
             "global Stage2 lane lease is outside its transport range");
  // Every accepted sequence is either already visible in the bounded
  // descriptor queue, owned by an active context, or completed by its
  // synchronous retirement path. Stage1 preparation owns no sequence. Keep
  // the accepted window independent of active context/lane geometry: workers
  // claim those resources only after the descriptor is visible to the batcher.
  // This lets Stage1 acknowledge a bounded burst and gives Stage2 a real
  // backlog to coalesce without allowing unbounded in-memory debt.
  const size_t completion_capacity = std::max<size_t>(
    std::max<size_t>(1, config.storage_owner_batch_max),
    config.storage_owner_maintenance_queue_depth);
  storage_owner_maintenance_completion_ring_ =
    std::make_unique<bounded::SlidingCompletionRing>(
      completion_capacity, initial_next, initial_durable);
  storage_owner_maintenance_admission_limit_ =
    stage2_accepted_sequence_limit(
      config.storage_owner_maintenance_queue_depth,
      completion_capacity);
  lib_assert(storage_owner_maintenance_admission_limit_ != 0,
             "Stage2 accepted descriptor window is empty");
  const size_t active_context_limit = stage2_context_admission_limit(
    worker_count, config.storage_owner_rpc_depth);
  lib_assert(active_context_limit != 0 &&
               active_context_limit <= std::numeric_limits<u32>::max(),
             "fixed Stage2 context limit is outside its counter range");
  storage_owner_maintenance_intent_capacity_ = completion_capacity;
  storage_owner_maintenance_intents_ =
    std::make_unique<StorageOwnerMaintenanceIntent[]>(completion_capacity);

  storage_owner_maintenance_shutdown_.store(false, std::memory_order_release);
  storage_owner_stage2_paused_.store(
    config.storage_owner_stage2_start_paused, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(storage_owner_maintenance_mutex_);
    storage_owner_maintenance_reserved_slots_ = 0;
  }
  storage_owner_maintenance_enqueued_.store(0, std::memory_order_relaxed);
  storage_owner_maintenance_finalize_enqueued_.store(0, std::memory_order_relaxed);
  storage_owner_maintenance_cleanup_enqueued_.store(0, std::memory_order_relaxed);
  storage_owner_maintenance_processed_.store(0, std::memory_order_relaxed);
  storage_owner_maintenance_finalized_live_.store(0, std::memory_order_relaxed);
  storage_owner_maintenance_failed_.store(0, std::memory_order_relaxed);
  storage_owner_maintenance_rpc_timeouts_.store(0, std::memory_order_relaxed);
  storage_owner_reverse_aggregate_batches_.store(0, std::memory_order_relaxed);
  storage_owner_reverse_aggregate_logical_requests_.store(
    0, std::memory_order_relaxed);
  storage_owner_reverse_aggregate_ops_.store(0, std::memory_order_relaxed);
  storage_owner_maintenance_stale_.store(0, std::memory_order_relaxed);
  storage_owner_maintenance_cleanup_processed_.store(0, std::memory_order_relaxed);
  storage_owner_maintenance_max_backlog_.store(0, std::memory_order_relaxed);
  storage_owner_maintenance_pressure_yields_.store(0, std::memory_order_relaxed);
  storage_owner_stage2_prune_contention_excluded_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_parent_contention_excluded_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_mandatory_promotions_preserved_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_gate_transport_retries_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_gate_busy_retries_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_physical_retries_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_source_lock_retries_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_source_adjacency_retries_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_allocation_retries_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_publish_lock_retries_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_reconcile_retries_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_batches_.store(0, std::memory_order_relaxed);
  storage_owner_stage2_batched_items_.store(0, std::memory_order_relaxed);
  storage_owner_lease_merge_atomic_cuts_.store(0, std::memory_order_relaxed);
  storage_owner_lease_merge_target_ops_.store(0, std::memory_order_relaxed);
  storage_owner_lease_merge_cross_context_batches_.store(
    0, std::memory_order_relaxed);
  storage_owner_lease_merge_cross_context_tasks_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_home_rpc_batches_.store(0, std::memory_order_relaxed);
  storage_owner_stage2_home_rpc_items_.store(0, std::memory_order_relaxed);
  storage_owner_stage2_home_score_rpc_batches_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_home_score_rpc_items_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_home_score_rpc_queries_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_home_score_rpc_request_bytes_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_home_score_rpc_response_bytes_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_home_scored_neighbors_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_score_home_wait_ns_.store(0, std::memory_order_relaxed);
  storage_owner_stage2_graph_home_wait_ns_.store(0, std::memory_order_relaxed);
  storage_owner_stage2_score_home_dispatches_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_graph_home_dispatches_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_dual_plane_dispatches_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_dual_plane_waits_.store(0, std::memory_order_relaxed);
  storage_owner_stage2_graph_prefetch_issued_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_graph_prefetch_hits_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_graph_prefetch_wasted_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_graph_feedback_base_hits_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_graph_feedback_base_wasted_.store(
    0, std::memory_order_relaxed);
  storage_owner_stage2_graph_feedback_next_outcome_.store(
    512, std::memory_order_relaxed);
  storage_owner_stage2_graph_issue_width_current_.store(
    std::min<u32>(4, config.storage_owner_stage2_graph_issue_width),
    std::memory_order_relaxed);
  for (auto& timing : storage_owner_stage2_phase_timing_) {
    timing.attempts.store(0, std::memory_order_relaxed);
    timing.task_attempts.store(0, std::memory_order_relaxed);
    timing.elapsed_ns.store(0, std::memory_order_relaxed);
  }
  storage_owner_maintenance_worker_idle_waits_.store(
    0, std::memory_order_relaxed);
  storage_owner_maintenance_worker_idle_ns_.store(
    0, std::memory_order_relaxed);
  storage_owner_maintenance_generic_wake_cursor_.store(
    0, std::memory_order_relaxed);
  storage_owner_maintenance_targeted_wakes_.store(
    0, std::memory_order_relaxed);
  storage_owner_maintenance_broadcast_wakes_.store(
    0, std::memory_order_relaxed);
  storage_owner_maintenance_generic_wakes_.store(
    0, std::memory_order_relaxed);
  storage_owner_maintenance_context_slots_scanned_.store(
    0, std::memory_order_relaxed);
  storage_owner_maintenance_lost_wake_avoided_.store(
    0, std::memory_order_relaxed);
  storage_owner_maintenance_ready_notifications_.store(
    0, std::memory_order_relaxed);
  storage_owner_maintenance_ready_stale_notifications_.store(
    0, std::memory_order_relaxed);
  storage_owner_maintenance_ready_tickets_drained_.store(
    0, std::memory_order_relaxed);
  storage_owner_maintenance_ready_overflow_scans_.store(
    0, std::memory_order_relaxed);
  storage_owner_maintenance_ready_fallback_scans_.store(
    0, std::memory_order_relaxed);
  storage_owner_search_lane_leases_.store(0, std::memory_order_relaxed);
  storage_owner_search_lane_lease_peak_.store(0, std::memory_order_relaxed);
  storage_owner_search_lane_lease_blocked_.store(
    0, std::memory_order_relaxed);
  for (u32 worker_id = 0; worker_id < worker_count; ++worker_id) {
    storage_owner_search_lane_blocked_contexts_[worker_id].store(
      0, std::memory_order_relaxed);
    storage_owner_search_lane_grants_[worker_id].store(
      0, std::memory_order_relaxed);
  }
  reset_storage_owner_maintenance_waiters(
    storage_owner_search_lane_waiters_);
  reset_storage_owner_maintenance_waiters(
    peer_rdma_read_global_waiters_);
  if (peer_rdma_read_peer_waiters_ != nullptr) {
    for (u32 peer = 0; peer < num_storage_nodes_; ++peer) {
      reset_storage_owner_maintenance_waiters(
        peer_rdma_read_peer_waiters_[peer]);
    }
  }
  if (peer_rdma_read_qp_waiters_ != nullptr) {
    for (size_t waiter = 0; waiter < peer_rdma_read_qp_waiter_count_;
         ++waiter) {
      reset_storage_owner_maintenance_waiters(
        peer_rdma_read_qp_waiters_[waiter]);
    }
  }
  if (peer_rpc_send_slot_waiters_ != nullptr) {
    for (size_t waiter = 0; waiter < peer_rpc_send_slot_waiter_count_;
         ++waiter) {
      reset_storage_owner_maintenance_waiters(
        peer_rpc_send_slot_waiters_[waiter]);
    }
  }
  const size_t production_packing_limit = std::min<size_t>(
    std::max<u32>(1, config.storage_owner_batch_max),
    kStage2SemanticExecutionBatch);
  storage_owner_stage2_packing_.reset(production_packing_limit);
  physical_stage1_items_.store(0, std::memory_order_relaxed);
  physical_stage1_total_ns_.store(0, std::memory_order_relaxed);
  physical_stage1_search_ns_.store(0, std::memory_order_relaxed);
  physical_stage1_prune_ns_.store(0, std::memory_order_relaxed);
  physical_stage1_allocate_write_ns_.store(0, std::memory_order_relaxed);
  physical_stage1_backlink_ns_.store(0, std::memory_order_relaxed);
  physical_stage1_candidates_.store(0, std::memory_order_relaxed);
  physical_stage1_remote_frontier_items_.store(0, std::memory_order_relaxed);
  physical_stage1_neighbors_.store(0, std::memory_order_relaxed);
  storage_owner_maintenance_active_workers_.store(0, std::memory_order_relaxed);
  storage_owner_maintenance_finalize_latency_ns_.store(0, std::memory_order_relaxed);
  storage_owner_maintenance_finalize_max_latency_ns_.store(0, std::memory_order_relaxed);
  for (auto& bucket : storage_owner_maintenance_finalize_latency_buckets_) {
    bucket.store(0, std::memory_order_relaxed);
  }
  storage_owner_maintenance_started_ns_.store(steady_now_ns(), std::memory_order_release);
  storage_owner_maintenance_last_observation_ns_.store(0, std::memory_order_relaxed);
  // Replace any telemetry tail left by an earlier process before accepting
  // the first mutation.  A benchmark with a zero-length write warmup still
  // needs a valid all-zero baseline; waiting for the first five-second
  // observation would otherwise force it back to host-local log files.
  gpu_search::maintenance_telemetry::publish(
    reinterpret_cast<byte_t*>(control),
    gpu_search::maintenance_telemetry::Snapshot{
      .shard_id = storage_id_,
      .published_steady_ns = steady_now_ns(),
      .admission_window = storage_owner_maintenance_admission_limit_,
      .active_stage2_context_limit = active_context_limit,
    });
  const u64 previous_runtime_epoch =
    storage_owner_maintenance_runtime_epoch_counter_.fetch_add(
      1, std::memory_order_acq_rel);
  lib_assert(previous_runtime_epoch != std::numeric_limits<u64>::max(),
             "Stage2 ready-context runtime epoch exhausted");
  const u64 runtime_epoch = previous_runtime_epoch + 1;
  lib_assert(storage_owner_maintenance_ready_queue_storage_.size() <=
               std::numeric_limits<size_t>::max() - worker_count,
             "Stage2 ready-context queue storage overflow");
  storage_owner_maintenance_ready_queue_storage_.reserve(
    storage_owner_maintenance_ready_queue_storage_.size() + worker_count);
  vec<std::unique_ptr<StorageOwnerReadyContextQueue>> runtime_ready_queues;
  runtime_ready_queues.reserve(worker_count);
  for (u32 worker_id = 0; worker_id < worker_count; ++worker_id) {
    lib_assert(storage_owner_maintenance_ready_queue_active_[worker_id].load(
                 std::memory_order_acquire) == nullptr,
               "Stage2 ready-context queue is already active");
    runtime_ready_queues.push_back(
      std::make_unique<StorageOwnerReadyContextQueue>(
        runtime_epoch, worker_id, contexts_per_worker));
  }
  for (u32 worker_id = 0; worker_id < worker_count; ++worker_id) {
    StorageOwnerReadyContextQueue* queue =
      runtime_ready_queues[worker_id].get();
    storage_owner_maintenance_ready_queue_storage_.push_back(
      std::move(runtime_ready_queues[worker_id]));
    storage_owner_maintenance_ready_queue_active_[worker_id].store(
      queue, std::memory_order_release);
  }
  const size_t remote_peer_count =
    num_storage_nodes_ > 1 ? static_cast<size_t>(num_storage_nodes_ - 1) : 1;
  lib_assert(static_cast<size_t>(worker_count) <=
               std::numeric_limits<size_t>::max() / contexts_per_worker,
             "stage2 reverse outbox worker/context capacity overflow");
  const size_t worker_context_capacity =
    static_cast<size_t>(worker_count) * contexts_per_worker;
  lib_assert(worker_context_capacity <=
               std::numeric_limits<size_t>::max() / remote_peer_count,
             "stage2 reverse outbox peer capacity overflow");
  const size_t reverse_outbox_capacity =
    worker_context_capacity * remote_peer_count;
  const u64 reverse_wire_max_u64 = std::max<u64>(
    1, static_cast<u64>(config.R) * config.storage_owner_batch_max);
  lib_assert(reverse_wire_max_u64 <= std::numeric_limits<u32>::max(),
             "stage2 reverse aggregate exceeds bounded wire item_count");
  const u32 reverse_wire_max = static_cast<u32>(reverse_wire_max_u64);
  storage_owner_reverse_outbox_ = std::make_unique<Stage2ReverseOutbox>(
    reverse_outbox_capacity, reverse_outbox_capacity, num_storage_nodes_,
    reverse_wire_max);
  storage_owner_reverse_completions_.clear();
  storage_owner_reverse_completions_.reserve(worker_count);
  const size_t completions_per_worker =
    contexts_per_worker * remote_peer_count;
  for (u32 worker_id = 0; worker_id < worker_count; ++worker_id) {
    storage_owner_reverse_completions_.push_back(
      std::make_unique<bounded::Queue<Stage2ReverseCompletion>>(
        completions_per_worker));
  }
  const size_t repair_capacity = std::max<size_t>(
    completion_capacity,
    2 * static_cast<size_t>(worker_count) *
      std::max<size_t>(1, config.storage_owner_rpc_depth) *
      std::max<size_t>(1, config.storage_owner_batch_max));
  storage_owner_repair_tasks_ =
    std::make_unique<bounded::Queue<StorageOwnerMaintenanceTask>>(
      repair_capacity);
  const size_t snapshot_stride = memory_node_detail::storage_owner_snapshot_stride();
  const size_t neighbor_stride = align_up(VamanaNode::neighbor_read_size());
  const size_t graph_stride = align_up(VamanaNode::hot_graph_entry_size());
  const size_t batch_slot_stride =
    memory_node_storage_owner_index_detail::batched_read_slot_stride(
      snapshot_stride);
  lib_assert(batch_slot_stride <=
               std::numeric_limits<size_t>::max() / snapshot_batch,
             "stage2 per-lane snapshot scratch size overflow");
  const size_t coroutine_scratch_stride =
    align_up(batch_slot_stride * snapshot_batch +
             std::max(VamanaNode::total_size(), neighbor_stride));
  storage_owner_search_lane_lease_limit_.store(
    static_cast<u32>(global_search_lane_lease_limit),
    std::memory_order_release);
  size_t total_scratch_bytes = 0;
  for (u32 worker_id = 0; worker_id < worker_count; ++worker_id) {
    lib_assert(coroutine_scratch_stride <=
                 std::numeric_limits<size_t>::max() /
                   physical_lanes_per_worker,
               "stage2 search lane scratch size overflow");
    const size_t worker_scratch_bytes =
      coroutine_scratch_stride * physical_lanes_per_worker;
    lib_assert(total_scratch_bytes <=
                 std::numeric_limits<size_t>::max() - worker_scratch_bytes,
               "stage2 aggregate peer scratch size overflow");
    total_scratch_bytes += worker_scratch_bytes;
  }

  storage_owner_maintenance_worker_states_.reserve(worker_count);
  for (u32 worker_id = 0; worker_id < worker_count; ++worker_id) {
    const u32 search_lanes = static_cast<u32>(physical_lanes_per_worker);
    const size_t scratch_bytes =
      coroutine_scratch_stride * static_cast<size_t>(search_lanes);
    auto worker = std::make_unique<StorageOwnerThread>(
      worker_id, search_lanes, config.max_send_queue_wr);
    if (peer_context_) {
      worker->init_peer_scratch(*peer_context_, scratch_bytes, coroutine_scratch_stride);
    }
    storage_owner_maintenance_worker_states_.push_back(std::move(worker));
  }
  // Publish stable channels only after every corresponding worker state is
  // initialized. Peer progress can run before the executor threads start; an
  // early epoch increment is harmless and closes that startup race.
  storage_owner_maintenance_wake_worker_count_.store(
    worker_count, std::memory_order_release);

  print_status("storage-owner peer scratch: snapshot_slot=" +
               std::to_string(snapshot_stride) + " graph_slot=" +
               std::to_string(graph_stride) + " batch=" +
               std::to_string(snapshot_batch) + " lane_peak_rdma_wrs=" +
               std::to_string(per_lane_peak_rdma_wrs) +
               " lane_useful_wave_rdma_wrs=" +
               std::to_string(useful_lane_wave_rdma_wrs) +
               " global_read_window=" +
               std::to_string(peer_credit_plan.global) +
               " search_lanes_global=" +
               std::to_string(global_search_lane_lease_limit) +
               " search_lanes_credit_derived=" +
               std::to_string(global_search_lane_count) +
               " search_lane_lease_cap=" +
               std::to_string(global_search_lane_lease_limit) +
               " search_lanes_physical_per_worker=" +
               std::to_string(physical_lanes_per_worker) +
               " ready_context_runtime_epoch=" +
               std::to_string(runtime_epoch) +
               " bytes_per_lane=" +
               std::to_string(coroutine_scratch_stride) +
               " bytes_total=" + std::to_string(total_scratch_bytes));

  for (u32 worker_id = 0; worker_id < worker_count; ++worker_id) {
    storage_owner_maintenance_workers_.emplace_back(
      [this, worker_id]() { storage_owner_maintenance_worker_loop(worker_id); });
    if (!config.disable_thread_pinning) {
      pin_thread(storage_owner_maintenance_workers_.back(),
                 core_assignment_.get_available_core());
    }
  }

  print_status("storage-owner maintenance workers: " + std::to_string(worker_count) +
               " (configured=" + std::to_string(config.storage_owner_maintenance_workers) +
               ", admission_baseline_workers=" +
               std::to_string(cpu_plan.maintenance_admission_workers) +
               ", context_limit=" +
               std::to_string(active_context_limit) +
               ", semantic_execution_batch=" +
               std::to_string(kStage2SemanticExecutionBatch) +
               ", work_conserving=true)");
  print_status("storage-owner stage2 reverse outbox descriptors: " +
               std::to_string(storage_owner_reverse_outbox_->capacity()) +
               " aggregates=" +
               std::to_string(storage_owner_reverse_outbox_->aggregate_capacity()) +
               " wire_max_ops=" + std::to_string(reverse_wire_max) +
               " (shared per-peer work-conserving aggregation)");
  print_status("storage-owner maintenance tuning: protocol=centroid-home-two-stage"
               " compaction_batch_target=" + std::to_string(config.storage_owner_batch_max) +
               " packing_policy=deterministic_b8"
               " packing_tail_wait_us=arrival_adaptive_capped_" +
               std::to_string(
                 config.storage_owner_stage2_batch_max_wait_us) +
               " packing_context_limit=" +
               std::to_string(production_packing_limit) +
               " backlog_limit=" +
               std::to_string(config.storage_owner_maintenance_queue_depth) +
               " admission_credit=bounded_accepted_backlog" +
               " admission_window=" +
               std::to_string(storage_owner_maintenance_admission_limit_) +
               " physical_completion_capacity=" +
               std::to_string(completion_capacity));
}

void MemoryNode::stop_storage_owner_maintenance_runtime() {
  // Foreground insert workers are joined before this call, so no new intent
  // can appear.  Keep peer progress alive and drain every queued/active stage2
  // context before asking executors to exit. The wait is bounded because peer
  // Peer runtimes have no cross-shard shutdown barrier: one shard may
  // already be offline, in which case infinite same-ID retry must not deadlock
  // process shutdown. A non-drained summary is reported as an incomplete drain.
  if (!storage_owner_maintenance_workers_.empty()) {
    std::unique_lock<std::mutex> lock(storage_owner_maintenance_mutex_);
    const u64 rpc_timeout_ms = storage_worker_config_ == nullptr
      ? 1000 : storage_worker_config_->storage_owner_rpc_timeout_ms;
    const auto drain_timeout = std::chrono::milliseconds(
      std::max<u64>(5000, std::min<u64>(60'000, rpc_timeout_ms * 3)));
    const bool drained = storage_owner_maintenance_cv_.wait_for(
      lock, drain_timeout, [&]() {
      return storage_owner_stage2_tasks_.empty() &&
             storage_owner_cleanup_tasks_.empty() &&
             storage_owner_maintenance_reserved_slots_ == 0 &&
             (storage_owner_repair_tasks_ == nullptr ||
              storage_owner_repair_tasks_->empty()) &&
             storage_owner_maintenance_active_workers_.load(
               std::memory_order_acquire) == 0;
    });
    if (!drained) {
      std::cerr << "[storage-owner] maintenance shutdown drain timed out; "
                   "final summary will report unfinished stage2 work"
                << " unfinished_finalize_dependencies=["
                << storage_owner_maintenance_dependencies_.dump() << "]"
                << std::endl;
    }
  }
  storage_owner_maintenance_shutdown_.store(true, std::memory_order_release);
  notify_storage_owner_maintenance();
  for (Stage1InflightRequestShard& inflight : stage1_inflight_requests_) {
    inflight.changed.notify_all();
  }

  for (auto& worker : storage_owner_maintenance_workers_) {
    if (worker.joinable()) {
      worker.join();
    }
  }
  lib_assert(storage_owner_maintenance_active_workers_.load(
               std::memory_order_acquire) == 0,
             "Stage2 executor stopped with a live context");
  for (auto& queue : storage_owner_maintenance_ready_queue_active_) {
    queue.store(nullptr, std::memory_order_release);
  }
  // Peer CQ progress remains alive below this point. Disable routing before
  // worker_states_ is cleared; the channels themselves have stable lifetime
  // and therefore remain safe for a notifier that already observed the old
  // count.
  storage_owner_maintenance_wake_worker_count_.store(
    0, std::memory_order_release);
  // A releasing executor can observe shutdown=false, be descheduled, and
  // publish a grant after its selected owner has already retired. All lane
  // releasers are joined here, so this final sweep closes that handoff race
  // before checking the node-wide lease invariant.
  u32 late_grants = 0;
  for (auto& grants : storage_owner_search_lane_grants_) {
    const u32 retired = grants.exchange(0, std::memory_order_acq_rel);
    lib_assert(late_grants <= std::numeric_limits<u32>::max() - retired,
               "Stage2 late search-lane grant count overflow");
    late_grants += retired;
  }
  if (late_grants != 0) {
    const u32 previous = storage_owner_search_lane_leases_.fetch_sub(
      late_grants, std::memory_order_acq_rel);
    lib_assert(previous >= late_grants,
               "Stage2 late search-lane grants underflowed leases");
  }
  lib_assert(storage_owner_search_lane_leases_.load(
               std::memory_order_acquire) == 0,
             "Stage2 executor stopped with a live global search-lane lease");
  storage_owner_search_lane_lease_limit_.store(0, std::memory_order_release);

  size_t stage2_remaining = 0;
  size_t cleanup_remaining = 0;
  {
    std::lock_guard<std::mutex> lock(storage_owner_maintenance_mutex_);
    stage2_remaining = storage_owner_stage2_tasks_.size();
    cleanup_remaining = storage_owner_cleanup_tasks_.size();
    storage_owner_stage2_tasks_.clear();
    storage_owner_cleanup_tasks_.clear();
  }
  if (storage_owner_repair_tasks_ != nullptr) {
    StorageOwnerMaintenanceTask abandoned;
    while (storage_owner_repair_tasks_->try_pop(abandoned)) {
      ++cleanup_remaining;
      abandoned = StorageOwnerMaintenanceTask{};
    }
  }

  if (storage_owner_certificate_leases_ != nullptr) {
    // Persistent reachability certificates are needed only while graph updates
    // are active. All maintenance workers have stopped, so later pruning can no
    // longer evict the published edges and the lease table can be reclaimed.
    storage_owner_certificate_leases_->clear();
  }

  // Keep the joined worker vector intact until after the final observation:
  // its size is the denominator for cumulative worker-idle time.  Clearing it
  // first would report idle_ratio=0 and busy_ratio=1 for every shutdown
  // summary, regardless of the observed waits.
  log_storage_owner_maintenance_observation(
    stage2_remaining, cleanup_remaining, true);
  storage_owner_maintenance_workers_.clear();
  storage_owner_maintenance_worker_states_.clear();
  storage_owner_repair_tasks_.reset();
  storage_owner_reverse_outbox_.reset();
  storage_owner_reverse_completions_.clear();
}

void MemoryNode::log_storage_owner_maintenance_observation(size_t stage2_remaining,
                                                           size_t cleanup_remaining,
                                                           bool final) {
  if (storage_owner_maintenance_enqueued_.load(std::memory_order_relaxed) == 0) {
    return;
  }

  const u64 finalize_enqueued =
    storage_owner_maintenance_finalize_enqueued_.load(std::memory_order_relaxed);
  const u64 cleanup_enqueued =
    storage_owner_maintenance_cleanup_enqueued_.load(std::memory_order_relaxed);
  const u64 finalized_live =
    storage_owner_maintenance_finalized_live_.load(std::memory_order_relaxed);
  const u64 stale =
    storage_owner_maintenance_stale_.load(std::memory_order_relaxed);
  const u64 live_required = finalize_enqueued > stale ? finalize_enqueued - stale : 0;
  const u64 total_finalize_latency_ns =
    storage_owner_maintenance_finalize_latency_ns_.load(std::memory_order_relaxed);
  const u64 max_finalize_latency_ns =
    storage_owner_maintenance_finalize_max_latency_ns_.load(std::memory_order_relaxed);
  const u64 started_ns =
    storage_owner_maintenance_started_ns_.load(std::memory_order_acquire);
  const u64 elapsed_ns = started_ns == 0 ? 0 : steady_now_ns() - started_ns;
  const double elapsed_s = static_cast<double>(elapsed_ns) / 1e9;
  const double repair_rate = elapsed_s > 0.0
                               ? static_cast<double>(finalized_live) / elapsed_s
                               : 0.0;
  const double avg_finalize_ms = finalized_live == 0
                                   ? 0.0
                                   : static_cast<double>(total_finalize_latency_ns) /
                                       static_cast<double>(finalized_live) / 1e6;
  u64 p99_target = finalized_live == 0 ? 0 : (finalized_live * 99 + 99) / 100;
  u64 p99_accumulated = 0;
  size_t p99_bucket = 0;
  for (; p99_bucket < storage_owner_maintenance_finalize_latency_buckets_.size();
       ++p99_bucket) {
    p99_accumulated += storage_owner_maintenance_finalize_latency_buckets_[p99_bucket].load(
      std::memory_order_relaxed);
    if (p99_accumulated >= p99_target) {
      break;
    }
  }
  const bool p99_finalize_over_30s = finalized_live != 0 &&
    p99_bucket >= kFinalizeLatencyBucketUpperNs.size() - 1;
  const size_t p99_finite_bucket = std::min(
    p99_bucket, kFinalizeLatencyBucketUpperNs.size() - 2);
  const double p99_finalize_ms = finalized_live == 0
    ? 0.0
    : static_cast<double>(
        kFinalizeLatencyBucketUpperNs[p99_finite_bucket]) / 1e6;
  std::string stage2_delay_histogram;
  for (size_t bucket = 0;
       bucket < storage_owner_maintenance_finalize_latency_buckets_.size();
       ++bucket) {
    if (bucket != 0) stage2_delay_histogram.push_back(',');
    stage2_delay_histogram += std::to_string(
      storage_owner_maintenance_finalize_latency_buckets_[bucket].load(
        std::memory_order_relaxed));
  }
  const u64 stage2_batches = storage_owner_stage2_batches_.load(std::memory_order_relaxed);
  const u64 stage2_batched_items =
    storage_owner_stage2_batched_items_.load(std::memory_order_relaxed);
  const Stage2PackingTelemetry stage2_packing =
    storage_owner_stage2_packing_.telemetry();
  std::array<u64, kStorageOwnerStage2TimingPhaseCount>
    stage2_phase_attempts{};
  std::array<u64, kStorageOwnerStage2TimingPhaseCount>
    stage2_phase_task_attempts{};
  std::array<u64, kStorageOwnerStage2TimingPhaseCount>
    stage2_phase_elapsed_ns{};
  for (size_t phase = 0;
       phase < kStorageOwnerStage2TimingPhaseCount; ++phase) {
    stage2_phase_attempts[phase] =
      storage_owner_stage2_phase_timing_[phase].attempts.load(
        std::memory_order_relaxed);
    stage2_phase_task_attempts[phase] =
      storage_owner_stage2_phase_timing_[phase].task_attempts.load(
        std::memory_order_relaxed);
    stage2_phase_elapsed_ns[phase] =
      storage_owner_stage2_phase_timing_[phase].elapsed_ns.load(
        std::memory_order_relaxed);
  }
  const auto phase_index = [](StorageOwnerStage2TimingPhase phase) {
    return static_cast<size_t>(phase);
  };
  const auto avg_phase_us_per_task = [&](
      StorageOwnerStage2TimingPhase phase) {
    const size_t index = phase_index(phase);
    return stage2_phase_task_attempts[index] == 0
      ? 0.0
      : static_cast<double>(stage2_phase_elapsed_ns[index]) /
          static_cast<double>(stage2_phase_task_attempts[index]) / 1e3;
  };
  const auto phase_elapsed_ms = [&](StorageOwnerStage2TimingPhase phase) {
    return static_cast<double>(stage2_phase_elapsed_ns[phase_index(phase)]) /
      1e6;
  };
  const u64 worker_idle_waits =
    storage_owner_maintenance_worker_idle_waits_.load(
      std::memory_order_relaxed);
  const u64 worker_idle_ns =
    storage_owner_maintenance_worker_idle_ns_.load(
      std::memory_order_relaxed);
  const u64 lost_wake_avoided =
    storage_owner_maintenance_lost_wake_avoided_.load(
      std::memory_order_relaxed);
  const u64 targeted_wakes =
    storage_owner_maintenance_targeted_wakes_.load(
      std::memory_order_relaxed);
  const u64 generic_wakes =
    storage_owner_maintenance_generic_wakes_.load(
      std::memory_order_relaxed);
  const u64 broadcast_wakes =
    storage_owner_maintenance_broadcast_wakes_.load(
      std::memory_order_relaxed);
  const u64 context_slots_scanned =
    storage_owner_maintenance_context_slots_scanned_.load(
      std::memory_order_relaxed);
  const double worker_observed_idle_ratio =
    elapsed_ns == 0 || storage_owner_maintenance_workers_.empty()
      ? 0.0
      : std::min(
          1.0,
          static_cast<double>(worker_idle_ns) /
            (static_cast<double>(elapsed_ns) *
             static_cast<double>(storage_owner_maintenance_workers_.size())));
  std::string stage2_phase_timing_log;
  const auto append_phase_timing = [&](
      const char* name, StorageOwnerStage2TimingPhase phase) {
    const size_t index = phase_index(phase);
    stage2_phase_timing_log += " stage2_phase_" + std::string(name) +
      "_attempts=" + std::to_string(stage2_phase_attempts[index]) +
      " stage2_phase_" + std::string(name) + "_task_attempts=" +
      std::to_string(stage2_phase_task_attempts[index]) +
      " stage2_phase_" + std::string(name) + "_elapsed_ms=" +
      std::to_string(phase_elapsed_ms(phase)) +
      " avg_stage2_phase_" + std::string(name) + "_us_per_task=" +
      std::to_string(avg_phase_us_per_task(phase));
  };
  append_phase_timing(
    "search", StorageOwnerStage2TimingPhase::continuation_search);
  append_phase_timing(
    "freeze_prune", StorageOwnerStage2TimingPhase::freeze_prune);
  append_phase_timing(
    "reverse_prepare", StorageOwnerStage2TimingPhase::reverse_prepare);
  append_phase_timing(
    "placement_authority",
    StorageOwnerStage2TimingPhase::placement_authority);
  append_phase_timing(
    "completion_handoff",
    StorageOwnerStage2TimingPhase::completion_handoff);
  append_phase_timing(
    "finalize", StorageOwnerStage2TimingPhase::finalize);
  stage2_phase_timing_log +=
    " maintenance_worker_idle_waits=" +
      std::to_string(worker_idle_waits) +
    " maintenance_worker_idle_ms=" +
      std::to_string(static_cast<double>(worker_idle_ns) / 1e6) +
    " maintenance_lost_wake_avoided=" +
      std::to_string(lost_wake_avoided) +
    " maintenance_targeted_wakes=" +
      std::to_string(targeted_wakes) +
    " maintenance_generic_wakes=" +
      std::to_string(generic_wakes) +
    " maintenance_broadcast_wakes=" +
      std::to_string(broadcast_wakes) +
    " maintenance_context_slots_scanned=" +
      std::to_string(context_slots_scanned) +
    " maintenance_ready_notifications=" +
      std::to_string(
        storage_owner_maintenance_ready_notifications_.load(
          std::memory_order_relaxed)) +
    " maintenance_ready_stale_notifications=" +
      std::to_string(
        storage_owner_maintenance_ready_stale_notifications_.load(
          std::memory_order_relaxed)) +
    " maintenance_ready_tickets_drained=" +
      std::to_string(
        storage_owner_maintenance_ready_tickets_drained_.load(
          std::memory_order_relaxed)) +
    " maintenance_ready_overflow_scans=" +
      std::to_string(
        storage_owner_maintenance_ready_overflow_scans_.load(
          std::memory_order_relaxed)) +
    " maintenance_ready_fallback_scans=" +
      std::to_string(
        storage_owner_maintenance_ready_fallback_scans_.load(
          std::memory_order_relaxed)) +
    " stage2_search_lane_lease_limit=" +
      std::to_string(storage_owner_search_lane_lease_limit_.load(
        std::memory_order_relaxed)) +
    " stage2_search_lane_lease_peak=" +
      std::to_string(storage_owner_search_lane_lease_peak_.load(
        std::memory_order_relaxed)) +
    " stage2_search_lane_lease_blocked=" +
      std::to_string(storage_owner_search_lane_lease_blocked_.load(
        std::memory_order_relaxed)) +
    " maintenance_worker_observed_idle_ratio=" +
      std::to_string(worker_observed_idle_ratio) +
    " maintenance_worker_observed_busy_ratio=" +
      std::to_string(1.0 - worker_observed_idle_ratio);
  const u64 stage1_search_budget_exhausted =
    storage_owner_stage1_search_budget_exhausted_.load(
      std::memory_order_relaxed);
  const u64 stage2_search_budget_exhausted =
    storage_owner_stage2_search_budget_exhausted_.load(
      std::memory_order_relaxed);
  const u64 stage2_continuations =
    storage_owner_stage2_continuations_.load(std::memory_order_relaxed);
  const u64 stage2_remote_frontier_items =
    storage_owner_stage2_remote_frontier_items_.load(
      std::memory_order_relaxed);
  const u64 stage2_remote_expansions =
    storage_owner_stage2_remote_expansions_.load(std::memory_order_relaxed);
  const u64 stage2_scored_candidates =
    storage_owner_stage2_scored_candidates_.load(std::memory_order_relaxed);
  const u64 stage2_graph_read_waves =
    storage_owner_stage2_graph_read_waves_.load(std::memory_order_relaxed);
  const u64 stage2_graph_unique_reads =
    storage_owner_stage2_graph_unique_reads_.load(std::memory_order_relaxed);
  const u64 stage2_graph_prefetch_issued =
    storage_owner_stage2_graph_prefetch_issued_.load(
      std::memory_order_relaxed);
  const u64 stage2_graph_prefetch_hits =
    storage_owner_stage2_graph_prefetch_hits_.load(
      std::memory_order_relaxed);
  const u64 stage2_graph_prefetch_wasted =
    storage_owner_stage2_graph_prefetch_wasted_.load(
      std::memory_order_relaxed);
  const u64 stage2_vector_read_waves =
    storage_owner_stage2_vector_read_waves_.load(std::memory_order_relaxed);
  const u64 stage2_vector_unique_reads =
    storage_owner_stage2_vector_unique_reads_.load(
      std::memory_order_relaxed);
  const u64 stage2_home_rpc_batches =
    storage_owner_stage2_home_rpc_batches_.load(std::memory_order_relaxed);
  const u64 stage2_home_rpc_items =
    storage_owner_stage2_home_rpc_items_.load(std::memory_order_relaxed);
  const u64 stage2_home_score_rpc_batches =
    storage_owner_stage2_home_score_rpc_batches_.load(
      std::memory_order_relaxed);
  const u64 stage2_home_score_rpc_items =
    storage_owner_stage2_home_score_rpc_items_.load(
      std::memory_order_relaxed);
  const u64 stage2_home_score_rpc_queries =
    storage_owner_stage2_home_score_rpc_queries_.load(
      std::memory_order_relaxed);
  const u64 stage2_home_score_rpc_request_bytes =
    storage_owner_stage2_home_score_rpc_request_bytes_.load(
      std::memory_order_relaxed);
  const u64 stage2_home_score_rpc_response_bytes =
    storage_owner_stage2_home_score_rpc_response_bytes_.load(
      std::memory_order_relaxed);
  const u64 stage2_home_scored_neighbors =
    storage_owner_stage2_home_scored_neighbors_.load(
      std::memory_order_relaxed);
  const u64 stage2_migrations =
    storage_owner_stage2_migrations_.load(std::memory_order_relaxed);
  const u64 stage2_final_edges =
    storage_owner_stage2_final_edges_.load(std::memory_order_relaxed);
  const u64 stage2_cross_edges_stage1_home =
    storage_owner_stage2_cross_edges_stage1_home_.load(
      std::memory_order_relaxed);
  const u64 stage2_cross_edges_final_home =
    storage_owner_stage2_cross_edges_final_home_.load(
      std::memory_order_relaxed);
  const u64 stage2_prune_contention_excluded =
    storage_owner_stage2_prune_contention_excluded_.load(
      std::memory_order_relaxed);
  const u64 stage2_parent_contention_excluded =
    storage_owner_stage2_parent_contention_excluded_.load(
      std::memory_order_relaxed);
  const u64 stage2_mandatory_promotions_preserved =
    storage_owner_stage2_mandatory_promotions_preserved_.load(
      std::memory_order_relaxed);
  const u64 stage2_gate_transport_retries =
    storage_owner_stage2_gate_transport_retries_.load(
      std::memory_order_relaxed);
  const u64 stage2_gate_busy_retries =
    storage_owner_stage2_gate_busy_retries_.load(
      std::memory_order_relaxed);
  const u64 stage2_physical_retries =
    storage_owner_stage2_physical_retries_.load(
      std::memory_order_relaxed);
  const u64 stage2_source_lock_retries =
    storage_owner_stage2_source_lock_retries_.load(
      std::memory_order_relaxed);
  const u64 stage2_source_adjacency_retries =
    storage_owner_stage2_source_adjacency_retries_.load(
      std::memory_order_relaxed);
  const u64 stage2_allocation_retries =
    storage_owner_stage2_allocation_retries_.load(
      std::memory_order_relaxed);
  const u64 stage2_publish_lock_retries =
    storage_owner_stage2_publish_lock_retries_.load(
      std::memory_order_relaxed);
  const u64 stage2_reconcile_retries =
    storage_owner_stage2_reconcile_retries_.load(
      std::memory_order_relaxed);
  const u64 reverse_aggregate_batches =
    storage_owner_reverse_aggregate_batches_.load(std::memory_order_relaxed);
  const u64 reverse_aggregate_logical_requests =
    storage_owner_reverse_aggregate_logical_requests_.load(
      std::memory_order_relaxed);
  const u64 reverse_aggregate_ops =
    storage_owner_reverse_aggregate_ops_.load(std::memory_order_relaxed);
  const u64 peer_stage1_enqueued =
    peer_stage1_enqueued_.load(std::memory_order_relaxed);
  const u64 peer_stage1_processed =
    peer_stage1_processed_.load(std::memory_order_relaxed);
  const u64 peer_stage1_items =
    peer_stage1_items_.load(std::memory_order_relaxed);
  const u64 peer_stage2_home_enqueued =
    peer_stage2_home_enqueued_.load(std::memory_order_relaxed);
  const u64 peer_stage2_home_processed =
    peer_stage2_home_processed_.load(std::memory_order_relaxed);
  const u64 peer_stage2_home_items =
    peer_stage2_home_items_.load(std::memory_order_relaxed);
  u64 peer_stage1_admission_waiters = 0;
  u64 peer_stage1_admission_waiter_items = 0;
  u64 peer_stage1_admission_owned_items = 0;
  u64 peer_stage1_admission_wake_coverage = 0;
  {
    std::lock_guard<std::mutex> lock(peer_stage1_tasks_mutex_);
    peer_stage1_admission_waiters =
      static_cast<u64>(peer_stage1_admission_waiters_.size());
    peer_stage1_admission_waiter_items =
      static_cast<u64>(peer_stage1_admission_waiter_items_);
    peer_stage1_admission_owned_items =
      static_cast<u64>(peer_stage1_admission_owned_items_);
    peer_stage1_admission_wake_coverage =
      static_cast<u64>(peer_stage1_admission_wake_coverage_);
  }
  const u64 peer_reverse_enqueued =
    peer_reverse_update_enqueued_.load(std::memory_order_relaxed);
  const u64 peer_reverse_processed =
    peer_reverse_update_processed_.load(std::memory_order_relaxed);
  const u64 peer_reverse_items_enqueued =
    peer_reverse_update_items_enqueued_.load(std::memory_order_relaxed);
  const u64 peer_reverse_items_processed =
    peer_reverse_update_items_processed_.load(std::memory_order_relaxed);
  const u64 peer_reverse_remaining = peer_reverse_enqueued > peer_reverse_processed
    ? peer_reverse_enqueued - peer_reverse_processed
    : 0;
  const double peer_stage1_rate = elapsed_s > 0.0
    ? static_cast<double>(peer_stage1_items) / elapsed_s
    : 0.0;
  const double peer_reverse_rate = elapsed_s > 0.0
    ? static_cast<double>(peer_reverse_items_processed) / elapsed_s
    : 0.0;
  const u64 active_contexts =
    storage_owner_maintenance_active_workers_.load(std::memory_order_acquire);
  u64 oldest_unfinished_sequence = 0;
  u64 stage2_head_sequence = 0;
  u64 cleanup_head_sequence = 0;
  if (storage_owner_maintenance_completion_ring_ != nullptr) {
    oldest_unfinished_sequence =
      storage_owner_maintenance_completion_ring_->finalized() + 1;
  }
  {
    std::lock_guard<std::mutex> lock(storage_owner_maintenance_mutex_);
    if (!storage_owner_stage2_tasks_.empty()) {
      stage2_head_sequence =
        storage_owner_stage2_tasks_.front().maintenance_sequence;
    }
    if (!storage_owner_cleanup_tasks_.empty()) {
      cleanup_head_sequence =
        storage_owner_cleanup_tasks_.front().maintenance_sequence;
    }
  }
  const u64 active_context_limit = stage2_context_admission_limit(
    storage_owner_maintenance_worker_states_.size(),
    storage_worker_config_ == nullptr
      ? 1 : storage_worker_config_->storage_owner_rpc_depth);
  const u64 repair_remaining = storage_owner_repair_tasks_ == nullptr
    ? 0
    : static_cast<u64>(storage_owner_repair_tasks_->approximate_size());
  const u64 maintenance_done =
    storage_owner_maintenance_processed_.load(std::memory_order_relaxed) +
    storage_owner_maintenance_cleanup_processed_.load(
      std::memory_order_relaxed);
  const u64 maintenance_enqueued =
    storage_owner_maintenance_enqueued_.load(std::memory_order_relaxed);
  const u64 counter_remaining = maintenance_enqueued > maintenance_done
    ? maintenance_enqueued - maintenance_done : 0;
  const u64 completion_outstanding =
    storage_owner_maintenance_completion_ring_ == nullptr
      ? 0
      : static_cast<u64>(
          storage_owner_maintenance_completion_ring_->outstanding());
  const u64 completion_incomplete =
    storage_owner_maintenance_completion_ring_ == nullptr
      ? 0
      : static_cast<u64>(
          storage_owner_maintenance_completion_ring_->incomplete());
  const u64 completed_behind_hole = completion_outstanding >
      completion_incomplete
    ? completion_outstanding - completion_incomplete
    : 0;
  const u64 completion_logical_full_failures =
    storage_owner_maintenance_completion_ring_ == nullptr
      ? 0
      : storage_owner_maintenance_completion_ring_->logical_full_failures();
  const u64 completion_physical_full_failures =
    storage_owner_maintenance_completion_ring_ == nullptr
      ? 0
      : storage_owner_maintenance_completion_ring_->physical_full_failures();
  // Queue cardinality alone becomes zero as soon as work enters a context,
  // even if that context is still waiting on remote shards. Report the larger
  // raw count so an observation does not hide pending RPC work.
  const u64 remaining = std::max<u64>(
    counter_remaining,
    static_cast<u64>(stage2_remaining + cleanup_remaining) +
      active_contexts + repair_remaining);
  auto* control = reinterpret_cast<gpu_search::format::StorageControlBlock*>(
    index_buffer_.get_full_buffer() + gpu_storage_control_offset_);
  const u64 reclaim_pending =
    std::atomic_ref<u64>(control->reclaim_pending_nodes).load(std::memory_order_acquire);
  const u64 reclaim_reused =
    std::atomic_ref<u64>(control->reclaim_reused_nodes).load(std::memory_order_acquire);
  const u64 dynamic_high_watermark =
    std::atomic_ref<u64>(control->dynamic_high_watermark).load(std::memory_order_acquire);

  gpu_search::maintenance_telemetry::Snapshot telemetry_snapshot{
    .shard_id = storage_id_,
    .published_steady_ns = steady_now_ns(),
    .stage2_enqueued = finalize_enqueued,
    .stage2_finalized_live = finalized_live,
    .stale = stale,
    .remaining = remaining,
    .peer_reverse_remaining = peer_reverse_remaining,
    .failed = storage_owner_maintenance_failed_.load(
      std::memory_order_relaxed),
    .peer_reverse_failed = peer_reverse_update_failed_.load(
      std::memory_order_relaxed),
    .admission_window = storage_owner_maintenance_admission_limit_,
    .completion_outstanding = completion_outstanding,
    .max_backlog = storage_owner_maintenance_max_backlog_.load(
      std::memory_order_relaxed),
    .stage1_search_budget_exhausted = stage1_search_budget_exhausted,
    .stage2_search_budget_exhausted = stage2_search_budget_exhausted,
    .stage2_continuations = stage2_continuations,
    .stage2_remote_frontier_items = stage2_remote_frontier_items,
    .stage2_remote_expansions = stage2_remote_expansions,
    .stage2_scored_candidates = stage2_scored_candidates,
    .stage2_migrations = stage2_migrations,
    .stage2_final_edges = stage2_final_edges,
    .stage2_cross_edges_stage1_home = stage2_cross_edges_stage1_home,
    .stage2_cross_edges_final_home = stage2_cross_edges_final_home,
    .pressure_yields = storage_owner_maintenance_pressure_yields_.load(
      std::memory_order_relaxed),
    .stage2_batches = stage2_batches,
    .stage2_batched_items = stage2_batched_items,
    .stage2_graph_read_waves = stage2_graph_read_waves,
    .stage2_graph_unique_reads = stage2_graph_unique_reads,
    .stage2_graph_prefetch_issued = stage2_graph_prefetch_issued,
    .stage2_graph_prefetch_hits = stage2_graph_prefetch_hits,
    .stage2_graph_prefetch_wasted = stage2_graph_prefetch_wasted,
    .stage2_vector_read_waves = stage2_vector_read_waves,
    .stage2_vector_unique_reads = stage2_vector_unique_reads,
  };
  for (size_t bucket = 0;
       bucket < telemetry_snapshot.stage2_delay_histogram.size(); ++bucket) {
    telemetry_snapshot.stage2_delay_histogram[bucket] =
      storage_owner_maintenance_finalize_latency_buckets_[bucket].load(
        std::memory_order_relaxed);
  }
  static_assert(gpu_search::maintenance_telemetry::kStage2PhaseCount ==
                kStorageOwnerStage2TimingPhaseCount);
  for (size_t phase = 0;
       phase < gpu_search::maintenance_telemetry::kStage2PhaseCount; ++phase) {
    telemetry_snapshot.stage2_phase_attempts[phase] =
      stage2_phase_attempts[phase];
    telemetry_snapshot.stage2_phase_task_attempts[phase] =
      stage2_phase_task_attempts[phase];
    telemetry_snapshot.stage2_phase_elapsed_ns[phase] =
      stage2_phase_elapsed_ns[phase];
  }
  telemetry_snapshot.maintenance_worker_idle_waits = worker_idle_waits;
  telemetry_snapshot.maintenance_worker_idle_ns = worker_idle_ns;
  telemetry_snapshot.maintenance_lost_wake_avoided = lost_wake_avoided;
  telemetry_snapshot.maintenance_targeted_wakes = targeted_wakes;
  telemetry_snapshot.maintenance_generic_wakes = generic_wakes;
  telemetry_snapshot.maintenance_broadcast_wakes = broadcast_wakes;
  telemetry_snapshot.maintenance_context_slots_scanned =
    context_slots_scanned;
  telemetry_snapshot.active_stage2_contexts = active_contexts;
  telemetry_snapshot.active_stage2_context_limit = active_context_limit;
  telemetry_snapshot.stage2_finalize_latency_ns =
    storage_owner_maintenance_finalize_latency_ns_.load(
      std::memory_order_relaxed);
  telemetry_snapshot.stage2_terminated_total =
    storage_owner_maintenance_stage2_terminated_.load(
      std::memory_order_relaxed);
  telemetry_snapshot.stage2_last_terminated_sequence =
    storage_owner_maintenance_stage2_last_terminated_sequence_.load(
      std::memory_order_relaxed);
  telemetry_snapshot.lease_merge_atomic_cuts =
    storage_owner_lease_merge_atomic_cuts_.load(std::memory_order_relaxed);
  telemetry_snapshot.lease_merge_target_ops =
    storage_owner_lease_merge_target_ops_.load(std::memory_order_relaxed);
  telemetry_snapshot.lease_merge_cross_context_batches =
    storage_owner_lease_merge_cross_context_batches_.load(
      std::memory_order_relaxed);
  telemetry_snapshot.lease_merge_cross_context_tasks =
    storage_owner_lease_merge_cross_context_tasks_.load(
      std::memory_order_relaxed);
  telemetry_snapshot.certificate_leases_active =
    storage_owner_certificate_leases_ == nullptr ? 0 :
      storage_owner_certificate_leases_->size();
  telemetry_snapshot.packing_target_batch = stage2_packing.target_batch;
  telemetry_snapshot.packing_arrival_interval_us =
    stage2_packing.estimated_arrival_interval_us;
  telemetry_snapshot.packing_waited_batches = stage2_packing.waited_batches;
  telemetry_snapshot.packing_wait_ns = stage2_packing.wait_ns;
  telemetry_snapshot.packing_target_flushes = stage2_packing.target_flushes;
  telemetry_snapshot.packing_deadline_flushes =
    stage2_packing.deadline_flushes;
  telemetry_snapshot.packing_cleanup_flushes =
    stage2_packing.cleanup_flushes;
  telemetry_snapshot.completion_incomplete = completion_incomplete;
  telemetry_snapshot.completion_logical_full_failures =
    completion_logical_full_failures;
  telemetry_snapshot.completion_physical_full_failures =
    completion_physical_full_failures;
  telemetry_snapshot.physical_stage1_items =
    physical_stage1_items_.load(std::memory_order_relaxed);
  telemetry_snapshot.physical_stage1_total_ns =
    physical_stage1_total_ns_.load(std::memory_order_relaxed);
  telemetry_snapshot.physical_stage1_search_ns =
    physical_stage1_search_ns_.load(std::memory_order_relaxed);
  telemetry_snapshot.physical_stage1_prune_ns =
    physical_stage1_prune_ns_.load(std::memory_order_relaxed);
  telemetry_snapshot.physical_stage1_allocate_write_ns =
    physical_stage1_allocate_write_ns_.load(std::memory_order_relaxed);
  telemetry_snapshot.physical_stage1_backlink_ns =
    physical_stage1_backlink_ns_.load(std::memory_order_relaxed);
  telemetry_snapshot.physical_stage1_candidates =
    physical_stage1_candidates_.load(std::memory_order_relaxed);
  telemetry_snapshot.physical_stage1_remote_frontier_items =
    physical_stage1_remote_frontier_items_.load(std::memory_order_relaxed);
  telemetry_snapshot.physical_stage1_neighbors =
    physical_stage1_neighbors_.load(std::memory_order_relaxed);
  telemetry_snapshot.stage2_home_rpc_batches = stage2_home_rpc_batches;
  telemetry_snapshot.stage2_home_rpc_items = stage2_home_rpc_items;
  telemetry_snapshot.stage2_home_scored_neighbors =
    stage2_home_scored_neighbors;
  telemetry_snapshot.stage2_home_score_rpc_batches =
    stage2_home_score_rpc_batches;
  telemetry_snapshot.stage2_home_score_rpc_items =
    stage2_home_score_rpc_items;
  telemetry_snapshot.stage2_home_score_rpc_queries =
    stage2_home_score_rpc_queries;
  telemetry_snapshot.stage2_home_score_rpc_request_bytes =
    stage2_home_score_rpc_request_bytes;
  telemetry_snapshot.stage2_home_score_rpc_response_bytes =
    stage2_home_score_rpc_response_bytes;
  telemetry_snapshot.stage2_score_home_wait_ns =
    storage_owner_stage2_score_home_wait_ns_.load(std::memory_order_relaxed);
  telemetry_snapshot.stage2_graph_home_wait_ns =
    storage_owner_stage2_graph_home_wait_ns_.load(std::memory_order_relaxed);
  telemetry_snapshot.stage2_score_home_dispatches =
    storage_owner_stage2_score_home_dispatches_.load(
      std::memory_order_relaxed);
  telemetry_snapshot.stage2_graph_home_dispatches =
    storage_owner_stage2_graph_home_dispatches_.load(
      std::memory_order_relaxed);
  telemetry_snapshot.stage2_dual_plane_dispatches =
    storage_owner_stage2_dual_plane_dispatches_.load(
      std::memory_order_relaxed);
  telemetry_snapshot.stage2_dual_plane_waits =
    storage_owner_stage2_dual_plane_waits_.load(std::memory_order_relaxed);
  gpu_search::maintenance_telemetry::publish(
    reinterpret_cast<byte_t*>(control), telemetry_snapshot);

  print_status(str("storage-owner maintenance ") + (final ? "summary" : "observation") +
               ": enqueued=" +
               std::to_string(storage_owner_maintenance_enqueued_.load(std::memory_order_relaxed)) +
               " stage2_enqueued=" +
               std::to_string(finalize_enqueued) +
               " cleanup_enqueued=" +
               std::to_string(cleanup_enqueued) +
               " stage2_tasks_done=" +
               std::to_string(storage_owner_maintenance_processed_.load(std::memory_order_relaxed)) +
               " stage2_finalized_live=" +
               std::to_string(finalized_live) +
               " cleanup_processed=" +
               std::to_string(storage_owner_maintenance_cleanup_processed_.load(std::memory_order_relaxed)) +
               " stale=" +
               std::to_string(stale) +
               " stage2_terminated_total=" +
               std::to_string(
                 storage_owner_maintenance_stage2_terminated_.load(
                   std::memory_order_relaxed)) +
               " stage2_last_terminated_sequence=" +
               std::to_string(
                 storage_owner_maintenance_stage2_last_terminated_sequence_
                   .load(std::memory_order_relaxed)) +
               " stage2_completion_ratio=" +
               std::to_string(ratio_or_zero(finalized_live, finalize_enqueued)) +
               " live_stage2_completion_ratio=" +
               std::to_string(ratio_or_zero(finalized_live, live_required)) +
               " avg_stage2_delay_ms=" +
               std::to_string(avg_finalize_ms) +
               " p99_stage2_delay_upper_ms=" +
               std::to_string(p99_finalize_ms) +
               " p99_stage2_delay_over_30s=" +
               (p99_finalize_over_30s ? "true" : "false") +
               " stage2_delay_histogram=" + stage2_delay_histogram +
               " max_stage2_delay_ms=" +
               std::to_string(static_cast<double>(max_finalize_latency_ns) / 1e6) +
               " compaction_batch_target=" +
               std::to_string(storage_worker_config_ != nullptr
                                ? storage_worker_config_->storage_owner_batch_max
                                : 0) +
               " compaction_max_delay_ms=" +
               std::to_string(
                 storage_worker_config_ != nullptr
                   ? static_cast<double>(
                       storage_worker_config_->
                         storage_owner_stage2_batch_max_wait_us) /
                       1000.0
                   : 0.0) +
               " stage2_rate_per_sec=" +
               std::to_string(repair_rate) +
               " stage1_search_budget_exhausted=" +
               std::to_string(stage1_search_budget_exhausted) +
               " stage2_search_budget_exhausted=" +
               std::to_string(stage2_search_budget_exhausted) +
               " stage2_continuations=" +
               std::to_string(stage2_continuations) +
               " stage2_remote_frontier_items=" +
               std::to_string(stage2_remote_frontier_items) +
               " avg_stage2_remote_frontier=" +
               std::to_string(ratio_or_zero(
                 stage2_remote_frontier_items, stage2_continuations)) +
               " stage2_remote_expansions=" +
               std::to_string(stage2_remote_expansions) +
               " avg_stage2_remote_expansions=" +
               std::to_string(ratio_or_zero(
                 stage2_remote_expansions, stage2_continuations)) +
               " stage2_scored_candidates=" +
               std::to_string(stage2_scored_candidates) +
               " avg_stage2_scored_candidates=" +
               std::to_string(ratio_or_zero(
                 stage2_scored_candidates, stage2_continuations)) +
               " stage2_graph_read_waves=" +
               std::to_string(stage2_graph_read_waves) +
               " avg_stage2_expansions_per_graph_wave=" +
               std::to_string(ratio_or_zero(
                 stage2_remote_expansions, stage2_graph_read_waves)) +
               " stage2_graph_unique_reads=" +
               std::to_string(stage2_graph_unique_reads) +
               " stage2_graph_prefetch_issued=" +
               std::to_string(stage2_graph_prefetch_issued) +
               " stage2_graph_prefetch_hits=" +
               std::to_string(stage2_graph_prefetch_hits) +
               " stage2_graph_prefetch_wasted=" +
               std::to_string(stage2_graph_prefetch_wasted) +
               " stage2_graph_prefetch_promotion_ratio=" +
               std::to_string(ratio_or_zero(
                 stage2_graph_prefetch_hits,
                 stage2_graph_prefetch_hits +
                   stage2_graph_prefetch_wasted)) +
               " stage2_graph_issue_width_current=" +
               std::to_string(
                 storage_owner_stage2_graph_issue_width_current_.load(
                   std::memory_order_relaxed)) +
               " stage2_vector_read_waves=" +
               std::to_string(stage2_vector_read_waves) +
               " avg_stage2_scores_per_vector_wave=" +
               std::to_string(ratio_or_zero(
                 stage2_scored_candidates, stage2_vector_read_waves)) +
               " stage2_vector_unique_reads=" +
               std::to_string(stage2_vector_unique_reads) +
               " stage2_home_rpc_batches=" +
               std::to_string(stage2_home_rpc_batches) +
               " stage2_home_rpc_items=" +
               std::to_string(stage2_home_rpc_items) +
               " avg_stage2_home_rpc_batch=" +
               std::to_string(ratio_or_zero(
                 stage2_home_rpc_items, stage2_home_rpc_batches)) +
               " stage2_home_score_rpc_batches=" +
               std::to_string(stage2_home_score_rpc_batches) +
               " stage2_home_score_rpc_items=" +
               std::to_string(stage2_home_score_rpc_items) +
               " stage2_home_score_rpc_queries=" +
               std::to_string(stage2_home_score_rpc_queries) +
               " stage2_home_score_rpc_request_bytes=" +
               std::to_string(stage2_home_score_rpc_request_bytes) +
               " stage2_home_score_rpc_response_bytes=" +
               std::to_string(stage2_home_score_rpc_response_bytes) +
               " avg_stage2_home_score_queries_per_rpc=" +
               std::to_string(ratio_or_zero(
                 stage2_home_score_rpc_queries,
                 stage2_home_score_rpc_batches)) +
               " avg_stage2_home_score_rpc_batch=" +
               std::to_string(ratio_or_zero(
                 stage2_home_score_rpc_items,
                 stage2_home_score_rpc_batches)) +
               " stage2_home_scored_neighbors=" +
               std::to_string(stage2_home_scored_neighbors) +
               " home_scores_per_expansion=" +
               std::to_string(ratio_or_zero(
                 stage2_home_scored_neighbors, stage2_home_rpc_items)) +
               " stage2_migrations=" +
               std::to_string(stage2_migrations) +
               " home_match_rate=" +
               std::to_string(finalized_live == 0 ? 0.0 :
                 1.0 - ratio_or_zero(stage2_migrations, finalized_live)) +
               " stage2_final_edges=" +
               std::to_string(stage2_final_edges) +
               " stage2_cross_edges_stage1_home=" +
               std::to_string(stage2_cross_edges_stage1_home) +
               " stage2_cross_edges_final_home=" +
               std::to_string(stage2_cross_edges_final_home) +
               " stage2_prune_contention_excluded=" +
               std::to_string(stage2_prune_contention_excluded) +
               " stage2_parent_contention_excluded=" +
               std::to_string(stage2_parent_contention_excluded) +
               " stage2_mandatory_promotions_preserved=" +
               std::to_string(stage2_mandatory_promotions_preserved) +
               " stage2_gate_transport_retries=" +
               std::to_string(stage2_gate_transport_retries) +
               " stage2_gate_busy_retries=" +
               std::to_string(stage2_gate_busy_retries) +
               " stage2_physical_retries=" +
               std::to_string(stage2_physical_retries) +
               " stage2_source_lock_retries=" +
               std::to_string(stage2_source_lock_retries) +
               " stage2_source_adjacency_retries=" +
               std::to_string(stage2_source_adjacency_retries) +
               " stage2_allocation_retries=" +
               std::to_string(stage2_allocation_retries) +
               " stage2_publish_lock_retries=" +
               std::to_string(stage2_publish_lock_retries) +
               " stage2_reconcile_retries=" +
               std::to_string(stage2_reconcile_retries) +
               " cross_edge_reduction_ratio=" +
               std::to_string(stage2_cross_edges_stage1_home == 0 ? 0.0 :
                 1.0 - ratio_or_zero(stage2_cross_edges_final_home,
                                     stage2_cross_edges_stage1_home)) +
               " failed=" +
               std::to_string(storage_owner_maintenance_failed_.load(std::memory_order_relaxed)) +
               " rpc_timeouts=" +
               std::to_string(storage_owner_maintenance_rpc_timeouts_.load(
                 std::memory_order_relaxed)) +
               " reverse_aggregate_batches=" +
               std::to_string(reverse_aggregate_batches) +
               " reverse_aggregate_logical_requests=" +
               std::to_string(reverse_aggregate_logical_requests) +
               " reverse_aggregate_ops=" +
               std::to_string(reverse_aggregate_ops) +
               " avg_reverse_aggregate_logicals=" +
               std::to_string(ratio_or_zero(
                 reverse_aggregate_logical_requests,
                 reverse_aggregate_batches)) +
               " avg_reverse_aggregate_ops=" +
               std::to_string(ratio_or_zero(
                 reverse_aggregate_ops, reverse_aggregate_batches)) +
               " max_backlog=" +
               std::to_string(storage_owner_maintenance_max_backlog_.load(std::memory_order_relaxed)) +
               " admission_window=" +
               std::to_string(storage_owner_maintenance_admission_limit_) +
               " completion_outstanding=" +
               std::to_string(completion_outstanding) +
               " completion_incomplete=" +
               std::to_string(completion_incomplete) +
               " completed_behind_hole=" +
               std::to_string(completed_behind_hole) +
               " completion_logical_full_failures=" +
               std::to_string(completion_logical_full_failures) +
               " completion_physical_full_failures=" +
               std::to_string(completion_physical_full_failures) +
               " pressure_yields=" +
               std::to_string(storage_owner_maintenance_pressure_yields_.load(std::memory_order_relaxed)) +
               " stage2_batches=" +
               std::to_string(stage2_batches) +
               " avg_stage2_batch_size=" +
               std::to_string(ratio_or_zero(stage2_batched_items, stage2_batches)) +
               " packing_target_batch=" +
               std::to_string(stage2_packing.target_batch) +
               " packing_admit_queue_avg=" +
               std::to_string(ratio_or_zero(
                 stage2_packing.admitted_queue_depth_sum,
                 stage2_batches)) +
               " packing_admit_queue_max=" +
               std::to_string(stage2_packing.admitted_queue_depth_max) +
               " packing_batch_1_7=" +
               std::to_string(stage2_packing.batch_1_to_7) +
               " packing_batch_8=" +
               std::to_string(stage2_packing.batch_8) +
               " packing_assembly_batches=" +
               std::to_string(stage2_packing.assembly_batches) +
               " packing_assembly_wait_ms=" +
               std::to_string(static_cast<double>(
                 stage2_packing.assembly_wait_ns) / 1e6) +
               " packing_arrival_interval_us=" +
               std::to_string(stage2_packing.estimated_arrival_interval_us) +
               " packing_waited_batches=" +
               std::to_string(stage2_packing.waited_batches) +
               " packing_wait_ms=" +
               std::to_string(static_cast<double>(stage2_packing.wait_ns) /
                              1e6) +
               " packing_target_flushes=" +
               std::to_string(stage2_packing.target_flushes) +
               " packing_deadline_flushes=" +
               std::to_string(stage2_packing.deadline_flushes) +
               " packing_cleanup_flushes=" +
               std::to_string(stage2_packing.cleanup_flushes) +
               stage2_phase_timing_log +
               " physical_stage1_items=" +
               std::to_string(physical_stage1_items_.load(
                 std::memory_order_relaxed)) +
               " physical_stage1_total_ns=" +
               std::to_string(physical_stage1_total_ns_.load(
                 std::memory_order_relaxed)) +
               " physical_stage1_search_ns=" +
               std::to_string(physical_stage1_search_ns_.load(
                 std::memory_order_relaxed)) +
               " physical_stage1_prune_ns=" +
               std::to_string(physical_stage1_prune_ns_.load(
                 std::memory_order_relaxed)) +
               " physical_stage1_allocate_write_ns=" +
               std::to_string(physical_stage1_allocate_write_ns_.load(
                 std::memory_order_relaxed)) +
               " physical_stage1_backlink_ns=" +
               std::to_string(physical_stage1_backlink_ns_.load(
                 std::memory_order_relaxed)) +
               " physical_stage1_candidates=" +
               std::to_string(physical_stage1_candidates_.load(
                 std::memory_order_relaxed)) +
               " physical_stage1_remote_frontier_items=" +
               std::to_string(physical_stage1_remote_frontier_items_.load(
                 std::memory_order_relaxed)) +
               " physical_stage1_neighbors=" +
               std::to_string(physical_stage1_neighbors_.load(
                 std::memory_order_relaxed)) +
               " peer_stage1_enqueued=" +
               std::to_string(peer_stage1_enqueued) +
               " peer_stage1_processed=" +
               std::to_string(peer_stage1_processed) +
               " peer_stage1_items=" +
               std::to_string(peer_stage1_items) +
               " avg_peer_stage1_items=" +
               std::to_string(ratio_or_zero(
                 peer_stage1_items, peer_stage1_processed)) +
               " peer_stage1_rate_per_sec=" +
               std::to_string(peer_stage1_rate) +
               " peer_stage1_max_queue=" +
               std::to_string(peer_stage1_max_queue_.load(
                 std::memory_order_relaxed)) +
               " peer_stage1_active_workers=" +
               std::to_string(peer_stage1_active_workers_.load(
                 std::memory_order_relaxed)) +
               " peer_stage2_home_enqueued=" +
               std::to_string(peer_stage2_home_enqueued) +
               " peer_stage2_home_processed=" +
               std::to_string(peer_stage2_home_processed) +
               " peer_stage2_home_items=" +
               std::to_string(peer_stage2_home_items) +
               " avg_peer_stage2_home_items=" +
               std::to_string(ratio_or_zero(
                 peer_stage2_home_items, peer_stage2_home_processed)) +
               " peer_stage2_home_max_queue=" +
               std::to_string(peer_stage2_home_max_queue_.load(
                 std::memory_order_relaxed)) +
               " peer_stage2_home_response_queue_drops=" +
               std::to_string(peer_stage2_home_response_queue_drops_.load(
                 std::memory_order_relaxed)) +
               " peer_stage2_home_response_send_wait_ms=" +
               std::to_string(static_cast<double>(
                 peer_stage2_home_response_send_wait_ns_.load(
                   std::memory_order_relaxed)) / 1e6) +
               " avg_peer_stage2_home_queue_wait_us=" +
               std::to_string(0.001 * ratio_or_zero(
                 peer_stage2_home_queue_wait_ns_.load(
                   std::memory_order_relaxed),
                 peer_stage2_home_processed)) +
               " avg_peer_stage2_home_execution_us=" +
               std::to_string(0.001 * ratio_or_zero(
                 peer_stage2_home_execution_ns_.load(
                   std::memory_order_relaxed),
                 peer_stage2_home_processed)) +
               " peer_stage1_release_deferred_batches=" +
               std::to_string(peer_stage1_release_deferred_batches_.load(
                 std::memory_order_relaxed)) +
               " peer_stage1_release_deferred_items=" +
               std::to_string(peer_stage1_release_deferred_items_.load(
                 std::memory_order_relaxed)) +
               " peer_stage1_duplicate_retry_responses=" +
               std::to_string(peer_stage1_duplicate_retry_responses_.load(
                 std::memory_order_relaxed)) +
               " peer_stage1_admission_retry_responses=" +
               std::to_string(peer_stage1_admission_retry_responses_.load(
                 std::memory_order_relaxed)) +
               " peer_stage1_retry_response_drops=" +
               std::to_string(peer_stage1_retry_response_drops_.load(
                 std::memory_order_relaxed)) +
               " peer_stage1_admission_waiters=" +
               std::to_string(peer_stage1_admission_waiters) +
               " peer_stage1_admission_waiter_items=" +
               std::to_string(peer_stage1_admission_waiter_items) +
               " peer_stage1_admission_owned_items=" +
               std::to_string(peer_stage1_admission_owned_items) +
               " peer_stage1_admission_wake_coverage=" +
               std::to_string(peer_stage1_admission_wake_coverage) +
               " peer_stage1_admission_parked=" +
               std::to_string(peer_stage1_admission_parked_.load(
                 std::memory_order_relaxed)) +
               " peer_stage1_admission_woken=" +
               std::to_string(peer_stage1_admission_woken_.load(
                 std::memory_order_relaxed)) +
               " peer_stage1_admission_reparked=" +
               std::to_string(peer_stage1_admission_reparked_.load(
                 std::memory_order_relaxed)) +
               " peer_stage1_max_admission_waiters=" +
               std::to_string(peer_stage1_max_admission_waiters_.load(
                 std::memory_order_relaxed)) +
               " peer_stage1_duplicate_coalesced=" +
               std::to_string(peer_stage1_duplicate_coalesced_.load(
                 std::memory_order_relaxed)) +
               " peer_reverse_enqueued=" +
               std::to_string(peer_reverse_enqueued) +
               " peer_reverse_processed=" +
               std::to_string(peer_reverse_processed) +
               " peer_reverse_remaining=" +
               std::to_string(peer_reverse_remaining) +
               " peer_reverse_items_enqueued=" +
               std::to_string(peer_reverse_items_enqueued) +
               " peer_reverse_items_processed=" +
               std::to_string(peer_reverse_items_processed) +
               " peer_reverse_rate_per_sec=" +
               std::to_string(peer_reverse_rate) +
               " peer_reverse_failed=" +
               std::to_string(peer_reverse_update_failed_.load(std::memory_order_relaxed)) +
               " peer_reverse_max_queue=" +
               std::to_string(peer_reverse_update_max_queue_.load(std::memory_order_relaxed)) +
               " lease_merge_atomic_cuts=" +
               std::to_string(storage_owner_lease_merge_atomic_cuts_.load(
                 std::memory_order_relaxed)) +
               " lease_merge_target_ops=" +
               std::to_string(storage_owner_lease_merge_target_ops_.load(
                 std::memory_order_relaxed)) +
               " lease_merge_cross_context_batches=" +
               std::to_string(storage_owner_lease_merge_cross_context_batches_.load(
                 std::memory_order_relaxed)) +
               " lease_merge_cross_context_tasks=" +
               std::to_string(storage_owner_lease_merge_cross_context_tasks_.load(
                 std::memory_order_relaxed)) +
               " certificate_leases_active=" +
               std::to_string(storage_owner_certificate_leases_ == nullptr ? 0 :
                 storage_owner_certificate_leases_->size()) +
               " reclaim_pending=" +
               std::to_string(reclaim_pending) +
               " reclaim_reused=" +
               std::to_string(reclaim_reused) +
               " dynamic_high_watermark=" +
               std::to_string(dynamic_high_watermark) +
               " oldest_unfinished_sequence=" +
               std::to_string(oldest_unfinished_sequence) +
               " stage2_head_sequence=" +
               std::to_string(stage2_head_sequence) +
               " cleanup_head_sequence=" +
               std::to_string(cleanup_head_sequence) +
               " stage2_remaining=" +
               std::to_string(stage2_remaining) +
               " cleanup_remaining=" +
               std::to_string(cleanup_remaining) +
               " cleanup_dependencies=" +
               std::to_string(storage_owner_maintenance_dependencies_.size()) +
               " active_contexts=" +
               std::to_string(active_contexts) +
               " active_context_limit=" +
               std::to_string(active_context_limit) +
               " repair_remaining=" +
               std::to_string(repair_remaining) +
               " remaining=" + std::to_string(remaining));
}

void MemoryNode::maybe_log_storage_owner_maintenance_observation() {
  const u64 now = steady_now_ns();
  u64 last = storage_owner_maintenance_last_observation_ns_.load(std::memory_order_acquire);
  while (now - last >= kMaintenanceObservationPeriodNs) {
    if (storage_owner_maintenance_last_observation_ns_.compare_exchange_weak(
          last, now, std::memory_order_acq_rel, std::memory_order_acquire)) {
      size_t stage2_remaining = 0;
      size_t cleanup_remaining = 0;
      {
        std::lock_guard<std::mutex> lock(storage_owner_maintenance_mutex_);
        stage2_remaining = storage_owner_stage2_tasks_.size();
        cleanup_remaining = storage_owner_cleanup_tasks_.size();
      }
      if (std::getenv("DUETANN_STAGE2_STALL_DEBUG") != nullptr) {
        std::lock_guard<std::mutex> lock(debug_cleanup_active_requests_mutex_);
        const auto wall_now = std::chrono::steady_clock::now();
        for (const auto& [thread, request] : debug_cleanup_active_requests_) {
          if (wall_now - request.second >= std::chrono::seconds(5)) {
            std::cerr << "[cleanup-handler-active] self=" << storage_id_
                      << " thread=" << thread
                      << " request_id=" << request.first
                      << " age_ms=" << std::chrono::duration_cast<
                        std::chrono::milliseconds>(wall_now - request.second).count()
                      << std::endl;
          }
        }
      }
      if (std::getenv("DUETANN_STAGE2_STALL_DEBUG") != nullptr &&
          storage_owner_certificate_leases_ != nullptr) {
        const auto leases = storage_owner_certificate_leases_->snapshot();
        for (size_t index = 0; index < leases.size() && index < 16; ++index) {
          const auto& [target, child, sequence] = leases[index];
          const RemotePtr target_pointer{target};
          const RemotePtr child_pointer{child};
          std::string message = "[lease-snapshot] self=" +
            std::to_string(storage_id_) + " target=" + std::to_string(target) +
            " child=" + std::to_string(child) +
            " sequence=" + std::to_string(sequence);
          if (storage_node_pointer_addressable(target_pointer)) {
            message += " target_header=" + std::to_string(
              load_local_node_header_acquire(target_pointer));
          }
          if (local_shard(child_pointer.memory_node()) &&
              storage_node_pointer_addressable(child_pointer)) {
            message += " child_header=" + std::to_string(
              load_local_node_header_acquire(child_pointer));
          }
          std::cerr << message << std::endl;
        }
      }
      log_storage_owner_maintenance_observation(stage2_remaining, cleanup_remaining, false);
      return;
    }
  }
}
