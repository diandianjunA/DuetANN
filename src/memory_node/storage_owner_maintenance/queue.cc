#include "memory_node/storage_owner_maintenance/detail.hh"
#include "memory_node/storage_owner_maintenance/admission_policy.hh"
#include "memory_node/storage_owner_maintenance/cleanup_scheduler.hh"

#include <cstdlib>
#include <syncstream>

using namespace memory_node_storage_owner_maintenance_detail;

u64 MemoryNode::arm_storage_owner_maintenance(
    StorageOwnerMaintenanceTask&& task, const Configuration& config) {
  vec<StorageOwnerMaintenanceTask> tasks;
  tasks.push_back(std::move(task));
  const u64 sequence = arm_storage_owner_maintenance_batch(tasks, config);
  if (sequence == 0 && !tasks.empty()) {
    task = std::move(tasks.front());
  }
  return sequence;
}

u64 MemoryNode::arm_storage_owner_maintenance_batch(
    vec<StorageOwnerMaintenanceTask>& tasks,
    const Configuration& config,
    bool* capacity_blocked) {
  const auto refinement_backpressure_active = [&]() {
    for (size_t worker = 0; worker < storage_owner_maintenance_workers_.size();
         ++worker) {
      if (storage_owner_refinement_backpressure_[worker].load(
            std::memory_order_acquire) != 0) {
        return true;
      }
    }
    return false;
  };
  if (capacity_blocked != nullptr) *capacity_blocked = false;
  // Peer receive/progress threads are intentionally started before the Stage2
  // executor so RC traffic can queue during node startup. A faster peer may
  // therefore deliver Stage1 in that narrow window; return an explicit retry
  // rather than entering try_begin() before its completion ring exists.
  if (!storage_owner_maintenance_enabled(config) ||
      storage_owner_maintenance_completion_ring_ == nullptr ||
      storage_owner_maintenance_admission_limit_ == 0 || tasks.empty() ||
      storage_insert_shutdown_.load(std::memory_order_acquire) ||
      tasks.size() > config.storage_owner_maintenance_queue_depth ||
      tasks.size() > storage_owner_maintenance_admission_limit_) {
    return 0;
  }
  for (const StorageOwnerMaintenanceTask& task : tasks) {
    if (task.target.is_null() ||
        task.kind != StorageOwnerMaintenanceKind::finalize_insert) {
      return 0;
    }
  }

  // In normal mode, publish the already validated physical-home request into
  // the bounded accepted backlog before the authority can ACK it. This permit
  // is wholly independent of active Stage2 contexts/search lanes: a
  // maintenance worker claims those resources only after it pops a visible
  // descriptor. Parking
  // here therefore means the complete configured backlog is full, not merely
  // that the execution window is busy. Retrying the whole RPC would repeat
  // deduplication, graph publication bookkeeping, and response construction
  // while making no durable progress.
  const size_t task_count = tasks.size();
  if (config.storage_owner_stage2_disabled) {
    vec<u32> work_items(task_count, 1);
    u64 first_sequence = 0;
    while (first_sequence == 0 &&
           !storage_insert_shutdown_.load(std::memory_order_acquire) &&
           !storage_owner_maintenance_shutdown_.load(
             std::memory_order_acquire)) {
      first_sequence = try_begin_storage_owner_maintenance_batch(
        span<const u32>{work_items});
      if (first_sequence != 0) break;
      std::unique_lock<std::mutex> lock(storage_owner_maintenance_mutex_);
      storage_owner_maintenance_cv_.wait_for(
        lock, std::chrono::milliseconds(1));
    }
    if (first_sequence == 0) return 0;
    storage_owner_maintenance_finalize_enqueued_.fetch_add(
      task_count, std::memory_order_relaxed);
    for (size_t item = 0; item < task_count; ++item) {
      complete_storage_owner_maintenance_sequence(
        first_sequence + static_cast<u64>(item));
    }
    return first_sequence;
  }
  {
    std::unique_lock<std::mutex> lock(storage_owner_maintenance_mutex_);
    storage_owner_maintenance_cv_.wait(lock, [&]() {
      return storage_owner_maintenance_shutdown_.load(
               std::memory_order_acquire) ||
        storage_insert_shutdown_.load(std::memory_order_acquire) ||
        refinement_insert_admission_allowed(
          refinement_backpressure_active(),
          maintenance_queue_batch_permit_available(
            storage_owner_stage2_tasks_.size() +
              storage_owner_cleanup_tasks_.size(),
            storage_owner_maintenance_reserved_slots_, task_count,
            config.storage_owner_maintenance_queue_depth));
    });
    if (storage_owner_maintenance_shutdown_.load(
          std::memory_order_acquire) ||
        storage_insert_shutdown_.load(std::memory_order_acquire)) {
      return 0;
    }
    storage_owner_maintenance_reserved_slots_ += task_count;
  }

  vec<u32> work_items(task_count, 1);
  // Do not enter SlidingCompletionRing::reserve_batch() here: its atomic wait
  // has no cancellation channel, while shutdown joins foreground workers
  // before stopping Stage2.  A full accepted window would otherwise make
  // graceful shutdown wait forever.  Keep the queue permit while retrying the
  // all-or-nothing reservation, but periodically recheck both shutdown flags.
  u64 first_sequence = 0;
  while (first_sequence == 0 &&
         !storage_insert_shutdown_.load(std::memory_order_acquire) &&
         !storage_owner_maintenance_shutdown_.load(
           std::memory_order_acquire)) {
    if (!refinement_backpressure_active()) {
      first_sequence = try_begin_storage_owner_maintenance_batch(
        span<const u32>{work_items});
      if (first_sequence != 0) break;
    }
    if (capacity_blocked != nullptr) *capacity_blocked = true;
    std::unique_lock<std::mutex> lock(storage_owner_maintenance_mutex_);
    storage_owner_maintenance_cv_.wait_for(
      lock, std::chrono::milliseconds(1));
  }
  if (first_sequence == 0) {
    std::lock_guard<std::mutex> lock(storage_owner_maintenance_mutex_);
    lib_assert(storage_owner_maintenance_reserved_slots_ >= task_count,
               "cancelled Stage1 arm lost its maintenance queue permit");
    storage_owner_maintenance_reserved_slots_ -= task_count;
    storage_owner_maintenance_cv_.notify_all();
    return 0;
  }
  const auto queued_at = std::chrono::steady_clock::now();
  size_t backlog = 0;
  bool enqueued = false;
  {
    std::lock_guard<std::mutex> lock(storage_owner_maintenance_mutex_);
    lib_assert(storage_owner_maintenance_reserved_slots_ >= task_count,
               "Stage1 arm lost its reserved maintenance queue batch");
    storage_owner_maintenance_reserved_slots_ -= task_count;
    if (!storage_owner_maintenance_shutdown_.load(
          std::memory_order_acquire)) {
      for (size_t item = 0; item < task_count; ++item) {
        tasks[item].maintenance_sequence =
          first_sequence + static_cast<u64>(item);
        tasks[item].queued_at = queued_at;
        lib_assert(storage_owner_maintenance_dependencies_.register_finalize(
                     tasks[item].maintenance_sequence, tasks[item].id,
                     tasks[item].generation, tasks[item].target.raw_address),
                   "duplicate physical Stage2 dependency");
        storage_owner_stage2_tasks_.push_back(std::move(tasks[item]));
      }
      if (std::getenv("DUETANN_STAGE2_STALL_DEBUG") != nullptr) {
        std::osyncstream(std::cerr) << "[stage2-arm] self=" << storage_id_
                  << " first_sequence=" << first_sequence
                  << " tasks=" << task_count
                  << " first_id=" << tasks.front().id
                  << " first_target=" << tasks.front().target.raw_address
                  << std::endl;
      }
      storage_owner_stage2_packing_.observe_enqueue(queued_at, task_count);
      backlog = storage_owner_stage2_tasks_.size() +
        storage_owner_cleanup_tasks_.size();
      enqueued = true;
    }
  }
  if (!enqueued) {
    // Shutdown is the only failure after sequence allocation. Finalize every
    // unused ticket synchronously so none can pin the durable watermark.
    for (size_t item = 0; item < task_count; ++item) {
      complete_storage_owner_maintenance_sequence(
        first_sequence + static_cast<u64>(item));
    }
    notify_storage_owner_maintenance();
    return 0;
  }

  storage_owner_maintenance_enqueued_.fetch_add(
    task_count, std::memory_order_relaxed);
  storage_owner_maintenance_finalize_enqueued_.fetch_add(
    task_count, std::memory_order_relaxed);
  atomic_utils::update_max_relaxed(
    storage_owner_maintenance_max_backlog_, static_cast<u64>(backlog));
  notify_one_storage_owner_maintenance_executor();
  return first_sequence;
}

u64 MemoryNode::activate_storage_owner_cleanup(
    StorageOwnerMaintenanceTask&& task, const Configuration& config) {
  vec<StorageOwnerMaintenanceTask> tasks;
  tasks.push_back(std::move(task));
  const u64 sequence = activate_storage_owner_cleanup_batch(tasks, config);
  if (sequence == 0 && !tasks.empty()) {
    task = std::move(tasks.front());
  }
  return sequence;
}

u64 MemoryNode::activate_storage_owner_cleanup_batch(
    vec<StorageOwnerMaintenanceTask>& tasks,
    const Configuration& config) {
  if (!storage_owner_maintenance_enabled(config) || tasks.empty() ||
      storage_insert_shutdown_.load(std::memory_order_acquire) ||
      tasks.size() > config.storage_owner_maintenance_queue_depth ||
      tasks.size() > storage_owner_maintenance_admission_limit_) {
    return 0;
  }
  for (const StorageOwnerMaintenanceTask& task : tasks) {
    if (task.target.is_null() ||
        task.kind != StorageOwnerMaintenanceKind::cleanup_deleted_node) {
      return 0;
    }
  }

  const size_t task_count = tasks.size();
  {
    std::unique_lock<std::mutex> lock(storage_owner_maintenance_mutex_);
    const auto permit_available = [&]() {
      return storage_owner_maintenance_shutdown_.load(
               std::memory_order_acquire) ||
        storage_insert_shutdown_.load(std::memory_order_acquire) ||
        maintenance_queue_batch_permit_available(
          storage_owner_stage2_tasks_.size() +
            storage_owner_cleanup_tasks_.size(),
          storage_owner_maintenance_reserved_slots_,
          task_count,
          config.storage_owner_maintenance_queue_depth);
    };
    while (!storage_owner_maintenance_cv_.wait_for(
        lock, std::chrono::seconds(5), permit_available)) {
      if (std::getenv("DUETANN_STAGE2_STALL_DEBUG") != nullptr) {
        std::osyncstream(std::cerr) << "[cleanup-admission-wait] self=" << storage_id_
                  << " tasks=" << task_count
                  << " first_id=" << tasks.front().id
                  << " stage2_queue=" << storage_owner_stage2_tasks_.size()
                  << " cleanup_queue=" << storage_owner_cleanup_tasks_.size()
                  << " reserved=" << storage_owner_maintenance_reserved_slots_
                  << " depth=" << config.storage_owner_maintenance_queue_depth
                  << " incomplete=" << storage_owner_maintenance_incomplete()
                  << std::endl;
      }
    }
    if (storage_owner_maintenance_shutdown_.load(
          std::memory_order_acquire) ||
        storage_insert_shutdown_.load(std::memory_order_acquire)) {
      return 0;
    }
    storage_owner_maintenance_reserved_slots_ += task_count;
  }

  vec<u32> work_items(task_count, 1);
  u64 first_sequence = 0;
  auto last_debug = std::chrono::steady_clock::now();
  while (first_sequence == 0 &&
         !storage_insert_shutdown_.load(std::memory_order_acquire) &&
         !storage_owner_maintenance_shutdown_.load(
           std::memory_order_acquire)) {
    first_sequence = try_begin_storage_owner_maintenance_batch(
      span<const u32>{work_items});
    if (first_sequence != 0) break;
    if (std::getenv("DUETANN_STAGE2_STALL_DEBUG") != nullptr &&
        std::chrono::steady_clock::now() - last_debug >=
          std::chrono::seconds(5)) {
      last_debug = std::chrono::steady_clock::now();
      std::osyncstream(std::cerr) << "[cleanup-completion-wait] self=" << storage_id_
                << " tasks=" << task_count
                << " first_id=" << tasks.front().id
                << " incomplete=" << storage_owner_maintenance_incomplete()
                << " admission_limit=" << storage_owner_maintenance_admission_limit_
                << std::endl;
    }
    std::unique_lock<std::mutex> lock(storage_owner_maintenance_mutex_);
    storage_owner_maintenance_cv_.wait_for(
      lock, std::chrono::milliseconds(1));
  }
  if (first_sequence == 0) {
    std::lock_guard<std::mutex> lock(storage_owner_maintenance_mutex_);
    lib_assert(storage_owner_maintenance_reserved_slots_ >= task_count,
               "cancelled cleanup activation lost its queue permit");
    storage_owner_maintenance_reserved_slots_ -= task_count;
    storage_owner_maintenance_cv_.notify_all();
    return 0;
  }
  const auto queued_at = std::chrono::steady_clock::now();
  size_t backlog = 0;
  bool enqueued = false;
  {
    std::lock_guard<std::mutex> lock(storage_owner_maintenance_mutex_);
    lib_assert(storage_owner_maintenance_reserved_slots_ >= task_count,
               "cleanup activation lost its reserved maintenance queue batch");
    storage_owner_maintenance_reserved_slots_ -= task_count;
    if (!storage_owner_maintenance_shutdown_.load(
          std::memory_order_acquire)) {
      // The task becomes runnable before the physical node is quiesced or
      // tombstoned. Its worker must first reparent every protected child and
      // may publish DELETED only after those reservations are ACKed.
      for (size_t item = 0; item < task_count; ++item) {
        tasks[item].maintenance_sequence =
          first_sequence + static_cast<u64>(item);
        tasks[item].queued_at = queued_at;
        cleanup_schedule_push(
          storage_owner_cleanup_tasks_, std::move(tasks[item]));
      }
      backlog = storage_owner_stage2_tasks_.size() +
        storage_owner_cleanup_tasks_.size();
      enqueued = true;
    }
  }
  if (!enqueued) {
    for (size_t item = 0; item < task_count; ++item) {
      complete_storage_owner_maintenance_sequence(
        first_sequence + static_cast<u64>(item));
    }
    notify_storage_owner_maintenance();
    return 0;
  }

  storage_owner_maintenance_enqueued_.fetch_add(
    task_count, std::memory_order_relaxed);
  storage_owner_maintenance_cleanup_enqueued_.fetch_add(
    task_count, std::memory_order_relaxed);
  atomic_utils::update_max_relaxed(
    storage_owner_maintenance_max_backlog_, static_cast<u64>(backlog));
  notify_one_storage_owner_maintenance_executor();
  return first_sequence;
}

u64 MemoryNode::begin_storage_owner_maintenance_sequence(u32 work_items) {
  return begin_storage_owner_maintenance_batch(
    span<const u32>{&work_items, 1});
}

u64 MemoryNode::begin_storage_owner_maintenance_batch(
    span<const u32> work_items) {
  lib_assert(storage_owner_maintenance_completion_ring_ != nullptr,
             "storage-owner completion ring is not initialized");
  lib_assert(storage_owner_maintenance_admission_limit_ != 0,
             "storage-owner accepted descriptor window is not initialized");
  // This claims bounded accepted-backlog capacity and a durable-watermark
  // sequence. It deliberately does not claim a context, search lane, RPC slot,
  // or other active Stage2 execution resource.
  const u64 sequence =
    storage_owner_maintenance_completion_ring_->reserve_batch(
      work_items, storage_owner_maintenance_admission_limit_);
  publish_storage_owner_maintenance_watermarks();
  return sequence;
}

u64 MemoryNode::try_begin_storage_owner_maintenance_batch(
    span<const u32> work_items) {
  lib_assert(storage_owner_maintenance_completion_ring_ != nullptr,
             "storage-owner completion ring is not initialized");
  lib_assert(storage_owner_maintenance_admission_limit_ != 0,
             "storage-owner accepted descriptor window is not initialized");
  const u64 sequence =
    storage_owner_maintenance_completion_ring_->try_reserve_batch(
      work_items, storage_owner_maintenance_admission_limit_);
  if (sequence != 0) publish_storage_owner_maintenance_watermarks();
  return sequence;
}

void MemoryNode::publish_storage_owner_maintenance_watermarks() {
  lib_assert(storage_owner_maintenance_completion_ring_ != nullptr,
             "storage-owner completion ring is not initialized");
  auto* control = reinterpret_cast<gpu_search::format::StorageControlBlock*>(
    index_buffer_.get_full_buffer() + gpu_storage_control_offset_);
  std::atomic_ref<u64> next(control->next_maintenance_sequence);
  std::atomic_ref<u64> durable(control->durable_maintenance_sequence);
  u64 observed_next = next.load(std::memory_order_acquire);
  const u64 desired_next =
    storage_owner_maintenance_completion_ring_->next_sequence();
  while (observed_next < desired_next &&
         !next.compare_exchange_weak(
           observed_next, desired_next,
           std::memory_order_release, std::memory_order_acquire)) {
  }
  u64 observed_durable = durable.load(std::memory_order_acquire);
  const u64 desired_durable =
    storage_owner_maintenance_completion_ring_->finalized();
  while (observed_durable < desired_durable &&
         !durable.compare_exchange_weak(
           observed_durable, desired_durable,
           std::memory_order_release, std::memory_order_acquire)) {
  }
}

void MemoryNode::complete_storage_owner_maintenance_sequence(u64 sequence) {
  complete_storage_owner_maintenance_sequence(sequence, 1);
}

void MemoryNode::complete_storage_owner_maintenance_sequence(
    u64 sequence, u32 work_items) {
  if (sequence == 0 || work_items == 0) return;
  lib_assert(storage_owner_maintenance_completion_ring_ != nullptr,
             "storage-owner completion ring is not initialized");
  storage_owner_maintenance_completion_ring_->complete(
    sequence, work_items);
  (void)storage_owner_maintenance_dependencies_.complete_finalize(sequence);
  publish_storage_owner_maintenance_watermarks();
  if (current_storage_owner_maintenance_worker_) {
    notify_storage_owner_maintenance_capacity();
  } else {
    notify_storage_owner_maintenance();
  }
  wake_peer_stage1_admission_waiters();
}

void MemoryNode::wake_peer_stage1_admission_waiters() {
  if (peer_stage1_admission_waiter_items_hint_.load(
        std::memory_order_acquire) == 0) {
    return;
  }
  if (storage_owner_maintenance_completion_ring_ == nullptr ||
      storage_owner_maintenance_admission_limit_ == 0 ||
      storage_worker_config_ == nullptr) {
    return;
  }
  const size_t incomplete =
    storage_owner_maintenance_completion_ring_->incomplete();
  if (incomplete >= storage_owner_maintenance_admission_limit_) return;
  size_t queue_available = 0;
  {
    std::lock_guard<std::mutex> lock(storage_owner_maintenance_mutex_);
    const size_t occupied = storage_owner_stage2_tasks_.size() +
      storage_owner_cleanup_tasks_.size() +
      storage_owner_maintenance_reserved_slots_;
    const size_t queue_depth =
      storage_worker_config_->storage_owner_maintenance_queue_depth;
    if (occupied >= queue_depth) return;
    queue_available = queue_depth - occupied;
  }
  size_t available = std::min(
    storage_owner_maintenance_admission_limit_ - incomplete,
    queue_available);
  u64 woken = 0;
  {
    std::lock_guard<std::mutex> lock(peer_stage1_tasks_mutex_);
    available = stage1_waiter_uncovered_wake_capacity(
      available, peer_stage1_admission_wake_coverage_);
    if (available == 0) return;
    // Reserve no hidden debt here: this is only a runnable notification. The
    // normal try-only arm remains the sole allocator. One visible credit can
    // wake an oversized FIFO head, whose *whole* demand becomes soft coverage;
    // its existing per-token fallback then makes truthful partial progress.
    // Requiring item_count visible credits before waking can starve forever in
    // a closed loop where other producers consume each returned credit before
    // a full wire batch accumulates.
    std::deque<PeerStage1Task> ready_waiters;
    while (available != 0 &&
           !peer_stage1_admission_waiters_.empty()) {
      const size_t item_count = std::max<size_t>(
        1, peer_stage1_admission_waiters_.front().header.item_count);
      const size_t coverage = stage1_waiter_head_wake_coverage(
        item_count, available);
      available = coverage >= available ? 0 : available - coverage;
      lib_assert(peer_stage1_admission_waiter_items_ >= item_count,
                 "Stage1 admission waiter item account underflow");
      peer_stage1_admission_waiter_items_ -= item_count;
      peer_stage1_admission_waiter_items_hint_.store(
        peer_stage1_admission_waiter_items_, std::memory_order_release);
      PeerStage1Task ready =
        std::move(peer_stage1_admission_waiters_.front());
      ready.admission_wake_coverage = static_cast<u32>(coverage);
      peer_stage1_admission_wake_coverage_ += coverage;
      ready_waiters.push_back(std::move(ready));
      peer_stage1_admission_waiters_.pop_front();
      ++woken;
    }
    // A returned completion credit is the event that made these old waiters
    // runnable. Put them ahead of fresh peer traffic so a hot receive stream
    // cannot repeatedly steal the credit and force wake -> repark CPU churn.
    // Moving the temporary queue from the back preserves waiter FIFO order.
    while (!ready_waiters.empty()) {
      peer_stage1_tasks_.push_front(std::move(ready_waiters.back()));
      ready_waiters.pop_back();
    }
  }
  if (woken != 0) {
    peer_stage1_admission_woken_.fetch_add(
      woken, std::memory_order_relaxed);
    peer_stage1_tasks_cv_.notify_all();
  }
}

u64 MemoryNode::storage_owner_maintenance_incomplete() const {
  return storage_owner_maintenance_completion_ring_ == nullptr
    ? 0
    : static_cast<u64>(
        storage_owner_maintenance_completion_ring_->incomplete());
}

bool MemoryNode::storage_owner_cleanup_ready(
    const StorageOwnerMaintenanceTask& task,
    const Configuration& config) const {
  if (config.storage_owner_lease_merge) {
    return task.cleanup_repair_only ||
      storage_owner_maintenance_dependencies_.cleanup_ready(
        task.id, task.generation, task.target.raw_address);
  }
  const auto* control = reinterpret_cast<
    const gpu_search::format::StorageControlBlock*>(
      index_buffer_.get_full_buffer() + gpu_storage_control_offset_);
  auto& durable_storage = const_cast<u64&>(
    control->durable_maintenance_sequence);
  const u64 durable = std::atomic_ref<u64>(durable_storage).load(
    std::memory_order_acquire);
  return cleanup_predecessors_durable(task.maintenance_sequence, durable);
}

bool MemoryNode::try_acquire_storage_owner_maintenance_slot(
    const Configuration& config) {
  // This counter is the global number of live stage2 contexts, not the number
  // of physical workers. Each maintenance executor owns a fixed rpc-depth
  // context pool; peer send credits are independently bounded and try-only.
  // Foreground and drain use the same fixed bounded worker share.
  const size_t admitted_contexts = stage2_context_admission_limit(
    storage_owner_maintenance_worker_states_.size(),
    config.storage_owner_rpc_depth);
  const u32 max_contexts = static_cast<u32>(std::min<u64>(
    admitted_contexts, std::numeric_limits<u32>::max()));
  u32 active = storage_owner_maintenance_active_workers_.load(std::memory_order_acquire);
  while (active < max_contexts) {
    if (storage_owner_maintenance_active_workers_.compare_exchange_weak(
          active, active + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}
