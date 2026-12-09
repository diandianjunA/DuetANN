#include "tools/breakdown_benchmark/two_stage_sampler.hh"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <syncstream>
#include <utility>

#include "service/compute_service.hh"

namespace tools::breakdown_benchmark {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double>(end - begin).count();
}

double milliseconds_between(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

struct MaintenanceTotals {
  u64 enqueued{};
  u64 completed{};
  u64 backlog{};
  u64 failed{};
};

MaintenanceTotals read_totals(ComputeService& service) {
  const auto snapshots = service.storage_maintenance_telemetry();
  if (snapshots.empty()) {
    throw std::runtime_error("two-stage sampler has no storage telemetry");
  }
  MaintenanceTotals totals;
  for (const auto& snapshot : snapshots) {
    if (!snapshot.has_value()) {
      throw std::runtime_error("two-stage sampler received incomplete telemetry");
    }
    const u64 completed = snapshot->stage2_finalized_live + snapshot->stale;
    const u64 unfinished = snapshot->stage2_enqueued > completed
      ? snapshot->stage2_enqueued - completed : 0;
    totals.enqueued += snapshot->stage2_enqueued;
    totals.completed += completed;
    totals.backlog += std::max(
      {unfinished, snapshot->remaining, snapshot->peer_reverse_remaining});
    totals.failed += snapshot->failed + snapshot->stage2_terminated_total;
  }
  return totals;
}

void write_json_atomic(
    const std::filesystem::path& path, const nlohmann::json& root) {
  if (path.empty()) return;
  std::filesystem::create_directories(path.parent_path());
  std::filesystem::path temporary = path;
  temporary += ".tmp";
  {
    std::ofstream output(temporary);
    output << root.dump(2) << '\n';
    if (!output) {
      throw std::runtime_error("failed to write two-stage sample checkpoint");
    }
  }
  std::filesystem::rename(temporary, path);
}

}  // namespace

TwoStageSampler::TwoStageSampler(
    ComputeService& service,
    const std::atomic<size_t>& stage1_completed,
    VectorDType dtype,
    u32 dim,
    std::function<const byte_t*(u32)> vector_for_id,
    TwoStageSamplerOptions options,
    Clock::time_point phase_start,
    Clock::time_point deadline,
    std::function<void(std::exception_ptr)> record_error)
    : service_(service),
      stage1_completed_(stage1_completed),
      dtype_(dtype),
      dim_(dim),
      vector_for_id_(std::move(vector_for_id)),
      options_(std::move(options)),
      phase_start_(phase_start),
      deadline_(deadline),
      record_error_(std::move(record_error)) {
  if (!options_.groundtruth_file.empty()) {
    groundtruth_ = read_groundtruth_bin(options_.groundtruth_file.string());
    if (groundtruth_.top_k < options_.recall_k) {
      throw std::invalid_argument("two-stage groundtruth top-k is too small");
    }
  }
}

TwoStageSampler::~TwoStageSampler() {
  try {
    finish();
  } catch (...) {
  }
}

void TwoStageSampler::start() {
  if (rate_thread_.joinable() || recall_thread_.joinable()) {
    throw std::logic_error("two-stage sampler was started more than once");
  }
  try {
    rate_thread_ = std::thread([this]() { run_rates(); });
    recall_thread_ = std::thread([this]() { run_recalls(); });
  } catch (...) {
    request_stop();
    if (rate_thread_.joinable()) rate_thread_.join();
    if (recall_thread_.joinable()) recall_thread_.join();
    throw;
  }
}

void TwoStageSampler::record_insert(
    u32 id,
    Clock::time_point started_at,
    Clock::time_point acknowledged_at) {
  std::lock_guard lock(records_mutex_);
  if (records_.size() == 4096) records_.pop_front();
  records_.push_back({id, started_at, acknowledged_at});
}

void TwoStageSampler::request_stop() {
  stop_.store(true, std::memory_order_release);
  stop_cv_.notify_all();
}

void TwoStageSampler::finish() {
  request_stop();
  if (rate_thread_.joinable()) rate_thread_.join();
  if (recall_thread_.joinable()) recall_thread_.join();
  checkpoint();
  std::lock_guard lock(samples_mutex_);
  if (first_error_ != nullptr) std::rethrow_exception(first_error_);
}

void TwoStageSampler::fail_current_exception() {
  {
    std::lock_guard lock(samples_mutex_);
    if (first_error_ == nullptr) first_error_ = std::current_exception();
  }
  record_error_(first_error_);
  request_stop();
}

nlohmann::json TwoStageSampler::unlocked_json() const {
  return {
    {"stage1_completion_scope", "client_acknowledged_fresh_inserts"},
    {"stage2_completion_scope",
     "storage_control_page_stage2_finalized_live_plus_stale"},
    {"rate_window_seconds", 5},
    {"recall_metric", groundtruth_.rows == 0
      ? "paired_inserted_vector_self_hit_at_k"
      : "paired_dynamic_groundtruth_recall_at_k"},
    {"groundtruth_file", options_.groundtruth_file.string()},
    {"groundtruth_insert_start_id", options_.groundtruth_insert_start_id},
    {"recall_interval_seconds", options_.recall_interval_seconds},
    {"recall_queries_per_stage", options_.recall_queries},
    {"recall_query_workers", 16},
    {"recall_k", options_.recall_k},
    {"stage2_initial_delay_ms", options_.stage2_initial_delay_ms},
    {"stage1_only_validity",
     "query_end_minus_insert_start_is_below_stage2_initial_delay_for_every_query"},
    {"stage2_finalized_validity",
     "fixed_maintenance_prefix_captured_after_stage1_recall_reached_durable_watermark"},
    {"foreground_load_paused_for_recall", false},
    {"rate_samples", rate_samples_},
    {"recall_samples", recall_samples_},
  };
}

nlohmann::json TwoStageSampler::to_json() const {
  std::lock_guard lock(samples_mutex_);
  return unlocked_json();
}

void TwoStageSampler::checkpoint() const {
  if (options_.checkpoint_path.empty()) return;
  std::lock_guard checkpoint_lock(checkpoint_mutex_);
  nlohmann::json root;
  {
    std::lock_guard lock(samples_mutex_);
    root = unlocked_json();
  }
  write_json_atomic(options_.checkpoint_path, root);
}

void TwoStageSampler::run_rates() {
  try {
    auto next = phase_start_;
    while (!stop_.load(std::memory_order_acquire)) {
      capture_rates();
      next += std::chrono::seconds(5);
      std::unique_lock lock(stop_mutex_);
      stop_cv_.wait_until(lock, next, [this]() {
        return stop_.load(std::memory_order_acquire);
      });
    }
  } catch (...) {
    fail_current_exception();
  }
}

void TwoStageSampler::capture_rates() {
  const auto captured_at = Clock::now();
  const MaintenanceTotals totals = read_totals(service_);
  const u64 stage1 = stage1_completed_.load(std::memory_order_relaxed);
  const double elapsed = seconds_between(phase_start_, captured_at);
  nlohmann::json sample = {
    {"elapsed_seconds", elapsed},
    {"within_measurement_window", captured_at <= deadline_},
    {"stage1_completed", stage1},
    {"stage2_enqueued", totals.enqueued},
    {"stage2_completed", totals.completed},
    {"stage2_backlog", totals.backlog},
    {"maintenance_failures", totals.failed},
  };

  if (previous_rate_valid_) {
    if (totals.enqueued < previous_stage2_enqueued_ ||
        totals.completed < previous_stage2_completed_ ||
        stage1 < previous_stage1_) {
      throw std::runtime_error("two-stage telemetry counters moved backwards");
    }
    const double interval = seconds_between(previous_rate_at_, captured_at);
    if (interval <= 0.0) {
      throw std::runtime_error("two-stage telemetry interval is not positive");
    }
    sample["interval_seconds"] = interval;
    sample["stage1_completed_delta"] = stage1 - previous_stage1_;
    sample["stage2_enqueued_delta"] =
      totals.enqueued - previous_stage2_enqueued_;
    sample["stage2_completed_delta"] =
      totals.completed - previous_stage2_completed_;
    sample["stage1_ops_per_sec"] =
      (stage1 - previous_stage1_) / interval;
    sample["stage2_enqueued_ops_per_sec"] =
      (totals.enqueued - previous_stage2_enqueued_) / interval;
    sample["stage2_completed_ops_per_sec"] =
      (totals.completed - previous_stage2_completed_) / interval;
    sample["rate_valid"] = true;
  } else {
    sample["rate_valid"] = false;
  }
  previous_rate_valid_ = true;
  previous_rate_at_ = captured_at;
  previous_stage1_ = stage1;
  previous_stage2_enqueued_ = totals.enqueued;
  previous_stage2_completed_ = totals.completed;
  {
    std::lock_guard lock(samples_mutex_);
    rate_samples_.push_back(std::move(sample));
  }
  checkpoint();
}

void TwoStageSampler::run_recalls() {
  try {
    auto next = phase_start_ +
      std::chrono::seconds(options_.recall_interval_seconds);
    while (!stop_.load(std::memory_order_acquire)) {
      std::unique_lock lock(stop_mutex_);
      stop_cv_.wait_until(lock, next, [this]() {
        return stop_.load(std::memory_order_acquire);
      });
      lock.unlock();
      if (stop_.load(std::memory_order_acquire)) break;
      capture_recalls();
      next += std::chrono::seconds(options_.recall_interval_seconds);
    }
  } catch (...) {
    fail_current_exception();
  }
}

double TwoStageSampler::run_self_hits(
    const std::vector<InsertRecord>& selected,
    std::vector<double>* query_age_ms) {
  std::atomic<size_t> next{0};
  std::atomic<bool> failed{false};
  std::vector<double> hits(selected.size(), 0.0);
  if (query_age_ms != nullptr) query_age_ms->assign(selected.size(), 0.0);
  std::exception_ptr first_error;
  std::mutex error_mutex;
  const size_t worker_count = std::min<size_t>(16, selected.size());
  std::vector<std::thread> workers;
  workers.reserve(worker_count);
  try {
    for (size_t worker = 0; worker < worker_count; ++worker) {
      workers.emplace_back([&]() {
        try {
          while (!failed.load(std::memory_order_acquire)) {
            const size_t index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= selected.size()) break;
            const InsertRecord& record = selected[index];
            const auto results = service_.search_raw(
              dtype_, vector_for_id_(record.id), dim_, options_.recall_k);
            if (groundtruth_.rows == 0) {
              hits[index] = std::find(results.begin(), results.end(), record.id) !=
                results.end();
            } else {
              if (record.id < options_.groundtruth_insert_start_id) {
                throw std::runtime_error("two-stage groundtruth ID is out of range");
              }
              const u64 groundtruth_index = static_cast<u64>(record.id) -
                options_.groundtruth_insert_start_id;
              if (groundtruth_index >= groundtruth_.rows) {
                throw std::runtime_error("two-stage groundtruth row is out of range");
              }
              const std::vector<u32> result_ids(results.begin(), results.end());
              hits[index] = recall_at(
                result_ids, groundtruth_.row(groundtruth_index), options_.recall_k);
            }
            if (query_age_ms != nullptr) {
              (*query_age_ms)[index] =
                milliseconds_between(record.started_at, Clock::now());
            }
          }
        } catch (...) {
          {
            std::lock_guard lock(error_mutex);
            if (first_error == nullptr) first_error = std::current_exception();
          }
          failed.store(true, std::memory_order_release);
        }
      });
    }
  } catch (...) {
    failed.store(true, std::memory_order_release);
    for (auto& worker : workers) worker.join();
    throw;
  }
  for (auto& worker : workers) worker.join();
  if (first_error != nullptr) std::rethrow_exception(first_error);
  if (failed.load(std::memory_order_acquire)) {
    throw std::runtime_error("parallel self-hit query failed");
  }
  return std::accumulate(hits.begin(), hits.end(), 0.0);
}

void TwoStageSampler::capture_recalls() {
  if (options_.recall_queries == 0) return;
  std::vector<InsertRecord> selected;
  {
    std::lock_guard lock(records_mutex_);
    if (records_.size() < options_.recall_queries) return;
    const size_t begin = records_.size() - options_.recall_queries;
    selected.assign(records_.begin() + static_cast<std::ptrdiff_t>(begin),
                    records_.end());
  }

  const auto stage1_started = Clock::now();
  std::vector<double> query_age_ms;
  const double stage1_hits = run_self_hits(selected, &query_age_ms);
  const double max_stage1_age_ms = *std::max_element(
    query_age_ms.begin(), query_age_ms.end());
  const auto stage1_finished = Clock::now();
  const bool stage1_only_valid =
    max_stage1_age_ms < options_.stage2_initial_delay_ms;
  if (!stage1_only_valid) {
    throw std::runtime_error(
      "Stage1-only recall crossed the Stage2 diagnostic delay window");
  }

  const auto wait_started = Clock::now();
  vec<u64> targets;
  vec<u64> durable;
  const bool maintenance_complete = service_.wait_for_storage_maintenance_prefix(
    std::chrono::milliseconds(options_.maintenance_timeout_ms),
    &targets, &durable);
  const auto wait_finished = Clock::now();
  if (!maintenance_complete || targets.size() != durable.size() ||
      !std::equal(targets.begin(), targets.end(), durable.begin(),
                  [](u64 target, u64 observed) { return observed >= target; })) {
    throw std::runtime_error(
      "paired Stage2 recall did not reach its fixed maintenance prefix");
  }

  const auto stage2_started = Clock::now();
  const double stage2_hits = run_self_hits(selected, nullptr);
  const auto stage2_finished = Clock::now();
  nlohmann::json ids = nlohmann::json::array();
  for (const InsertRecord& record : selected) ids.push_back(record.id);
  const double stage1_recall =
    static_cast<double>(stage1_hits) / selected.size();
  const double stage2_recall =
    static_cast<double>(stage2_hits) / selected.size();
  nlohmann::json sample = {
    {"elapsed_seconds", seconds_between(phase_start_, stage1_started)},
    {"queries", selected.size()},
    {"k", options_.recall_k},
    {"ids", std::move(ids)},
    {"stage1_only_recall", stage1_recall},
    {"stage2_finalized_recall", stage2_recall},
    {"stage2_minus_stage1", stage2_recall - stage1_recall},
    {"stage1_only_valid", true},
    {"stage2_finalized_valid", true},
    {"max_stage1_query_age_upper_bound_ms", max_stage1_age_ms},
    {"stage1_recall_seconds", seconds_between(stage1_started, stage1_finished)},
    {"fixed_prefix_wait_seconds", seconds_between(wait_started, wait_finished)},
    {"stage2_recall_seconds", seconds_between(stage2_started, stage2_finished)},
    {"maintenance_targets", targets},
    {"durable_sequences", durable},
  };
  {
    std::lock_guard lock(samples_mutex_);
    recall_samples_.push_back(std::move(sample));
  }
  std::osyncstream(std::cerr)
    << "[two-stage][paired-recall] queries=" << selected.size()
    << " stage1=" << stage1_recall
    << " stage2=" << stage2_recall
    << " max_stage1_age_ms=" << max_stage1_age_ms
    << " fixed_prefix_wait_s=" << seconds_between(wait_started, wait_finished)
    << std::endl;
  checkpoint();
}

}  // namespace tools::breakdown_benchmark
