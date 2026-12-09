#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "common/vector_dtype.hh"
#include "nlohmann/json.hh"
#include "tools/breakdown_benchmark/dataset.hh"

class ComputeService;

namespace tools::breakdown_benchmark {

struct TwoStageSamplerOptions {
  size_t recall_interval_seconds{30};
  size_t recall_queries{100};
  u32 recall_k{10};
  u32 stage2_initial_delay_ms{0};
  size_t maintenance_timeout_ms{0};
  std::filesystem::path checkpoint_path;
  std::filesystem::path groundtruth_file;
  u32 groundtruth_insert_start_id{0};
};

class TwoStageSampler {
public:
  TwoStageSampler(
    ComputeService& service,
    const std::atomic<size_t>& stage1_completed,
    VectorDType dtype,
    u32 dim,
    std::function<const byte_t*(u32)> vector_for_id,
    TwoStageSamplerOptions options,
    std::chrono::steady_clock::time_point phase_start,
    std::chrono::steady_clock::time_point deadline,
    std::function<void(std::exception_ptr)> record_error);
  ~TwoStageSampler();

  TwoStageSampler(const TwoStageSampler&) = delete;
  TwoStageSampler& operator=(const TwoStageSampler&) = delete;

  void start();
  void record_insert(
    u32 id,
    std::chrono::steady_clock::time_point started_at,
    std::chrono::steady_clock::time_point acknowledged_at);
  void finish();
  nlohmann::json to_json() const;

private:
  struct InsertRecord {
    u32 id{};
    std::chrono::steady_clock::time_point started_at;
    std::chrono::steady_clock::time_point acknowledged_at;
  };

  void run_rates();
  void run_recalls();
  void capture_rates();
  void capture_recalls();
  double run_self_hits(
    const std::vector<InsertRecord>& selected,
    std::vector<double>* query_age_ms);
  void request_stop();
  void fail_current_exception();
  void checkpoint() const;
  nlohmann::json unlocked_json() const;

  ComputeService& service_;
  const std::atomic<size_t>& stage1_completed_;
  VectorDType dtype_;
  u32 dim_;
  std::function<const byte_t*(u32)> vector_for_id_;
  TwoStageSamplerOptions options_;
  GroundTruth groundtruth_;
  std::chrono::steady_clock::time_point phase_start_;
  std::chrono::steady_clock::time_point deadline_;
  std::function<void(std::exception_ptr)> record_error_;

  std::atomic<bool> stop_{false};
  std::mutex stop_mutex_;
  std::condition_variable stop_cv_;
  std::thread rate_thread_;
  std::thread recall_thread_;

  std::mutex records_mutex_;
  std::deque<InsertRecord> records_;

  mutable std::mutex samples_mutex_;
  nlohmann::json rate_samples_ = nlohmann::json::array();
  nlohmann::json recall_samples_ = nlohmann::json::array();
  bool previous_rate_valid_{};
  std::chrono::steady_clock::time_point previous_rate_at_;
  u64 previous_stage1_{};
  u64 previous_stage2_enqueued_{};
  u64 previous_stage2_completed_{};
  std::exception_ptr first_error_;
  mutable std::mutex checkpoint_mutex_;
};

}  // namespace tools::breakdown_benchmark
