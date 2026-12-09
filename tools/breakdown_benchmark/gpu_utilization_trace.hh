#pragma once

#include <chrono>
#include <exception>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "gpu_search/types.hh"
#include "service/compute_service.hh"

namespace tools::breakdown_benchmark {

struct GpuUtilizationSample {
  double elapsed_seconds{};
  double interval_seconds{};
  u64 query_blocks{};
  u64 queries_completed{};
  u64 interval_queries{};
  u64 gpu_residence_ns{};
  u64 interval_gpu_residence_ns{};
  u64 gpu_rdma_wait_ns{};
  u64 interval_gpu_rdma_wait_ns{};
  u64 distance_compute_ns{};
  u64 interval_distance_compute_ns{};
  u64 pdf_gpu_compute_ns{};
  u64 interval_pdf_gpu_compute_ns{};
  double query_cta_utilization{};
  double rdma_wait_ratio{};
  double effective_gpu_utilization{};
  double distance_compute_utilization{};
  double pdf_gpu_compute_utilization{};
};

GpuUtilizationSample make_gpu_utilization_sample(
  const gpu_search::TelemetrySnapshot& current,
  const gpu_search::TelemetrySnapshot& previous,
  std::chrono::steady_clock::time_point sampled_at,
  std::chrono::steady_clock::time_point previous_sampled_at,
  std::chrono::steady_clock::time_point phase_start);

class GpuUtilizationTrace {
public:
  GpuUtilizationTrace(
    ComputeService& service, const std::string& output_path,
    std::chrono::steady_clock::time_point phase_start,
    std::chrono::steady_clock::time_point deadline,
    std::chrono::milliseconds interval);
  ~GpuUtilizationTrace();

  void finish();

private:
  void run();
  void write_sample(const GpuUtilizationSample& sample);

  ComputeService& service_;
  std::ofstream output_;
  std::chrono::steady_clock::time_point phase_start_;
  std::chrono::steady_clock::time_point deadline_;
  std::chrono::milliseconds interval_;
  std::thread thread_;
  std::mutex mutex_;
  std::exception_ptr error_;
  bool finished_{};
};

std::unique_ptr<GpuUtilizationTrace> make_gpu_utilization_trace_from_env(
  ComputeService& service,
  std::chrono::steady_clock::time_point phase_start,
  std::chrono::steady_clock::time_point deadline);

}  // namespace tools::breakdown_benchmark
