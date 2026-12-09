#include "tools/breakdown_benchmark/gpu_utilization_trace.hh"

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace tools::breakdown_benchmark {
namespace {

u64 counter_delta(u64 current, u64 previous) {
  return current >= previous ? current - previous : 0;
}

u64 pdf_gpu_compute_time(const gpu_search::TelemetrySnapshot& snapshot) {
  const u64 excluded = snapshot.gpu_graph_validation_ns +
    snapshot.gpu_neighbor_decode_ns + snapshot.gpu_visited_ns +
    snapshot.gpu_beam_selection_ns + snapshot.gpu_rdma_wait_ns +
    snapshot.gpu_beam_merge_ns;
  return snapshot.gpu_active_ns > excluded ? snapshot.gpu_active_ns - excluded : 0;
}

int utilization_interval_from_env() {
  const char* value = std::getenv("DUETANN_GPU_UTILIZATION_INTERVAL_MS");
  if (value == nullptr || *value == '\0') return 100;
  size_t consumed = 0;
  const std::string text(value);
  const long interval = std::stol(text, &consumed);
  if (consumed != text.size() || interval < 10 || interval > 60000) {
    throw std::invalid_argument(
      "DUETANN_GPU_UTILIZATION_INTERVAL_MS must be an integer in [10, 60000]");
  }
  return static_cast<int>(interval);
}

}  // namespace

GpuUtilizationSample make_gpu_utilization_sample(
  const gpu_search::TelemetrySnapshot& current,
  const gpu_search::TelemetrySnapshot& previous,
  std::chrono::steady_clock::time_point sampled_at,
  std::chrono::steady_clock::time_point previous_sampled_at,
  std::chrono::steady_clock::time_point phase_start) {
  GpuUtilizationSample sample;
  sample.elapsed_seconds = std::chrono::duration<double>(
    sampled_at - phase_start).count();
  sample.interval_seconds = std::chrono::duration<double>(
    sampled_at - previous_sampled_at).count();
  sample.query_blocks = current.gpu_query_blocks;
  sample.queries_completed = current.queries_completed;
  sample.interval_queries = counter_delta(
    current.queries_completed, previous.queries_completed);
  sample.gpu_residence_ns = current.gpu_active_ns;
  sample.interval_gpu_residence_ns = counter_delta(
    current.gpu_active_ns, previous.gpu_active_ns);
  sample.gpu_rdma_wait_ns = current.gpu_rdma_wait_ns;
  sample.interval_gpu_rdma_wait_ns = counter_delta(
    current.gpu_rdma_wait_ns, previous.gpu_rdma_wait_ns);
  sample.distance_compute_ns = current.gpu_pq_score_ns;
  sample.interval_distance_compute_ns = counter_delta(
    current.gpu_pq_score_ns, previous.gpu_pq_score_ns);
  sample.pdf_gpu_compute_ns = pdf_gpu_compute_time(current);
  sample.interval_pdf_gpu_compute_ns = counter_delta(
    pdf_gpu_compute_time(current), pdf_gpu_compute_time(previous));
  const double capacity_ns = sample.interval_seconds * 1e9 *
    static_cast<double>(sample.query_blocks);
  if (capacity_ns > 0.0) {
    sample.query_cta_utilization =
      static_cast<double>(sample.interval_gpu_residence_ns) / capacity_ns;
    const u64 effective_ns = sample.interval_gpu_residence_ns >
        sample.interval_gpu_rdma_wait_ns
      ? sample.interval_gpu_residence_ns - sample.interval_gpu_rdma_wait_ns
      : 0;
    sample.effective_gpu_utilization = static_cast<double>(effective_ns) / capacity_ns;
    sample.distance_compute_utilization =
      static_cast<double>(sample.interval_distance_compute_ns) / capacity_ns;
    sample.pdf_gpu_compute_utilization =
      static_cast<double>(sample.interval_pdf_gpu_compute_ns) / capacity_ns;
  }
  if (sample.interval_gpu_residence_ns != 0) {
    sample.rdma_wait_ratio = std::min(
      1.0, static_cast<double>(sample.interval_gpu_rdma_wait_ns) /
        static_cast<double>(sample.interval_gpu_residence_ns));
  }
  return sample;
}

GpuUtilizationTrace::GpuUtilizationTrace(
  ComputeService& service, const std::string& output_path,
  std::chrono::steady_clock::time_point phase_start,
  std::chrono::steady_clock::time_point deadline,
  std::chrono::milliseconds interval)
    : service_(service),
      output_(output_path, std::ios::out | std::ios::trunc),
      phase_start_(phase_start),
      deadline_(deadline),
      interval_(interval) {
  if (!output_) {
    throw std::runtime_error("cannot open GPU utilization trace: " + output_path);
  }
  if (deadline <= phase_start || interval.count() <= 0) {
    throw std::invalid_argument("invalid GPU utilization trace time window");
  }
  if (service_.gpu_search_telemetry().gpu_query_blocks == 0) {
    throw std::runtime_error(
      "GPU utilization trace requires persistent query CTA telemetry");
  }
  output_ << "elapsed_seconds,interval_seconds,query_blocks,queries_completed,"
             "interval_queries,gpu_residence_ns,interval_gpu_residence_ns,"
             "gpu_rdma_wait_ns,interval_gpu_rdma_wait_ns,distance_compute_ns,"
             "interval_distance_compute_ns,pdf_gpu_compute_ns,"
             "interval_pdf_gpu_compute_ns,query_cta_utilization,rdma_wait_ratio,"
             "effective_gpu_utilization,distance_compute_utilization,"
             "pdf_gpu_compute_utilization\n";
  output_ << std::setprecision(12);
  thread_ = std::thread([this]() { run(); });
  std::cerr << "[breakdown] GPU utilization trace=" << output_path
            << " interval_ms=" << interval_.count() << std::endl;
}

GpuUtilizationTrace::~GpuUtilizationTrace() {
  if (finished_) return;
  finished_ = true;
  if (thread_.joinable()) thread_.join();
}

void GpuUtilizationTrace::finish() {
  if (finished_) return;
  finished_ = true;
  if (thread_.joinable()) thread_.join();
  if (error_ != nullptr) std::rethrow_exception(error_);
  if (!output_.good()) {
    throw std::runtime_error("failed to write GPU utilization trace");
  }
}

void GpuUtilizationTrace::write_sample(const GpuUtilizationSample& sample) {
  output_ << sample.elapsed_seconds << ','
          << sample.interval_seconds << ','
          << sample.query_blocks << ','
          << sample.queries_completed << ','
          << sample.interval_queries << ','
          << sample.gpu_residence_ns << ','
          << sample.interval_gpu_residence_ns << ','
          << sample.gpu_rdma_wait_ns << ','
          << sample.interval_gpu_rdma_wait_ns << ','
          << sample.distance_compute_ns << ','
          << sample.interval_distance_compute_ns << ','
          << sample.pdf_gpu_compute_ns << ','
          << sample.interval_pdf_gpu_compute_ns << ','
          << sample.query_cta_utilization << ','
          << sample.rdma_wait_ratio << ','
          << sample.effective_gpu_utilization << ','
          << sample.distance_compute_utilization << ','
          << sample.pdf_gpu_compute_utilization << '\n';
  output_.flush();
  if (!output_) throw std::runtime_error("failed to write GPU utilization sample");
}

void GpuUtilizationTrace::run() {
  try {
    auto previous = service_.gpu_search_telemetry();
    auto previous_sampled_at = phase_start_;
    write_sample(make_gpu_utilization_sample(
      previous, previous, phase_start_, previous_sampled_at, phase_start_));
    for (auto next = phase_start_ + interval_;; next += interval_) {
      const auto scheduled_at = std::min(next, deadline_);
      std::this_thread::sleep_until(scheduled_at);
      const auto current = service_.gpu_search_telemetry();
      const auto sampled_at = std::min(
        std::chrono::steady_clock::now(), deadline_);
      write_sample(make_gpu_utilization_sample(
        current, previous, sampled_at, previous_sampled_at, phase_start_));
      previous = current;
      previous_sampled_at = sampled_at;
      if (scheduled_at == deadline_) break;
    }
  } catch (...) {
    std::lock_guard<std::mutex> lock(mutex_);
    error_ = std::current_exception();
  }
}

std::unique_ptr<GpuUtilizationTrace> make_gpu_utilization_trace_from_env(
  ComputeService& service,
  std::chrono::steady_clock::time_point phase_start,
  std::chrono::steady_clock::time_point deadline) {
  const char* output_path = std::getenv("DUETANN_GPU_UTILIZATION_TRACE");
  if (output_path == nullptr || *output_path == '\0') return nullptr;
  return std::make_unique<GpuUtilizationTrace>(
    service, output_path, phase_start, deadline,
    std::chrono::milliseconds(utilization_interval_from_env()));
}

}  // namespace tools::breakdown_benchmark
