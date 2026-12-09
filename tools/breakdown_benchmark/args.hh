#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/types.hh"

namespace tools::breakdown_benchmark {

using ConfigMap = std::unordered_map<std::string, std::string>;

struct Args {
  std::string service_config_path;
  std::string profile_name{"unspecified"};
  std::string system_variant_label{"unspecified"};
  std::string workload{"both"};
  size_t warmup_ops{100};
  size_t measure_ops{1000};
  size_t warmup_seconds{0};
  size_t measure_seconds{0};
  size_t client_threads{4};
  double read_ratio{0.5};
  std::string mixed_mode{"probability"};
  size_t write_threads{};
  double target_query_qps{};
  double target_write_qps{};
  std::string recall_query_file;
  std::string performance_query_file;
  std::string performance_query_mode{"single_pass"};
  std::string insert_file;
  std::string groundtruth_file;
  size_t recall_queries{1000};
  uint32_t recall_k{0};
  std::string recall_mode{"all"};
  uint32_t recall_base_id_limit{0};
  std::vector<std::string> storage_maintenance_logs;
  bool recall_only{false};
  bool synthetic{false};
  std::string report_json_path;
  std::string report_text_path;
  uint32_t insert_start_id{0};
  double write_insert_ratio{0.5};
  double write_upsert_ratio{0.4};
  double write_delete_ratio{0.1};
  std::string mixed_delete_mode{"base"};
  uint32_t hotspot_id_count{};
  std::string dynamic_state_file;
  size_t seed_insert_count{0};
  size_t single_reader_write_cycles_per_query{2};
  size_t maintenance_timeout_ms{0};
  bool skip_maintenance_drain{false};
  bool stage1_recall_before_drain{false};
  size_t stage1_recall_checkpoint_interval{0};
  size_t stage1_self_recall_queries{0};
  std::string stage1_groundtruth_dir;
  std::string stage1_checkpoint_json;
  std::string stage2_resume_notice_file;
  size_t two_stage_recall_interval_seconds{0};
  size_t two_stage_recall_queries{100};
  std::string two_stage_samples_json;
  std::string two_stage_groundtruth_file;
};

ConfigMap read_config(const std::string& path);
std::vector<std::string> build_service_argv(const std::string& service_config_path);
std::vector<char*> make_argv(std::vector<std::string>& args);
Args parse_args(int argc, char** argv);

}  // namespace tools::breakdown_benchmark
