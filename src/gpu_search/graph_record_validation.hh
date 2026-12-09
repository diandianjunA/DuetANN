#pragma once

#include <cstdint>

#include "common/constants.hh"
#include "vamana/graph_extent_policy.hh"

namespace gpu_search::graph_record_validation {

enum class SnapshotState : std::uint8_t {
  valid,
  stale_incarnation,
  invalid,
};

enum class ReadAction : std::uint8_t {
  accept,
  discard_stale,
  retry,
  fail,
};

inline constexpr std::uint32_t kGraphRecordHeaderBytes =
  vamana::graph_extent::kHeaderBytes;
inline constexpr std::uint32_t kGraphPointerBytes =
  vamana::graph_extent::kPointerBytes;
inline constexpr std::uint32_t kGraphPublicationVersionOffset = 12;
inline constexpr std::uint32_t kGraphExtentEdgesPerClass =
  vamana::graph_extent::kQuantumEdges;
inline constexpr std::uint8_t kGraphExtentClassUnknown =
  vamana::graph_extent::kUnknownLevel;

#if defined(__CUDACC__)
#define DUETANN_GRAPH_RECORD_HD __host__ __device__ __forceinline__
#else
#define DUETANN_GRAPH_RECORD_HD inline
#endif

DUETANN_GRAPH_RECORD_HD bool graph_publication_committed(std::uint32_t version) {
  return (version & 1u) == 0;
}

DUETANN_GRAPH_RECORD_HD bool graph_publication_stable_across_read(
    const std::uint8_t* record, const std::uint8_t* post_read_version) {
  if (record == nullptr || post_read_version == nullptr) return false;
  const std::uint32_t before =
    static_cast<std::uint32_t>(record[kGraphPublicationVersionOffset]) |
    (static_cast<std::uint32_t>(record[kGraphPublicationVersionOffset + 1]) << 8) |
    (static_cast<std::uint32_t>(record[kGraphPublicationVersionOffset + 2]) << 16) |
    (static_cast<std::uint32_t>(record[kGraphPublicationVersionOffset + 3]) << 24);
  const std::uint32_t after =
    static_cast<std::uint32_t>(post_read_version[0]) |
    (static_cast<std::uint32_t>(post_read_version[1]) << 8) |
    (static_cast<std::uint32_t>(post_read_version[2]) << 16) |
    (static_cast<std::uint32_t>(post_read_version[3]) << 24);
  return before == after && graph_publication_committed(after);
}

DUETANN_GRAPH_RECORD_HD bool is_full_record_avoidance_hit(
    bool class_guided, bool partial_read, SnapshotState snapshot) {
  return class_guided && partial_read && snapshot == SnapshotState::valid;
}

DUETANN_GRAPH_RECORD_HD std::uint32_t full_record_avoidance_misses(
    std::uint32_t logical_reads, std::uint32_t hits) {
  return hits < logical_reads ? logical_reads - hits : 0;
}

DUETANN_GRAPH_RECORD_HD std::uint16_t checksum16(
    const std::uint8_t* data, std::uint32_t bytes) {
  std::uint32_t hash = 2166136261u;
  for (std::uint32_t index = 0; index < bytes; ++index) {
    if (index == 2 || index == 3) continue;
    hash ^= data[index];
    hash *= 16777619u;
  }
  hash ^= hash >> 16;
  return static_cast<std::uint16_t>(hash);
}

// Return 16777619^exponent modulo 2^32. Unsigned overflow is the arithmetic
// required by FNV-1a, so exponentiation by squaring can append a long run of
// zero bytes without reading or materializing them.
DUETANN_GRAPH_RECORD_HD std::uint32_t fnv1a_prime_power(
    std::uint32_t exponent) {
  std::uint32_t result = 1u;
  std::uint32_t base = 16777619u;
  while (exponent != 0) {
    if ((exponent & 1u) != 0) result *= base;
    exponent >>= 1;
    if (exponent != 0) base *= base;
  }
  return result;
}

// Compute the existing full-record checksum from an actually consumed prefix
// and a logical all-zero suffix. This is byte-for-byte equivalent to
// checksum16() over a canonical zero-padded record, but touches only
// prefix_bytes and advances the zero suffix in O(log suffix_bytes). A caller
// may therefore exclude class-rounding padding that was transferred but is
// outside the count declared by the validated header.
//
// Bytes 2 and 3 store the checksum and are excluded by the on-disk checksum
// format. The generic skipped_suffix calculation also keeps the helper exact
// for prefixes shorter than the graph header, although class-guided callers
// always transfer at least the complete 16-byte header.
DUETANN_GRAPH_RECORD_HD std::uint16_t checksum16_zero_extended_prefix(
    const std::uint8_t* data,
    std::uint32_t prefix_bytes,
    std::uint32_t total_bytes) {
  if (data == nullptr || prefix_bytes > total_bytes) return 0;
  std::uint32_t hash = 2166136261u;
  for (std::uint32_t index = 0; index < prefix_bytes; ++index) {
    if (index == 2 || index == 3) continue;
    hash ^= data[index];
    hash *= 16777619u;
  }
  std::uint32_t zero_steps = total_bytes - prefix_bytes;
  if (prefix_bytes <= 2 && total_bytes > 2) --zero_steps;
  if (prefix_bytes <= 3 && total_bytes > 3) --zero_steps;
  hash *= fnv1a_prime_power(zero_steps);
  hash ^= hash >> 16;
  return static_cast<std::uint16_t>(hash);
}

DUETANN_GRAPH_RECORD_HD std::uint32_t load_u32(
    const std::uint8_t* data) {
  return static_cast<std::uint32_t>(data[0]) |
    (static_cast<std::uint32_t>(data[1]) << 8) |
    (static_cast<std::uint32_t>(data[2]) << 16) |
    (static_cast<std::uint32_t>(data[3]) << 24);
}

// Inspect only the fixed header. In particular, this helper is safe before a
// class-guided reader has fetched the complete counted neighbor prefix. The
// returned byte count is exact (not class-rounded) and must fit inside the
// transferred prefix before a reconstructed record may be accepted.
DUETANN_GRAPH_RECORD_HD bool required_class_guided_bytes(
    const std::uint8_t* record,
    std::uint32_t available_bytes,
    std::uint32_t graph_degree,
    std::uint32_t graph_entry_capacity,
    std::uint32_t& required_bytes) {
  required_bytes = 0;
  if (record == nullptr || available_bytes < kGraphRecordHeaderBytes ||
      graph_entry_capacity < graph_degree) {
    return false;
  }
  const std::uint32_t stable_count = record[0];
  const std::uint32_t provisional_count = (record[1] >> 4) & 0xfu;
  const std::uint32_t provisional_capacity =
    graph_entry_capacity - graph_degree;
  if ((record[1] & 0x0eu) != 0 ||
      stable_count > graph_degree ||
      provisional_count > provisional_capacity ||
      stable_count + provisional_count > graph_entry_capacity ||
      !graph_publication_committed(
        load_u32(record + kGraphPublicationVersionOffset))) {
    return false;
  }
  required_bytes = kGraphRecordHeaderBytes +
    (stable_count + provisional_count) * kGraphPointerBytes;
  return true;
}

DUETANN_GRAPH_RECORD_HD std::uint32_t graph_extent_bytes_for_class(
    std::uint8_t extent_class,
    std::uint32_t record_bytes,
    std::uint32_t graph_entry_capacity) {
  return vamana::graph_extent::bytes_for_level(
    extent_class, record_bytes, graph_entry_capacity);
}

DUETANN_GRAPH_RECORD_HD std::uint8_t graph_extent_class_for_required_bytes(
    std::uint32_t required_bytes,
    std::uint32_t graph_entry_capacity) {
  return vamana::graph_extent::level_for_required_bytes(
    required_bytes, graph_entry_capacity);
}

// Four extent levels share one aligned word so adaptation can use one CAS
// while preserving the other three nodes.
DUETANN_GRAPH_RECORD_HD std::uint8_t packed_graph_extent_class(
    std::uint32_t word, std::uint32_t byte_index) {
  if (byte_index >= sizeof(std::uint32_t)) {
    return kGraphExtentClassUnknown;
  }
  return static_cast<std::uint8_t>(
    word >> (byte_index * 8u));
}

DUETANN_GRAPH_RECORD_HD vamana::graph_extent::AdaptationResult
adapted_graph_extent_word(
    std::uint32_t observed_word, std::uint32_t byte_index,
    std::uint8_t observed_graph_class, std::uint32_t& adapted_word) {
  adapted_word = observed_word;
  if (byte_index >= sizeof(std::uint32_t)) return {};
  const std::uint32_t shift = byte_index * 8u;
  const std::uint32_t mask = 0xffu << shift;
  const std::uint8_t cached_class =
    static_cast<std::uint8_t>((observed_word & mask) >> shift);
  const auto transition = vamana::graph_extent::adapt_level(
    cached_class, observed_graph_class);
  if (transition.adaptation == vamana::graph_extent::Adaptation::none) {
    return transition;
  }
  adapted_word = (observed_word & ~mask) |
    (static_cast<std::uint32_t>(transition.level) << shift);
  return transition;
}

DUETANN_GRAPH_RECORD_HD bool graph_record_is_zero_initialized_dynamic(
    const std::uint8_t* record) {
  return record[0] == 0 && record[1] == 0 && record[2] == 0 &&
    record[3] == 0 && load_u32(record + 4) == 0 &&
    load_u32(record + 8) == 0 && load_u32(record + 12) == 0;
}

// A checksum-valid dynamic graph record with another incarnation is not a
// damaged RDMA response: cleanup may have recycled the slot while an older
// read-committed query still holds its tagged handle.  Static records are never
// recycled, so an incarnation mismatch for incarnation zero remains invalid.
DUETANN_GRAPH_RECORD_HD SnapshotState classify_snapshot(
    const std::uint8_t* record,
    std::uint32_t record_bytes,
    std::uint32_t graph_degree,
    std::uint32_t graph_entry_capacity,
    std::uint32_t expected_incarnation) {
  if (record == nullptr || record_bytes < 16 ||
      graph_entry_capacity < graph_degree) {
    return SnapshotState::invalid;
  }
  if (graph_record_is_zero_initialized_dynamic(record)) {
    return expected_incarnation == 0
      ? SnapshotState::invalid : SnapshotState::stale_incarnation;
  }
  const std::uint16_t stored_checksum =
    static_cast<std::uint16_t>(record[2]) |
    static_cast<std::uint16_t>(
      static_cast<std::uint16_t>(record[3]) << 8);
  std::uint32_t required_bytes = 0;
  const bool structurally_valid =
    required_class_guided_bytes(
      record, record_bytes, graph_degree, graph_entry_capacity,
      required_bytes) &&
    required_bytes <= record_bytes &&
    stored_checksum == checksum16(record, record_bytes);
  if (!structurally_valid) return SnapshotState::invalid;

  const std::uint32_t stored_incarnation = load_u32(record + 8);
  if (stored_incarnation == expected_incarnation) {
    return SnapshotState::valid;
  }
  return expected_incarnation == 0
    ? SnapshotState::invalid : SnapshotState::stale_incarnation;
}

// Validate a one-sided short read without touching bytes that the NIC did not
// overwrite. Static graph records are canonically zero-padded at build time;
// therefore the stored full-record checksum must equal the checksum of the
// transferred prefix followed by logical zeros. A stale extent hint whose
// unseen suffix contains published data fails this test and is upgraded to
// the authoritative full-record path by the caller.
DUETANN_GRAPH_RECORD_HD SnapshotState classify_zero_extended_snapshot(
    const std::uint8_t* record,
    std::uint32_t transferred_bytes,
    std::uint32_t record_bytes,
    std::uint32_t graph_degree,
    std::uint32_t graph_entry_capacity,
    std::uint32_t expected_incarnation) {
  if (record == nullptr ||
      transferred_bytes < kGraphRecordHeaderBytes ||
      transferred_bytes >= record_bytes ||
      graph_entry_capacity < graph_degree) {
    return SnapshotState::invalid;
  }
  if (graph_record_is_zero_initialized_dynamic(record)) {
    return expected_incarnation == 0
      ? SnapshotState::invalid : SnapshotState::stale_incarnation;
  }
  const std::uint16_t stored_checksum =
    static_cast<std::uint16_t>(record[2]) |
    static_cast<std::uint16_t>(
      static_cast<std::uint16_t>(record[3]) << 8);
  std::uint32_t required_bytes = 0;
  const bool structurally_valid =
    required_class_guided_bytes(
      record, transferred_bytes, graph_degree, graph_entry_capacity,
      required_bytes) &&
    required_bytes <= transferred_bytes &&
    stored_checksum == checksum16_zero_extended_prefix(
      record, required_bytes, record_bytes);
  if (!structurally_valid) return SnapshotState::invalid;

  const std::uint32_t stored_incarnation = load_u32(record + 8);
  if (stored_incarnation == expected_incarnation) {
    return SnapshotState::valid;
  }
  return expected_incarnation == 0
    ? SnapshotState::invalid : SnapshotState::stale_incarnation;
}

DUETANN_GRAPH_RECORD_HD ReadAction decide_read_action(
    bool transport_succeeded,
    SnapshotState snapshot,
    bool attempts_remain) {
  if (!transport_succeeded) return ReadAction::fail;
  if (snapshot == SnapshotState::valid) return ReadAction::accept;
  if (snapshot == SnapshotState::stale_incarnation) {
    return ReadAction::discard_stale;
  }
  return attempts_remain ? ReadAction::retry : ReadAction::fail;
}

// Optimistic partial attempts are outside the authoritative full-record
// snapshot budget. `batch_attempt` is zero based. Class-guided reads use one
// optimistic prefix; Header->Neighbor uses two before falling back after a
// cross-read checksum conflict. Once an entry has upgraded to full, subtract
// those partial attempts so it still receives the complete full-read budget.
DUETANN_GRAPH_RECORD_HD bool snapshot_retry_available(
    std::uint32_t batch_attempt,
    std::uint32_t optimistic_partial_attempts,
    bool current_read_is_partial,
    std::uint32_t maximum_batch_attempts,
    std::uint32_t maximum_full_attempts) {
  if (batch_attempt + 1u >= maximum_batch_attempts) return false;
  if (current_read_is_partial) return maximum_full_attempts != 0;
  const std::uint32_t completed_attempts = batch_attempt + 1u;
  const std::uint32_t completed_optimistic_attempts =
    optimistic_partial_attempts < completed_attempts
      ? optimistic_partial_attempts : completed_attempts;
  const std::uint32_t full_attempts_after_current =
    completed_attempts - completed_optimistic_attempts;
  return full_attempts_after_current < maximum_full_attempts;
}

#undef DUETANN_GRAPH_RECORD_HD

}  // namespace gpu_search::graph_record_validation
