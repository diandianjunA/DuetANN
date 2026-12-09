#include "common/configuration.hh"
#include "memory_node/memory_node.hh"

#include <csignal>
#include <cstdlib>

extern MemoryNode* duetann_active_memory_node;

extern "C" void handle_memory_node_term(int) {
  if (duetann_active_memory_node != nullptr) {
    duetann_active_memory_node->request_shutdown();
  }
}

extern "C" void handle_memory_node_stage2_resume(int) {
  if (duetann_active_memory_node != nullptr) {
    duetann_active_memory_node->resume_storage_owner_stage2();
  }
}

int main(int argc, char** argv) {
  std::signal(SIGTERM, handle_memory_node_term);
  std::signal(SIGUSR2, handle_memory_node_stage2_resume);
  std::signal(SIGUSR1, MemoryNode::enable_mutation_completion_trace);
  configuration::IndexConfiguration config{argc, argv};
  config.is_server = true;
  MemoryNode memory_node{config};
  return EXIT_SUCCESS;
}
