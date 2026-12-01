// Buffered diagnostic spans for one private, teacher-forced 256-token request.
#pragma once
#include <cstdint>
#include <filesystem>
namespace host_phases {
uint64_t now();
void begin();
void end(const std::filesystem::path &dir, const char *mode, int first, int rc,
         uint64_t entered, uint64_t submitted, uint64_t output_ready);
}
