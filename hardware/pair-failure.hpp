// Only the opt-in, single-slot pair worker calls this helper. Uncertain KV never
// leaves a surviving worker if clearing the model's private memory itself fails.
#pragma once
#include <cstdlib>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ios>

namespace pair_failure {

template<class Clear, class Report>
int discard(Clear clear, Report report) noexcept {
    try {
        clear();
    } catch (...) {
        std::_Exit(EXIT_FAILURE);
    }
    try {
        report();
    } catch (...) {
        // The request already failed and the tentative state has been discarded.
    }
    return -3;
}

inline void record(const std::filesystem::path & dir, const char * reason) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(dir / "native.log", std::ios::app);
    out << "rejected " << reason << '\n';
    out.close(); // include buffered write errors
}

inline void report_current_exception(const std::filesystem::path & dir) noexcept {
    auto report = [&](const char * reason) {
        std::fprintf(stderr, "pair7 rejected after discarding state: %s\n", reason);
        try {
            record(dir, reason);
        } catch (...) {
            std::fputs("pair7: rejection receipt unavailable after state discard\n", stderr);
        }
    };
    try {
        throw;
    } catch (const std::exception & error) {
        report(error.what());
    } catch (...) {
        report("unknown error");
    }
}

}
