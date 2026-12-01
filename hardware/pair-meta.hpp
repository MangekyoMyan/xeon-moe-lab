// Only the private paired worker uses this per-context storage. The scheduler
// still sees entirely new groups, input writers and ggml graphs on every call.
#pragma once
#include "llama-graph.h"
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <sys/resource.h>
#include <time.h>

namespace pair_meta {
using Bytes = std::vector<uint8_t>;
using Buffers = std::array<Bytes,3>;

struct Bank {
    inline static std::atomic<uint64_t> next_id{0};
    const uint64_t id = ++next_id;
    uint64_t generation = 0, loans = 0, invalidations = 0;
    bool busy = false;
    Buffers slots;
};
struct Reserve final : llm_graph_result {
    explicit Reserve(int64_t n) : llm_graph_result(n) {}
    Bank bank;
};
struct Stamp {
    int64_t wall=0, cpu=0, minor=0, major=0;
    static Stamp sample() noexcept {
        timespec t{}; rusage r{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);
        getrusage(RUSAGE_THREAD,&r);
        return {std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                int64_t(t.tv_sec)*1000000000+t.tv_nsec,r.ru_minflt,r.ru_majflt};
    }
};
enum Phase { acquire0, acquire1, acquire2, sync_in, reset_in, output_read, sync_out, reset_out, destroy_return, phase_end };
struct Lease {
    Bank & bank;
    bool retain;
    const std::filesystem::path & log;
    bool detail;
    int first;
    int64_t limit;
    bool complete = false;
    Buffers staging;
    std::array<size_t,3> old_capacity{}, size{}, capacity{};
    std::array<Stamp,phase_end> start{}, end{};
    Lease(Bank & b,bool reuse,int64_t n,int pos,const std::filesystem::path & file,bool timers) :
        bank(b),retain(reuse),log(file),detail(timers),first(pos),limit(n) {
        if (bank.busy) throw std::logic_error("nested graph metadata loan");
        if (retain) {
            bank.busy = true;
            ++bank.loans;
            staging.swap(bank.slots);
            for (int i=0;i<3;++i) old_capacity[i]=staging[i].capacity();
        }
    }
    Lease(const Lease &) = delete;
    Lease & operator=(const Lease &) = delete;
    void begin(Phase p) noexcept { if(detail) start[p]=Stamp::sample(); }
    void finish(Phase p) noexcept { if(detail) end[p]=Stamp::sample(); }
    Bytes take(int i) noexcept {
        begin(static_cast<Phase>(i));
        return std::move(staging[i]);
    }
    void ready(int i,const Bytes & v) noexcept {
        finish(static_cast<Phase>(i));
        size[i]=v.size();capacity[i]=v.capacity();
    }
    int allocations() const noexcept {
        int total=0;
        for (int i=0;i<3;++i) total+=capacity[i]>old_capacity[i];
        return total;
    }
    void receipt(std::ostream & o,size_t tensors) const {
        o<<" meta "<<retain<<' '<<bank.id<<' '<<bank.generation+(retain && allocations()!=0)
         <<' '<<bank.loans<<' '<<bank.invalidations<<' '<<allocations()<<' '<<limit<<' '<<tensors;
        for(int i=0;i<3;++i) o<<' '<<old_capacity[i]<<' '<<size[i]<<' '<<capacity[i];
    }
    ~Lease() noexcept {
        if (retain) {
            if (complete) {
                if (allocations()) ++bank.generation;
                bank.slots.swap(staging);
            } else {
                Buffers empty;
                empty.swap(staging);
                ++bank.invalidations;
                ++bank.generation;
            }
            bank.busy=false;
        }
        if (!detail) return;
        finish(destroy_return);
        auto file=std::fopen(log.c_str(),"a");
        if (!file) return;
        std::fprintf(file,"lease %d %d %d %llu %llu %llu %llu %d\n",first,int(retain),int(complete),
                     (unsigned long long)bank.id,(unsigned long long)bank.generation,(unsigned long long)bank.loans,
                     (unsigned long long)bank.invalidations,allocations());
        static const char *names[]={"group0","group1","combined","sync_in","reset_in","output","sync_out","reset_out","destroy_return"};
        for(int i=0;i<phase_end;++i) if(start[i].wall && end[i].wall>=start[i].wall) {
            const auto &a=start[i];const auto &b=end[i];
            std::fprintf(file,"section %d %s %lld %lld %lld %lld %lld\n",int(retain),names[i],(long long)a.wall,
                (long long)b.wall,(long long)(b.cpu-a.cpu),(long long)(b.minor-a.minor),(long long)(b.major-a.major));
        }
        std::fclose(file);
    }
};
class Result final : public llm_graph_result {
    Lease & lease;
    int index;
public:
    Result(int64_t nodes,Lease & l,int i) : llm_graph_result(nodes,l.take(i)),lease(l),index(i) {
        lease.ready(i,buf_compute_meta);
    }
    ~Result() override {
        // Stage the backing privately until all base objects (including writers,
        // params and ggml contexts) and both Groups have been fully destroyed.
        if (lease.retain) buf_compute_meta.swap(lease.staging[index]);
    }
};
}
