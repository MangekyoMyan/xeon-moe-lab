// CUDA 12.9 CUPTI activity collector for one explicitly bracketed private request.
// Records share CLOCK_MONOTONIC with the server boundary hooks and the client.
#include <cupti.h>
#include "json.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include <time.h>
#include <unistd.h>

namespace fs = std::filesystem;
using json = nlohmann::json;
namespace {
constexpr size_t buffer_bytes = 2u << 20;
constexpr size_t max_rows = 4u << 20;
constexpr uint32_t none = UINT32_MAX;
struct Row {
    uint32_t kind, id, device, context, stream, correlation, extra1, extra2;
    uint64_t start, end, value, extra64;
};
static_assert(sizeof(Row) == 64, "on-disk layout");
struct State {
    fs::path dir;
    std::mutex lock;
    std::atomic<bool> retain{false};
    std::atomic<unsigned> errors{0};
    std::vector<Row> rows;
    std::map<std::string,uint32_t> kernel_ids;
    std::vector<std::string> names;
    std::map<std::pair<uint32_t,uint64_t>,uint64_t> allocation_ids;
    std::set<std::pair<CUcontext,uint32_t>> queues{{nullptr,0}};
    std::map<unsigned,size_t> unexpected;
    size_t overflow=0, deliveries=0;
    uint32_t version=0;
};
State & state() { static State *s = new State; return *s; }
uint64_t CUPTIAPI clock_ns() {
    timespec t{}; clock_gettime(CLOCK_MONOTONIC,&t);
    return uint64_t(t.tv_sec)*1000000000ULL+t.tv_nsec;
}
void publish(const char *name, const json &j) {
    auto path=state().dir/name;
    const auto tmp=path.string()+".tmp";
    std::ofstream out(tmp,std::ios::trunc); out<<j.dump()<<'\n'; out.close();
    if(!out) throw std::runtime_error("cannot write "+tmp);
    fs::rename(tmp,path);
}
bool checked(CUptiResult result,const char *where) {
    if(result==CUPTI_SUCCESS) return true;
    const char *description=nullptr;
    cuptiGetResultString(result,&description);
    std::fprintf(stderr,"x9 CUPTI %s: %s\n",where,description?description:"unknown");
    state().errors++;
    return false;
}
void CUPTIAPI request(uint8_t **p,size_t *size,size_t *limit) {
    void *memory=nullptr;
    if(posix_memalign(&memory,64,buffer_bytes)!=0) { state().errors++; memory=nullptr; }
    *p=static_cast<uint8_t*>(memory); *size=memory?buffer_bytes:0; *limit=0;
}
void store(const CUpti_Activity *record) {
    State &s=state();
    if(s.rows.size()>=max_rows) { ++s.overflow; return; }
    Row r{}; r.kind=record->kind; r.device=r.context=r.stream=none;
    switch(record->kind) {
    case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
        const auto *v=reinterpret_cast<const CUpti_ActivityKernel9*>(record);
        std::string name=v->name?v->name:"<unnamed>";
        auto [it,added]=s.kernel_ids.try_emplace(name,uint32_t(s.names.size()));
        if(added) s.names.push_back(name);
        r.id=it->second;r.device=v->deviceId;r.context=v->contextId;r.stream=v->streamId;
        r.correlation=v->correlationId;r.start=v->start;r.end=v->end;r.extra1=v->graphId;r.extra64=v->graphNodeId;
        break;
    }
    case CUPTI_ACTIVITY_KIND_MEMORY2: {
        const auto *v=reinterpret_cast<const CUpti_ActivityMemory4*>(record);
        r.id=v->memoryOperationType;r.device=v->deviceId;r.context=v->contextId;r.stream=v->streamId;
        r.correlation=v->correlationId;r.extra1=v->memoryKind;r.extra2=v->isAsync;
        r.start=r.end=v->timestamp;r.value=v->bytes;
        if(v->address){
            auto key=std::make_pair(v->contextId,v->address);
            r.extra64=s.allocation_ids.try_emplace(key,s.allocation_ids.size()+1).first->second;
        }
        break;
    }
    case CUPTI_ACTIVITY_KIND_MEMCPY: {
        const auto *v=reinterpret_cast<const CUpti_ActivityMemcpy6*>(record);
        r.id=v->copyKind;r.device=v->deviceId;r.context=v->contextId;r.stream=v->streamId;r.correlation=v->correlationId;
        r.extra1=v->runtimeCorrelationId;r.extra2=(uint32_t(v->srcKind)<<16)|v->dstKind;
        r.start=v->start;r.end=v->end;r.value=v->bytes;r.extra64=v->graphNodeId;
        break;
    }
    case CUPTI_ACTIVITY_KIND_MEMCPY2: {
        const auto *v=reinterpret_cast<const CUpti_ActivityMemcpyPtoP4*>(record);
        r.id=v->copyKind;r.device=v->deviceId;r.context=v->contextId;r.stream=v->streamId;r.correlation=v->correlationId;
        r.extra1=v->srcDeviceId;r.extra2=v->dstDeviceId;r.start=v->start;r.end=v->end;r.value=v->bytes;r.extra64=v->graphNodeId;
        break;
    }
    case CUPTI_ACTIVITY_KIND_MEMSET: {
        const auto *v=reinterpret_cast<const CUpti_ActivityMemset4*>(record);
        r.id=v->value;r.device=v->deviceId;r.context=v->contextId;r.stream=v->streamId;
        r.correlation=v->correlationId;r.start=v->start;r.end=v->end;r.value=v->bytes;r.extra64=v->graphNodeId;
        break;
    }
    case CUPTI_ACTIVITY_KIND_DRIVER: case CUPTI_ACTIVITY_KIND_RUNTIME: case CUPTI_ACTIVITY_KIND_INTERNAL_LAUNCH_API: {
        const auto *v=reinterpret_cast<const CUpti_ActivityAPI*>(record);
        r.id=v->cbid;r.correlation=v->correlationId;r.extra1=v->processId;r.extra2=v->threadId;
        r.start=v->start;r.end=v->end;r.value=v->returnValue;
        break;
    }
    case CUPTI_ACTIVITY_KIND_CUDA_EVENT: {
        const auto *v=reinterpret_cast<const CUpti_ActivityCudaEvent2*>(record);
        r.id=v->eventId;r.device=v->deviceId;r.context=v->contextId;r.stream=v->streamId;r.correlation=v->correlationId;
        r.start=r.end=v->deviceTimestamp;r.extra64=v->cudaEventSyncId;
        break;
    }
    case CUPTI_ACTIVITY_KIND_SYNCHRONIZATION: {
        const auto *v=reinterpret_cast<const CUpti_ActivitySynchronization2*>(record);
        r.id=v->type;r.context=v->contextId;r.stream=v->streamId;r.correlation=v->correlationId;
        r.extra1=v->cudaEventId;r.start=v->start;r.end=v->end;r.value=v->returnValue;r.extra64=v->cudaEventSyncId;
        break;
    }
    default:++s.unexpected[r.kind];return;
    }
    s.rows.push_back(r);
}
void CUPTIAPI complete(CUcontext context,uint32_t stream,uint8_t *p,size_t,size_t valid) {
    State &s=state();
    try {
        std::lock_guard<std::mutex> hold(s.lock);
        s.queues.emplace(context,stream);
        if(s.retain.load()) {
            ++s.deliveries;
            CUpti_Activity *rec=nullptr;
            while(valid) {
                const auto rc=cuptiActivityGetNextRecord(p,valid,&rec);
                if(rc==CUPTI_ERROR_MAX_LIMIT_REACHED) break;
                if(!checked(rc,"activity iteration")) break;
                store(rec);
            }
        }
    } catch(...) { ++s.errors; }
    std::free(p);
}
size_t drops() {
    std::set<std::pair<CUcontext,uint32_t>> queues;
    {std::lock_guard<std::mutex> g(state().lock);queues=state().queues;}
    size_t sum=0;
    for(auto [context,stream]:queues) {
        size_t n=0;
        if(checked(cuptiActivityGetNumDroppedRecords(context,stream,&n),"dropped records")) sum+=n;
    }
    return sum;
}
void wait_for(const char *name) {
    auto &s=state();
    // The external maintenance guard also bounds the lifetime of this process.
    const auto end=std::chrono::steady_clock::now()+std::chrono::minutes(45);
    while(!fs::exists(s.dir/name)) {
        if(std::chrono::steady_clock::now()>=end) throw std::runtime_error("capture control timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}
void capture() {
    State &s=state();
    try {
        publish("loaded.json",{{"version",s.version},{"pid",getpid()},{"clock","CLOCK_MONOTONIC"}});
        wait_for("start");
        checked(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED),"flush before capture");
        const auto dropped_before=drops();
        const bool memory_only=std::getenv("X9_PAIR_MEMORY")!=nullptr;
        const std::vector<CUpti_ActivityKind> required=memory_only?std::vector<CUpti_ActivityKind>{CUPTI_ACTIVITY_KIND_MEMORY2}:std::vector<CUpti_ActivityKind>{CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_DRIVER,CUPTI_ACTIVITY_KIND_RUNTIME};
        const std::vector<CUpti_ActivityKind> optional=memory_only?std::vector<CUpti_ActivityKind>{}:std::vector<CUpti_ActivityKind>{CUPTI_ACTIVITY_KIND_MEMCPY2,CUPTI_ACTIVITY_KIND_MEMSET,CUPTI_ACTIVITY_KIND_CUDA_EVENT,CUPTI_ACTIVITY_KIND_SYNCHRONIZATION};
        std::vector<CUpti_ActivityKind> enabled;
        json unavailable=json::array();
        s.rows.reserve(memory_only ? 4096u : 131072u);
        for(auto k:required) if(checked(cuptiActivityEnable(k),"enable required kind")) enabled.push_back(k);
        for(auto k:optional) {
            const auto rc=cuptiActivityEnable(k);
            if(rc==CUPTI_SUCCESS) enabled.push_back(k);
            else unavailable.push_back({{"kind",int(k)},{"status",int(rc)}});
        }
        if(s.errors.load()) throw std::runtime_error("required CUPTI setup failed");
        s.retain.store(true);
        uint64_t armed=clock_ns();
        publish("armed.json",{{"mono_ns",armed},{"enabled",enabled},{"optional_unavailable",unavailable}});
        wait_for("stop");
        uint64_t stopped=clock_ns();
        checked(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED),"flush after completed request");
        for(auto it=enabled.rbegin();it!=enabled.rend();++it) checked(cuptiActivityDisable(*it),"disable activity");
        if(!memory_only) checked(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL),"disable kernels");
        checked(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED),"final flush");
        size_t lost=drops();s.retain.store(false);
        std::lock_guard<std::mutex> hold(s.lock);
        std::ofstream out(s.dir/"activity.bin",std::ios::binary|std::ios::trunc);
        out.write(reinterpret_cast<const char*>(s.rows.data()),s.rows.size()*sizeof(Row));out.close();
        if(!out) throw std::runtime_error("activity file write failed");
        publish("names.json",s.names);
        publish("complete.json",{{"rows",s.rows.size()},{"row_bytes",sizeof(Row)},{"errors",s.errors.load()},
            {"overflow",s.overflow},{"unexpected",s.unexpected},{"buffers",s.deliveries},{"dropped",lost},
            {"dropped_before",dropped_before},{"armed",armed},{"stop",stopped},{"enabled",enabled},
            {"optional_unavailable",unavailable},{"cupti_version",s.version},
            {"types",{{"memory",int(CUPTI_ACTIVITY_KIND_MEMORY2)},{"kernel",int(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)},{"copy",int(CUPTI_ACTIVITY_KIND_MEMCPY)},
                      {"peer",int(CUPTI_ACTIVITY_KIND_MEMCPY2)},{"memset",int(CUPTI_ACTIVITY_KIND_MEMSET)},
                      {"driver",int(CUPTI_ACTIVITY_KIND_DRIVER)},{"runtime",int(CUPTI_ACTIVITY_KIND_RUNTIME)},
                      {"internal",int(CUPTI_ACTIVITY_KIND_INTERNAL_LAUNCH_API)},{"event",int(CUPTI_ACTIVITY_KIND_CUDA_EVENT)},
                      {"sync",int(CUPTI_ACTIVITY_KIND_SYNCHRONIZATION)}}}});
    } catch(const std::exception &e) {
        std::fprintf(stderr,"x9 CUPTI capture: %s\n",e.what());
        try {publish("failed.json",{{"reason",e.what()},{"errors",s.errors.load()}});} catch(...) {}
    }
}
} // namespace
extern "C" __attribute__((visibility("default"))) int InitializeInjection() {
    static std::once_flag once;
    std::call_once(once,[]{
        State &s=state();
        const char *base=std::getenv("X9_TRACE_DIR");
        if(!base) return;
        s.dir=base;
        if(!checked(cuptiGetVersion(&s.version),"version") ||
           !checked(cuptiSetThreadIdType(CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM),"Linux TID for API correlation") ||
           !checked(cuptiActivityRegisterTimestampCallback(clock_ns),"timestamp callback") ||
           !checked(cuptiActivityRegisterCallbacks(request,complete),"buffer callbacks") ||
           (!std::getenv("X9_PAIR_MEMORY") && !checked(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL),"early kernel tracking"))) {
            publish("failed.json",{{"reason","initialize"},{"errors",s.errors.load()}});return;
        }
        std::thread(capture).detach();
    });
    return 1;
}
