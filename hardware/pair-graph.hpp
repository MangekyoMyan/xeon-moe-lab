#include "pair-meta.hpp"
#include "pair-failure.hpp"
// Private x9ram study. The two original model graphs keep separate, immutable inputs.
// Only the three routed layer-7 weights share a scheduler copy across the groups.
#include "ggml-cpp.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <vector>

namespace { namespace pair7 {
using tensor = ggml_tensor;
using graph = ggml_cgraph;
namespace fs = std::filesystem;

void require(bool ok, const std::string & reason) {
    if (!ok) throw std::runtime_error("pair7: " + reason);
}
struct Control {
    fs::path dir;
    std::string mode = "A";
    int first = -1;
    bool diagnostic = false;
    bool retain = false, measure_meta = false;
    fs::path meta_log;
};
Control control() {
    Control c;
    const char * dir = std::getenv("X9_PAIR_LAB");
    if (!dir) return c;
    c.dir = dir;
    std::ifstream in(c.dir / "control");
    int diag = 0;
    if (!(in >> c.mode >> c.first >> diag)) return Control{};
    require(c.mode == "A" || c.mode == "S" || c.mode == "U", "unknown mode");
    c.diagnostic = diag != 0;
    int keep=0, measure=0;
    if (in >> keep >> measure) {
        require((keep==0 || keep==1) && (measure==0 || measure==1), "invalid metadata policy");
        c.retain=c.mode=="U" && keep;
        c.measure_meta=measure;
        if (measure) c.meta_log=c.dir/"meta-sections.log";
    }
    return c;
}
int64_t ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
void record(const fs::path & dir, const std::string & s) {
    std::ofstream out(dir/"native.log",std::ios::app);
    out << s << '\n';
    require(bool(out), "writing private receipt");
}
void binary(const fs::path & p, const void * data, size_t count) {
    std::ofstream f(p, std::ios::binary); f.write(static_cast<const char *>(data),count);
    f.close(); require(bool(f), "writing diagnostic row");
}
int index_of(graph * g, const char * name) {
    int found = -1;
    for (int i=0;i<ggml_graph_n_nodes(g);++i) if (std::string(ggml_graph_node(g,i)->name)==name) {
        require(found < 0, std::string("duplicate node ") + name);
        found = i;
    }
    require(found >= 0, std::string("missing node ") + name);
    return found;
}
const tensor * root(const tensor * t) {
    while (t && t->view_src) t=t->view_src;
    return t;
}
struct Span { uintptr_t start, end; std::string label; };
struct Access { std::vector<Span> reads, writes; };
// Compare actual address intervals. Mark full persistent roots conservatively, including views.
void add(std::vector<Span> & spans,const tensor * t) {
    t=root(t);
    if (!t || !t->data || !t->buffer || ggml_backend_buffer_get_usage(t->buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return;
    const auto base=reinterpret_cast<uintptr_t>(t->data);
    for (const auto & s:spans) if(s.start==base && s.end==base+ggml_nbytes(t)) return;
    spans.push_back({base,base+ggml_nbytes(t),t->name});
}
bool view_only(ggml_op op) {
    return op==GGML_OP_VIEW || op==GGML_OP_RESHAPE || op==GGML_OP_PERMUTE || op==GGML_OP_TRANSPOSE || op==GGML_OP_NONE;
}
Access access(graph * g,int begin,int end) {
    Access a;
    for(int i=begin;i<end;i++) {
        const auto * n=ggml_graph_node(g,i);
        // Creating a GGML view has no data operation. Account for the underlying
        // physical bytes at every actual consumer, including reads through nested views.
        if(view_only(n->op)) continue;
        for (auto * s:n->src) if(s) add(a.reads,s);
        add(a.writes,n);
    }
    return a;
}
void no_overlap(const std::vector<Span> & a,const std::vector<Span> & b) {
    for(const auto & x:a) for(const auto & y:b)
        require(x.start>=y.end || y.start>=x.end, "persistent dependency crosses cut: "+x.label+" / "+y.label);
}
bool layer_weight(const tensor * t) {
    return t && (std::string(t->name)=="blk.7.ffn_gate_exps.weight" ||
                 std::string(t->name)=="blk.7.ffn_up_exps.weight" ||
                 std::string(t->name)=="blk.7.ffn_down_exps.weight");
}
struct Group {
    pair_meta::Result result;
    std::vector<ggml_backend_buffer_ptr> inputs;
    std::array<int,6> cut{};
    std::array<tensor *,3> projection{};
    tensor * ids=nullptr;
    tensor * joined=nullptr;
    int outputs=0;
    size_t input_bytes=0;
    Group(int max_nodes, pair_meta::Lease & lease, int index): result(max_nodes,lease,index) {}
    void prepare(ggml_backend_t cpu,const llama_ubatch & u,bool diagnostic) {
        // Use the real input writers WHILE their host SWA cells and compressor cursor still describe this group.
        // Keep inactive/unreachable inputs unallocated, as in the ordinary allocator.
        graph * g=result.get_gf();
        std::set<tensor *> used;
        for (int i=0;i<ggml_graph_n_nodes(g);++i) {
            auto * n=ggml_graph_node(g,i);
            for(auto * s:n->src) if(s && (s->flags & GGML_TENSOR_FLAG_INPUT)) used.insert(s);
        }
        // A zero-length out_ids is populated by a host writer even with zero logits.
        for (auto * t=ggml_get_first_tensor(result.get_ctx());t;t=ggml_get_next_tensor(result.get_ctx(),t)) {
            if (!(t->flags & GGML_TENSOR_FLAG_INPUT) || t->buffer) continue;
            if (!used.count(t) && ggml_nelements(t)!=0) continue;
            require(t->op==GGML_OP_NONE && !t->view_src,"input layout");
            const size_t bytes=std::max<size_t>(ggml_nbytes(t),64);
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_buffer(cpu,bytes+ggml_backend_get_alignment(cpu)));
            require(bool(buf),"host plan allocation");
            require(ggml_backend_tensor_alloc(buf.get(),t,ggml_backend_buffer_get_base(buf.get()))==GGML_STATUS_SUCCESS,"host plan binding");
            input_bytes+=ggml_nbytes(t); inputs.push_back(std::move(buf));
        }
        result.set_inputs(&u);
        cut={0,index_of(g,"ffn_moe_gate-7"),index_of(g,"ffn_moe_up-7"),
                 index_of(g,"ffn_moe_down-7"),index_of(g,"ffn_out-7")+1,ggml_graph_n_nodes(g)};
        for(size_t k=1;k<cut.size();++k) require(cut[k-1]<cut[k],"unexpected layer 7 graph order");
        for(int p=0;p<3;p++) {
            projection[p]=ggml_graph_node(g,cut[p+1]);
            require(projection[p]->op==GGML_OP_MUL_MAT_ID && layer_weight(projection[p]->src[0]),"unexpected expert path");
        }
        ids=projection[0]->src[2]; joined=ggml_graph_node(g,cut[4]-1);
        require(ids==projection[1]->src[2] && ids==projection[2]->src[2] && ids->ne[0]==6 && ids->ne[1]==128,"routed shape");
        if(diagnostic) {ggml_set_output(ids); if(ids->view_src)ggml_set_output(ids->view_src); ggml_set_output(joined);}
    }
};
struct Trial {
    const Control & c;
    std::array<Group *,2> groups;
    std::array<std::vector<int32_t>,2> ordered;
    std::array<size_t,3> copied{}, calls{};
    std::array<uintptr_t,3> stages{};
    std::array<int,3> invoked{};
    int64_t first_upload=0;
    explicit Trial(const Control & c,Group & a,Group & b):c(c),groups{&a,&b} {}
    void build(llm_graph_result & combined) {
        // New host-side descriptors (same read-only backing) prevent a copy of each OTHER
        // host expert bank from being kept on GPU between its two distant uses.
        std::map<tensor *,tensor *> aliases;
        auto * g1=groups[1]->result.get_gf();
        for (int i=0;i<ggml_graph_n_nodes(g1);++i) {
            auto * n=ggml_graph_node(g1,i);
            if (n->op!=GGML_OP_MUL_MAT_ID) continue;
            auto * w=n->src[0];
            if (layer_weight(w) || !w->buffer || !ggml_backend_buffer_is_host(w->buffer)) continue;
            require(w->op==GGML_OP_NONE && !w->view_src && ggml_backend_buffer_get_usage(w->buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS,"unexpected host expert representation");
            auto & alias=aliases[w];
            if(!alias) {alias=ggml_dup_tensor(combined.get_ctx(),w); *alias=*w;}
            n->src[0]=alias;
        }
        std::array<std::array<Access,5>,2> access_by_phase;
        for(int group=0;group<2;group++) {
            auto & v=*groups[group];
            for(int p=0;p<5;p++) access_by_phase[group][p]=access(v.result.get_gf(),v.cut[p],v.cut[p+1]);
        }
        if(c.diagnostic) {
            std::ofstream receipt(c.dir/"graph-proof.tsv");
            for(int g=0;g<2;g++) {
                auto & v=*groups[g]; auto * graph=v.result.get_gf();
                std::map<const tensor *,int> produced;
                for(int i=0;i<ggml_graph_n_nodes(graph);i++) produced.emplace(ggml_graph_node(graph,i),i);
                for(int p=0;p<5;p++) {
                    receipt<<"phase "<<g<<" "<<p<<" "<<v.cut[p]<<" "<<v.cut[p+1]<<"\n";
                    for(int i=v.cut[p];i<v.cut[p+1];i++) {
                        auto * n=ggml_graph_node(graph,i);
                        for(auto * src:n->src) {
                            auto * storage=root(src);
                            if(storage && std::string(storage->name)=="dsv4_csa_state_kv_l8")
                                receipt<<"l8_use "<<g<<" "<<p<<" "<<i<<" "<<ggml_op_name(n->op)<<" "<<n->name<<" "<<(view_only(n->op)?"metadata":"data")<<"\n";
                        }
                    }
                    for(auto & r:access_by_phase[g][p].writes) receipt<<"write "<<g<<" "<<p<<" "<<r.label<<" "<<r.end-r.start<<"\n";
                }
                for(int p=1;p<=4;p++) {
                    std::set<const tensor *> seen;
                    for(int i=v.cut[p];i<ggml_graph_n_nodes(graph);i++) {
                        for(auto * src:ggml_graph_node(graph,i)->src) {
                            auto * t=root(src);
                            if(!t || t->buffer || !produced.count(t) || produced.at(t)>=v.cut[p] || !seen.insert(t).second)continue;
                            receipt<<"live "<<g<<" "<<p<<" "<<t->name<<" "<<ggml_nbytes(t)<<"\n";
                        }
                    }
                }
                for(auto * t=ggml_get_first_tensor(v.result.get_ctx());t;t=ggml_get_next_tensor(v.result.get_ctx(),t)) {
                    if(!(t->flags & GGML_TENSOR_FLAG_INPUT) || !t->buffer) continue;
                    receipt<<"input "<<g<<" "<<t->name<<" "<<ggml_type_name(t->type)<<" "<<ggml_nbytes(t)<<" "<<t->ne[0]<<" "<<t->ne[1]<<"\n";
                    if(t->ne[0]==128 && t->type==GGML_TYPE_I64 && ggml_nelements(t)==128) {
                        auto * idx=static_cast<const int64_t *>(t->data);
                        receipt<<"positions "<<g<<" "<<t->name;for(int i=0;i<128;i++)receipt<<" "<<idx[i];receipt<<"\n";
                    }
                }
            }
        }
        for (int early=0;early<5;++early) for(int late=early+1;late<5;++late) {
            const auto & a=access_by_phase[1][early]; const auto & b=access_by_phase[0][late];
            no_overlap(a.writes,b.reads); no_overlap(a.reads,b.writes); no_overlap(a.writes,b.writes);
        }
        for(auto * t:groups[0]->projection) {
            const auto name=std::string(t->name)+".pair0";
            ggml_set_name(t,name.c_str());
        }
        std::set<tensor *> observed;
        // Expand in the original topological order of each group, including every side-effect node.
        auto * out=combined.get_gf();
        for(int p=0;p<5;++p) for(auto * v:groups) {
            auto * g=v->result.get_gf();
            for(int i=v->cut[p];i<v->cut[p+1];i++) {
                auto * n=ggml_graph_node(g,i);
                int before=ggml_graph_n_nodes(out);
                ggml_build_forward_order(out,n);
                int delta=ggml_graph_n_nodes(out)-before;
                require(delta==(observed.insert(n).second?1:0),"missing dependency or an unexpected cross-group node");
            }
        }
    }
    void read_ids(ggml_backend_t backend) {
        for(int group=0;group<2;group++) {
            auto * t=groups[group]->ids;
            require(t->type==GGML_TYPE_I32 && t->nb[0]==sizeof(int32_t) && t->nb[1]%4==0 && ggml_nbytes(t)<(1u<<20),"route storage");
            std::vector<int32_t> wide(ggml_nbytes(t)/4);
            ggml_backend_tensor_get_async(backend,t,wide.data(),0,ggml_nbytes(t));
            ggml_backend_synchronize(backend);
            for(int i=0;i<128;i++) {
                std::set<int> distinct;
                for(int k=0;k<6;k++) {
                    int id=wide[i*(t->nb[1]/4)+k];
                    require(id>=0 && id<384 && distinct.insert(id).second,"invalid real top-6");
                    ordered[group].push_back(id);
                }
            }
        }
    }
    void upload(ggml_backend_t backend,const tensor * src,tensor * dst,ggml_cgraph * split) {
        int p=std::string(src->name)=="blk.7.ffn_gate_exps.weight"?0:
              std::string(src->name)=="blk.7.ffn_up_exps.weight"?1:2;
        if(ggml_graph_n_nodes(split)>0 && c.diagnostic) {
            std::ostringstream os;os<<"split "<<p<<" "<<ggml_graph_node(split,0)->name<<" "<<ggml_graph_n_nodes(split)<<" "
                <<(ggml_graph_node(split,0)==groups[0]->projection[p])<<" "<<(groups[0]->projection[p]->src[0]==dst)<<" "<<(groups[1]->projection[p]->src[0]==dst);
            record(c.dir,os.str());
        }
        require(ggml_graph_n_nodes(split)>0 && ggml_graph_node(split,0)==groups[0]->projection[p] &&
            groups[0]->projection[p]->src[0]==dst && groups[1]->projection[p]->src[0]==dst,"unexpected split or distinct stage");
        require(invoked[p]++==0 && (!p || invoked[p-1]==1) && src->ne[2]==384,"projection order");
        if(p==0) {first_upload=ns(); read_ids(backend);}
        auto send=[&](const std::array<bool,384> & ids) {
            for(int i=0;i<384;) {
                if(!ids[i]) {++i;continue;}
                int j=i+1;while(j<384 && ids[j])++j;
                size_t off=i*src->nb[2],bytes=(j-i)*src->nb[2]+(j<384?std::min<size_t>(512,src->nb[2]):0);
                require(off+bytes<=ggml_nbytes(dst) && off+bytes<=ggml_nbytes(src),"expert weight bounds");
                ggml_backend_tensor_set_async(backend,dst,static_cast<const uint8_t *>(src->data)+off,off,bytes);
                calls[p]++;copied[p]+=bytes;i=j;
            }
        };
        stages[p]=reinterpret_cast<uintptr_t>(dst->data);
        std::array<bool,384> used{};
        for(auto & group:ordered) {
            for(int id:group) used[id]=true;
            if(c.mode=="S") {send(used);used.fill(false);}
        }
        if(c.mode=="U") send(used);
    }
};
static thread_local Trial * active=nullptr;
} }
