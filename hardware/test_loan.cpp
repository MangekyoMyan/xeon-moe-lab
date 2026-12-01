#include "pair-meta.hpp"
#include "pair-failure.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <sys/wait.h>
#include <unistd.h>

using namespace pair_meta;
static const std::filesystem::path no_log{};
void cycle(Bank &bank,bool retain,int limit,int expected) {
    Lease loan(bank,retain,limit,0,no_log,false);
    {
        Result a(limit,loan,0), b(limit,loan,1), joined(limit*2,loan,2);
        assert(loan.allocations()==expected);
        for (auto *result:{&a,&b,&joined}) {
            assert(ggml_graph_n_nodes(result->get_gf())==0 && result->inputs.empty());
            assert(result->t_logits==nullptr && result->fused_nodes.empty());
            auto *value=ggml_new_tensor_1d(result->get_ctx(),GGML_TYPE_F32,4);
            auto *square=ggml_sqr(result->get_ctx(),value);
            ggml_build_forward_expand(result->get_gf(),square);
            assert(ggml_graph_n_nodes(result->get_gf())==1 && ggml_graph_node(result->get_gf(),0)==square);
            result->t_logits=square;
        }
        if (retain) {
            assert(bank.busy && bank.slots[0].empty());
            try {Lease nested(bank,true,limit,0,no_log,false);assert(false);} catch(const std::logic_error &) {}
        }
        loan.complete=true;
    }
    if (retain) assert(bank.busy && loan.staging[1].size()>0 && bank.slots[1].empty());
}
int main() {
    Bank first,other;
    assert(first.id!=other.id);
    cycle(first,false,128,3);
    assert(!first.busy && !first.loans && first.slots[0].empty());
    cycle(first,true,128,3);
    assert(first.generation==1 && first.loans==1);
    for (auto &b:first.slots) std::fill(b.begin(),b.end(),0xa5);
    cycle(first,true,128,0);cycle(first,false,128,3);cycle(first,true,1024,3);
    assert(first.generation==2 && first.loans==3);
    cycle(other,true,128,3);
    for (bool partial:{true,false}) {
        try {
            Lease loan(first,true,1024,0,no_log,false);Result a(1024,loan,0);
            if (partial) throw std::runtime_error("after first graph");
            Result b(1024,loan,1), c(2048,loan,2);
            throw std::runtime_error("after all three");
        } catch(const std::runtime_error &){}
        assert(!first.busy && first.slots[0].capacity()==0 && first.slots[2].capacity()==0);
        cycle(first,true,1024,3);
    }
    assert(first.invalidations==2 && other.invalidations==0);cycle(other,true,128,0);
    int order=0;
    assert(pair_failure::discard([&]{assert(!first.busy);++order;},[&]{assert(order==1);++order;throw 7;})==-3 && order==2);
    pid_t child=fork();assert(child>=0);
    if (!child) {
        try {Lease lease(first,true,1024,0,no_log,false);Result a(1024,lease,0);throw 9;}
        catch(...) {pair_failure::discard([&]{assert(!first.busy);throw 4;},[]{std::_Exit(61);});}
        std::_Exit(62);
    }
    int status=0;assert(waitpid(child,&status,0)==child && WIFEXITED(status) && WEXITSTATUS(status)==EXIT_FAILURE);
    std::cout<<"fresh, cold, dirty reuse, growth, isolated owners, reentry, partial and full unwinding, clean retry, log failure, fatal cleanup: pass\n";
}
