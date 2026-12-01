"""Rebuild each libllama TU whose recorded dependencies include the private graph declaration."""
from concurrent.futures import ThreadPoolExecutor
import difflib,json,shlex,shutil,subprocess
from pathlib import Path
from lab import *
PRE=LAB/'pair-fixed-acceptance-20261202'
UP=LAB/'deepseek41-bringup-20261101'
SRC=UP/'source/src'
BUILD=UP/'build'
TREE=ROOT/'build/src'
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def symlink(src,dst):
    if not dst.exists():dst.symlink_to(src.resolve())
    assert dst.resolve()==src.resolve()
def prepare():
    shutil.copytree(SRC,TREE,dirs_exist_ok=True)
    symlink(UP/'source/include',TREE.parent/'include')
    symlink(UP/'source/ggml',TREE.parent/'ggml')
    unit=PRE/'build/physical/llama-context.cpp'
    h=(SRC/'llama-graph.h').read_text()
    decl='    llm_graph_result(int64_t max_nodes);'
    (TREE/'llama-graph.h').write_text(replace(h,decl,decl+'\n    llm_graph_result(int64_t max_nodes, std::vector<uint8_t> backing);'))
    g=(SRC/'llama-graph.cpp').read_text()
    ctor='llm_graph_result::llm_graph_result(int64_t max_nodes) : max_nodes(max_nodes) {'
    (TREE/'llama-graph.cpp').write_text(replace(g,ctor,'''llm_graph_result::llm_graph_result(int64_t max_nodes) : llm_graph_result(max_nodes, {}) {}
llm_graph_result::llm_graph_result(int64_t max_nodes, std::vector<uint8_t> backing) :
    buf_compute_meta(std::move(backing)), max_nodes(max_nodes) {'''))
    ctx=replace(unit.read_text(),'gf_res_reserve.reset(new llm_graph_result(max_nodes));','''if (model.arch==LLM_ARCH_DEEPSEEK41 && std::getenv("X9_PAIR_LAB")) {
        gf_res_reserve.reset(new pair_meta::Reserve(max_nodes));
    } else {
        gf_res_reserve.reset(new llm_graph_result(max_nodes));
    }''')
    (TREE/unit.name).write_text(ctx)
    hdr=(PRE/'pair-graph.hpp').read_text()
    hdr='#include "pair-meta.hpp"\n'+hdr
    hdr=replace(hdr,'bool diagnostic = false;','bool diagnostic = false;\n    bool retain = false, measure_meta = false;\n    fs::path meta_log;')
    hdr=replace(hdr,'c.diagnostic = diag != 0;', '''c.diagnostic = diag != 0;
    int keep=0, measure=0;
    if (in >> keep >> measure) {
        require((keep==0 || keep==1) && (measure==0 || measure==1), "invalid metadata policy");
        c.retain=c.mode=="U" && keep;
        c.measure_meta=measure;
        if (measure) c.meta_log=c.dir/"meta-sections.log";
    }''')
    hdr=replace(hdr,'llm_graph_result result;','pair_meta::Result result;')
    hdr=replace(hdr,'explicit Group(int max_nodes): result(max_nodes) {}','Group(int max_nodes, pair_meta::Lease & lease, int index): result(max_nodes,lease,index) {}')
    (ROOT/'pair-graph.hpp').write_text(hdr)
    loop=(PRE/'pair-loop.inc').read_text()
    loop=replace(loop,'pair7::Group first(limit),second(limit);','''auto * owner=dynamic_cast<pair_meta::Reserve *>(gf_res_reserve.get());
                pair7::require(owner!=nullptr,"private metadata owner");
                pair_meta::Lease lease(owner->bank,lab_control.retain,limit,lab_control.first,lab_control.meta_log,lab_control.measure_meta);
                pair7::Group first(limit,lease,0),second(limit,lease,1);''')
    loop=replace(loop,'llm_graph_result combined(limit*2);','pair_meta::Result combined(limit*2,lease,2);\n                lease.begin(pair_meta::sync_in);')
    loop=replace(loop,'ggml_backend_sched_synchronize(sched.get());\n                ggml_backend_sched_reset(sched.get());','''ggml_backend_sched_synchronize(sched.get());
                lease.finish(pair_meta::sync_in);
                lease.begin(pair_meta::reset_in);
                ggml_backend_sched_reset(sched.get());
                lease.finish(pair_meta::reset_in);''')
    loop=replace(loop,'~Reset(){ggml_backend_sched_synchronize(s);ggml_backend_sched_reset(s);pair7::active=nullptr;}\n                } reset{sched.get()};','''pair_meta::Lease & lease;
                    ~Reset(){
                        lease.begin(pair_meta::sync_out);
                        ggml_backend_sched_synchronize(s);
                        lease.finish(pair_meta::sync_out);
                        lease.begin(pair_meta::reset_out);
                        ggml_backend_sched_reset(s);
                        pair7::active=nullptr;
                        lease.finish(pair_meta::reset_out);
                        lease.begin(pair_meta::destroy_return);
                    }
                } reset{sched.get(),lease};''')
    loop=replace(loop,'const auto done=pair7::ns();','const auto done=pair7::ns();\n                lease.begin(pair_meta::output_read);')
    loop=replace(loop,'n_tokens_prev+=256;','lease.finish(pair_meta::output_read);\n                n_tokens_prev+=256;')
    loop=replace(loop,'pair7::record(lab_control.dir,receipt.str());','lease.receipt(receipt,model.n_tensors());\n                pair7::record(lab_control.dir,receipt.str());\n                lease.complete=true;')
    (ROOT/'pair-loop.inc').write_text(loop)
    diffs=[]
    for a,b in [(SRC/'llama-graph.cpp',TREE/'llama-graph.cpp'),(SRC/'llama-graph.h',TREE/'llama-graph.h'),(unit,TREE/unit.name),*[(PRE/n,ROOT/n) for n in ('pair-loop.inc','pair-graph.hpp')]]:
        diffs.extend(difflib.unified_diff(a.read_text().splitlines(True),b.read_text().splitlines(True),fromfile='before/'+a.name,tofile='after/'+b.name))
    (ROOT/'candidate.diff').write_text(''.join(diffs))
def main():
    prepare()
    prior=load(PRE/'build/physical/BUILD.json')
    expected='ec408f2d981989869cf32b594b000838a1ca1528deff55ef99d5c08f16fd60d9'
    assert digest(PRE/'build/physical/libllama.so.0.8.0')==expected
    lk=prior['link'][:];ix=lk.index('-o')+1
    lk[ix]=str(PHYSICAL/'relinked-parent.so');cwd=BUILD/'src'
    subprocess.run(lk,cwd=cwd,check=True)
    assert digest(lk[ix])==expected
    dep=cwd/'CMakeFiles/llama.dir'
    db={v['output']:v for v in load(BUILD/'compile_commands.json') if Path(v['directory'])==cwd}
    replacements={};jobs=[]
    for libobj in [z for z in prior['link'] if z.endswith('.o')]:
        key=libobj if not Path(libobj).is_absolute() else 'CMakeFiles/llama.dir/'+Path(libobj).name
        d=(cwd/(key+'.d')).read_text()
        if 'llama-graph.h' not in d and not key.endswith('llama-context.cpp.o'):continue
        item=db['src/'+key];file=Path(item['file'])
        if file.suffix=='.cxx':
            new=ROOT/'build/unity'/file.name;new.parent.mkdir(exist_ok=True)
            new.write_text(file.read_text().replace(str(SRC)+'/',str(TREE)+'/'))
        else:new=TREE/file.relative_to(SRC)
        cmd=shlex.split(item['command'])
        if Path(libobj).is_absolute() and new.name!='llama-context.cpp':
            provider=Path(libobj).parent
            original=provider/new.name
            recipe=load(provider/('LOADER_BUILD.json' if new.name=='llama-model.cpp' else 'BUILD.json'))
            cmd=recipe['commands'][0][:] if 'commands' in recipe else recipe['compile'][:]
            assert cmd[cmd.index('-c')+1]==str(original)
            assert digest(original)==(recipe['sources'][new.name] if 'sources' in recipe else recipe['source_private'])
            shutil.copyfile(original,new)
            new=original  # Preserve __FILE__ exactly, use the private graph declaration via -I.

        cmd[cmd.index('-c')+1]=str(new)
        obj=PHYSICAL/(Path(key).name)
        cmd[cmd.index('-o')+1]=str(obj)
        cmd=[('-I'+str(TREE) if x=='-I'+str(SRC) else x.replace(str(SRC)+'/.' ,str(TREE)+'/.')) if x.startswith('-I') else x for x in cmd]
        cmd[1:1]=['-I'+str(ROOT),'-ffile-prefix-map='+str(TREE)+'='+str(SRC),'-MMD','-MF',str(obj)+'.d']
        jobs.append({'cmd':cmd,'object':str(obj),'source':str(new),'parent_link_entry':libobj})
        replacements[libobj]=str(obj)
    assert len(jobs)>=15
    import hashlib
    def fingerprint(item):
        inventory=[digest(Path(item['source'])),digest(TREE/'llama-graph.h'),digest(ROOT/'pair-meta.hpp'),
                   digest(ROOT/'pair-graph.hpp'),digest(ROOT/'pair-loop.inc'),digest(ROOT/'pair-failure.hpp'),item['cmd']]
        return hashlib.sha256(json.dumps(inventory).encode()).hexdigest()
    def compile(item):
        args=item['cmd'];obj=Path(item['object']);depfile=Path(str(obj)+'.d')
        if obj.exists() and depfile.exists() and (Path(str(obj)+'.inputs')).is_file() and Path(str(obj)+'.inputs').read_text()==fingerprint(item):return
        log=Path(str(obj)+'.log')
        with log.open('wb') as f:r=subprocess.run(args,cwd=cwd,stdout=f,stderr=f)
        if r.returncode:raise RuntimeError(log.read_text()[-4000:])
        Path(str(obj)+'.inputs').write_text(fingerprint(item))
    with ThreadPoolExecutor(max_workers=6) as ex:list(ex.map(compile,jobs))
    for j in jobs:
        obj=Path(j['object']);deps=Path(str(obj)+'.d').read_text()
        assert {Path(x).resolve() for x in deps.split() if x.endswith('/llama-graph.h')}=={TREE/'llama-graph.h'},(obj,j['source'])
        j['sha256']=digest(obj);j['compiled_source_sha256']=digest(j['source'])
        parent=cwd/j['parent_link_entry']
        j['parent_object_sha256']=digest(parent)
        if obj.name not in ('llama-context.cpp.o','llama-graph.cpp.o'):
            assert j['sha256']==j['parent_object_sha256'],('unexpected object change',obj)
    lib=PHYSICAL/'libllama.so.0.8.0'
    lk=[replacements.get(x,x) for x in prior['link']];lk[ix]=str(PHYSICAL/'candidate-staged.so')
    subprocess.run(lk,cwd=cwd,check=True)
    Path(lk[ix]).replace(lib)
    for n in ('libllama.so.0','libllama.so'):symlink(lib,PHYSICAL/n)
    for n in ('libggml-base.so.0.28.0','libggml-base.so.0','libggml-base.so','SCHEDULER.json'):
        symlink(PRE/'build/physical'/n,PHYSICAL/n)
    for n in ('BUILD.json','libllama-server-impl.so'):symlink(PRE/'build'/n,ROOT/'build'/n)
    save(PHYSICAL/'BUILD.json',dict(base_sha256=prior['base_sha256'],previous_pair_sha256=expected,library_sha256=digest(lib),
          scheduler_sha256=BASE_FIXED,compile_units=jobs,link=lk,parent_relink_sha256=digest(PHYSICAL/'relinked-parent.so'),
          retained_source={n:digest(ROOT/n) for n in ('pair-graph.hpp','pair-loop.inc','pair-meta.hpp','pair-failure.hpp')},
          graph_layout='one nonvirtual overload only; all libllama graph-header dependents rebuilt'))
    print(len(jobs),digest(lib))
if __name__=='__main__':main()
