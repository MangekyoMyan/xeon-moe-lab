"""Link the one-object change against the exact previously measured candidate."""
from lab import *
import difflib
import shutil
import subprocess

def link_to(src,dst):
    if not dst.exists():dst.symlink_to(src.resolve())
    assert dst.resolve()==src.resolve()

def build():
    out=PHYSICAL
    out.mkdir(parents=True,exist_ok=True)
    archive=OLD/'share/hardware'
    prev=OLD/'build/physical'
    fixed=OLD/'next/build/physical'
    assert digest(prev/'libllama.so.0.8.0')==OLD_LLAMA
    assert digest(fixed/'libggml-base.so.0.28.0')==BASE_FIXED
    assert digest(fixed/'ggml-backend.cpp')==digest(archive/'after-layer7/ggml-backend.cpp')
    for n in ('BUILD.json','libllama-server-impl.so'):link_to(OLD/'build'/n,ROOT/'build'/n)
    for n in ('SCHEDULER.json','libggml-base.so.0.28.0','libggml-base.so.0','libggml-base.so'):
        link_to(fixed/n,out/n)
    h=archive/'pair-graph.hpp';loop=archive/'pair-loop.inc';unit=archive/'as-compiled/llama-context.cpp'
    assert digest(h)==digest(OLD/h.name) and digest(loop)==digest(OLD/loop.name) and digest(unit)==digest(prev/unit.name)
    before=loop.read_text()
    start=before.index('            } catch(const std::exception & e) {')
    assert before.count('catch(')==1 and 'pair7::record(lab_control.dir,std::string("rejected ")+e.what());' in before[start:]
    new=before[:start]+'''            } catch (...) {
                return pair_failure::discard(
                    [&] { memory->clear(true); },
                    [&] { pair_failure::report_current_exception(lab_control.dir); });
            }
        }
'''
    (ROOT/loop.name).write_text(new)
    (ROOT/h.name).write_text('#include "pair-failure.hpp"\n'+h.read_text())
    (ROOT/'cleanup.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True),new.splitlines(True),fromfile='previous/pair-loop.inc',tofile='fixed/pair-loop.inc')))
    shutil.copyfile(unit,out/unit.name)
    rec=load(prev/'BUILD.json')
    cc=rec['compile'][:]; cc[cc.index('-I'+str(OLD))]='-I'+str(ROOT)
    obj=out/'llama-context.cpp.o'
    cc[cc.index('-c')+1]=str(out/unit.name);cc[cc.index('-o')+1]=str(obj)
    lk=rec['link'][:]
    lk[lk.index('-o')+1]=str(out/'previous-relinked.so')
    cwd=LAB/'deepseek41-bringup-20261101/build/src'
    subprocess.run(lk,cwd=cwd,check=True)
    assert digest(out/'previous-relinked.so')==OLD_LLAMA
    subprocess.run(cc,cwd=cwd,check=True)
    lib=out/'libllama.so.0.8.0'
    lk[lk.index(str(prev/'llama-context.cpp.o'))]=str(obj);lk[lk.index('-o')+1]=str(lib)
    subprocess.run(lk,cwd=cwd,check=True)
    for n in ('libllama.so','libllama.so.0'):link_to(lib,out/n)
    ds=digest(lib);assert ds!=OLD_LLAMA
    save(out/'BUILD.json',dict(base_sha256=rec['base_sha256'],previous_pair_sha256=OLD_LLAMA,
         library_sha256=ds,scheduler_sha256=BASE_FIXED,compile=cc,link=lk,
         compiled_source=digest(out/unit.name),headers={n:digest(ROOT/n) for n in ('pair-graph.hpp','pair-loop.inc','pair-failure.hpp')}))
    print(ds,BASE_FIXED)
if __name__=='__main__':build()
