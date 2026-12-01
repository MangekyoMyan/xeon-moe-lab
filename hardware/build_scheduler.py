"""Rebuild the deployed MXFP4-aware ggml scheduler with three explicit pair submission boundaries."""
from constants import *
import subprocess
import inspect
import x9ram_pilot
def build():
    old=LAB/'gpu-stream-20261103'
    rec=j(old/'SCHEDULER.json'); src=old/'ggml-backend.cpp'
    assert hashfile(src)==rec['source_sha256']
    out=R/'build/physical'
    mark='bool need_new_split = false;'
    code=src.read_text()
    repl='''// The layer-7 lab schedule shares the routed bank across two adjacent consumers.
            // Both readers must finish before the next projection can upload to the stage.
            const bool pair_first = node->op == GGML_OP_MUL_MAT_ID &&
                (strcmp(node->name, "ffn_moe_gate-7.pair0") == 0 ||
                 strcmp(node->name, "ffn_moe_up-7.pair0") == 0 ||
                 strcmp(node->name, "ffn_moe_down-7.pair0") == 0);
            bool need_new_split = pair_first && i > split->i_start;'''
    assert code.count(mark)==1
    unit=out/'ggml-backend.cpp';unit.write_text(code.replace(mark,repl))
    cmd=rec['compile'][:];cmd[cmd.index('-c')+1]=str(unit)
    obj=out/'ggml-backend.cpp.o';cmd[cmd.index('-o')+1]=str(obj)
    cwd=LAB/'deepseek41-bringup-20261101/build/ggml/src'
    lk=[a for a in rec['link'] if not a.startswith('-Wl,--dependency-file=')]
    baseline=out/'backend-relinked.so';lk[lk.index('-o')+1]=str(baseline)
    subprocess.run(lk,cwd=cwd,check=True);assert hashfile(baseline)==rec['library_sha256']
    subprocess.run(cmd,cwd=cwd,check=True)
    dso=out/'libggml-base.so.0.28.0';lk[lk.index('-o')+1]=str(dso)
    lk[lk.index(str(old/'ggml-backend.cpp.o'))]=str(obj);subprocess.run(lk,cwd=cwd,check=True)
    for n in ('libggml-base.so','libggml-base.so.0'):
        if not (out/n).exists():(out/n).symlink_to(dso.name)
    put(out/'SCHEDULER.json',dict(deployed=rec['library_sha256'],source_base=hashfile(src),source_private=hashfile(unit),sha256=hashfile(dso),compile=cmd,link=lk))
    # Keep the existing launch and monitor intact. Extend the expected backing-file list.
    src=inspect.getsource(x9ram_pilot.engine)
    mark='            expected = {**arithmetic, str(impl.resolve()): impl_hash}'
    verify='''            if use_layout and (layout/"SCHEDULER.json").is_file():
                sc=load(layout/"SCHEDULER.json")
                k=next(k for k in arithmetic if Path(k).name=="libggml-base.so.0.28.0")
                lib=layout/"libggml-base.so.0.28.0"
                if arithmetic.pop(k)!=sc["deployed"] or digest(lib)!=sc["sha256"]:
                    raise RuntimeError("private scheduler backing mismatch")
                arithmetic[str(lib.resolve())]=sc["sha256"]
'''
    assert src.count(mark)==1
    (R/'pilot_pair.py').write_text('from x9ram_pilot import *\n'+src.replace(mark,verify+mark))
    print(hashfile(dso))
if __name__=='__main__':build()
