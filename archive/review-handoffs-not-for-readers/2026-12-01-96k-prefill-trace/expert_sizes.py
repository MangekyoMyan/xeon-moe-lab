"""Read only GGUF tensor metadata. Match observed copy sizes to candidate expert strides."""
import ctypes as C
from collections import Counter,defaultdict
from pathlib import Path
import re
from trace_analysis import *

class Params(C.Structure):
    _fields_=[("no_alloc",C.c_bool),("ctx",C.c_void_p)]
def inventory():
    lab=BASE.parent;host=read(BASE/"BEFORE.json");libs=host["mapped_runtime_hashes"]
    file=Path(next(k for k in libs if Path(k).name=="libggml-base.so.0.28.0"));assert digest(file)==libs[str(file)]
    g=C.CDLL(str(file))
    sig={"gguf_init_from_file":(C.c_void_p,[C.c_char_p,Params]),"gguf_free":(None,[C.c_void_p]),
         "gguf_get_n_tensors":(C.c_int64,[C.c_void_p]),"gguf_get_tensor_name":(C.c_char_p,[C.c_void_p,C.c_int64]),
         "gguf_get_tensor_ne":(C.POINTER(C.c_int64),[C.c_void_p,C.c_int64]),
         "gguf_get_tensor_type":(C.c_int,[C.c_void_p,C.c_int64]),"gguf_get_tensor_size":(C.c_size_t,[C.c_void_p,C.c_int64]),
         "ggml_row_size":(C.c_size_t,[C.c_int,C.c_int64]),"ggml_type_name":(C.c_char_p,[C.c_int])}
    for name,(ret,args) in sig.items():
        f=getattr(g,name);f.restype=ret;f.argtypes=args
    rows=[]
    for filename in host["mapped_gguf_files"]:
        ctx=g.gguf_init_from_file(str(filename).encode(),Params(True,None))
        if not ctx:raise RuntimeError("cannot read shard metadata")
        try:
            for i in range(g.gguf_get_n_tensors(ctx)):
                name=g.gguf_get_tensor_name(ctx,i).decode()
                match=re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight",name)
                if not match:continue
                ne=list(g.gguf_get_tensor_ne(ctx,i)[:4]);typ=g.gguf_get_tensor_type(ctx,i)
                stride=g.ggml_row_size(typ,ne[0])*ne[1];size=g.gguf_get_tensor_size(ctx,i)
                assert stride*ne[2]*ne[3]==size and ne[3]==1 and ne[2]>1
                rows.append(dict(tensor=name,layer=int(match.group(1)),projection=match.group(2),dims=ne,
                    ggml_type=g.ggml_type_name(typ).decode(),bytes_per_expert=stride,tensor_bytes=size,shard=Path(filename).name))
        finally:g.gguf_free(ctx)
    assert rows and len({r["tensor"] for r in rows})==len(rows)
    sources={
      "vendor/llama.cpp/src/llama-context.cpp":lab/"deepseek41-bringup-20261101/source/src/llama-context.cpp",
      "current/overlays/ggml/src/ggml-cuda/ggml-cuda.cu":lab/"exploration-20261112/cuda-sort/ggml-cuda.cu",
      "current/overlays/ggml/src/ggml-backend.cpp":lab/"gpu-stream-20261103/ggml-backend.cpp"}
    used={}
    for rel,p in sources.items():
        local=digest(p);assert local==digest(BASE/"checkout"/rel),rel
        used[rel]=local
    cuda=read(lab/"exploration-20261112/cuda-sort/BUILD.json")
    backend=read(lab/"gpu-stream-20261103/SCHEDULER.json")
    assert used["current/overlays/ggml/src/ggml-cuda/ggml-cuda.cu"]==cuda["candidate_source_sha256"]
    assert used["current/overlays/ggml/src/ggml-backend.cpp"]==backend["source_sha256"]
    return dict(rows=rows,GGUF_reader_sha256=libs[str(file)],source_sha256=used,
                model_manifest=host["model_download_manifest_sha256"],method="metadata with no tensor allocation; nb[2] from ggml row size x ne[1]")
def match_sizes():
    tensors=read(E/"expert-metadata.json")["rows"];kinds=read(E/"trace-complete.json")["types"];b=read(E/"trace-boundary.json")
    by_size=defaultdict(set)
    for t in tensors:
        width=t["bytes_per_expert"]
        for count in range(1,t["dims"][2]+1):
            by_size[width*count].add((width,count,0))
            if count<t["dims"][2]:by_size[width*count+min(512,width)].add((width,count,min(512,width)))
    actual=Counter();memory=defaultdict(lambda:dict(records=0,bytes=0,record_ns=0))
    for t in records():
        if t[0]==kinds["copy"] and t[1]==1 and b["lo"]<=t[8]<=t[9]<=b["hi"]:
            actual[t[10]]+=1
            src=t[7]>>16;dst=t[7]&65535
            key=f"src{src}.dst{dst}.s{t[4]}"
            m=memory[key];m["records"]+=1;m["bytes"]+=t[10];m["record_ns"]+=t[9]-t[8]
    rows=[]
    for sz,occurs in actual.items():
        choices=sorted(by_size.get(sz,()))
        rows.append(dict(copy_bytes=sz,records=occurs,total_bytes=sz*occurs,eligible_patterns=[list(x) for x in choices]))
    rows.sort(key=lambda x:-x["total_bytes"])
    total=sum(r["total_bytes"] for r in rows)
    match=sum(r["total_bytes"] for r in rows if r["eligible_patterns"])
    padded=sum(r["total_bytes"] for r in rows if any(p[-1]==512 for p in r["eligible_patterns"]))
    pinned=sum(v["bytes"] for key,v in memory.items() if key.startswith("src2."))
    assert sum(v["bytes"] for v in memory.values())==total
    return dict(eligible_tensors=len(tensors),strides={str(x):v for x,v in sorted(Counter(t["bytes_per_expert"] for t in tensors).items())},
                HtoD_bytes=total,bytes_matching_a_pattern=match,bytes_matching_a_padded_pattern=padded,fraction=match/total,
                CUPTI_memory_kinds_by_stream=dict(memory),HtoD_pinned_host_bytes=pinned,HtoD_pinned_fraction=pinned/total,
                padded_fraction=padded/total,all_sizes=rows,interpretation="size compatibility only; activity records do not identify source tensors")
if __name__=="__main__":
    write(E/"expert-metadata.json",inventory())
    v=match_sizes();write(BASE/"COPY_SIZES.json",v)
    print(v["eligible_tensors"],v["strides"],v["HtoD_bytes"],v["fraction"],v["padded_fraction"])
