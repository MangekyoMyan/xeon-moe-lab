"""Read the six layer-7 weight descriptors from GGUF headers without loading weights."""
import ctypes as C
import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent;E=R/'evidence'
class Params(C.Structure):_fields_=[('no_alloc',C.c_bool),('ctx',C.c_void_p)]
def main():
    info=json.loads((R/'BEFORE.json').read_bytes())
    lib=next(p for p in info['mapped_runtime_hashes'] if p.endswith('/libggml-base.so.0.28.0'))
    assert hashlib.sha256(Path(lib).read_bytes()).hexdigest()==info['mapped_runtime_hashes'][lib]
    g=C.CDLL(lib);I=C.c_int64;V=C.c_void_p
    sig={'gguf_init_from_file':(V,[C.c_char_p,Params]),'gguf_free':(None,[V]),'gguf_get_n_tensors':(I,[V]),
         'gguf_get_tensor_name':(C.c_char_p,[V,I]),'gguf_get_tensor_ne':(C.POINTER(I),[V,I]),
         'gguf_get_tensor_type':(C.c_int,[V,I]),'gguf_get_tensor_size':(C.c_size_t,[V,I]),'gguf_get_tensor_offset':(C.c_size_t,[V,I]),
         'gguf_get_data_offset':(C.c_size_t,[V]),'ggml_type_name':(C.c_char_p,[C.c_int]),'ggml_row_size':(C.c_size_t,[C.c_int,I])}
    for k,(ret,arg) in sig.items():f=getattr(g,k);f.restype=ret;f.argtypes=arg
    names={f'blk.7.ffn_{k}_{ext}.weight' for k in ('gate','up','down') for ext in ('exps','shexp')};rows={}
    for f in info['mapped_gguf_files']:
        c=g.gguf_init_from_file(f.encode(),Params(True,None));assert c
        try:
            for i in range(g.gguf_get_n_tensors(c)):
                name=g.gguf_get_tensor_name(c,i).decode()
                if name not in names:continue
                ne=list(g.gguf_get_tensor_ne(c,i)[:4]);t=g.gguf_get_tensor_type(c,i);size=g.gguf_get_tensor_size(c,i)
                stride=g.ggml_row_size(t,ne[0])*ne[1];off=g.gguf_get_data_offset(c)+g.gguf_get_tensor_offset(c,i)
                assert name not in rows and size==stride*ne[2]*ne[3] and off+size<=Path(f).stat().st_size
                rows[name]=dict(file=Path(f).name,offset=off,ne=ne,type=t,quant=g.ggml_type_name(t).decode(),bytes=size,stride=stride)
        finally:g.gguf_free(c)
    assert set(rows)==names
    (E/'model-layer.json').write_text(json.dumps(rows,indent=2)+'\n')
    print([(k,v['quant'],v['ne']) for k,v in rows.items()])
if __name__=='__main__':main()
