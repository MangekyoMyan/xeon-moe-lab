"""Read every host-routed expert tensor's physical offset from the actual GGUF shard headers."""
from lab import *
import ctypes as C
class Params(C.Structure):
    _fields_=[('no_alloc',C.c_bool),('ctx',C.c_void_p)]
def main():
    info=load(ROOT/'BEFORE.json')
    path=next(k for k in info['mapped_runtime_hashes'] if k.endswith('/libggml-base.so.0.28.0'))
    assert digest(path)==info['mapped_runtime_hashes'][path]
    g=C.CDLL(path);I=C.c_int64;V=C.c_void_p;S=C.c_size_t
    sig={'gguf_init_from_file':(V,[C.c_char_p,Params]),'gguf_free':(None,[V]),'gguf_get_n_tensors':(I,[V]),
         'gguf_get_tensor_name':(C.c_char_p,[V,I]),'gguf_get_tensor_ne':(C.POINTER(I),[V,I]),'gguf_get_tensor_type':(C.c_int,[V,I]),
         'gguf_get_tensor_size':(S,[V,I]),'gguf_get_tensor_offset':(S,[V,I]),'gguf_get_data_offset':(S,[V]),
         'ggml_type_name':(C.c_char_p,[C.c_int]),'ggml_row_size':(S,[C.c_int,I])}
    for k,(r,a) in sig.items():f=getattr(g,k);f.restype=r;f.argtypes=a
    meta={v['tensor']:v for v in load(LAB/'paired-experts-20261201/share/evidence/expert-metadata.json')['rows'] if v['layer']<37}
    result={}
    for name in info['mapped_gguf_files']:
        c=g.gguf_init_from_file(name.encode(),Params(True,None));assert c
        try:
            for i in range(g.gguf_get_n_tensors(c)):
                key=g.gguf_get_tensor_name(c,i).decode()
                if key not in meta:continue
                ref=meta[key];dim=list(g.gguf_get_tensor_ne(c,i)[:4]);t=g.gguf_get_tensor_type(c,i)
                size=g.gguf_get_tensor_size(c,i);stride=g.ggml_row_size(t,dim[0])*dim[1]
                off=g.gguf_get_data_offset(c)+g.gguf_get_tensor_offset(c,i)
                assert dim[:3]==ref['dims'][:3] and dim[2:]==[384,1] and size==stride*384==ref['tensor_bytes']
                assert stride==ref['bytes_per_expert'] and ref['shard']==Path(name).name and off+size<=Path(name).stat().st_size
                result[key]=dict(offset=off,file=Path(name).name,bytes=size,stride=stride,shape=dim,quant=g.ggml_type_name(t).decode())
        finally:g.gguf_free(c)
    assert len(result)==111 and set(result)==set(meta)
    save(E/'expert-headers.json',result);print('verified',len(result),'tensor descriptors')
if __name__=='__main__':main()
