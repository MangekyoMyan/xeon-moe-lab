"""Optional, experiment-only Libgcrypt SHA-256 using the baseline's streaming buffer size."""
import ctypes as C
import hashlib
import io
from types import SimpleNamespace

CHUNK=262144
class Gcrypt:
    def __init__(self):
        lib=self.lib=C.CDLL("libgcrypt.so.20")
        signatures={
            "gcry_check_version":(C.c_char_p,[C.c_char_p]),
            "gcry_md_map_name":(C.c_int,[C.c_char_p]),
            "gcry_md_get_algo_dlen":(C.c_uint,[C.c_int]),
            "gcry_md_open":(C.c_uint,[C.POINTER(C.c_void_p),C.c_int,C.c_uint]),
            "gcry_md_write":(None,[C.c_void_p,C.c_void_p,C.c_size_t]),
            "gcry_md_read":(C.c_void_p,[C.c_void_p,C.c_int]),
            "gcry_md_close":(None,[C.c_void_p])}
        for name,(ret,args) in signatures.items():
            fn=getattr(lib,name);fn.restype=ret;fn.argtypes=args
        self.version=lib.gcry_check_version(None).decode()
        self.algo=lib.gcry_md_map_name(b"SHA256")
        if not self.algo or lib.gcry_md_get_algo_dlen(self.algo)!=32:
            raise RuntimeError("SHA-256 unavailable")
    def file_digest(self,file,algorithm):
        if algorithm!="sha256":
            raise ValueError("experimental backend supports SHA-256 only")
        handle=C.c_void_p()
        if self.lib.gcry_md_open(C.byref(handle),self.algo,0)!=0:
            raise OSError("gcry_md_open failed")
        try:
            buf=bytearray(CHUNK)
            address=C.addressof(C.c_ubyte.from_buffer(buf))
            while True:
                count=file.readinto(buf)
                if count is None:
                    raise BlockingIOError("would block")
                if count==0:break
                self.lib.gcry_md_write(handle,address,count)
            p=self.lib.gcry_md_read(handle,self.algo)
            if not p:raise OSError("digest unavailable")
            raw=C.string_at(p,32)
            return SimpleNamespace(hexdigest=raw.hex)
        finally:self.lib.gcry_md_close(handle)
    def __getattr__(self,name):
        return getattr(hashlib,name)

def selftest():
    g=Gcrypt()
    for size in (0,1,63,64,65,CHUNK-1,CHUNK,CHUNK+1,2*CHUNK+3):
        v=bytes(range(251))*(size//251)+bytes(range(size%251))
        assert g.file_digest(io.BytesIO(v),"sha256").hexdigest()==hashlib.sha256(v).hexdigest()
    class Broken:
        def __init__(self):self.count=0
        def readinto(self,b):
            self.count+=1
            if self.count==1:b[0]=17;return 1
            raise OSError("read failed in the middle")
    try:g.file_digest(Broken(),"sha256")
    except OSError:pass
    else:raise AssertionError("partial read accepted")
    return g.version
if __name__=="__main__":print(selftest())
