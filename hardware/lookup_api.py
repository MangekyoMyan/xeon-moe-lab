"""Decode only the CUPTI API identifiers observed on this host with the matching SDK headers."""
from trace_analysis import *
import re
def main():
    sdk=BASE.parent/'strata-tc-study-20261031/cupti/cuda_cupti-linux-x86_64-12.9.79-archive/include'
    kinds=read(E/'trace-complete.json')['types'];seen=defaultdict(set)
    for row in records():seen[row[0]].add(row[1])
    names={};headers={}
    for label in ("runtime","driver"):
        p=sdk/("cupti_"+label+"_cbid.h")
        headers[p.name]=digest(p)
        pattern=rf"CUPTI_{label.upper()}_TRACE_CBID_(\w+)\s*=\s*(\d+)"
        mapping={int(i):n for n,i in re.findall(pattern,p.read_text())}
        names[label]={str(i):mapping.get(i,f"CBID-{i}") for i in sorted(seen[kinds[label]])}
    write(E/'api-names.json',dict(names=names,header_sha256=headers))
if __name__=='__main__':main()
