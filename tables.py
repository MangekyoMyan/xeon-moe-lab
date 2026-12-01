from pathlib import Path
import csv
from paired_metrics import E,R,j
def table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    s=j(R/'SUMMARY.json')
    blocks=[]
    for family,v in s['timing'].items():
        for field,data in v.items():
            for row in data['blocks']:blocks.append(dict(family=family,metric=field,**row))
    table(E/'timing-blocks.csv',blocks)
    t=[]
    for mode,record in s['trace']['trials'].items():
        for op in record['ops']:t.append(dict(mode=mode,kind=op['kind'],projection=op['projection'],group=op['group'],
              gpu_begin_ns=op['start_relative_ns'],gpu_end_ns=op['end_relative_ns'],scope_records=op['n'],
              union_ns=op['device_union_ns'],weight_bytes=op['bytes'],streams='|'.join(map(str,op['streams']))))
    table(E/'gpu-operations.csv',t)
    a=[]
    for layer,pairs in j(E/'multi-layer-estimate.json')['layers'].items():
        for p in pairs:
            a.append(dict(layer=layer,first=p['groups'][0],second=p['groups'][1],distinct0=p['unique'][0],distinct1=p['unique'][1],
                          common=p['common'],union=p['union'],separate_bytes=p['separate'],possible_union_bytes=p['one_upload'],potential_saved=p['separate']-p['one_upload']))
    table(E/'route-projections.csv',a)
if __name__=='__main__':main()
