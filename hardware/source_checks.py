"""Check checkout/overlay identity and the actual GGUF source ownership at the proposed cut."""
from constants import *
import subprocess
src=LAB/'deepseek41-bringup-20261101/source'
published=PRIOR/'checkout'
base=j(PRIOR/'CODE.json')['engine_source_baseline']
def output(*args,**kw):return subprocess.check_output(args,**kw)
def main():
    files={}
    for name in ('src/models/deepseek41.cpp','src/llama-kv-cache-dsv4.cpp','src/llama-context.cpp','ggml/src/ggml-backend.cpp','src/llama-graph.cpp','src/llama-kv-cache.cpp'):
        data=output('git','-C',str(published),'show',base+':vendor/llama.cpp/'+name)
        local=src/name
        files[name]={'published_sha256':hashlib.sha256(data).hexdigest(),'local_sha256':hashfile(local),'equal':data==local.read_bytes()}
    original=j(LAB/'checkpoint-v2-20261128/build-release/physical/BUILD.json')
    assert original['source_original']==files['src/llama-kv-cache.cpp']['local_sha256']
    meta=j(LAB/'deepseek41-bringup-20261101/gguf-metadata.json')['metadata']
    meta={k.removeprefix('deepseek41.'):v for k,v in meta.items() if k.startswith('deepseek41.') and not('token_map' in k or len(str(v))>500)}
    kv=meta['attention.kv_source_layers'];idx=meta['attention.indexer.source_layers']
    summary=[]
    for i,ratio in enumerate(meta['attention.compress_ratios']):
        summary.append(dict(layer=i,ratio=ratio,kv=max(s for s in kv if s<=i) if ratio else None,idx=max(s for s in idx if s<=i) if ratio else None))
    assert not any(x['layer']>7 and x['ratio'] and min(x['kv'],x['idx'])<=7 for x in summary)
    out=dict(baseline=base,upstream=output('git','-C',str(src),'rev-parse','HEAD',text=True).strip(),files=files,
             physical_kv_overlay=original['source_private'],plain_api_lib=j(R/'BEFORE.json')['mapped_runtime_hashes'],
             old_private_lib=original['library_sha256'],new_private_lib=j(R/'build/physical/BUILD.json')['library_sha256'],
             layers=summary,source_meta=meta,cut=7,engram_layers=meta['ple.layers'],ngram=meta['ple.ngram_size'])
    deployed=j(LAB/'gpu-stream-20261103/SCHEDULER.json')
    assert deployed['source_sha256']==hashfile(LAB/'gpu-stream-20261103/ggml-backend.cpp')
    out['deployed_scheduler_overlay']={k:deployed[k] for k in ('source_sha256','library_sha256')}
    if (R/'build/physical/SCHEDULER.json').exists():out['candidate_scheduler']=j(R/'build/physical/SCHEDULER.json')
    put(E/'code-identities.json',out);print({k:v['equal'] for k,v in files.items()})
if __name__=='__main__':main()
