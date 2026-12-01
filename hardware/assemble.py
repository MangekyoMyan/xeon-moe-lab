"""Record same-build provider provenance and previous-output identities before packaging."""
from lab import *
import platform,subprocess
def main():
    q=load(E/'quality-pass.json')
    trials=E/'trials'/q['run'];parent=PRE/load(PRE/'evidence/quality-pass.json')['reference_q1'];pindex=load(PRE/'share/evidence/numeric-index.json')
    refs={}
    def expected(new,old,keys):
        for k in keys:
            stored=pindex[str((old/k).relative_to(PRE/'evidence'))]['sha256']
            assert digest(new/k)==stored==digest(old/k),k
            refs[str((new/k).relative_to(E))]=stored
    expected(trials/'F-q1',parent,[f.name for f in parent.iterdir() if f.suffix in ('.f32','.ids')])
    for length in load(ROOT/'PLAN.json')['short_lengths']:
        n='len'+str(length);prior=parent.parent/('A-'+n)
        expected(trials/('R-'+n),prior,[f.name for f in prior.glob('row-*.f32')])
    save(E/'parent-output-hashes.json',refs)
    before=load(ROOT/'BEFORE.json');after=load(ROOT/'FINAL_LIVE.json');b=load(PHYSICAL/'BUILD.json')
    ready=[load(path) for path in sorted(E.glob('*-ready.json'))]
    assert all(x['identity']['arithmetic_libraries']['libllama.so.0.8.0']==b['library_sha256'] for x in ready)
    note=load(PRE/'evidence/normal-environment.json')
    note.update(normal_before_pid=before['pid'],normal_final_pid=after['pid'],final_services=after.get('services',after.get('units',{})),checked_alerts=after['active_alerts'],
                kernel=platform.release(),cpu_table=subprocess.check_output(['/usr/bin/lscpu','-p=CPU,Socket,Core,Node'],text=True).splitlines(),
                model_revision=after['model_revision'],model_manifest=after['model_download_manifest_sha256'],source_profile=after['config_sha256'])
    save(E/'normal-environment.json',note)
    save(ROOT/'CODE.json',dict(build=b['library_sha256'],parent=b['parent_relink_sha256'],ggml_base=b['scheduler_sha256'],
        reviewed_cpu='77045d4304947a49ac0fcc62ed68e8dbbc169a54',parent_full_engine='ae43cf8a01f5c2e73383123db227847478604ea4',
        rebuilt=len(b['compile_units']),bit_identical_objects=sum(x['sha256']==x['parent_object_sha256'] for x in b['compile_units']),
        changed_objects=[Path(x['object']).name for x in b['compile_units'] if x['sha256']!=x['parent_object_sha256']],
        actual={x['phase']:dict(pid=x['pid'],strict=x['strict_id'],mapped=x['identity']['arithmetic_libraries'],
                            output_cap=x['output_cap'],native_startup_s=(x['native_ready_ns']-x['open_start_ns'])/1e9) for x in ready},
        normal_deployed=after['mapped_runtime_hashes'],ordinary_profile=after['config_sha256'],sources=b['retained_source']))
if __name__=='__main__':main()
