from driver import *
import filecmp
from native import common_tokens, Error, image_tokens
from planner import Config, Profile, plan

def rows(folder):
    return sorted(p.name for p in folder.glob('row-*.f32'))

def compare(label,actual,reference,names):
    assert names
    previous.check(label,actual,reference,names)

def compare_images(group):
    base=group['A'];root=ROOT/'private-captured-images'
    for p in group.values():
        assert p['sha']==base['sha'] and p['size']==base['size'] and p['position']==base['position']
        assert p['ids_sha256']==base['ids_sha256'] and p['file_check']['status']=='verified'
        if p==base:continue
        a=root/base['local_copy'];b=root/p['local_copy']
        assert a.stat().st_ino!=b.stat().st_ino and filecmp.cmp(a,b,shallow=False)
    return dict(position=base['position'],sha256=base['sha'],bytes=base['size'],ids_sha256=base['ids_sha256'],
                separate_files=sorted(v['local_copy'] for v in group.values()),memcmp_equal=True)

def fixed_plan(compat,start,end):
    policy=plan(Config('fixed',1024),'pair-meta-retain',start,end,{},8<<30,Profile(compat),common=start)
    assert policy['next_position']==1024
    return policy

def quality():
    with engine('quality',cap=4) as (n,run):
        pt=anchor(n,run)
        previous.put_control(run,'A',-1,False)
        previous.restore(n,pt,prefix)
        assert n.replay(pack(prefix+suffix[:256]),True)==256
        p895=previous.canonical(n,prefix+suffix[:256])
        p895.update(ids_sha256=as_ids_hash(prefix+suffix[:256]),output_cap=4,process_epoch=n.epoch)
        assert pt['compat']==p895['compat']==n.compat and p895['position']==895
        save(E/'anchors-quality.json',{'639':pt,'895':p895})
        ref={};images={k:{} for k in ('from639','inside895')};future_changes={}
        lengths=load(ROOT/'PLAN.json')['short_lengths']
        common_ids=prefix+suffix
        for mode in 'AFR':
            def request(label,ids,point=pt,**kw):
                return run_case(n,run,mode+'-'+label,mode,ids,point,diagnostic=True,**kw)
            q1=request('q1',prefix+suffix[:256],count=2,pair=mode!='A')
            q2=request('q2',prefix+future[:256],count=2,pair=mode!='A')
            assert rows(q1)==rows(q2)==sorted(previous.row_keys())
            base_names=rows(q1)+previous.layers()
            if mode=='A':
                ref.update(q1=q1,q2=q2)
                old=PRE/load(PRE/'evidence/quality-pass.json')['reference_q1']
                compare('stock',q1,old,rows(q1))
                compare('parent-layer',q1,old,previous.layers())
            else:
                compare('A-q1',q1,ref['q1'],base_names);compare('A-q2',q2,ref['q2'],base_names)
                if mode=='F':
                    compare('parent-fresh',q1,PRE/load(PRE/'evidence/quality-pass.json')['reference_q1'],base_names)
                else:
                    repeat=request('repeat-after-q2-decode',prefix+suffix[:256],count=2,pair=True)
                    compare('after-q2-decode',repeat,q1,base_names)
                    metas=[load(x/'meta.json') for x in (q1,q2,repeat)]
                    assert [v['allocations'] for v in metas]==[3,0,0]
                    assert len({(v['owner'],v['generation']) for v in metas})==1
            compare('fixed-past',q2,q1,['row-766.f32','layer7-639.f32','layer7-639.ids'])
            diff=previous.trial_rows(q2,q1,['row-894.f32','layer7-767.f32','layer7-767.ids'])
            assert all(v['different'] and not v.get('nonfinite') for v in diff.values())
            assert load(q1/'request.json')['reply']['sampled']!=load(q2/'request.json')['reply']['sampled']
            future_changes[mode]=diff
            ids=common_ids[:1024]
            fp=fixed_plan(n.compat,639,len(ids))
            q=request('fixed',ids,pair=mode!='A',stops=[fp['next_position']])
            save(q/'planner.json',fp)
            images['from639'][mode]=capture_point(n,run,q,ids,1024,mode+'-from639')
            live=request('live-after-1024',ids+resume_suffix,None,cache=1024,count=2)
            fp=fixed_plan(n.compat,895,1151)
            inside=request('inside',common_ids,p895,count=2,at=895,stops=[fp['next_position']],pair=False)
            save(inside/'planner.json',fp)
            images['inside895'][mode]=capture_point(n,run,inside,common_ids,1024,mode+'-inside895')
            native=[r.split() for r in (inside/'shadow.log').read_text().splitlines()]
            assert [(int(r[1]),int(r[2])) for r in native]==[(895,129),(1024,127),(1151,1)],native
            resumed=request('inside-suffix',ids+resume_suffix,images['inside895'][mode],count=2)
            for label,folder in [('fixed',q),('live',live),('inside',inside),('inside-suffix',resumed)]:
                if mode=='A':ref[label]=folder
                else:compare('ordinary',folder,ref[label],rows(ref[label]))
            for length in lengths if mode=='R' else []:
                tag='len'+str(length)
                folder=request(tag,common_ids[:P+length],pair=mode!='A' and length>=256)
                known=PRE/load(PRE/'evidence/quality-pass.json')['reference_q1']
                ref_len=known.parent/('A-'+tag)
                compare('previous-ordinary',folder,ref_len,rows(ref_len))
        equal={tag:compare_images(arms) for tag,arms in images.items()}
        save(E/'image-comparisons.json',dict(images=images,comparisons=equal,same_image_across_both_planner_cases=equal['from639']['sha256']==equal['inside895']['sha256']))
        save(E/'future-change.json',future_changes)
        # Plan from actual short observations of this new candidate.
        costs=Profile(n.compat)
        for i in range(2):
            b=time.monotonic_ns();n.erase();costs.add('empty',0,0,(time.monotonic_ns()-b)/1e6)
            b=time.monotonic_ns();previous.restore(n,pt,prefix);costs.add('restore',P,0,(time.monotonic_ns()-b)/1e6,pt['size'])
            b=time.monotonic_ns();snap=previous.canonical(n,prefix);costs.add('save',P,0,(time.monotonic_ns()-b)/1e6,snap['size'])
        for path in sorted((E/'trials'/run.name).glob('R-*/request.json')):
            t=load(path)['reply']['timings'];costs.add('prefill',t['cache_n'],t['prompt_n'],t['prompt_ms'])
        present={pt['sha']:{'positions':[P],'bytes':pt['size'],'protected':True}}
        horizon=1663
        auto=plan(Config('auto',1024),'pair-meta-retain',P,horizon,present,8<<30,costs,common=P)
        save(E/'auto-plan.json',auto)
        stops=auto['after_plan_forecast']['attempt_positions']
        edited=common_ids[:954]+future[320:410]
        common=common_tokens(pack(common_ids),pack(edited));assert common==954
        setups=[('edit',edited,P,[common])]
        bounds=[P]+list(stops)+[horizon]
        match=next(((lo,hi) for lo,hi in zip(bounds,bounds[1:]) if hi-lo>=256),None)
        if stops and match:
            first=match[0];end=max(first+256,min(horizon,stops[0]+5))
            setups.append(('auto',(prefix+(suffix+future)*2)[:end],first,[s for s in stops if s<=end]))
        for label,ids,at,checkpoints in setups:
            assert checkpoints
            for mode in 'AR':
                folder=run_case(n,run,mode+'-'+label,mode,ids,pt,at=at,diagnostic=True,stops=checkpoints,pair=mode!='A')
                if mode=='A':ref[label]=folder
                else:compare('ordinary',folder,ref[label],rows(ref[label]))
        ids1024=common_ids[:1024]
        second_position=ids1024+future[:256]
        far={}
        for mode in 'FR':
            far[mode]=run_case(n,run,'at1024-'+mode,mode,second_position,images['from639']['R'],at=1024,diagnostic=True,count=2,pair=True)
        names=rows(far['F'])+['layer7-'+str(pos)+'.'+ext for pos in (1024,1152) for ext in ('f32','ids')]
        assert 'row-1279.f32' in names and 'row-1280.f32' in names
        compare('fresh-at-other-position',far['R'],far['F'],names)
        assert load(far['R']/'meta.json')['allocations']==0
        marker('quality-pass',run,reference_q1=str(ref['q1'].relative_to(ROOT)),reference_live=str(ref['live'].relative_to(ROOT)),
               anchor=pt,fixed_U=images['from639']['R'],cases=[dict(name=k,first=a,stops=c,length=len(ids)) for k,ids,a,c in setups],
               current_epoch=n.epoch,auto_reason=auto['selection_evidence'],short_lengths=lengths)

def interrupted():
    # This is a fresh worker of the *fixed* build; its only test request is internal.
    saved=load(E/'quality-pass.json');pt=saved['anchor']
    with engine('discard',cap=4,cancel=True) as (n,run):
        assert pt['compat']==n.compat and run.resolve().parent==ROOT/'runs'
        target=n.images/(pt['sha']+'.slot')
        previous.restore(n,pt,prefix)
        assert check_image_file(target,pt['sha'],pt['size'],tokens=pack(prefix),limit=n.limit)['status']=='verified'
        before={p.name for p in n.images.glob('*.slot')}
        control=run/'native.log'
        warm=run_case(n,run,'warm-before-abort','R',prefix+suffix[:256],pt,diagnostic=True,count=2,pair=True,measure=True)
        first=load(warm/'meta.json')
        assert first['allocations']==3
        previous.restore(n,pt,prefix)
        control.rename(run/'warm-native.log')
        control.mkdir(mode=0o700)
        # Only the rejection receipt for this disposable process will be written here.
        # Positive timing and normal API logs live in other directories.
        policy(n,run,'R',P,False,True)
        error_log=run/'server.stderr.log';offset=error_log.stat().st_size
        (run/'arm-abort').touch(exist_ok=False)
        start=time.monotonic_ns()
        try:
            n.generate(prefix+suffix[:256],1,lambda _:None)
        except Error as exc:
            code=exc.code; detail=exc.details.get('native')
            assert code in ('generation_failed','native_error') and 'Compute error' in str(detail),(code,detail)
        else:raise AssertionError('expected an explicit failure from the disposable slot')
        done=time.monotonic_ns()
        assert (run/'abort-fired').is_file() and not (run/'arm-abort').exists()
        assert control.is_dir() and not list(control.iterdir())
        slots=n.call('GET','/slots');assert len(slots)==1 and slots[0]['is_processing'] is False
        after={p.name for p in n.images.glob('*.slot')};assert before==after
        with error_log.open('rb') as f:f.seek(offset);lines=f.read().decode(errors='replace').splitlines()
        rejected=[r for r in lines if 'pair7 rejected after discarding state:' in r]
        sink=[r for r in lines if 'pair7: rejection receipt unavailable after state discard' in r]
        assert len(rejected)==len(sink)==1 and lines.index(rejected[0])<lines.index(sink[0]),(rejected,sink)
        empty=n.call('POST','/slots/0?action=save',{'filename':'discard-inspection.slot'})
        assert empty['n_saved']==0
        empty_ids=image_tokens(n.images/'discard-inspection.slot',n.limit)
        assert empty_ids==b''
        verified=check_image_file(target,pt['sha'],pt['size'],tokens=pack(prefix),limit=n.limit)
        assert verified['status']=='verified'
        control.rmdir()  # our own empty diagnostic fixture
        failed_meta=(run/'meta-sections.log').read_text()
        (E/'abort-meta-sections.log').write_text(failed_meta)
        assert any(line.startswith('lease 639 1 0 ') for line in failed_meta.splitlines())
        same=run_case(n,run,'same-owner-retry','R',prefix+suffix[:256],pt,diagnostic=True,count=2,pair=True,measure=True)
        compare('A-after-discard',same,ROOT/saved['reference_q1'],previous.row_keys()+previous.layers())
        second=load(same/'meta.json')
        assert second['owner']==first['owner'] and second['generation']>first['generation'] and second['invalidations']==1 and second['allocations']==3
        marker('discard-pass',run,epoch=n.epoch,compat=n.compat,failed_request_sha256=as_ids_hash(prefix+suffix[:256]),
               start_ns=start,finished_ns=done,gate_marker=True,same_owner_retry=str(same.relative_to(ROOT)),before_meta=first,retry_meta=second,rejection_diagnostic=sink[0],discard_diagnostic=rejected[0],
               explicit_error=code,message=detail,processing=False,committed_ids_after_error=0,inspection=empty,
               images_before=sorted(before),images_before_inspection=sorted(after),anchor_rechecked=verified)

def recovery():
    q=load(E/'quality-pass.json');ab=load(E/'discard-pass.json')
    with engine('recovery',cap=4,cancel=True) as (n,run):
        assert n.epoch!=ab['epoch'] and n.epoch!=q['current_epoch'] and ab['compat']==n.compat
        ids=(prefix+suffix)[:1024]+resume_suffix
        live=run_case(n,run,'restore1024','R',ids,q['fixed_U'],diagnostic=True,count=2)
        ref=ROOT/q['reference_live'];compare('live-reference',live,ref,rows(ref))
        retried=run_case(n,run,'retry256','R',prefix+suffix[:256],q['anchor'],diagnostic=True,count=2,pair=True)
        assert load(retried/'meta.json')['allocations']==3
        ref=ROOT/q['reference_q1'];compare('A-after-discard',retried,ref,previous.row_keys()+previous.layers())
        assert load(retried/'request.json')['prompt_sha256']==ab['failed_request_sha256']
        marker('recovery-pass',run,new_epoch=n.epoch,prior_epoch=ab['epoch'],restore1024=str(live.relative_to(ROOT)),
               retry=str(retried.relative_to(ROOT)),same_request=True,restored_ids=639,new_ids=256,pair_activations=1)
