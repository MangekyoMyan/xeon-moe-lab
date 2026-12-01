"""Run short/tail policies after the three main correctness cases, in a private catalog."""
from experiment import *
def run_extra():
    assert (E/'quality-complete.json').exists()
    with service('boundaries',abort_probe=True) as (n,run):
        for mode in ('A','U'):
            point=ready_prefix(n,run,mode)
            for length in (1,127,128,129,255,256,257):
                out=request(n,run,mode+'-len'+str(length),mode,prefix+tail[:length],P0,point,True,count=1)
                if mode=='U':
                    ref=out.parent/('A-len'+str(length));check('against-A',out,ref,[p.name for p in ref.glob('row-*.f32')])
            end_ids=(prefix+tail)[:1024]
            q=request(n,run,mode+'-at1024',mode,end_ids,P0,point,True,count=1,stop=1024)
            live=request(n,run,mode+'-live-from1024',mode,end_ids+fixture[720:727],1024,None,True)
            if mode=='A':reference=live
            else:
                check('A-live',live,reference,[p.name for p in reference.glob('row-*.f32')])
                r=R/j(E/'restore-check.json')['reference']
                check('U-restored',live,r,[p.name for p in r.glob('row-*.f32')])
        from native import common_tokens
        # Feed the existing planner short-prefill and image-cost observations of this candidate.
        costs=Profile(n.compat)
        for _ in range(2):
            t=time.monotonic_ns();n.erase(); ms=(time.monotonic_ns()-t)/1e6
            costs.add('empty',0,0,ms)
            t=time.monotonic_ns();r=restore(n,point,prefix);ms=(time.monotonic_ns()-t)/1e6
            costs.add('restore',P0,0,ms,point['size'])
            t=time.monotonic_ns();snap=canonical(n,prefix);ms=(time.monotonic_ns()-t)/1e6
            costs.add('save',P0,0,ms,snap['size'])
        for p in sorted((E/'trials'/run.name).glob('U-*/request.json')):
            r=j(p);tm=r['reply']['timings'];costs.add('prefill',tm['cache_n'],tm['prompt_n'],tm['prompt_ms'])
        present={point['sha']:{'positions':[P0],'bytes':point['size'],'protected':True}}
        horizon=1663
        auto=plan(Config('auto',1024),'private-synthetic',P0,horizon,present,8<<30,costs,common=P0)
        put(E/'auto-plan.json',auto)
        allstops=auto['after_plan_forecast']['attempt_positions']
        # Execute only a span actually covered by the returned plan.
        bounds=[P0]+list(allstops)+[horizon]
        match=next(((left,right) for left,right in zip(bounds,bounds[1:]) if right-left>=256),None)
        edited_from=prefix+tail
        edited_to=edited_from[:954]+variant[320:410]
        common=common_tokens(pack(edited_from),pack(edited_to))
        assert 895<common<1024
        setups=[('edit-common',edited_to,P0,[common])]
        if allstops and match:
            first=match[0]
            end=max(first+256,min(horizon,allstops[0]+5))
            if end<=horizon:
                source=prefix+(tail+variant)*2
                setups.append(('auto',source[:end],first,[s for s in allstops if s<=end]))
        for label,ids,first,stops in setups:
            assert stops
            folders={}
            for mode in ('A','U'):
                mark=ready_prefix(n,run,mode)
                folders[mode]=request(n,run,mode+'-'+label,mode,ids,P0,mark,True,count=1,stop=stops,expected_pair=mode=='U',pair_at=first)
            a=folders['A'];u=folders['U']
            check('against-A',u,a,[p.name for p in a.glob('row-*.f32')])
        put(E/'extra.json',dict(run=run.name,short_lengths=[1,127,128,129,255,256,257],
            kept_live_position=1024,auto_next=auto['next_position'],auto_tested=any(x[0]=='auto' for x in setups),
            actual_common=common,queries=[dict(case=label,first=first,length=len(ids),stops=stops) for label,ids,first,stops in setups]))

        if rem()>535:
            from native import Error
            mark=ready_prefix(n,run,'U')
            assert len(list(n.images.glob(mark['sha']+'.slot')))==1
            before={p.name for p in n.images.glob('*.slot')}
            put_control(run,'U',P0,False)
            (run/'arm-abort').touch(exist_ok=False)
            try:
                n.generate(prefix+tail[:256],1,lambda _:None)
            except Error as exc:
                error=exc.code
            else:raise AssertionError("injected partial pair did not fail")
            assert (run/'abort-fired').is_file() and not (run/'arm-abort').exists()
            after={p.name for p in n.images.glob('*.slot')};assert after==before
            slots=n.call('GET','/slots');assert len(slots)==1 and not slots[0]['is_processing']
            put_control(run,'A')
            # Query the server's own committed ID count after the failed native call.
            cleared=n.call('POST','/slots/0?action=save',{'filename':'empty-after-abort.slot'})
            assert cleared['n_saved']==0
            put(E/'abort.json',dict(run=run.name,first=P0,attempted=256,last_committed=mark,
                published_ids_after_error=cleared['n_saved'],new_images_before_inspection=len(after-before),
                error=error,initial_epoch=n.epoch))
    if (E/'abort.json').exists() and rem()>470:
        with service('abort-restore',abort_probe=True) as (n,run):
            data=j(E/'abort.json');assert data['initial_epoch']!=n.epoch
            folder=request(n,run,'recovery','U',prefix+tail[:127],P0,data['last_committed'],True,count=1)
            case=E/'trials'/data['run']/'A-len127'
            check('after-discard',folder,case,[p.name for p in case.glob('row-*.f32')])
            data.update(fresh_epoch=n.epoch,replayed=127,reused=P0,matching_rows=[p.name for p in case.glob('row-*.f32')])
            put(E/'abort.json',data)
