"""Use the exact advertised ./branch open command, then verify the retained images after Ctrl+C."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
R=Path(__file__).resolve().parent
E=R/'evidence'

def main():
    data=json.loads((E/'retained-after-return.json').read_bytes())
    g=data['selected'];owner=R.stat()
    args=[str(R/'branch'),'open','--context-tokens',str(g['context']),'--ubatch-tokens',str(g['ubatch'])]
    if g['text_only']:args.append('--text-only')
    term=R/'entry-terminal.log'
    def cli(*opts):return subprocess.check_output([str(R/'branch'),*opts],cwd=R,text=True,user=owner.st_uid,group=owner.st_gid,extra_groups=[],timeout=160)
    before=json.loads(cli('--json','ram','status','--verify'))
    assert any(d['catalog']==data['store'] for d in before['catalogs'])
    with term.open('x') as output:
        proc=subprocess.Popen(args,cwd=R,stdout=output,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        try:
            end=time.monotonic()+1700
            while proc.poll() is None and time.monotonic()<end:
                if 'Branch CLI ready' in term.read_text():break
                time.sleep(2)
            else:raise RuntimeError('launcher failed to reach readiness')
            state=json.loads(cli('--json','status'))
            active=next(v for v in state['branches'] if v['id']==state['ticket']['branch'])
            assert active['name']=='continue-32768' and active['processed']==32768 and active['last_replay_tokens']==0
            start=time.monotonic_ns()
            result=json.loads(cli('--json','recover'));wall=(time.monotonic_ns()-start)/1e6
            assert result['restore_tier']=='host_ram' and result['exact_head'] and result['replayed']==0
            assert result['native_restore_receipt']['filename'].startswith('.ram-')
            # Exercise streaming known-ID replay on a dirty head. Leave the saved
            # continuation branch active afterwards.
            name="entry-replay-"+str(int(time.time()))
            cli("--json","fork",name,"--from","prefix-32768")
            cli("--json","checkout",name)
            short=json.loads(cli("--json","turn","--text","確認番号は7です。数字だけを返してください。","--max-tokens","4"))
            known=json.loads(cli("--json","recover"))
            assert known["from_position"]==32768 and known["restore_tier"]=="host_ram"
            assert known["replayed"]==short["processed"]-32768>0
            back=json.loads(cli("--json","checkout","continue-32768"))
            assert back["replayed"]==0 and back["restore_tier"]=="host_ram"
            marks=json.loads(cli('--json','ram','status','--verify'))
            horizon=min(1_000_000,g['context'])
            preview=json.loads(cli('--json','checkpoint','preview','--history-tokens',str(horizon)))
            assert preview['slot_geometry']['context']==g['context'] and preview['remaining_positions_at_history']==g['context']-horizon
        finally:
            if proc.poll() is None:proc.send_signal(signal.SIGINT)
            rc=proc.wait(timeout=700)
            if rc:raise RuntimeError(f'launcher exited {rc}')
    after=json.loads(cli('--json','ram','status','--verify'))
    for c in after['catalogs']:
        for m in c['marks']:assert m['ram_present'] and m['sha256_verified'] and m['resident_pages']==m['total_pages']
    assert before['resident_file_bytes']==after['resident_file_bytes']
    (E/'actual-entry.json').write_text(json.dumps(dict(command=args,active=active,geometry=state['slot_geometry'],
        recovery=result,recover_cli_wall_ms=wall,active_marks=marks,known_id_replay=known,continued_from=back,remaining_at_1m=preview['remaining_positions_at_history'],
        after_normal_restore=after,offline_text=cli('ram','status','--verify')),ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
