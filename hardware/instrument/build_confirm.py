from pathlib import Path
import json,subprocess,hashlib
d=Path(__file__).resolve().parent
cmd=[str(d/'confirm.cpp') if i==str(d/'local.cpp') else str(d/'confirm') if i==str(d/'local') else i for i in json.loads((d/'local-build.json').read_bytes())['command']]
subprocess.run(cmd,check=True);(d/'confirm-build.json').write_text(json.dumps(dict(command=cmd,files={p:hashlib.sha256((d/p).read_bytes()).hexdigest() for p in ('local_support.hpp','local.cpp','confirm.cpp','confirm')}),indent=2)+'\n')
