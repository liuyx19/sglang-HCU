"""Runtime selection is changed only while the PD workers are idle."""
import json
import os
import time
from pathlib import Path
ROLE=os.environ.get('XP_ROLE','')
FILE=Path(os.environ['XP_CONTROL']) if os.environ.get('XP_CONTROL') else None
LAST=-1.0
CFG={'run':'startup','chat':0,'overlap':False,'profile':False,'injection':'bounded'}
def cfg():
    global LAST,CFG
    t=time.monotonic()
    if t-LAST>.65 and FILE:
        try:
            x=json.loads(FILE.read_bytes())
            if x.get('chat') in (0,1) and isinstance(x['run'],str) and x['injection'] in ('bounded','compact','adaptive','projection'):
                CFG=x
        except (OSError,ValueError,KeyError):
            pass
        LAST=t
    return CFG

def log(kind,**v):
    os.write(1,('XP_'+kind+' '+json.dumps(v,separators=(',',':'))+'\n').encode())


_MAP=None
def policy(idx=0):
    global _MAP
    if _MAP is None:
        import mmap
        with FILE.with_name("policy.bin").open("rb") as fd:
            _MAP=mmap.mmap(fd.fileno(),4096,access=mmap.ACCESS_READ)
    return _MAP[idx]
