"""Out-of-band path evidence. The paired timed plan never enables this sink."""
import json
from pathlib import Path

folder=None
seen=set()
def configure(path):
    global folder
    if folder!=path:
        seen.clear()
        folder=path

def hit(name,*signature):
    key=(name,signature)
    if key in seen:return
    seen.add(key)
    from sglang.srt.runtime_context import get_parallel
    rank=get_parallel().attn_cp_rank
    with (Path(folder)/f'modules{rank}.jsonl').open('a') as f:
        f.write(json.dumps([name,*signature])+'\n')
