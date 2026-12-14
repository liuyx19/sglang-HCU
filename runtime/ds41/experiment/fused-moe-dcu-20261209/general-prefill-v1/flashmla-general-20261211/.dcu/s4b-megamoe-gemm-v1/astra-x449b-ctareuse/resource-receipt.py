from pathlib import Path
import sys,json
p=Path(__file__).resolve().parent;sys.path.insert(0,str(p.parent))
from analyze_binary import inspect
r=inspect(p/'mega.so')
(p/'compiled-resources.json').write_text(json.dumps({p.name:r},indent=2))
print([[z['vgpr_count'],z['vgpr_spill_count'],z['sgpr_spill_count'],z['private_segment_fixed_size']] for z in r['kernels']])
assert all(z['vgpr_count']<=256 and z['wavefront_size']==64 and z['group_segment_fixed_size']+16384<=65536 for z in r['kernels'])
