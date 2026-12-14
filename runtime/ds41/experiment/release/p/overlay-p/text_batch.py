"""Share one BPE worker across single texts and mixed batches."""
from functools import lru_cache
import time

TOKENIZER=None
TABLE=None
ADDED=()

def initialize(path,cpus=()):
    import os
    from pathlib import Path
    import json
    from tokenizers import Tokenizer
    from text_partition import bpe_boundaries
    global TOKENIZER,TABLE,ADDED
    if cpus:os.sched_setaffinity(0,cpus)
    os.environ['RAYON_NUM_THREADS']=str(max(1,min(16,len(cpus) or 16)))
    os.environ['TOKENIZERS_PARALLELISM']='true'
    TOKENIZER=Tokenizer.from_file(path)
    TABLE=bpe_boundaries(path)
    info=json.loads(Path(path).read_bytes())
    ADDED=tuple(r['content'] for r in info['added_tokens'] if r['content'])

def encode(texts,lanes=16):
    from text_partition import independent_chunks
    single=isinstance(texts,str)
    texts=[texts] if single else texts
    n=sum(map(len,texts));items=[];ends=[];started=time.perf_counter()
    for text in texts:
        # An independent string in a batch already supplies parallelism. Give
        # a longer member more lanes in proportion to its share of the work.
        parts=min(lanes,max(1,round(len(text)*lanes/max(1,n))),max(1,len(text)//768))
        chunks=(independent_chunks(text,parts,ADDED,TABLE) if TABLE is not None and parts>1 else None) or [text]
        items.extend(chunks);ends.append(len(items))
    if len(items)==1:
        ids=[TOKENIZER.encode(items[0],add_special_tokens=True).ids]
    else:
        rows=TOKENIZER.encode_batch(items,add_special_tokens=True)
        ids=[];prev=0
        for end in ends:
            ids.append(rows[prev].ids if end==prev+1 else [v for row in rows[prev:end] for v in row.ids])
            prev=end
    return (ids[0] if single else ids),len(items),(time.perf_counter()-started)*1000
