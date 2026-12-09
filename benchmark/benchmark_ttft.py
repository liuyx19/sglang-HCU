#!/usr/bin/env python3
"""Fixed input_ids and cold-prefix TTFT through the actual PD router."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import time
import urllib.request
from uuid import uuid4

POOL=(671,4787,13769,46012,54994,1060,270,41638,6397,603,35,8205,294,17229,3947,3345,7226,455,3287,304)
QUERY=(201,10375,28,1999,344,223,1002,940,223,1069,33,9361,418,270,1167,1353,603,7805,28)
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request_ids(length,index=8):
    return random.Random(410000+length*100+index).choices(POOL,k=length-len(QUERY))+list(QUERY)


def request(url,length,index=8):
    ids=request_ids(length,index)
    payload=dict(input_ids=ids,sampling_params=dict(temperature=0,max_new_tokens=16,ignore_eos=True),stream=True)
    original=json.dumps(payload,separators=(',',':')).encode()
    req=urllib.request.Request(url.rstrip('/')+'/generate',data=original,headers={'Content-Type':'application/json'})
    start=time.perf_counter()
    unique='scnet-m148-f1-'+uuid4().hex
    # Match the retained benchmark's Cold.open JSON decode/re-encode inside its timer.
    tagged=dict(json.loads(req.data),cache_salt=unique,extra_key=unique,rid=unique)
    req=urllib.request.Request(req.full_url,data=json.dumps(tagged,separators=(',',':')).encode(),headers=dict(req.header_items()))
    first=None;final=None
    with OPENER.open(req,timeout=1200) as response:
        for raw in response:
            line=raw.strip()
            if line==b'data: [DONE]':break
            if not line.startswith(b'data: '):continue
            event=json.loads(line[6:])
            if first is None and event.get('output_ids'):first=time.perf_counter()
            final=event
    end=time.perf_counter()
    assert first is not None and final is not None,'Missing streamed tokens'
    meta=final.get('meta_info',{})
    result=dict(length=length,index=index,ttft_ms=(first-start)*1000,e2e_ms=(end-start)*1000,
        request_sha256=hashlib.sha256(original).hexdigest(),
        ids_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
        prompt_tokens=meta.get('prompt_tokens'),cached_tokens=meta.get('cached_tokens'),
        completion_tokens=meta.get('completion_tokens'),finish_reason=meta.get('finish_reason'),
        output_ids=final.get('output_ids'),text=final.get('text'))
    assert result['prompt_tokens']==length and result['cached_tokens']==0,result
    assert len(result['output_ids'])==result['completion_tokens']==16,result
    assert result['finish_reason']=={'type':'length','length':16},result
    if index==8:assert result['output_ids'][0]==223,result
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',required=True)
    p.add_argument('--lengths',nargs='+',type=int,default=[130000,260000])
    p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--repeats',type=int,default=11)
    p.add_argument('--index',type=int,default=8)
    p.add_argument('--output',type=Path,default=Path('ttft-results.json'))
    a=p.parse_args();rows=[]
    for n in a.lengths:
        for i in range(a.warmup+a.repeats):
            r=request(a.url,n,a.index);r.update(warmup=i<a.warmup,repeat=i)
            rows.append(r)
            a.output.write_text(json.dumps(dict(status='running',samples=rows),indent=2),encoding='utf8')
            print(n,'warmup' if r['warmup'] else 'measured',i,f"TTFT={r['ttft_ms']:.2f}ms",'cached=0',flush=True)
    metrics={str(n):dict(median_ttft_ms=median(r['ttft_ms'] for r in rows if r['length']==n and not r['warmup']),
                         samples=sum(r['length']==n and not r['warmup'] for r in rows)) for n in a.lengths}
    a.output.write_text(json.dumps(dict(status='complete',version='ttft-a232ce99b6',cases=metrics,samples=rows),indent=2),encoding='utf8')
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':main()
