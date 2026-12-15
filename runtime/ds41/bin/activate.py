#!/usr/bin/env python3
"""Qualify the exact X449F plan for a new P worker before opening to clients."""
import argparse,copy,fcntl,hashlib,json,mmap,os,secrets,struct,sys,time,urllib.request
from pathlib import Path
root=Path('/experiment')
run=root/'release/activation'
ctl=root/'release/controls'
config=root/'release'
read=lambda p: json.loads(p.read_bytes())
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
http=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def write(p,obj):
    t=p.with_suffix('.next')
    t.write_text(json.dumps(obj,separators=(',',':')))
    t.replace(p)

def publish(value):
    t=ctl/'plan.next'
    t.write_text(json.dumps(value,separators=(',',':')))
    with (ctl/'suite-control.bin').open('r+b') as f, mmap.mmap(f.fileno(),4096) as mm:
        e=struct.unpack_from('<Q',mm,8)[0]
        mm[0]=0
        t.replace(ctl/'suite-plan.json')
        struct.pack_into('<Q',mm,8,e+1)
        mm[0]=3
        mm.flush()

def configure(label,*,dg=False,warm=False,op=None):
    p=read(config/'warm.json')
    p.update(name=run.name+'-'+label,symhandoff=False,compact_terminal_rows=False)
    if dg:p['candidate']='DG-THREE'
    p['flashmla_r20'].update(allow_library_load=warm,library_ack=str(run/'flash-ready') if warm else None)
    s=p['fused_expert']
    s.update(sample=label,allow_library_load=warm,allow_lazy_pack=warm,
        paired_timing=not(warm or op),record_visits=False,direct_diagnostic=bool(op or warm),
        audit_dir=str(run),direct_audit_dir=str(run),record_consumption_receipts=False)
    for k in ('direct_control','general_witness','handoff_verify'):s.pop(k,None)
    if op:
        s['direct_control']=dict(op=op,transition=run.name+'-'+label)
        if op=='enable':s['direct_control']['expected_layers']=list(range(21))
    publish(p)

def stage(role):
    policy=config/'policy.bin'
    live=read(config/'production.json')
    if role=='p':
        run.mkdir(parents=True,exist_ok=True)
        (ctl/'suite-control.bin').write_bytes(bytes(4096))
        policy.write_bytes(bytes(4096))
        write(config/'live.json',dict(live,run='init'))
        configure('boot',dg=True,warm=True)
    elif role=='d':
        policy.write_bytes(bytes([0, 2, 1, 3, 3, 1, 0, 0])+bytes(4088))
        write(config/'live.json',live)

def api(url,endpoint,body=None,timeout=12):
    with http.open(urllib.request.Request(url+endpoint,data=body),timeout=timeout) as r:
        assert r.status==200
        return r.read()

def wait_ready(router,pid):
    last=None
    end=time.monotonic()+2100
    while time.monotonic()<end:
        if pid and os.getppid()!=pid:raise RuntimeError('Prefill process exited')
        try:
            workers=json.loads(api(router,'/workers'))['workers']
            if len(workers)==2 and all(w['is_healthy'] and w.get('model_id')=='ds41-pd'for w in workers):
                urls=[w['url'].rstrip('/')for w in workers]
                info=[json.loads(api(u,'/server_info')) for u in urls]
                if sorted(a.get('mem_fraction_static',0) for a in info)==[.85,.86] and all(
                        a['status']=='ready' and a['tp_size']==8 and a['context_length']==1048576 and
                        a['speculative_algorithm']=='DSPARK' and a['speculative_dspark_block_size']==5
                        and a['speculative_num_draft_tokens']==6 for a in info):
                    idle(urls)
                    return urls
        except (OSError,ValueError,TimeoutError,KeyError) as e:last=str(e)
        time.sleep(4)
    raise TimeoutError('No matching healthy P8/D8 pair: '+str(last))

def idle(urls):
    for _ in range(150):
        if not any(a['num_running_reqs'] or a['num_waiting_reqs'] for url in urls
                   for a in json.loads(api(url,'/v1/loads'))['loads']):return
        time.sleep(.2)
    raise RuntimeError('Bootstrap needs an idle PD pair')

def request(router,urls,label,n):
    # Synthetic, non-sensitive data. No request fixtures or model weights in the image.
    seed=secrets.randbelow(997)
    ids=[1024+((seed+1543*i)%23571) for i in range(n)]
    value=dict(input_ids=ids,stream=True,cache_salt=secrets.token_hex(16),extra_key=secrets.token_hex(16),
               sampling_params=dict(temperature=0,max_new_tokens=16,ignore_eos=True))
    req=urllib.request.Request(router+'/generate',data=json.dumps(value).encode(),
                               headers={'Content-Type':'application/json'})
    done=False
    last={}
    with http.open(req,timeout=480)as rsp:
        for line in rsp:
            if not line.startswith(b'data:'):continue
            event=line[5:].strip()
            if event==b'[DONE]':done=True;break
            last=json.loads(event)
            if last.get('error'):raise RuntimeError(label+' failed')
    meta=last.get('meta_info',{})
    if not done or meta.get('prompt_tokens')!=n or meta.get('completion_tokens')!=16:
        raise RuntimeError('Incomplete bootstrap at '+label)
    idle(urls)
    print('X449F warmup',label,n,flush=True)

def main(router,pid):
    urls=wait_ready(router,pid)
    target=read(config/'selected.json')
    expected=sha(config/'selected.json')
    request(router,urls,'boot',130000)
    for label,n,op in [('prime',130000,None),('arm',130000,'arm'),('all-trained',260000,None),
                        ('tail-trained',130000,None),('general-placement',4096,None),('enable',130000,'enable')]:
        configure(label,warm=op!='enable',op=op)
        request(router,urls,label,n)
        if op:
            votes=[read(run/'control'/(run.name+'-'+label)/('rank%d.json'%r)) for r in range(8)]
            assert [v['rank'] for v in votes]==list(range(8))
    assert all(v['receipt']['enabled'] for v in votes)
    warm=copy.deepcopy(target)
    ack=run/'flash-ack'
    warm['flashmla_r20'].update(allow_library_load=True,library_ack=str(ack))
    publish(warm)
    request(router,urls,'flash',4096)
    fvotes=[read(ack/('rank%d.json'%r)) for r in range(8)]
    assert all(v['library_sha256']==target['flashmla_r20']['library_sha256'] and
               v['library']==target['flashmla_r20']['library'] for v in fvotes)
    publish(target)
    assert sha(ctl/'suite-plan.json')==expected
    with (config/'policy.bin').open('r+b')as f,mmap.mmap(f.fileno(),4096)as m:
        m[:8]=bytes([0, 2, 1, 3, 3, 1, 63, 0])
        m.flush()
    write(config/'live.json',read(config/'production.json'))
    time.sleep(1.1)
    request(router,urls,'active',65011)
    for url in urls:
        assert b'Cache flushed.' in api(url,'/flush_cache?timeout=20',b'',timeout=45)
    idle(urls)
    summary=dict(version='X449F',active=True,plan=expected,expert=len(votes),flash=len(fvotes),
                 policy=[0, 2, 1, 3, 3, 1, 63, 0],decode_policy=[0, 2, 1, 3, 3, 1, 0, 0],worker_pid=pid)
    write(Path('/run/ds41/ready.json'),summary)
    print('X449F_READY',json.dumps(summary),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('router')
    parser.add_argument('pid',type=int)
    args=parser.parse_args()
    try:main(args.router.rstrip('/'),args.pid)
    except BaseException as error:
        write(Path('/run/ds41/failed.json'),dict(version='X449F',error=str(error)[:400]))
        # Fail closed. Do not silently serve a partially activated plan.
        if os.getppid()==args.pid:
            import signal
            os.kill(args.pid,signal.SIGTERM)
        raise
