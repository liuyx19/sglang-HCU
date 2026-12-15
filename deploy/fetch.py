#!/usr/bin/env python3
"""Fetch only external dependencies required for a clean local build."""
import argparse,hashlib,json,os,sys,time,urllib.request,urllib.error,http.client
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if os.name=='nt' and not str(ROOT).startswith('\\\\?\\'):
    ROOT=Path('\\\\?\\'+str(ROOT))
META=ROOT/'deploy/x449f.json'
SPEC=json.loads(META.read_bytes())
URL='https://github.com/liuyx19/sglang-HCU/releases/download/'+SPEC['tag']+'/'
BLOCK=4*1024*1024

def require(ok,msg):
    if not ok:raise RuntimeError(str(msg))
def checksum(path):
    d=hashlib.sha256()
    with path.open('rb')as src:
        for part in iter(lambda:src.read(BLOCK),b''):d.update(part)
    return d.hexdigest()
def same(path,item):
    return path.is_file()and path.stat().st_size==item['bytes'] and checksum(path)==item['sha256']
def download(item,cache,offline=False):
    name=item['file']
    require(Path(name).name==name and name not in ('','.','..'),name)
    target=cache/name
    if same(target,item):return target
    require(not target.exists(),f'Existing file differs from manifest: {target}')
    require(not offline,f'Missing asset in offline mode: {name}')
    tmp=cache/(name+'.partial')
    require(not tmp.is_symlink(),tmp)
    for retry in range(5):
        try:
            start=tmp.stat().st_size if tmp.is_file() else 0
            if start>=item['bytes']:start=0
            print(f'Fetching {name} from byte {start}',flush=True)
            req=urllib.request.Request(URL+name,headers={'User-Agent':'sglang-hcu-x449f','Accept-Encoding':'identity'})
            if start:req.add_header('Range',f'bytes={start}-')
            with urllib.request.urlopen(req,timeout=120) as data:
                partial=data.status==206
                if partial:
                    require(data.headers['Content-Range'].startswith(f'bytes {start}-'),'bad range')
                with tmp.open('ab'if partial else 'wb')as f:
                    for part in iter(lambda:data.read(BLOCK),b''):
                        f.write(part);require(f.tell()<=item['bytes'],name)
            require(same(tmp,item),f'Checksum mismatch for {name}')
            tmp.replace(target);return target
        except (OSError,RuntimeError,http.client.HTTPException) as e:
            if retry==4:raise
            print('Retry',retry+1,str(e)[:90],file=sys.stderr);time.sleep(2**retry)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--cache',type=Path,default=ROOT/'artifacts')
    a=p.parse_args()
    cache=a.cache.expanduser().resolve()
    cache.mkdir(parents=True,exist_ok=True)
    assets=SPEC['userspace']['parts']+[SPEC['headers'],SPEC['python_extensions']]
    for item in assets:
        download(item,cache,a.offline)
    print('Verified',len(assets),'build dependencies in',cache)
if __name__=='__main__':main()
