#!/usr/bin/env python3
"""Fetch a verified X449F runtime and install checkout-local native extensions."""
import argparse,base64,hashlib,io,json,os,shutil,subprocess,sys,tarfile,tempfile,time,urllib.request,urllib.error
from pathlib import Path,PurePosixPath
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
        except (OSError,RuntimeError) as e:
            if retry==4:raise
            print('Retry',retry+1,str(e)[:90],file=sys.stderr);time.sleep(2**retry)
def native(asset):
    needed=SPEC['native']['files'];seen=set()
    with tarfile.open(asset,'r:gz')as ar:
        for obj in ar:
            name=obj.name
            require(name in needed and name not in seen and obj.isfile() and name.endswith('.so'),name)
            dest=ROOT/name
            require(not dest.is_symlink() and ROOT in dest.resolve().parents and '..' not in PurePosixPath(name).parts,name)
            seen.add(name)
            if dest.exists():
                require(checksum(dest)==needed[name],f'Refusing to replace modified native file {name}');continue
            dest.parent.mkdir(exist_ok=True,parents=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False)as tmp:
                shutil.copyfileobj(ar.extractfile(obj),tmp,length=BLOCK)
            tmp=Path(tmp.name)
            require(checksum(tmp)==needed[name],name)
            tmp.chmod(0o755);tmp.replace(dest)
    require(seen==set(needed),'Missing native files')
    print('Installed and verified',len(seen),'native binaries')
def checkout():
    rt=ROOT/'runtime/ds41';fp=rt/'manifest.json'
    require(checksum(fp)==SPEC['runtime_manifest'],fp)
    for name,digest in json.loads(fp.read_bytes())['files'].items():
        require(checksum(rt/name)==digest,name)
    py=ROOT/'python'
    entries={p.relative_to(py).as_posix():checksum(p) for p in (py/'sglang').rglob('*')
             if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.pyo')}
    require(len(entries)==SPEC['python_files'],'Use a clean release checkout (unexpected files in python/sglang)')
    require(hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest()==SPEC['python_tree'],
            'SGLang source checksum mismatch. Check for local edits and automatic CRLF conversions.')
    print('Checkout OK',len(entries),'SGLang files, release manifest',SPEC['runtime_manifest'])
def image(cache,local,offline):
    info=SPEC['image']
    target=Path(local).expanduser().resolve() if local else cache/info['file']
    if same(target,info):return target
    require(not local and not target.exists(),f'Provided SIF missing or failed SHA-256: {target}')
    require(info.get('parts'),'Use --sif /path/to/sglang_0.5.18_X449F_pd.sif for offline deployment')
    chunks=[download(v,cache,offline)for v in info['parts']]
    tmp=target.with_suffix('.sif.tmp')
    require(not tmp.is_symlink(),tmp)
    with tmp.open('wb')as dst:
        for chunk in chunks:
            with chunk.open('rb')as f:shutil.copyfileobj(f,dst,length=BLOCK)
    require(same(tmp,info),'Combined SIF does not match the release')
    tmp.replace(target)
    return target
def filesystem(sif,cache):
    if not shutil.which('unsquashfs'):raise RuntimeError('Install squashfs-tools with unsquashfs first')
    path=cache/'rootfs-X449F'
    marker=cache/'rootfs-X449F.sha256'
    ident=SPEC['image']['sha256']
    if path.exists():
        require(marker.exists()and marker.read_text().strip()==ident and
                checksum(path/'opt/ds41/manifest.json')==SPEC['runtime_manifest'],
                'An unrelated or incomplete rootfs exists. Use a fresh --cache path.')
        return path
    offset=SPEC['image']['offset']
    with sif.open('rb')as src:src.seek(offset);require(src.read(4)==b'hsqs','Invalid SIF rootfs offset')
    work=Path(tempfile.mkdtemp(prefix='image-',dir=cache))
    args=['unsquashfs','-no-progress','-d',str(work/'rootfs')]
    help_text=subprocess.run(['unsquashfs','-help'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT).stdout
    if b'offset' in help_text or b'o[ffset]' in help_text:
        subprocess.run(args+['-o',str(offset),str(sif)],check=True)
    else:
        with sif.open('rb')as src,(work/'root.sq').open('xb')as out:
            src.seek(offset);shutil.copyfileobj(src,out,length=BLOCK)
        subprocess.run(args+[str(work/'root.sq')],check=True)
        (work/'root.sq').unlink()
    require(checksum(work/'rootfs/opt/ds41/manifest.json')==SPEC['runtime_manifest'],'Invalid rootfs')
    (work/'rootfs').rename(path);work.rmdir();marker.write_text(ident+'\n')
    return path
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=ROOT/'artifacts')
    parser.add_argument('--offline',action='store_true',help='Only use already downloaded files')
    parser.add_argument('--sif',help='Use a locally supplied X449F SIF; check against the release manifest')
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument('--source',action='store_true',help='Unpack userspace and run local Python sources with official binaries')
    choice.add_argument('--native-only',action='store_true',help='Install just the checkout extensions and verify the code')
    a=parser.parse_args();cache=a.cache.expanduser().resolve();cache.mkdir(exist_ok=True,parents=True)
    if a.native_only or a.source:
        native(download(SPEC['native'],cache,a.offline));checkout()
        if a.native_only:return
    path=image(cache,a.sif,a.offline)
    if a.source:
        path=filesystem(path,cache)
        print('X449F_SOURCE='+str(ROOT))
    print('IMAGE='+str(path))
if __name__=='__main__':
    try:main()
    except (OSError,RuntimeError,subprocess.CalledProcessError)as e:
        print('Installation stopped:',e,file=sys.stderr)
        sys.exit(1)
