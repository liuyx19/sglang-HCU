#!/usr/bin/env python3
"""Build a standalone X449F Apptainer directory from Git and release dependencies."""
import argparse,hashlib,io,json,os,re,shutil,subprocess,sys,tarfile,tempfile
from pathlib import Path
from fetch import ROOT,SPEC,require,checksum,download
CHUNK=4*1024*1024
HASH=re.compile(rb'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])')

def jwrite(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def assets(cache,offline):
    cache.mkdir(exist_ok=True,parents=True)
    chunks=[download(x,cache,offline) for x in SPEC['userspace']['parts']]
    return chunks,download(SPEC['headers'],cache,offline),download(SPEC['python_extensions'],cache,offline)

def decompress(chunks):
    cmd=['zstd','-q','-d','-c']
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
        import threading
        errors=[]
        def feed():
            try:
                with child.stdin:
                    for p in chunks:
                        with p.open('rb')as f:shutil.copyfileobj(f,child.stdin,CHUNK)
            except Exception as e:errors.append(e)
        worker=threading.Thread(target=feed,daemon=True)
        worker.start()
        try:
            yield from iter(lambda:child.stdout.read(CHUNK),b'')
            worker.join()
            if errors:raise errors[0]
            require(child.wait()==0,'zstd decompression failed')
        finally:
            if child.poll() is None:child.kill()

def unpack_dependencies(root,chunks):
    root.mkdir()
    count=0
    check=hashlib.sha256()
    # Exact content and size of every compressed chunk are checked before extraction.
    with subprocess.Popen(['tar','--extract','--file=-','--no-same-owner','--same-permissions','-C',root],stdin=subprocess.PIPE)as tar:
        with tar.stdin:
            for block in decompress(chunks):
                count+=len(block)
                require(count<=SPEC['userspace']['bytes'],'Extra data in dependency stream')
                tar.stdin.write(block)
                check.update(block)
            tar.stdin.write(bytes(1024))
        require(tar.wait()==0,'GNU tar could not extract the dependencies')
    require(count==SPEC['userspace']['bytes']and check.hexdigest()==SPEC['userspace']['sha256'],'Dependency stream checksum mismatch')
    require(not (root/'opt/ds41').exists() and not (root/'usr/local/lib/python3.10/dist-packages/sglang').exists(),'Unexpected pre-installed application')
    require((root/'opt/dtk').is_dir(),'Missing DTK')

def extract_files(p,root,names,prefix):
    seen=set()
    with tarfile.open(p,'r:gz')as tar:
        for m in tar:
            n=m.name
            require(m.isfile()and not m.issym()and n.startswith(prefix) and '..'not in Path(n).parts and n not in seen,n)
            if names is not None:require(n in names,n)
            dest=root/n
            require(dest.resolve().is_relative_to(root)and not dest.is_symlink(),n)
            dest.parent.mkdir(exist_ok=True,parents=True)
            with dest.open('xb')as out:shutil.copyfileobj(tar.extractfile(m),out)
            dest.chmod(0o755 if n.endswith('.so')else 0o644)
            if names is not None:require(checksum(dest)==names[n],n)
            seen.add(n)
    if names is not None:require(set(names)==seen,'Incomplete native Python support')
    else:require(len(seen)==SPEC['headers']['files'],'Incomplete HYTLASS headers')

def copy_sources(work):
    src=work/'checkout'
    ignore=shutil.ignore_patterns('*.so','*.pyc','*.pyo','__pycache__','.git','build')
    for k in ('deploy','kernels','runtime/ds41','python/sglang'):
        p=ROOT/k
        for f in p.rglob('*'):
            require(not f.is_symlink(),f'Unexpected symlink {f}')
        if k in ['python/sglang','runtime/ds41']:
            # Some production packages and the allocator helper have a real "build" directory.
            shutil.copytree(p,src/k,ignore=shutil.ignore_patterns('*.so','*.pyc','*.pyo','__pycache__'))
        elif k=='deploy':
            (src/k).mkdir(parents=True,exist_ok=True)
            for n in ['build-kernels.py','abi-gfx936.json','x449f.json']:shutil.copy2(p/n,src/k/n)
        else:shutil.copytree(p,src/k,ignore=ignore)
    rc=src/'runtime/ds41'
    require(checksum(rc/'manifest.json')==SPEC['runtime_manifest'],'Runtime manifest does not match release')
    manifest=json.loads((rc/'manifest.json').read_bytes())
    expect=set(manifest['files'])-set(k for k in manifest['files']if k.endswith('.so'))
    require({str(p.relative_to(rc))for p in rc.rglob('*')if p.is_file()}==expect|{'manifest.json'},'Use a clean source tree')
    for k in expect:require(checksum(rc/k)==manifest['files'][k],k)
    return src,manifest

def compile_from_tree(root,work,src,jobs):
    build=work/'compiled'
    build.mkdir()
    for k in ['scratch','tmp']: (work/k).mkdir()
    (work/'scratch/.x449f-compile-area').touch(exist_ok=False)
    flags=['apptainer','exec','--cleanenv','--containall','--no-mount','hostfs,bind-paths']
    env={k:v for k,v in os.environ.items()if not k.startswith(('APPTAINERENV_','SINGULARITYENV_'))}
    env.update(APPTAINERENV_HYTLASS_ROOT='/mnt/hytlass',APPTAINERENV_OMP_NUM_THREADS='1',APPTAINERENV_TMPDIR='/tmp')
    subprocess.run([*flags,'--pwd','/run/ds41','-B',str(src)+':/mnt:ro','-B',str(build)+':/run/ds41:rw',
                    '-B',str(work/'scratch')+':/experiment:rw','-B',str(work/'tmp')+':/tmp:rw',
                    root,'python3','-B','-u','/mnt/deploy/build-kernels.py','--jobs',str(jobs),'--build','/run/ds41'],env=env,check=True,cwd=work)
    return build

def install(root,work,src,build,manifest):
    rows=json.loads((build/'build-record.json').read_bytes())
    rc=src/'runtime/ds41'
    libraries={k for k in manifest['files']if k.endswith('.so')}
    require(len(rows)==len(libraries) and {q['path']for q in rows}=={'runtime/ds41/'+k for k in libraries},'Native library coverage failed')
    old_to_new={}
    for row in rows:
        k=row['path']
        relative=k[len('runtime/ds41/'):]
        require(row['status']=='ok' and checksum(build/k)==row['sha256'],k)
        require(not (src/k).exists(),k)
        (src/k).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(build/k,src/k)
        (src/k).chmod(0o755)
        old_to_new[manifest['files'][relative]]=row['sha256']
    # Relink the hash references of locally built extensions. No model arithmetic changes.
    originals={k:(rc/k).read_bytes() for k in manifest['files']if k not in libraries}
    for _ in range(len(originals)+1):
        updates={}
        for k,v in originals.items():
            new=HASH.sub(lambda m:old_to_new.get(m[0].decode(),m[0].decode()).encode(),v)
            h=hashlib.sha256(new).hexdigest()
            previous=manifest['files'][k]
            if h!=old_to_new.get(previous,previous):
                (rc/k).write_bytes(new)
                updates[previous]=h
        if not updates:break
        old_to_new.update(updates)
    else:raise ValueError('Cyclic digest dependencies')
    for k,h in manifest['files'].items():
        remapped=old_to_new.get(h,h)
        require(checksum(rc/k)==remapped,'Local hash chain '+k)
        manifest['files'][k]=remapped
    jwrite(rc/'manifest.json',manifest)
    package=src/'python/sglang'
    expected={str(x.relative_to(src/'python')):checksum(x) for x in package.rglob('*')if x.is_file()}
    require(len(expected)==SPEC['python_files']and hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()==SPEC['python_tree'],'Unexpected SGLang package contents')
    shutil.copytree(package,root/'usr/local/lib/python3.10/dist-packages/sglang')
    shutil.copytree(rc,root/'opt/ds41')
    print('Verifying runtime, Python imports and installed extension hashes...',flush=True)
    extra=['apptainer','exec','--cleanenv','--containall','--no-mount','hostfs,bind-paths','--pwd','/run/ds41',root,'python3','-B']
    subprocess.run([*extra,'/opt/ds41/bin/entrypoint.py','verify'],check=True,cwd=work)
    subprocess.run([*extra,'-c',"import sglang; import importlib.util as u; assert u.find_spec('sglang.launch_server'); print('SGLang',sglang.__file__)"],check=True,cwd=work)
    jwrite(work/'receipt.json',dict(version=SPEC['version'],tag=SPEC['tag'],compiler_verified=len(rows),
        identical=sum(int(row['identical'])for row in rows),installed_manifest=checksum(root/'opt/ds41/manifest.json'),
        release_manifest=SPEC['runtime_manifest'],python_files=len(expected),library_checks=rows))
    print('Build validated. Set IMAGE='+str(root),flush=True)
    print('Use build-image.py --pack-built with this work directory to finish packaging.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',type=Path,default=ROOT/'artifacts')
    ap.add_argument('--work',type=Path,help='New private directory on a Linux filesystem')
    ap.add_argument('--jobs',type=int,default=2)
    ap.add_argument('--offline',action='store_true')
    ap.add_argument('--download-only',action='store_true')
    a=ap.parse_args()
    os.umask(0o077)
    chunks,headers,py=assets(a.cache.expanduser().resolve(),a.offline)
    if a.download_only:
        print('Build dependencies downloaded and verified.')
        return
    require(a.work is not None and 1<=a.jobs<=32,'Set --work and --jobs 1..32')
    require(sys.platform.startswith('linux')and sys.version_info>=(3,10),'Linux and Python 3.10+ required')
    for exe in ['zstd','tar','apptainer']:require(shutil.which(exe),exe+' is required')
    work=a.work.expanduser().resolve()
    require(not work.exists()and not set(':,\n').intersection(str(work)),'Use a new directory with no bind delimiters')
    work.mkdir(parents=True,mode=0o700)
    require(shutil.disk_usage(work).free>=39*1024**3,'Insufficient free disk space')
    root=work/'X449F'
    src,manifest=copy_sources(work)
    extract_files(headers,src,None,'hytlass/')
    extract_files(py,src,SPEC['python_extensions']['files'],'python/sglang/')
    print('Extracting toolchain and libraries without a pre-installed SGLang or service...',flush=True)
    unpack_dependencies(root,chunks)
    build=compile_from_tree(root,work,src,a.jobs)
    install(root,work,src,build,manifest)

if __name__=='__main__':main()
