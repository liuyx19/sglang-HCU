#!/usr/bin/env python3
"""Build an X449F SIF locally from the checked-out source and dependency cache."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
from fetch import ROOT, SPEC, checksum, require

def clean_env():
    return {k:v for k,v in os.environ.items() if not k.startswith(('APPTAINERENV_', 'SINGULARITYENV_'))
            and k not in ('APPTAINER_BIND','APPTAINER_BINDPATH','SINGULARITY_BIND','SINGULARITY_BINDPATH')}

def verify(path, cwd):
    base=['apptainer','exec','--cleanenv','--containall','--no-mount','hostfs,bind-paths',
          '--pwd','/run/ds41',str(path),'python3','-B']
    for args in [['/opt/ds41/bin/entrypoint.py','verify'],
                 ['-c',"import importlib.util as m, sglang; assert m.find_spec('sglang.launch_server'); print(sglang.__file__)"]]:
        subprocess.run(base+args,env=clean_env(),cwd=cwd,check=True)

def pack(work, jobs, squash):
    root=work/'X449F'
    receipt=json.loads((work/'receipt.json').read_bytes())
    require(root.is_dir() and not root.is_symlink(),'Missing locally built root')
    require(receipt['release_manifest']==SPEC['runtime_manifest'] and receipt['version']==SPEC['version']
            and receipt['tag']==SPEC['tag'] and receipt['compiler_verified']==len(SPEC['compiled_library_reference']),'Incompatible build receipt')
    require(receipt['installed_manifest']==checksum(root/'opt/ds41/manifest.json'),'Installed manifest mismatch')
    require(shutil.disk_usage(work).free>=22*1024**3,'Reserve 22 GiB to package the built root')
    final=work/'sglang_0.5.18_X449F_pd.sif'
    sums=final.with_suffix('.sif.sha256')
    tmp=work/('.local-image-%d'%os.getpid())
    require(not final.exists() and not sums.exists(),'Image or checksum already exists')
    tmp.mkdir(mode=0o700)
    sq=tmp/'local.squashfs'
    part=tmp/'local.sif'
    try:
        print('Packing the locally built filesystem...',flush=True)
        subprocess.run([squash,root,sq,'-noappend','-no-progress','-all-root','-processors',str(jobs)],check=True)
        for args in [['new',part],['add','--datatype','6','--groupid','1','--filename','ds41-release.json',part,root/'opt/ds41/release.json'],
                     ['add','--datatype','4','--groupid','1','--partarch','2','--partfs','1','--parttype','2',part,sq],
                     ['list',part]]:
            subprocess.run(['apptainer','sif',*args],check=True,env=clean_env())
        verify(part,work)
        digest=checksum(part)
        with sums.open('x',encoding='ascii') as fp:
            fp.write(digest+'  '+final.name+'\n')
        part.rename(final)
        print('Verified image. Set IMAGE='+str(final),flush=True)
        print('SHA-256 '+digest,flush=True)
    finally:
        for f in [sq,part]:
            if f.is_file() and not f.is_symlink():
                f.unlink()
        if not any(tmp.iterdir()):
            tmp.rmdir()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,help='New build directory on Linux')
    p.add_argument('--cache',type=Path,default=ROOT/'artifacts')
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--offline',action='store_true')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--download-only',action='store_true')
    mode.add_argument('--pack-built',action='store_true',help='Finish a previous successful build-from-source.py run in --work')
    a=p.parse_args()
    os.umask(0o077)
    cmd=[sys.executable,'-B',str(ROOT/'deploy/build-from-source.py'),'--cache',str(a.cache.expanduser().resolve())]
    if a.offline:cmd+=['--offline']
    if a.download_only:
        subprocess.run(cmd+['--download-only'],check=True)
        return
    require(sys.platform.startswith('linux') and sys.version_info>=(3,10),'Requires Linux and Python 3.10+')
    require(a.work is not None and 1<=a.jobs<=32,'Choose --work and from 1 to 32 jobs')
    work=a.work.expanduser().resolve()
    require(not set(':,\n').intersection(str(work)),'Use paths without bind delimiters')
    squash=shutil.which('mksquashfs') or '/usr/sbin/mksquashfs'
    require(os.access(squash,os.X_OK) and shutil.which('apptainer'),'Install squashfs-tools and Apptainer')
    if not a.pack_built:
        require(not work.exists(),'Choose a new --work for a clean build')
        work.parent.mkdir(parents=True,exist_ok=True)
        require(shutil.disk_usage(work.parent).free>=66*1024**3,'Reserve 66 GiB in the build directory, plus the cache')
        subprocess.run(cmd+['--work',str(work),'--jobs',str(a.jobs)],env=clean_env(),check=True)
    pack(work,a.jobs,squash)

if __name__=='__main__':main()
