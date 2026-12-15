#!/usr/bin/env python3
"""Compile the source-available X449F extensions for gfx936 using the pinned DTK."""
from pathlib import Path
import argparse,hashlib,os,shutil,json,subprocess,sys,struct,re,concurrent.futures
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
K=ROOT/'kernels'
SPEC=json.loads((ROOT/'deploy/x449f.json').read_bytes())
LIB={k:v for k,v in SPEC['compiled_library_reference'].items() if k.startswith('runtime/ds41/')}
torch=Path('/usr/local/lib/python3.10/dist-packages/torch')
vendor=torch.parent/'megamoe/dcu_megamoe_opt'
hytlass=Path(os.environ.get('HYTLASS_ROOT','/tmp/hytlass'))
hipcc='/opt/dtk/bin/hipcc'
def fingerprint(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()

def elf_units(data):
    for match in re.finditer(b'\x7fELF\x02\x01',data):
        base=match.start()
        if base+64>len(data):continue
        offset=base+struct.unpack_from('<Q',data,base+40)[0]
        size,n,ix=struct.unpack_from('<HHH',data,base+58)
        if size!=64 or ix>=n or offset+n*size>len(data):continue
        section=offset+ix*size
        start=base+struct.unpack_from('<Q',data,section+24)[0]
        if not (base<=start<len(data)):continue
        machine=struct.unpack_from('<H',data,base+18)[0]
        entry={'machine':machine}
        for i in range(n):
            k,kind,flags,addr,count=struct.unpack_from('<IIQ8xQQ',data,offset+i*size)
            if kind!=1 or not count:continue
            key=data[start+k:data.index(b'\0',start+k)].decode()
            if flags&4 or key in {'.rodata','.data','.data.rel.ro','.init_array','.fini_array','.bss'}:
                value=data[base+addr:base+addr+count]
                if len(value)!=count:raise ValueError('Invalid ELF')
                entry[key]=hashlib.sha256(value).hexdigest()
        if '.text' in entry:yield entry
def signature(p):
    return list(elf_units(p.read_bytes()))

def public_symbols(p):
    lines=subprocess.check_output(['nm','-D','--defined-only',p],text=True).splitlines()
    return sorted(f[2] for f in (line.split() for line in lines) if len(f)>2 and f[1]=='T'and not f[2].startswith('_Z'))

def tasks(build):
    moe=build/'moe'
    if not moe.exists():shutil.copytree(K/'ops/moe',moe)
    subprocess.run([sys.executable,'-B',moe/'generate.py',vendor/'csrc/kernels/w4a8_gemm.cu'],check=True,cwd=moe)
    # Preserve compiler source locations for deterministic __FILE__ strings.
    stage=Path('/experiment')
    if not (stage/'.x449f-compile-area').is_file():raise RuntimeError('Use deploy/build-from-source.py to create an isolated build area')
    def mapped(name,folder):
        root=stage/name
        if not root.exists():shutil.copytree(folder,root)
        return root
    cp8=mapped('x449f-20261214/flash5',K/'flashmla-cp8')
    radix=mapped('fused-moe-dcu-20261209/general-prefill-v1/flashmla-general-20261211/.dcu/candidates/upstream',K/'flashmla-radix')
    flash=mapped('flashmla-flow-20261203/suite-732acb52ab/rescale-fragments/source',K/'flashmla')
    if not (flash/'csrc').exists():(flash/'include').rename(flash/'csrc')
    if not (flash/'probe.cu').exists():(flash/'prefill.cu').rename(flash/'probe.cu')
    gather=mapped('rope',K/'ops/prefill')
    if not (gather/'rope_store.cu').exists():(gather/'rope-gather.cu').rename(gather/'rope_store.cu')
    guard=mapped('gm05-megagate-20261208/allocator-guard-cb423c2db10a4475/source',K/'allocator')
    (moe/'seven_comm.hip').write_text((K/'ops/moe/seven_comm.hip').read_text()+'\n'+(K/'ops/moe/m150_ipc.cpp').read_text())
    outputs={}
    def add(tail,directory,cmd):
        keys=[k for k in LIB if k.endswith('/'+tail)]
        if len(keys)!=1 or keys[0] in outputs:raise RuntimeError('Nonunique target '+tail)
        outputs[keys[0]]=(directory,cmd)
    def hip(tail,path,args=(),source=None):
        add(tail,path.parent,[hipcc,'--offload-arch=gfx936','-O3','-std=c++17','-shared','-fPIC','-x','hip',*args,source or path.name,'-o'])
    hip('mega.so',K/'megamoe/mega.hip')
    hip('mega_gate.so',K/'megagate/mega_gate.hip')
    hip('build-b3635fe7f8371343/gate.so',K/'symhandoff/mega_gate.hip')
    def dg(tail,path,defines):
        add(tail,path.parent,[hipcc,'-std=c++17','-O3','--offload-arch=gfx936',*['-D'+k for k in defines],'-fPIC','-shared','-fvisibility=hidden',path.name,'-ldl','-o'])
    dg('mhc.so',K/'symhandoff/mhc.hip',['DG_NEW_CONSUMER=1','DG_SHIFTED4=1','deepgemm=dg_symhandoff'])
    for v in [0,1]:
        dg('mhc-consumer-ee5e57e521d116d0/mhc-0-%d.so'%v,K/'deepgemm/mhc/mhc.hip',['DS41_DEEPGEMM_LIBRARY="/usr/local/lib/python3.10/dist-packages/deepgemm/_k_gfx936.cpython-310-x86_64-linux-gnu.so"','DG_NEW_CONSUMER=%d'%v,'DG_SHIFTED4=1','deepgemm=dg_native_main_mhc_%d'%v])
    for p,v in [(0,0),(0,4),(8,0),(8,4),(8,5)]:
        defs=['DG_LDS_PAD=%d'%p,'DG_SHIFTED4=%d'%int(v>=4),'DG_SPLIT_FAST=0','DG_WAVE4=%d'%int(v==5),'DG_REDUCE=%d'%int(v!=0),'deepgemm=dg_mhc_p%d_v%d'%(p,v)]
        dg('build-a7bfcf1ba11fadf2/mhc-%d-%d.so'%(p,v),K/'deepgemm/mhc-variants/mhc.hip',defs)
    hip('score.so',K/'deepgemm/score/score.hip')
    for name,out in [('p2_routes','p2_routes-a7001e915386eb13'),('p3_down','p3_down-299ed77165da2920'),*[(v,v)for v in ['gate','down','peer_probe','direct_gate','r1_down','r2_down','seven_comm','seven_return','wave_swiglu','down_return']]]:
        hip(('kernels/' if name=='gate'else '')+out+'.so',moe/(name+'.hip'),['-I'+str(vendor/'include')])
    ops=K/'ops'
    incl=['-I'+str(torch/'include'),'-I'+str(torch/'include/torch/csrc/api/include'),'-I/usr/include/python3.10']
    for n in ['m4_native_score','m67_l20_score']:
        hip(n+'.so',ops/'indexer-score/native_score.cu')
    for n,t,s in [('m13_native_topk_1024',1024,0),('m13_native_topk_512',512,0),('m19_topk_1024_4096',1024,4096),('m19_topk_1024_8192',1024,8192),('m67_l20_topk',1024,4096)]:
        hip(n+'.so',ops/('indexer-topk-samples' if s else 'indexer-topk')/'native_topk.cu',['-DSCNET_M8_THREADS='+str(t),'-DSCNET_M14_SAMPLES='+str(s)])
    for tail,source in [('m67_rope_store.so','rope-store/rope_store.cu'),('m80_extra.so','prefill/rope-gather.cu'),('quantize.so','prefill/quantize.cu'),('packed-weights.so','prefill/stats.cu')]:
        hip(tail,(gather/'rope_store.cu' if tail=='m80_extra.so' else ops/source),incl+(['-DSCNET_WEIGHT=1','-DSCNET_INPUT=0']if tail=='packed-weights.so'else []))
    name='_d41_native_allocator_guard_321852a9feed1623'
    add(name+'.so',guard,['c++','-DTORCH_EXTENSION_NAME='+name,'-DTORCH_API_INCLUDE_EXTENSION_H','-I'+str(guard),'-I/opt/dtk/hip/include',*[s for x in incl for s in ['-isystem',x[2:]]],'-fPIC','-std=c++17','-O2','-std=c++17','-DUSE_ROCM=1','-c',str(guard/'native_guard.cpp'),'-o',str(build/'native_guard.o'),'-D__HIP_PLATFORM_AMD__=1','-DUSE_ROCM=1','-DHIPBLAS_V2','-DPYTORCH_DTK_VERSION=260400','-fPIC','--link--','c++',str(build/'native_guard.o'),'-shared','-L'+str(torch/'lib'),'-Wl,-rpath,'+str(torch/'lib'),'-lc10_hip','-ltorch_hip','-lc10','-ltorch_cpu','-ltorch','-ltorch_python','-o'])
    for n,flag in [('libcp8_pack','CP8_PACK_OUT=1'),('libcp8_csa','CP8_ORDER=save'),('libcp8_replay','CP8_ORDER=replay')]:
        add(n+'.so',cp8,['env',flag,'bash','build.sh'])
    add('flashmla/candidate.so',radix,['bash','build-compat.sh'])
    aicc=['/opt/dtk/bin/aicc','-x','hip','-O3','-std=c++20','-DNDEBUG','-DHIP_ENABLE_WARP_SYNC_BUILTINS','-ffast-math','--offload-arch=gfx936','-mcode-object-version=5','-mllvm=-support-768-vgprs=true','-mllvm=-disable-machine-sink','-mllvm=-disable-code-sink','-mllvm=-amdgpu-enable-rewrite-partial-reg-uses=false','-mllvm=-allow-gvn-convergent-call=true','-mllvm=-disallow-uniform-vmed3-combine=true','-mllvm=-hcu-pre-emit-load-store-opt=false','-mllvm=-amdgpu-early-inline-all=true','-mllvm=-amdgpu-function-calls=false','-fno-finite-math-only','--gpu-max-threads-per-block=256','-DFLASH_MLA_BF16_TYPE=1','-shared','-fPIC','-I'+str(flash/'csrc'),'-I'+str(flash/'csrc/kerutils-parent'),'-I'+str(hytlass/'include'),str(flash/'probe.cu'),'-o']
    add('rescale-fragments/candidate.so',flash,aicc)
    if set(outputs)!=set(LIB):raise RuntimeError(sorted(set(LIB)-set(outputs)))
    return outputs

def build_all(target,jobs,subset=None):
    target.mkdir(parents=True,exist_ok=True)
    os.environ['HYTLASS_ROOT']=str(hytlass)
    for k in ['CP8_PACK_OUT','CP8_ORDER','LD_PRELOAD']:os.environ.pop(k,None)
    abi=json.loads((ROOT/'deploy/abi-gfx936.json').read_bytes())
    if set(abi)!=set(LIB):raise RuntimeError('ABI manifest and library manifest differ')
    todo=tasks(target)
    def compile_one(k):
        folder,cmd=todo[k]
        output=target/k
        output.parent.mkdir(exist_ok=True,parents=True)
        reference=abi[k]
        log=output.with_suffix('.log')
        with log.open('wb')as out:
            if '--link--'in cmd:
                split=cmd.index('--link--')
                subprocess.run(cmd[:split],cwd=folder,stdout=out,stderr=subprocess.STDOUT,check=True)
                cmd=cmd[split+1:]
            proc=subprocess.run([*cmd,str(output)],cwd=folder,stdout=out,stderr=subprocess.STDOUT)
        if proc.returncode or not output.exists():
            print('FAILED',k,'log',log,flush=True)
            return {'path':k,'status':'failed'}
        data=output.read_bytes()
        clean=re.sub(rb'(?i)(?<=://)[^/\s:@\0]+:[^/\s@\0]+@',lambda m:b'build-metadata'[:len(m[0])].ljust(len(m[0]),b'-'),data)
        before=signature(output)
        if clean!=data:
            output.write_bytes(clean)
            if before!=signature(output):raise ValueError('Metadata edit affected executable sections')
        identical=fingerprint(output)==LIB[k]
        code=before==reference['elf']
        exports=public_symbols(output)==reference['exports']
        # Only aicc FlashMLA builds may vary in ELF compilation IDs and linker metadata.
        allowed=output.name.startswith('libcp8_') or output.name=='candidate.so'
        valid=exports and code and (identical or allowed)
        result={'path':k,'sha256':fingerprint(output),'identical':identical,'exports':exports,
                'gpu_images':len(before)-1,'machine_code_and_data':code,'status':'ok' if valid else 'mismatch'}
        print('BUILT',output.name,'byte-identical',identical,'code & data',code,'ABI',exports,flush=True)
        return result
    keys=[k for k in todo if subset is None or re.search(subset,k)]
    if not keys:raise ValueError('No build targets selected')
    with concurrent.futures.ThreadPoolExecutor(jobs)as pool:
        results=list(pool.map(compile_one,keys))
    (target/'build-record.json').write_text(json.dumps(results,indent=2)+'\n')
    print('TOTAL',len(results),Counter(row['status']for row in results),flush=True)
    if any(row['status']!='ok'for row in results):raise RuntimeError('See build logs in '+str(target))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--build',type=Path,required=True)
    cli.add_argument('--jobs',type=int,default=2)
    cli.add_argument('--only',help='Build a subset for development. Does not install it.')
    args=cli.parse_args()
    build_all(args.build.resolve(),args.jobs,args.only)
