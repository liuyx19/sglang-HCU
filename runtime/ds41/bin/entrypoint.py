#!/usr/bin/env python3
"""Launch the Prefill, Decode or Router process from the image."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import sys

INSTALL=Path('/opt/ds41')
RUNTIME=Path('/run/ds41')
VERSION='ds41-gfx936-megamoe'


def payload_digest():
    return hashlib.sha256((INSTALL/'manifest.json').read_bytes()).hexdigest()


def fusion_proof():
    return os.environ.get('DS41_FUSION_PROOF') == '1'


def initialize():
    RUNTIME.mkdir(parents=True,exist_ok=True)
    with (RUNTIME/'.initialize.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        marker=RUNTIME/'release.json'
        if marker.exists():
            assert json.loads(marker.read_bytes())['version']==VERSION,'Use a separate empty runtime directory for another release.'
            if (RUNTIME/'manifest.sha256').read_text().strip() != payload_digest():
                raise ValueError('Runtime directory was initialized with a different release payload.')
            if bool(json.loads(marker.read_bytes()).get('fusion_proof')) != fusion_proof():
                raise ValueError('Use a separate runtime directory when changing DS41_FUSION_PROOF.')
            return
        for name in ('home','cache','tmp','witness','logs'):(RUNTIME/name).mkdir(exist_ok=True)
        target=RUNTIME/'experiment'
        shutil.copytree(INSTALL/'experiment',target,dirs_exist_ok=True)
        for name in ('moe-seven-20261130/requests','prefill-next-20261126-moditer07-merge/route-capture'):
            (target/name).mkdir(parents=True,exist_ok=True)
        for p in target.rglob('*.bin'):p.chmod(0o644)
        if fusion_proof():
            p = target/'release/controls/suite-plan.json'
            plan = json.loads(p.read_bytes())
            plan['fused_expert']['development_ack'] = '/run/ds41/witness/megamoe'
            plan['flashmla_r20']['library_ack'] = '/run/ds41/witness/flashmla'
            p.write_text(json.dumps(plan, indent=2))
        (RUNTIME/'manifest.sha256').write_text(payload_digest()+'\n')
        temporary = RUNTIME/'release.json.tmp'
        temporary.write_text(json.dumps(dict(version=VERSION, fusion_proof=fusion_proof())))
        temporary.replace(marker)


def cpu_list(text):
    selected=[]
    for part in text.split(','):
        if '-' in part:
            low,high=map(int,part.split('-',1));selected.extend(range(low,high+1))
        else:selected.append(int(part))
    return selected


def tokenizer_cpus(role,requested):
    allowed=sorted(os.sched_getaffinity(0))
    preferred=cpu_list(requested) if requested else list(range(64,80) if role=='p' else range(80,96))
    if requested and not set(preferred)<=set(allowed):
        raise ValueError('Requested tokenizer CPUs are outside this process CPU affinity: '+str(allowed))
    result=preferred if set(preferred)<=set(allowed) else allowed[:16]
    if not result:raise ValueError('No CPUs available for tokenizer')
    return ','.join(map(str,result))


def check_model():
    path=Path('/models/ds41/config.json')
    if not path.is_file():raise ValueError('Bind the existing model directory to /models/ds41, read-only.')
    expected=json.loads((INSTALL/'release.json').read_bytes())['model_config_sha256']
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=expected:raise ValueError(f'Model config differs from the validated W4A8 checkpoint: expected {expected}, got {actual}')
    manifest = json.loads((INSTALL/'release.json').read_bytes())
    for name, digest in manifest.get('model_metadata_sha256', {}).items():
        resource = path.parent/name
        if not resource.is_file() or hashlib.sha256(resource.read_bytes()).hexdigest() != digest:
            raise ValueError('Model metadata differs from the validated checkpoint: '+name)


def main():
    parser=argparse.ArgumentParser(description='SGLang '+VERSION+' for gfx936, P8 + D8 PD deployment')
    sub=parser.add_subparsers(dest='role',required=True)
    for role,port in (('p',31000),('d',31000)):
        p=sub.add_parser(role)
        p.add_argument('--host-ip',required=True)
        p.add_argument('--interface',required=True)
        p.add_argument('--hcas',default='shca_0,shca_1,shca_2,shca_3')
        p.add_argument('--port',type=int,default=port)
        p.add_argument('--bootstrap-port',type=int,default=9998)
        p.add_argument('--tokenizer-cpus')
        p.add_argument('--dry-run',action='store_true')
    p=sub.add_parser('pdroute')
    p.add_argument('--prefill',required=True)
    p.add_argument('--decode',required=True)
    p.add_argument('--host',default='0.0.0.0')
    p.add_argument('--port',type=int,default=9000)
    p.add_argument('--bootstrap-port',type=int,default=9998)
    p.add_argument('--dry-run',action='store_true')
    p=sub.add_parser('verify')
    p.add_argument('--model',action='store_true')
    sub.add_parser('version')
    args,extra=parser.parse_known_args()
    if extra and extra[0]=='--':extra=extra[1:]
    if args.role=='version':
        print((INSTALL/'release.json').read_text());return
    if args.role=='verify':
        manifest=json.loads((INSTALL/'manifest.json').read_bytes())
        for relative,digest in manifest['files'].items():
            p=INSTALL/relative
            assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==digest,relative
        if args.model:check_model()
        print(json.dumps(dict(version=VERSION,files=len(manifest['files']),verified=True)));return
    initialize()
    os.environ.update(HOME=str(RUNTIME/'home'),TMPDIR=str(RUNTIME/'tmp'),
                      HF_HOME=str(RUNTIME/'cache/huggingface'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if args.role=='pdroute':
        cmd=[sys.executable,'-m','sglang_router.launch_router','--pd-disaggregation',
             '--prefill',args.prefill,str(args.bootstrap_port),'--decode',args.decode,
             '--host',args.host,'--port',str(args.port),'--worker-startup-timeout-secs','1800',*extra]
    else:
        check_model()
        if args.host_ip in ('0.0.0.0','::'):raise ValueError('--host-ip must be the node address reachable by its PD peer.')
        if not (Path('/sys/class/net')/args.interface).exists():raise ValueError('Network interface not found: '+args.interface)
        env=json.loads((INSTALL/'config'/('env-'+args.role+'.json')).read_bytes())
        for name in ('NCCL_TOPO_FILE', 'HIPBLASLT_TUNING_OVERRIDE_FILE', 'HIPBLASLT_TENSILE_LIBPATH',
                     'ROCBLAS_TENSILE_LIBPATH', 'SGLANG_DSV41_INT8_BLASLT_ALGO_CONFIG'):
            if name in env and not Path(env[name]).exists():
                del env[name]
        for name in ('PATH', 'LD_LIBRARY_PATH'):
            if name in env and os.environ.get(name):
                env[name] = ':'.join(dict.fromkeys(filter(None, (env[name] + ':' + os.environ[name]).split(':'))))
        os.environ.update(env)
        os.environ['PYTHONPATH']='/experiment/release/'+args.role+'/overlay-'+args.role+':/usr/local/'
        os.environ.update(P_PORT=str(args.port if args.role=='p' else 31000),
                          D_PORT=str(args.port if args.role=='d' else 31000),BOOTSTRAP_PORT=str(args.bootstrap_port),
                          DS41_TOKENIZER_CPUS=tokenizer_cpus(args.role,args.tokenizer_cpus))
        if extra:raise ValueError('Unsupported extra worker arguments; use the validated worker command shown by --dry-run.')
        script=Path('/experiment/release')/args.role/('serve-'+args.role+'.sh')
        cmd=['bash',str(script),args.role,args.host_ip,args.interface,args.hcas]
    print('DS41_RELEASE',VERSION,'COMMAND',shlex.join(cmd),flush=True)
    if not args.dry_run:os.execvpe(cmd[0],cmd,os.environ)


if __name__=='__main__':
    try:main()
    except (ValueError,AssertionError) as error:
        print('DS41_STARTUP_ERROR:',error,file=sys.stderr);raise SystemExit(2)
