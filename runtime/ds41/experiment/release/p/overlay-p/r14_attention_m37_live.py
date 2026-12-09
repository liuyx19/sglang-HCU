"""Publish the validated C2 cache bytes directly from each pair owner."""

import json
import os
from functools import cache
from pathlib import Path


ROWS = 32768
LOCAL = 4096
HALF = LOCAL//2
WIDTH = 512
CP_SIZE = 8
EXTRA_PAGE = 128
STATE_BYTES = 4*WIDTH*2
PUBLISHED = object()
NONCE = os.environ.get('SCNET_R14_ATTENTION_AUDIT','')
DEFAULT = os.environ.get('SCNET_M67_DEFAULT')=='1'
TRIAL_TAG = f'scnet-m67-{NONCE}-'
AUDIT_TAG = f'r14-attention-{NONCE}-'


@cache
def selected_layers():
    path = Path(__file__).with_name('m44-packed-layer-choices.json')
    return frozenset(map(int,json.loads(path.read_text())))


@cache
def witness():
    path = Path(__file__).with_name('m44-wire-witness.json')
    return json.loads(path.read_text())


def mode(backend,layer,batch,prefix,rank):
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    rids = getattr(batch,'rids',None)
    rid = rids[0] if rids else ''
    tagged = bool(NONCE and rid.startswith(TRIAL_TAG))
    audit = bool(NONCE and rid.startswith(AUDIT_TAG) and '-m67-audit-' in rid)
    requested = audit or (rid.startswith(TRIAL_TAG+'trial-') if tagged else DEFAULT)
    enabled = False
    if requested and layer.layer_id in selected_layers():
        pool = backend.token_to_kv_pool
        enabled = (type(pool).__name__=='CpCacheLayerSplitDeepSeekV4TokenToKVPool'
                   and layer.indexer is not None and layer.indexer.owns_k and layer.indexer.rope_head_dim==64
                   and not pool.uniform_fp8 and not pool._unified_kv
                   and pool.get_extra_key_layout(layer.layer_id) is KVLayout.V4
                   and pool.get_extra_key_page_size(layer.layer_id)==EXTRA_PAGE)
    if tagged and rank==0 and prefix==0 and witness()=={'layer':layer.layer_id,'branch':'pack'}:
        print('SCNET_M44_ROUTED',rid,int(enabled),flush=True)
    return enabled, enabled and audit


def read_pages(pool,layer_id,slots):
    from sglang.kernels.ops.attention.dsv4.fp4_indexer import gather_fp4_index_k

    index = pool.get_index_k_with_scale_buffer(layer_id)
    index_payload = gather_fp4_index_k(index,slots,page_size=index.shape[1]//68)
    if not pool._owns_extra_key_layer_id(layer_id):
        return index_payload
    item = pool._owner_compress_layer_item(layer_id)
    extra = item.compress_kv_pool.get_key_buffer(item.compress_layer_id).view(index.dtype)
    page_ids = (slots.long()//EXTRA_PAGE).unique(sorted=True)
    return (*index_payload,extra.index_select(0,page_ids))


def publish(backend,layer,local,projection,req,pos,padding,rank,group,slots,*,schedule=None):
    import torch
    import torch.distributed as dist
    from sglang.kernels.ops.attention.dsv4 import fused_store_cache
    from sglang.kernels.ops.attention.dsv4.fp4_indexer import index_k_rope_pack
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4
    from r14_attention_c2_page_scatter import scatter_extra,scatter_index

    assert local.shape==(HALF,WIDTH) and local.dtype==torch.bfloat16 and local.is_contiguous()
    assert projection.dtype==torch.float32 and projection.shape==(LOCAL,2*WIDTH)
    pool = backend.token_to_kv_pool
    layer_id = layer.layer_id
    device = local.device
    logical = (torch.arange(HALF,device=device,dtype=torch.int64)+(rank%2)*HALF)*4+rank//2
    frequencies = layer.freqs_cis[pos[::2].index_select(0,logical)]
    shape = local.new_empty((ROWS//2,WIDTH))
    shape.view(-1,*local.shape).copy_(local.unsqueeze(0))
    idx_keys = layer.indexer.k_norm(layer.indexer.forward_wk(shape))[:HALF]
    encoded, scales = index_k_rope_pack(idx_keys,frequencies,64)
    page_bytes = KVLayout.V4.page_bytes(EXTRA_PAGE)
    local_extra = torch.zeros((HALF//EXTRA_PAGE+1,page_bytes),device=device,dtype=torch.uint8)
    small_slots = torch.arange(EXTRA_PAGE,EXTRA_PAGE+HALF,device=device,dtype=torch.int64)
    from r14_attention_m67_live import library, plans

    if plans()['packed_c2'][str(layer_id)]:
        import ctypes as ct

        call = library('m67_rope_store.so','scnet_rope_store',
                       (ct.c_void_p,)*4+(ct.c_int,ct.c_int64,ct.c_int64,ct.c_size_t))
        ptrs = (local,frequencies,local_extra,small_slots)
        stream = torch.cuda.current_stream(local.device).cuda_stream
        status = call(*(t.data_ptr() for t in ptrs),HALF,EXTRA_PAGE,page_bytes,stream)
        if status:
            raise RuntimeError(f'Packed Extra page store returned HIP status {status}')
    else:
        rotated = _rope_fq4(local,frequencies,64,compressed_kv=True)
        fused_store_cache(input=rotated,cache=local_extra,indices=small_slots,page_size=EXTRA_PAGE,
                          type='flashmla',layout=KVLayout.V4)
    wire = torch.cat((encoded.reshape(-1).view(torch.uint8),scales.view(torch.uint8),
                      local_extra[1:].reshape(-1),projection[-1].view(torch.uint8)))
    received = wire.new_empty((CP_SIZE,wire.numel()))
    if schedule is not None:
        schedule('packed-wire')
    dist.all_gather_into_tensor(received.view(-1),wire,group=group)
    tail = received[:,-STATE_BYTES:].contiguous().view(torch.float32)
    kv,score = tail.split(WIDTH,dim=-1)
    backend._low_ratio_pair_partners(layer_id=layer_id,kv=kv,score=score,req=req[-CP_SIZE:],
                                    pos=pos[-CP_SIZE:],pad=padding[-CP_SIZE:])
    index = pool.get_index_k_with_scale_buffer(layer_id)
    assert index.dtype==torch.uint8 and index.is_contiguous() and index.shape[1]%68==0
    index_page = index.shape[1]//68
    scatter_index[(ROWS//2//16,)](received,slots,index,wire.numel(),index_page,HALF,16,num_warps=4)
    # Match the CP cache pool's page-cache invalidation on every rank.
    pool._extra_full_read_key = None
    if pool._owns_extra_key_layer_id(layer_id):
        item = pool._owner_compress_layer_item(layer_id)
        extra = item.compress_kv_pool.get_key_buffer(item.compress_layer_id).view(torch.uint8)
        assert extra.is_contiguous() and extra.shape[1]==page_bytes
        scatter_extra[(ROWS//2//8,)](
            received,slots,extra,wire.numel(),page_bytes,EXTRA_PAGE,HALF,8,num_warps=8,
        )
    return PUBLISHED


def audit(backend,layer,latent,local,projection,req,pos,padding,rank,group,slots,state,prefix,*,schedule=None):
    import torch

    ring = state.kv_score_buffer.kv_score
    n = state.ring_size
    ring_slots = state.translate_from_req_position_to_state_loc(req[-n:],pos[-n:]).long()
    expected_ring = ring.index_select(0,ring_slots).view(torch.int32)
    backend._low_ratio_write_group(layer,None,slots,pos[::2].contiguous(),fuse_index_store=True,
                                   fuse_rope_fq_store=True,normalized_latent=latent)
    reference = read_pages(backend.token_to_kv_pool,layer.layer_id,slots)
    publish(backend,layer,local,projection,req,pos,padding,rank,group,slots,schedule=schedule)
    observed = read_pages(backend.token_to_kv_pool,layer.layer_id,slots)
    page_check = len(reference)==len(observed) and all(a.equal(b) for a,b in zip(reference,observed,strict=True))
    ring_check = expected_ring.equal(ring.index_select(0,ring_slots).view(torch.int32))
    complete = not bool(padding.any()) and bool((slots>0).all())
    print('SCNET_M44_PACKED',prefix,layer.layer_id,rank,int(page_check),int(ring_check),int(complete),flush=True)
    return PUBLISHED


def transform(text):
    buffer_code = '''    send = torch.empty(PACKET_WORDS, dtype=torch.bfloat16, device=x.device)
    received = torch.empty((CP_SIZE, PACKET_WORDS), dtype=send.dtype, device=x.device)
'''
    patches = (
        (buffer_code,''),
        ('    norm = layer.compressor.norm\n    local_latent = pool_pairs(left_kv, right_kv, left_gate, right_gate, norm.weight, norm.eps)\n',
         '''    norm = layer.compressor.norm
    local_latent = pool_pairs(left_kv, right_kv, left_gate, right_gate, norm.weight, norm.eps)
    import r14_attention_m37_live as packet_path

    prefix = int(prefixes[0])
    pack, audit_pack = packet_path.mode(backend, layer, batch, prefix, rank)
    if pack:
        slots = core.c2_out_loc[1:total:2].clamp_min(0).contiguous()
        if not audit_pack:
            return packet_path.publish(backend, layer, local_latent, projected, req, pos, padding, rank, group, slots)
'''+buffer_code),
        ('    return latent\n\n\ndef transform(source):',
         '''    if audit_pack:
        return packet_path.audit(backend, layer, latent, local_latent, projected, req, pos,
                                 padding, rank, group, slots, state, prefix)
    return latent


def transform(source):'''),
        ('''                from scnet_module_replay_entry import hit

                hit('MODULE-SCOPE-C2-PAIRS', layer.layer_id, total)
                slots = self.forward_metadata.core_metadata.c2_out_loc[1:total:2].clamp_min(0).contiguous()
                self._low_ratio_write_group(
                    layer, None, slots, pos_global[:total:2].contiguous(),
                    fuse_index_store=x.is_cuda and _supports_index_k_rope_pack(),
                    fuse_rope_fq_store=True, normalized_latent=paired,
                )
''','''                from r14_attention_m37_live import PUBLISHED as _published_c2
                from scnet_module_replay_entry import hit

                hit('MODULE-SCOPE-C2-PAIRS', layer.layer_id, total)
                if paired is not _published_c2:
                    slots = self.forward_metadata.core_metadata.c2_out_loc[1:total:2].clamp_min(0).contiguous()
                    self._low_ratio_write_group(
                        layer, None, slots, pos_global[:total:2].contiguous(),
                        fuse_index_store=x.is_cuda and _supports_index_k_rope_pack(),
                        fuse_rope_fq_store=True, normalized_latent=paired,
                    )
'''),
    )
    for before, after in patches:
        if text.count(before)!=1:
            raise RuntimeError('C2 pair layout code changed: '+before.splitlines()[0])
        text = text.replace(before,after,1)
    return text
