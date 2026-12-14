"""Split at independent pretoken boundaries of this verified ByteLevel BPE."""
import re
from functools import lru_cache
from collections import defaultdict

HAN_KANA = '\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff'
SAFE_BOUNDARY = re.compile(
    r'(?<=[A-Za-z]) (?=[A-Za-z])'
    + rf'|(?<=[{HAN_KANA}])(?=[^{HAN_KANA}\s])'
    + rf'|(?<=[^{HAN_KANA}\s])(?=[{HAN_KANA}])'
)

@lru_cache(maxsize=4)
def token_edges(added_tokens):
    # An added token crossing or touching a cut would bypass pretokenization.
    # Key by its codepoint at the seam to keep the common case inexpensive.
    edges={}
    for token in added_tokens:
        for offset in range(len(token)+1):
            if offset<len(token):
                key=(False,token[offset])
            else:
                key=(True,token[-1])
            edges.setdefault(key,[]).append((token,offset))
    return edges

IDEOGRAPH=re.compile(rf'[{HAN_KANA}]')

@lru_cache(maxsize=2)
def bpe_boundaries(path):
    import json
    from pathlib import Path
    config=json.loads(Path(path).read_bytes())
    stages=config['pre_tokenizer']['pretokenizers']
    model=config['model']
    normal=config['normalizer']
    if (normal!={'type':'Sequence','normalizers':[]} or model['type']!='BPE'
        or model.get('continuing_subword_prefix') or model.get('end_of_word_suffix')
        or model.get('dropout') or stages[1]['pattern']!={'Regex':'['+HAN_KANA+']+'}
        or stages[-1]['type']!='ByteLevel' or stages[-1]['add_prefix_space']
        or config['post_processor']['type']!='ByteLevel'):
        return None
    visible=list(range(33,127))+list(range(161,173))+list(range(174,256))
    unseen=[b for b in range(256) if b not in visible]
    decode={chr(c):c for c in visible}
    decode.update({chr(256+i):b for i,b in enumerate(unseen)})
    edges=defaultdict(list)
    maxlen=0
    for token in model['vocab']:
        if any(ch not in decode for ch in token):continue
        bs=bytes(decode[ch] for ch in token)
        maxlen=max(maxlen,len(bs))
        for k in range(1,len(bs)):
            # A complete token crossing an interior Han/Kana seam contains
            # exactly this UTF-8 continuation/start pair, even when the token
            # begins or ends in the middle of another codepoint.
            if 128<=bs[k-1]<=191 and 224<=bs[k]<=239:
                edges[bs[k-1],bs[k]].append((bs[:k],bs[k:]))
    return maxlen,edges

def certified_cjk_cut(text,cut,table):
    if not (0<cut<len(text) and IDEOGRAPH.fullmatch(text[cut-1]) and IDEOGRAPH.fullmatch(text[cut])):
        return False
    size,edges=table
    left=text[max(0,cut-size):cut].encode()
    right=text[cut:cut+size].encode()
    return not any(left.endswith(a) and right.startswith(b) for a,b in edges.get((left[-1],right[0]),()))

def independent_chunks(text, parts, added_tokens, bpe=None):
    if parts < 2 or len(text)<parts:
        return None
    edges=token_edges(tuple(t for t in added_tokens if t))
    cuts=[0]
    for part in range(1,parts):
        target=max(cuts[-1]+1,len(text)*part//parts)
        # Bound planning work on an indivisible run. A later partition can
        # still find a usable boundary instead of rescanning the entire input.
        end=min(len(text),target+max(512,len(text)//parts))
        def allowed(cut):
            candidates=(*edges.get((False,text[cut]),()),*edges.get((True,text[cut-1]),()))
            return not any(cut>=k and text.startswith(t,cut-k) for t,k in candidates)
        if bpe is not None and IDEOGRAPH.fullmatch(text[target:target+1] or ' '):
            cut=next((i for i in range(target,min(end,target+32)) if certified_cjk_cut(text,i,bpe) and allowed(i)),None)
            if cut is not None:
                cuts.append(cut)
                continue
        for match in SAFE_BOUNDARY.finditer(text,target,end):
            cut=match.start()
            if allowed(cut):
                cuts.append(cut)
                break
    return [text[a:b] for a,b in zip(cuts,cuts[1:]+[len(text)])] if len(cuts)>1 else None
