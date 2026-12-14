"""Keep the native short-input encoder and parallelize independently decodable text."""
import asyncio
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path

def install():
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from text_batch import initialize,encode
    original=TokenizerManager._tokenize_texts
    old_init=TokenizerManager.__init__
    control=Path(os.environ['SCNET_FIVE_CONTROL'])

    def get_worker(manager,mode):
        worker=getattr(manager,'_general_text_pool',None)
        if worker is not None and manager._general_text_mode==mode:return worker
        if worker is not None:worker.shutdown(wait=True)
        cpus=tuple(int(c) for c in os.environ.get('SCNET_FIVE_TOKENIZER_CPUS','').split(',') if c) if mode==3 else ()
        worker=ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn'),
            initializer=initialize,initargs=('/models/ds41/tokenizer.json',cpus))
        manager._general_text_pool=worker;manager._general_text_mode=mode
        return worker

    def start(manager,*args,**kwargs):
        old_init(manager,*args,**kwargs)
        mode=control.read_bytes()[0]
        if mode and getattr(manager.tokenizer,'is_fast',False):
            get_worker(manager,mode).submit(encode,'warm up').result(timeout=180)

    async def tokenize(manager,texts,is_cross_encoder=False,tokenization_timing=None):
        mode=control.read_bytes()[0]
        single=isinstance(texts,str)
        items=[texts] if single else texts
        if (mode and not is_cross_encoder and getattr(manager.tokenizer,'is_fast',False)
                and not getattr(manager.model_config,'is_embedding_gemma',False)
                and isinstance(items,list) and items and all(isinstance(t,str) for t in items)):
            lanes=4 if mode==1 else 16
            total=sum(map(len,items))
            # If every member already constitutes one parallel unit, the native
            # tokenizer's encode_batch avoids the helper process transfer.
            if total and any(min(len(t)//768,round(len(t)*lanes/total))>=2 for t in items):
                ids,_,_=await asyncio.wrap_future(get_worker(manager,mode).submit(encode,texts,lanes))
                kind=manager._detect_input_format(texts,False)
                return manager._extract_tokenizer_results([ids] if single else ids,None,kind,len(items))
        return await original(manager,texts,is_cross_encoder,tokenization_timing)
    TokenizerManager.__init__=start
    TokenizerManager._tokenize_texts=tokenize
