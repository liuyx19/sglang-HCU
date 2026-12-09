"""Exact chunk tokenization for long ASCII text at independent word boundaries."""

import asyncio
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import re
import time


TOKENIZER = None
BOUNDARY = re.compile(r'(?<=[A-Za-z]) (?=[A-Za-z])')


def initialize(tokenizer_path, cpus):
    global TOKENIZER
    os.environ['TOKENIZERS_PARALLELISM'] = 'true'
    os.environ['RAYON_NUM_THREADS'] = '16'
    if cpus:
        os.sched_setaffinity(0, cpus)
    from tokenizers import Tokenizer

    TOKENIZER = Tokenizer.from_file(tokenizer_path)


def split_text(text, parts, special_tokens):
    if len(text) < 32768 or not text.isascii() or any(token in text for token in special_tokens):
        return None
    cuts = [0]
    for index in range(1, parts):
        found = BOUNDARY.search(text, max(cuts[-1] + 1, len(text) * index // parts))
        if found is None:
            break
        cuts.append(found.start())
    cuts.append(len(text))
    if len(cuts) < 3:
        return None
    return [text[a:b] for a, b in zip(cuts, cuts[1:])]


def encode(chunks):
    start = time.perf_counter()
    result = TOKENIZER.encode_batch(chunks, add_special_tokens=False)
    return [token for row in result for token in row.ids], (time.perf_counter() - start) * 1000


class ParallelTokenizer:
    def __init__(self, tokenizer_path, special_tokens, cpus=()):
        self.special_tokens = tuple(special_tokens)
        self.executor = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'),
                                            initializer=initialize, initargs=(tokenizer_path, tuple(cpus)))

    def submit(self, text, parts):
        chunks = split_text(text, parts, self.special_tokens)
        return None if chunks is None else self.executor.submit(encode, chunks)

    def close(self):
        self.executor.shutdown(wait=True)


def install():
    from pathlib import Path
    from hashlib import sha256
    import json
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    original = TokenizerManager._tokenize_texts
    control = Path(os.environ['SCNET_FIVE_CONTROL'])
    original_init = TokenizerManager.__init__

    def initialize_manager(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        mode = control.read_bytes()[0]
        if mode and getattr(getattr(self, 'tokenizer', None), 'is_fast', False):
            cpus = tuple(map(int, os.environ.get('SCNET_FIVE_TOKENIZER_CPUS', '').split(','))) if mode == 3 else ()
            worker = ParallelTokenizer('/models/ds41/tokenizer.json', self.tokenizer.all_special_tokens, cpus)
            # Initialize the one helper during service startup. The measured
            # encode path is unchanged, and the first long request avoids spawn.
            warmup = ['scnet tokenizer warmup ' * 64] * 16
            worker.executor.submit(encode, warmup).result(timeout=180)
            self._five_tokenizer_worker = worker
            self._five_tokenizer_bound = mode == 3
            print('FIVE_TOKENIZER_READY', mode, os.getpid(), cpus, flush=True)

    TokenizerManager.__init__ = initialize_manager

    async def tokenize(self, texts, is_cross_encoder=False, tokenization_timing=None):
        mode = control.read_bytes()[0]
        if mode and isinstance(texts, str) and not is_cross_encoder and getattr(self.tokenizer, 'is_fast', False):
            worker = getattr(self, '_five_tokenizer_worker', None)
            bound = mode == 3
            if worker is not None and getattr(self, '_five_tokenizer_bound', False) != bound:
                worker.close()
                worker = None
            if worker is None:
                cpus = tuple(map(int, os.environ.get('SCNET_FIVE_TOKENIZER_CPUS', '').split(','))) if mode == 3 else ()
                worker = ParallelTokenizer('/models/ds41/tokenizer.json', self.tokenizer.all_special_tokens, cpus)
                self._five_tokenizer_worker = worker
                self._five_tokenizer_bound = bound
            submitted = worker.submit(texts, 4 if mode == 1 else 16)
            if submitted is not None:
                started = time.perf_counter()
                ids, worker_ms = await asyncio.wrap_future(submitted)
                print('FIVE_TOKENIZER', mode, len(texts), len(ids), round(worker_ms, 4),
                      round((time.perf_counter() - started) * 1000, 4), flush=True)
                return ids, None
        return await original(self, texts, is_cross_encoder, tokenization_timing)

    TokenizerManager._tokenize_texts = tokenize
    original_request = TokenizerManager._tokenize_one_request

    async def register(self, obj, *args, **kwargs):
        result = await original_request(self, obj, *args, **kwargs)
        if (os.environ.get('SCNET_FIVE_PARENT') and os.environ.get('SCNET_FIVE_REQUESTS')
                and hasattr(result, 'input_ids') and getattr(result, 'rid', None)
                and len(result.input_ids) >= 32768):
            root = Path(os.environ['SCNET_FIVE_REQUESTS'])
            target = root / (sha256(result.rid.encode()).hexdigest() + '.json')
            temporary = target.with_suffix(f'.{os.getpid()}.tmp')
            temporary.write_text(json.dumps({'length': len(result.input_ids)}))
            try:
                temporary.replace(target)
            except FileExistsError:
                # Some shared-file-system rename races report EEXIST. An already
                # committed identical record is sufficient; a different length
                # must never silently enable a stale pruning decision.
                assert json.loads(target.read_text())['length'] == len(result.input_ids)
                temporary.unlink(missing_ok=True)
        return result

    TokenizerManager._tokenize_one_request = register
