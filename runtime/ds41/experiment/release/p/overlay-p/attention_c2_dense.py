"""Bind the same exact C2 scorer on the installed one-band native branch."""


def transform(source):
    head, old, tail = source.partition('    def _low_ratio_index_topk_dense(\n')
    body, end, rest = tail.partition('\n    def ')
    assert old and end
    marker = '            logits = _hcu_dense_fp4_mqa_logits(\n'
    assert body.count(marker)==1
    body = body.replace(marker,'''            from r14_attention_live_entry import SCORE_J1, create_score_scope, compute_score

            requested_width = ceil_align(max(lc_per_req), 4)
            score_arena = create_score_scope(q, requested_width, num_tokens, q_lens_cpu, candidate_blocks) if SCORE_J1.get() else None
            logits = compute_score(
                _hcu_dense_fp4_mqa_logits, score_arena,
''',1)
    edge = '                ceil_align(max(lc_per_req), 4),\n                candidate_blocks=candidate_blocks,\n'
    assert body.count(edge)==1
    body = body.replace(edge,'                requested_width,\n                candidate_blocks=candidate_blocks,\n',1)
    return head+old+body+end+rest
