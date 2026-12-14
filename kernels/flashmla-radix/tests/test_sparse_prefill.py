"""Check the public API against a dense reference on synthetic inputs."""

import unittest

import torch

from flashmla_hcu import SparsePrefill


def reference(q, kv, indices, scale, sink, lengths):
    ids = indices[:, 0].long()
    valid = (ids >= 0) & (ids < kv.shape[0])
    if lengths is not None:
        valid &= torch.arange(ids.shape[1])[None, :] < lengths[:, None]
    gathered = kv[:, 0][ids.masked_fill(~valid, 0)].double()
    logits = (q.double() @ gathered.transpose(1, 2)) * scale
    logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
    maximum = logits.amax(dim=-1)
    lse = logits.logsumexp(dim=-1)
    normalizer = torch.logaddexp(lse, sink.double()) if sink is not None else lse
    normalizer = normalizer.masked_fill(normalizer == float("-inf"), float("inf"))
    output = (logits - normalizer[..., None]).exp() @ gathered
    return output.float(), maximum.float(), lse.masked_fill(lse == -torch.inf, torch.inf).float()


def serving_inputs(requests, *, csa, compression=2, cp_size=1, rank=0, scatter=False):
    """Build a flat KV workspace for (cached prefix, new queries) per request."""
    window = 128
    compressed_topk = 512 if csa else 0
    slots = torch.arange(window + compressed_topk)[None, :]
    compressed_base = 0
    swa_base = sum((prefix + extend) // compression for prefix, extend in requests) if csa else 0
    index_groups, length_groups, sample_rows = [], [], []
    global_query_base, local_query_base = 0, 0

    for prefix, extend in requests:
        end = prefix + extend
        first = prefix + (rank - global_query_base) % cp_size
        positions = torch.arange(min(first, end), end, cp_size)
        swa_start = max(0, prefix - window + 1)
        swa_lengths = (positions + 1).clamp(max=window)
        compressed_visible = (positions + 1) // compression
        compressed_lengths = compressed_visible.clamp(max=compressed_topk)
        lengths = (compressed_lengths + swa_lengths).to(torch.int32)

        # Spread unique selections across the visible history. The rotated order
        # varies by query and keeps the same selected set and valid prefix.
        divisor = compressed_lengths.clamp_min(1)[:, None]
        offsets_in_history = slots
        if scatter:
            offsets_in_history = (slots + positions[:, None] * 37) % divisor
        compressed_ids = compressed_base + (
            offsets_in_history * compressed_visible[:, None] // divisor
        )
        swa_ids = (
            swa_base + (positions + 1 - swa_lengths - swa_start)[:, None]
            + slots - compressed_lengths[:, None]
        )
        ids = torch.where(slots < compressed_lengths[:, None], compressed_ids, swa_ids)
        index_groups.append(ids.masked_fill(slots >= lengths[:, None], -1).to(torch.int32))
        length_groups.append(lengths)

        # Always check request boundaries, and sample where the window or TopK fills.
        row_count = positions.numel()
        offsets = {0, row_count // 2, row_count - 1} if row_count else set()
        transitions = [window - 2, window - 1, window]
        if csa:
            saturation = compression * compressed_topk - 1
            transitions.extend([saturation - 1, saturation, saturation + 1])
        for position in transitions:
            offset = (position - first) // cp_size
            offsets.update(i for i in (offset, offset + 1) if 0 <= i < row_count)
        sample_rows.extend(local_query_base + i for i in sorted(offsets))
        global_query_base += extend
        local_query_base += row_count
        compressed_base += end // compression if csa else 0
        swa_base += end - swa_start

    rng = torch.Generator().manual_seed(15686)
    indices = torch.cat(index_groups).unsqueeze(1)
    q = torch.randn(indices.shape[0], 64, 512, generator=rng, dtype=torch.bfloat16)
    kv = torch.randn(swa_base, 1, 512, generator=rng, dtype=torch.bfloat16)
    lengths = torch.cat(length_groups)
    return q, kv, indices, lengths, torch.tensor(sample_rows)


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "needs a gfx936 HIP GPU")
class SparsePrefillTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        if not getattr(props, "gcnArchName", "").startswith("gfx936"):
            raise unittest.SkipTest("needs gfx936")
        cls.prefill = SparsePrefill()

    def check_prefill(self, q, kv, ids, sink, lengths, *, sample_rows=None):
        scale = 512**-0.5
        if sample_rows is None:
            expected = reference(q, kv, ids, scale, sink, lengths)
        else:
            sampled_lengths = lengths[sample_rows] if lengths is not None else None
            expected = reference(q[sample_rows], kv, ids[sample_rows], scale, sink, sampled_lengths)
        output = self.prefill(
            q.cuda(), kv.cuda(), ids.cuda(), scale=scale,
            sink=sink.cuda() if sink is not None else None,
            lengths=lengths.cuda() if lengths is not None else None,
        )
        if sample_rows is not None:
            gpu_rows = sample_rows.cuda()
            output = tuple(result.index_select(0, gpu_rows) for result in output)
        for result, target, (rtol, atol) in zip(
            output, expected, ((0.03, 0.015), (0.0002, 0.0002), (0.0002, 0.0002)),
            strict=True,
        ):
            torch.testing.assert_close(result.cpu().float(), target, rtol=rtol, atol=atol)

    def check_shape(self, topk, kv_rows, use_sink, use_lengths):
        rng = torch.Generator().manual_seed(15686)
        q = torch.randn(3, 64, 512, generator=rng).to(torch.bfloat16)
        kv = torch.randn(kv_rows, 1, 512, generator=rng).to(torch.bfloat16)
        ids = torch.randint(kv_rows, (3, 1, topk), generator=rng, dtype=torch.int32)
        ids[0, 0, :3] = torch.tensor([-1, kv_rows, -7])
        ids[2, 0] = -1
        sink = torch.linspace(-0.75, 0.75, 64) if use_sink else None
        lengths = torch.tensor([topk, topk - 7, 0], dtype=torch.int32) if use_lengths else None
        self.check_prefill(q, kv, ids, sink, lengths)

    def check_serving(self, requests, *, csa, use_lengths=True, expected_kv_rows=None):
        q, kv, ids, lengths, sample_rows = serving_inputs(requests, csa=csa)
        if expected_kv_rows is not None:
            self.assertEqual(kv.shape[0], expected_kv_rows)
        sink = torch.linspace(-0.75, 0.75, 64)
        self.check_prefill(q, kv, ids, sink, lengths if use_lengths else None, sample_rows=sample_rows)

    def test_swa_without_optional_inputs(self):
        self.check_shape(128, 256, use_sink=False, use_lengths=False)

    def test_swa_with_sink_and_lengths(self):
        self.check_shape(128, 256, use_sink=True, use_lengths=True)

    def test_csa_short_history(self):
        self.check_shape(640, 1024, use_sink=True, use_lengths=True)

    def test_csa_long_history(self):
        self.check_shape(640, 65537, use_sink=True, use_lengths=True)

    def test_serving_swa(self):
        with self.subTest(case="mixed_short_prompts_and_cached_suffix"):
            self.check_serving(((0, 7), (0, 129), (2048, 1)), csa=False, use_lengths=False)
        with self.subTest(case="full_chunk"):
            self.check_serving(((8192, 4096),), csa=False)

    def test_serving_csa(self):
        with self.subTest(case="first_chunk_crosses_history_topk"):
            self.check_serving(((0, 1031),), csa=True)
        with self.subTest(case="uneven_batch_with_and_without_cached_prefix"):
            self.check_serving(((9, 1), (4096, 73), (0, 257)), csa=True, use_lengths=False)
        with self.subTest(case="full_chunk_with_long_history"):
            self.check_serving(((200000, 3839), (4096, 257)), csa=True)

    def test_csa_workspace_dispatch_boundaries(self):
        for kv_rows in (65536, 65537, 131072, 131073):
            # A one-token Prefill suffix gives 128 SWA rows plus the C2 history.
            prefix = 2 * (kv_rows - 128) - 1
            for use_lengths in (True, False):
                with self.subTest(kv_rows=kv_rows, use_lengths=use_lengths):
                    self.check_serving(
                        ((prefix, 1),), csa=True, use_lengths=use_lengths, expected_kv_rows=kv_rows
                    )


if __name__ == "__main__":
    unittest.main()
