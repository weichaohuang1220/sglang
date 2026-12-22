"""Chunked input-logprob processing must match the non-chunked reference.

Regression for the cross-chunk stitching accounting: zero-logprob-row
sequences (logprob opt-outs in mixed batches, mid-chunked-prefill segments)
were skipped or double-emitted, drifting the per-request entry counts that
the scheduler asserts on. Next-token token-ids logprobs of mixed batches
must also copy to the CPU like the eager path.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.logprob_processor import (
    _GRAPH_POOL_BORROW_SLACK_BYTES,
    InputLogprobProcessor,
    fit_input_logprob_chunks_to_memory,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.logprob_test_utils import coverage_cases, finalized
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

VOCAB = 11
# Heterogeneous per-sequence parameters; uniform ones hide misalignment.
TOPK_CYCLE = [2, 0, 3]
# [] is a valid probe set distinct from None (opt-out).
TOKEN_IDS_CYCLE = [[0, 3], None, [1], []]
# start == extend_len is the zero-logprob-row shape. Order determines the cyclic
# width-3/4 heterogeneous coverage cases.
SEQ_SPEC_MENU = ((1, 1), (2, 2), (3, 0), (4, 1), (5, 5), (2, 0), (6, 2))
# 7 singletons + 7*7 ordered pairs + 4*7 wide cases each at width 3 and 4.
EXPECTED_CASES = 112


def _build_batch(seq_specs, with_token_ids):
    """seq_specs: list of (extend_len, logprob_start_len). Mirrors
    LogitsProcessor._get_pruned_states for the extend-with-logprobs path."""
    pruned_rows = []
    token_to_seq_idx = []
    sample_indices = []
    input_logprob_indices = []
    pruned_lens = []
    sample_pt = -1
    lp_pt = 0
    for idx, (extend_len, start) in enumerate(seq_specs):
        eff_start = start - 1 if extend_len == start else start
        rows = extend_len - eff_start
        pruned_rows.append(torch.randn(rows, VOCAB, dtype=torch.float32))
        token_to_seq_idx.extend([idx] * rows)
        sample_pt += rows
        sample_indices.append(sample_pt)
        n_lp = extend_len - start
        input_logprob_indices.extend([lp_pt + i for i in range(n_lp)])
        lp_pt += rows
        pruned_lens.append(n_lp)
    metadata = SimpleNamespace(
        sample_indices_cpu=sample_indices,
        input_logprob_indices_cpu=input_logprob_indices,
        extend_return_top_logprob=True,
        extend_token_ids_logprob=with_token_ids,
        top_logprobs_nums=[TOPK_CYCLE[i % 3] for i in range(len(seq_specs))],
        input_candidate_selectors=None,
        extend_logprob_pruned_lens_cpu=pruned_lens,
        extend_input_logprob_token_ids_gpu=torch.zeros(
            len(input_logprob_indices), dtype=torch.int64
        ),
        token_ids_logprobs=(
            [TOKEN_IDS_CYCLE[i % len(TOKEN_IDS_CYCLE)] for i in range(len(seq_specs))]
            if with_token_ids
            else [None] * len(seq_specs)
        ),
    )
    return (
        torch.cat(pruned_rows),
        torch.tensor(sample_indices, dtype=torch.int64),
        torch.tensor(input_logprob_indices, dtype=torch.int64),
        token_to_seq_idx,
        metadata,
    )


def _run(proc, batch, chunked, chunk_size):
    pruned_states, sample_indices, input_logprob_indices, t2s, metadata = batch
    proc.enable_logprobs_chunk = chunked
    proc.logprobs_chunk_size = chunk_size

    def get_logits_fn(states, lm_head, logits_metadata, **kwargs):
        return states.float()

    result, sampled = proc.forward(
        pruned_states=pruned_states,
        sample_indices=sample_indices,
        input_logprob_indices=input_logprob_indices,
        token_to_seq_idx=t2s,
        lm_head=None,
        get_logits_fn=get_logits_fn,
        logits_metadata=metadata,
    )
    return finalized(result), sampled


class TestLogprobChunkStitching(CustomTestCase):
    def _sweep(self, with_token_ids):
        torch.manual_seed(0)
        proc = InputLogprobProcessor(vocab_size=VOCAB)
        combos = list(coverage_cases(SEQ_SPEC_MENU, max_seqs=4))
        self.assertEqual(len(combos), EXPECTED_CASES)
        tried = 0
        for combo in combos:
            batch = _build_batch(list(combo), with_token_ids)
            # Same unit as the production gate: grid rows, not logprob rows.
            total_rows = batch[0].shape[0]
            for chunk_size in (1, 2, 3, 5):
                if total_rows <= chunk_size:
                    continue
                tried += 1
                ref, ref_sampled = _run(proc, batch, False, 10**9)
                got, got_sampled = _run(proc, batch, True, chunk_size)
                label = f"specs={list(combo)} chunk={chunk_size}"
                self.assertEqual(ref.top_logprobs_val, got.top_logprobs_val, label)
                self.assertEqual(ref.top_logprobs_idx, got.top_logprobs_idx, label)
                if with_token_ids:
                    self.assertEqual(
                        ref.token_ids_logprobs_val,
                        got.token_ids_logprobs_val,
                        label,
                    )
                    self.assertEqual(
                        ref.token_ids_logprobs_idx,
                        got.token_ids_logprobs_idx,
                        label,
                    )
                torch.testing.assert_close(
                    ref.token_logprobs, got.token_logprobs, msg=label
                )
                torch.testing.assert_close(ref_sampled, got_sampled, msg=label)
        self.assertGreater(tried, 100)

    def test_top_logprobs_stitching(self):
        self._sweep(with_token_ids=False)

    def test_token_ids_logprobs_stitching(self):
        self._sweep(with_token_ids=True)


class _Head(torch.nn.Module):
    def __init__(self, processor):
        super().__init__()
        self.input_logprob_processor = processor


class _LoRALMHead(torch.nn.Module):
    def set_lm_head_pass(self, pass_idx):
        pass


class TestChunkFitsFreeMemory(CustomTestCase):
    """A chunk whose logits do not fit the memory left after start-up used to OOM
    on the first long prompt-logprob request and kill the server. It is shrunk
    once at start-up instead, and keeps its size whenever it fits."""

    BYTES_PER_ROW = 3 * VOCAB * 4

    def _fit(self, free_rows, chunking_group=None, extra_module=None):
        proc = InputLogprobProcessor(vocab_size=VOCAB, chunking_group=chunking_group)
        proc.enable_fast_input_logprobs = False
        proc.enable_logprobs_chunk = True
        proc.logprobs_chunk_size = 2048
        model = _Head(proc)
        if extra_module is not None:
            model.extra = extra_module
        free_bytes = _GRAPH_POOL_BORROW_SLACK_BYTES + free_rows * self.BYTES_PER_ROW
        with mock.patch.object(
            torch.cuda, "mem_get_info", return_value=(free_bytes, 0)
        ):
            fit_input_logprob_chunks_to_memory(model, device="cuda")
        return proc

    def _rows_per_call(self, proc):
        chunk_size = proc.logprobs_chunk_size
        torch.manual_seed(0)
        batch = _build_batch([(150, 0), (150, 0)], with_token_ids=True)
        reference, reference_sampled = _run(proc, batch, False, 10**9)
        pruned_states, sample_indices, input_logprob_indices, t2s, metadata = batch
        proc.enable_logprobs_chunk = True
        rows_per_call = []

        def get_logits_fn(states, lm_head, logits_metadata, **kwargs):
            rows_per_call.append(states.shape[0])
            return states.float()

        proc.logprobs_chunk_size = chunk_size
        result, sampled = proc.forward(
            pruned_states=pruned_states,
            sample_indices=sample_indices,
            input_logprob_indices=input_logprob_indices,
            token_to_seq_idx=t2s,
            lm_head=None,
            get_logits_fn=get_logits_fn,
            logits_metadata=metadata,
        )
        got = finalized(result)
        self.assertEqual(reference.top_logprobs_val, got.top_logprobs_val)
        self.assertEqual(reference.token_ids_logprobs_val, got.token_ids_logprobs_val)
        torch.testing.assert_close(reference.token_logprobs, got.token_logprobs)
        torch.testing.assert_close(reference_sampled, sampled)
        return rows_per_call

    def test_chunk_shrinks_to_fit_free_memory(self):
        proc = self._fit(free_rows=100)
        self.assertEqual(proc.logprobs_chunk_size, 64)
        rows_per_call = self._rows_per_call(proc)
        self.assertEqual(sum(rows_per_call), 300)
        self.assertEqual(max(rows_per_call), 64)

    def test_chunk_that_fits_keeps_its_size(self):
        self.assertEqual(self._fit(free_rows=5000).logprobs_chunk_size, 2048)

    def test_ranks_shrink_to_the_smallest_fit(self):
        # Another TP rank fits 200 rows: every rank shrinks to it.
        def all_reduce(tensor, op, group):
            tensor.copy_(torch.minimum(tensor, torch.tensor(200)))

        with mock.patch.object(torch.distributed, "all_reduce", all_reduce):
            proc = self._fit(free_rows=5000, chunking_group=object())
        self.assertEqual(proc.logprobs_chunk_size, 192)

    def test_lora_lm_head_or_explicit_size_keeps_its_size(self):
        # LoRA plans its lm_head passes on the configured chunk size.
        proc = self._fit(free_rows=100, extra_module=_LoRALMHead())
        self.assertEqual(proc.logprobs_chunk_size, 2048)
        with envs.SGLANG_LOGPROB_CHUNK_SIZE.override(2048):
            self.assertEqual(self._fit(free_rows=100).logprobs_chunk_size, 2048)


if __name__ == "__main__":
    unittest.main()
