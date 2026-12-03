"""Speculative decoding: a small draft model proposes k tokens, the target model
verifies them all in one forward pass, and rejection sampling keeps the output
distribution exactly equal to sampling from the target alone.

Per decode step, for a sequence of length n (target has K/V for positions 0..n-2):
  1. propose: the draft runs k autoregressive steps and samples d_1..d_k from its
     distributions q_1..q_k (its own paged cache, its own allocator).
  2. verify:  the target runs ONE forward over [t_{n-1}, d_1, ..., d_k] at positions
     n-1..n+k-1, giving p_1..p_{k+1}.
  3. accept:  d_i is kept with probability min(1, p_i(d_i) / q_i(d_i)), stopping at the
     first rejection at index a. A final token is then drawn from
     normalize(max(0, p_{a+1} - q_{a+1})) (with q_{k+1} := 0, so if all k were accepted
     this is just a bonus sample from p_{k+1}). Each step emits a+1 tokens, 1..k+1.
  4. rollback: the target cache is valid for positions < n+a, the draft cache for
     positions < min(n+a, n+k-1). Both block tables are truncated, which frees whole
     blocks past those points. Acceptance is ragged across the batch.

Greedy rows use one-hot p and q, so the same rule reduces to "accept iff the draft
token equals the target argmax", and the output is token-identical to plain greedy.
"""

from __future__ import annotations

from collections.abc import Sequence as Seq

import torch

from miniserve.engine.attention import build_attention_metadata
from miniserve.engine.kv_cache import BlockAllocator, BlockTable, allocate_kv_cache
from miniserve.engine.model import TransformerLM
from miniserve.engine.sampler import Sampler
from miniserve.engine.sequence import Sequence


def rejection_sample(
    p: torch.Tensor,  # [B, k+1, V] target distributions
    q: torch.Tensor,  # [B, k, V]   draft distributions
    draft_tokens: torch.Tensor,  # [B, k]
    generators: Seq[torch.Generator],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (num_accepted [B] in 0..k, final_token [B])."""
    b, k1, v = p.shape
    k = k1 - 1
    dev = p.device
    # One draw per draft position + one for the final token, from each row's own generator.
    u = torch.stack([torch.rand(k + 1, generator=g) for g in generators]).to(dev, p.dtype)

    idx = draft_tokens.unsqueeze(-1)
    p_d = p[:, :k].gather(-1, idx).squeeze(-1)  # [B, k]
    q_d = q.gather(-1, idx).squeeze(-1)
    # u < p/q  <=>  u*q < p  (q_d > 0 because d was sampled from q)
    accept = u[:, :k] * q_d < p_d
    num_accepted = accept.int().cumprod(dim=1).sum(dim=1)  # length of the accepted prefix

    q_pad = torch.cat([q, torch.zeros(b, 1, v, device=dev, dtype=q.dtype)], dim=1)
    rows = torch.arange(b, device=dev)
    residual = (p[rows, num_accepted] - q_pad[rows, num_accepted]).clamp_(min=0)
    total = residual.sum(-1, keepdim=True)
    # total == 0 only if p == q at a rejected position, which has probability 0; guard anyway.
    residual = torch.where(total > 0, residual / total.clamp(min=1e-30), p[rows, num_accepted])
    cdf = residual.cumsum(-1)
    final = torch.searchsorted(cdf, (u[:, k:] * cdf[:, -1:]).contiguous(), right=True)
    return num_accepted, final.squeeze(1).clamp_(max=v - 1)


class SpecDecoder:
    def __init__(
        self,
        draft: TransformerLM,
        num_speculative_tokens: int,
        num_blocks: int,
        block_size: int,
        sampler: Sampler,
    ) -> None:
        if num_speculative_tokens < 1:
            raise ValueError("num_speculative_tokens must be >= 1")
        self.draft = draft
        self.k = num_speculative_tokens
        self.block_size = block_size
        self.sampler = sampler
        # Same block count as the target: a draft table never holds more tokens than the
        # target table of the same sequence, so the draft allocator cannot run out first.
        self.allocator = BlockAllocator(num_blocks)
        self.kv_cache = allocate_kv_cache(
            draft.cfg, num_blocks, block_size, draft.dtype, draft.device
        )
        self.num_steps = 0
        self.num_proposed = 0
        self.num_accepted = 0
        self.num_emitted = 0

    # ------------------------------------------------------------------ draft forward

    def _ensure_table(self, seq: Sequence, num_tokens: int) -> BlockTable:
        if seq.draft_block_table is None:
            seq.draft_block_table = BlockTable(self.allocator, self.block_size)
            seq.draft_num_computed = 0
        t = seq.draft_block_table
        if num_tokens > t.num_tokens:
            t.append_tokens(num_tokens - t.num_tokens)
        return t

    def _draft_forward(
        self, seqs: Seq[Sequence], histories: Seq[list[int]], want_logits: bool
    ) -> torch.Tensor | None:
        """Feed each sequence's not-yet-cached draft tokens; return last-token logits."""
        dev = self.draft.device
        ids: list[int] = []
        pos: list[int] = []
        q_lens, ctx, tables = [], [], []
        for s, h in zip(seqs, histories, strict=True):
            t = self._ensure_table(s, len(h))
            ids.extend(h[s.draft_num_computed :])
            pos.extend(range(s.draft_num_computed, len(h)))
            q_lens.append(len(h) - s.draft_num_computed)
            ctx.append(len(h))
            tables.append(t.blocks)
            s.draft_num_computed = len(h)
        meta = build_attention_metadata(q_lens, ctx, tables, self.block_size, dev)
        hidden = self.draft(
            torch.tensor(ids, device=dev), torch.tensor(pos, device=dev), self.kv_cache, meta
        )
        if not want_logits:
            return None
        return self.draft.compute_logits(hidden[meta.last_token_indices()])

    def prefill(self, seqs: Seq[Sequence]) -> None:
        """Mirror a target prefill: cache the same tokens in the draft model."""
        self._draft_forward(seqs, [s.all_token_ids for s in seqs], want_logits=False)

    def propose(self, seqs: Seq[Sequence]) -> tuple[torch.Tensor, torch.Tensor]:
        """k autoregressive draft steps. Returns (draft_tokens [B, k], q [B, k, V])."""
        histories = [s.all_token_ids for s in seqs]
        params = [s.params for s in seqs]
        gens = [s.generator for s in seqs]
        tokens, probs = [], []
        for _ in range(self.k):
            logits = self._draft_forward(seqs, histories, want_logits=True)
            assert logits is not None
            logits = self.sampler.apply_repetition_penalty(logits, histories, params)
            q = self.sampler.probs(logits, params)
            tok = self.sampler.sample_from_probs(q, gens)
            for h, t in zip(histories, tok.tolist(), strict=True):
                h.append(t)
            tokens.append(tok)
            probs.append(q)
        return torch.stack(tokens, dim=1), torch.stack(probs, dim=1)

    # ------------------------------------------------------------------ verify + accept

    def verify_and_accept(
        self,
        target: TransformerLM,
        target_cache: torch.Tensor,
        seqs: Seq[Sequence],
        draft_tokens: torch.Tensor,
        q: torch.Tensor,
    ) -> list[list[int]]:
        """One target forward over k+1 positions per sequence, rejection sampling, rollback.

        Returns the tokens to emit for each sequence (1..k+1 each). Block tables and
        num_computed counters are rolled back here; the caller appends the tokens.
        """
        k = self.k
        dev = target.device
        b = len(seqs)
        d_list = draft_tokens.tolist()
        ids: list[int] = []
        pos: list[int] = []
        tables = []
        lens = [len(s) for s in seqs]
        for s, n, d in zip(seqs, lens, d_list, strict=True):
            assert s.block_table is not None and s.num_computed == n - 1
            assert s.block_table.num_tokens >= n + k, "scheduler must reserve k lookahead slots"
            ids.append(s.all_token_ids[-1])
            ids.extend(d)
            pos.extend(range(n - 1, n + k))
            tables.append(s.block_table.blocks)
        meta = build_attention_metadata(
            [k + 1] * b, [n + k for n in lens], tables, self.block_size, dev
        )
        hidden = target(
            torch.tensor(ids, device=dev), torch.tensor(pos, device=dev), target_cache, meta
        )
        logits = target.compute_logits(hidden)  # [B*(k+1), V]

        # Row (b, i) predicts position n_b - 1 + i + 1; its history includes d_1..d_i.
        hist, params = [], []
        for s, d in zip(seqs, d_list, strict=True):
            base = s.all_token_ids
            for i in range(k + 1):
                hist.append(base + d[:i])
                params.append(s.params)
        logits = self.sampler.apply_repetition_penalty(logits, hist, params)
        p = self.sampler.probs(logits, params).view(b, k + 1, -1)

        num_acc, final = rejection_sample(p, q, draft_tokens, [s.generator for s in seqs])
        out: list[list[int]] = []
        for s, n, d, a, f in zip(seqs, lens, d_list, num_acc.tolist(), final.tolist(), strict=True):
            assert s.block_table is not None and s.draft_block_table is not None
            s.block_table.truncate(n + a)
            s.num_computed = n + a
            draft_valid = min(n + a, n + k - 1)
            s.draft_block_table.truncate(draft_valid)
            s.draft_num_computed = draft_valid
            out.append(d[:a] + [f])
            self.num_accepted += a
        self.num_steps += 1
        self.num_proposed += k * b
        self.num_emitted += sum(len(o) for o in out)
        return out

    def stats(self) -> dict[str, float | None]:
        steps_seqs = self.num_proposed / self.k if self.num_proposed else 0
        return {
            "acceptance_rate": self.num_accepted / self.num_proposed if self.num_proposed else None,
            "mean_tokens_per_seq_step": self.num_emitted / steps_seqs if steps_seqs else None,
        }
