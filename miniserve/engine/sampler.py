"""Batched sampler: repetition penalty, greedy, temperature, top-k, top-p, seeded RNG.

All per-token math is batched over [B, V] tensors. The only per-sequence Python work
is reading parameters and drawing one uniform number per row from that request's own
`torch.Generator`. Inverse-CDF sampling needs only one random number per row, which
is what makes per-request seeding cheap (a single shared generator could not give each
request a reproducible stream independent of what else is in the batch).

`probs()` exposes the exact distribution a token is sampled from. Speculative decoding
needs this for the acceptance ratio p_target(x) / p_draft(x).
"""

from __future__ import annotations

from collections.abc import Sequence as Seq

import torch

from miniserve.engine.sequence import SamplingParams


class Sampler:
    def apply_repetition_penalty(
        self, logits: torch.Tensor, token_ids: Seq[list[int]], params: Seq[SamplingParams]
    ) -> torch.Tensor:
        """HF semantics: for every token already in prompt+output, positive logits are
        divided by the penalty and negative ones multiplied by it."""
        rows = [i for i, p in enumerate(params) if p.repetition_penalty != 1.0]
        if not rows:
            return logits
        b, v = logits.shape
        r_idx: list[int] = []
        t_idx: list[int] = []
        for i in rows:
            toks = set(token_ids[i])
            r_idx.extend([i] * len(toks))
            t_idx.extend(toks)
        seen = torch.zeros(b, v, dtype=torch.bool, device=logits.device)
        seen[
            torch.tensor(r_idx, device=logits.device), torch.tensor(t_idx, device=logits.device)
        ] = True
        pen = torch.tensor(
            [p.repetition_penalty for p in params], dtype=logits.dtype, device=logits.device
        ).unsqueeze(1)
        penalized = torch.where(logits > 0, logits / pen, logits * pen)
        return torch.where(seen, penalized, logits)

    def probs(self, logits: torch.Tensor, params: Seq[SamplingParams]) -> torch.Tensor:
        """Final sampling distribution [B, V] (after temperature, top-k, top-p).

        Greedy rows get a one-hot distribution on the argmax.
        """
        b, v = logits.shape
        dev = logits.device
        greedy = torch.tensor([p.greedy for p in params], device=dev)
        temps = torch.tensor(
            [1.0 if p.greedy else p.temperature for p in params], dtype=logits.dtype, device=dev
        ).unsqueeze(1)
        scaled = logits / temps

        top_ks = [p.top_k if p.top_k > 0 else v for p in params]
        top_ps = [p.top_p for p in params]
        if any(k < v for k in top_ks) or any(p < 1.0 for p in top_ps):
            sorted_l, sorted_idx = scaled.sort(dim=-1, descending=True)
            ranks = torch.arange(v, device=dev).unsqueeze(0)
            k_t = torch.tensor(top_ks, device=dev).unsqueeze(1)
            sorted_l = sorted_l.masked_fill(ranks >= k_t, float("-inf"))
            p_t = torch.tensor(top_ps, dtype=logits.dtype, device=dev).unsqueeze(1)
            sp = torch.softmax(sorted_l, dim=-1)
            # Drop a token if the mass strictly before it already reaches top_p
            # (so the top-1 token is always kept).
            drop = (sp.cumsum(dim=-1) - sp) >= p_t
            sorted_l = sorted_l.masked_fill(drop, float("-inf"))
            scaled = torch.full_like(scaled, float("-inf")).scatter(1, sorted_idx, sorted_l)

        out = torch.softmax(scaled, dim=-1)
        if greedy.any():
            onehot = torch.zeros_like(out).scatter_(1, logits.argmax(-1, keepdim=True), 1.0)
            out = torch.where(greedy.unsqueeze(1), onehot, out)
        return out

    def sample_from_probs(
        self, probs: torch.Tensor, generators: Seq[torch.Generator]
    ) -> torch.Tensor:
        """Inverse-CDF sampling with one uniform draw per row from that row's generator."""
        u = torch.tensor(
            [torch.rand((), generator=g).item() for g in generators],
            dtype=probs.dtype,
            device=probs.device,
        ).unsqueeze(1)
        cdf = probs.cumsum(dim=-1)
        u = u * cdf[:, -1:]  # guard against cumsum rounding (total slightly != 1)
        idx = torch.searchsorted(cdf, u, right=True).clamp_(max=probs.shape[1] - 1)
        return idx.squeeze(1)

    def __call__(
        self,
        logits: torch.Tensor,  # [B, V] fp32
        token_ids: Seq[list[int]],
        params: Seq[SamplingParams],
        generators: Seq[torch.Generator],
    ) -> torch.Tensor:
        logits = self.apply_repetition_penalty(logits, token_ids, params)
        if all(p.greedy for p in params):
            return logits.argmax(dim=-1)
        probs = self.probs(logits, params)
        tokens = self.sample_from_probs(probs, generators)
        greedy = torch.tensor([p.greedy for p in params], device=logits.device)
        return torch.where(greedy, logits.argmax(dim=-1), tokens)
