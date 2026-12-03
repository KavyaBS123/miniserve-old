"""M3 (CPU): batched sampler."""

from __future__ import annotations

import pytest
import torch

from miniserve.engine.sampler import Sampler
from miniserve.engine.sequence import SamplingParams


def _gen(seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def test_greedy_and_top_k_1_are_argmax():
    s = Sampler()
    logits = torch.randn(5, 50)
    params = [SamplingParams(temperature=0)] * 3 + [SamplingParams(top_k=1)] * 2
    out = s(logits, [[]] * 5, params, [_gen(i) for i in range(5)])
    assert torch.equal(out, logits.argmax(-1))


def test_temperature_probs():
    s = Sampler()
    logits = torch.randn(2, 10)
    p = s.probs(logits, [SamplingParams(temperature=0.5), SamplingParams(temperature=2.0)])
    torch.testing.assert_close(p[0], torch.softmax(logits[0] / 0.5, -1))
    torch.testing.assert_close(p[1], torch.softmax(logits[1] / 2.0, -1))


def test_top_k_top_p_mask():
    s = Sampler()
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.1, 0.06, 0.04]]))
    p = s.probs(logits, [SamplingParams(top_k=2)])
    torch.testing.assert_close(p[0], torch.tensor([0.625, 0.375, 0, 0, 0]))
    p = s.probs(logits, [SamplingParams(top_p=0.85)])  # 0.5+0.3 < 0.85 -> keep 3
    torch.testing.assert_close(p[0], torch.tensor([0.5, 0.3, 0.1, 0, 0]) / 0.9)
    p = s.probs(logits, [SamplingParams(top_p=0.01)])  # always keep the top token
    torch.testing.assert_close(p[0], torch.tensor([1.0, 0, 0, 0, 0]))


def test_repetition_penalty_matches_hf():
    transformers = pytest.importorskip("transformers")
    from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

    logits = torch.randn(2, 20)
    seen = [[1, 3, 3, 7], [0, 19]]
    ours = Sampler().apply_repetition_penalty(
        logits.clone(), seen, [SamplingParams(repetition_penalty=1.3)] * 2
    )
    hf = RepetitionPenaltyLogitsProcessor(1.3)(
        torch.tensor([[1, 3, 3, 7], [0, 19, 19, 19]]), logits.clone()
    )
    torch.testing.assert_close(ours, hf)
    assert transformers  # silence unused


def test_seeded_rows_independent_of_batch():
    """A seeded request draws the same tokens no matter what else is in the batch."""
    s = Sampler()
    logits = torch.randn(1, 30)
    g_a = _gen(7)
    alone = [s(logits, [[]], [SamplingParams()], [g_a]).item() for _ in range(20)]
    g_b = _gen(7)
    batched = []
    for i in range(20):
        big = torch.cat([torch.randn(3, 30), logits])
        gens = [_gen(100 + i), _gen(200 + i), _gen(300 + i), g_b]
        batched.append(s(big, [[]] * 4, [SamplingParams()] * 4, gens)[3].item())
    assert alone == batched


def test_sampling_distribution_chi_square():
    """Empirical token frequencies match softmax(logits / T) (chi-square, p=0.001)."""
    s = Sampler()
    logits = torch.tensor([[2.0, 1.0, 0.5, 0.0, -1.0]])
    params = [SamplingParams(temperature=0.8)]
    expected = torch.softmax(logits[0] / 0.8, -1)
    n = 20000
    g = _gen(0)
    batch = 500
    counts = torch.zeros(5)
    for _ in range(n // batch):
        toks = s(logits.expand(batch, -1), [[]] * batch, params * batch, [g] * batch)
        counts += torch.bincount(toks, minlength=5)
    chi2 = (((counts - n * expected) ** 2) / (n * expected)).sum().item()
    assert chi2 < 18.47, f"chi2={chi2:.2f} (df=4 critical value at p=0.001 is 18.47)"
