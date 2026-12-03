"""M5 (CPU): speculative decoding correctness."""

from __future__ import annotations

import pytest
import torch

from miniserve.config import CacheConfig, EngineConfig, SchedulerConfig, SpecDecodeConfig
from miniserve.engine.engine import LLMEngine
from miniserve.engine.sequence import SamplingParams
from miniserve.engine.spec_decode import rejection_sample
from tests.helpers import CharTokenizer, tiny_model
from tests.test_engine import PARAMS, _prompts


def _spec_engine(target, draft, k, num_blocks=256, block_size=4) -> LLMEngine:
    cfg = EngineConfig(
        device="cpu",
        dtype="float32",
        cache=CacheConfig(block_size=block_size, num_blocks=num_blocks),
        scheduler=SchedulerConfig(
            max_num_seqs=16, max_num_batched_tokens=512, max_model_len=128, watermark=0.0
        ),
        spec=SpecDecodeConfig(num_speculative_tokens=k),
    )
    return LLMEngine(target, CharTokenizer(), cfg, draft_model=draft)


def _plain_engine(target, num_blocks=256) -> LLMEngine:
    cfg = EngineConfig(
        device="cpu",
        dtype="float32",
        cache=CacheConfig(block_size=4, num_blocks=num_blocks),
        scheduler=SchedulerConfig(
            max_num_seqs=16, max_num_batched_tokens=512, max_model_len=128, watermark=0.0
        ),
    )
    return LLMEngine(target, CharTokenizer(), cfg)


def _perturbed(model, scale, seed):
    """A draft that agrees with the target only sometimes -> ragged acceptance."""
    draft = tiny_model(seed=0)
    draft.load_state_dict(model.state_dict())
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in draft.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return draft


GREEDY = SamplingParams(temperature=0, max_tokens=40, ignore_eos=True)


@pytest.mark.parametrize("k", [1, 2, 4, 6])
@pytest.mark.parametrize("draft_kind", ["identical", "perturbed", "unrelated"])
def test_greedy_spec_identical_to_plain_greedy(k, draft_kind):
    target = tiny_model(seed=0)
    draft = {
        "identical": lambda: tiny_model(seed=0),
        "perturbed": lambda: _perturbed(target, 0.1, seed=2),
        "unrelated": lambda: tiny_model(seed=99),
    }[draft_kind]()
    prompts = _prompts(8, seed=4)
    ref = _plain_engine(target).generate(prompts, GREEDY)
    eng = _spec_engine(target, draft, k)
    got = eng.generate(prompts, GREEDY)
    assert [o.output_token_ids for o in got] == [o.output_token_ids for o in ref]
    rate = eng.stats()["spec_acceptance_rate"]
    if draft_kind == "identical":
        assert rate == 1.0
    elif draft_kind == "perturbed":
        assert 0.0 < rate < 1.0, rate  # really ragged
        print(f"[spec] k={k} perturbed-draft acceptance={rate:.3f}")
    # Rollback leaves no leaks in either cache.
    assert eng.allocator.num_free == eng.num_blocks
    assert eng.spec is not None and eng.spec.allocator.num_free == eng.num_blocks


def test_spec_with_preemption_and_mixed_params_no_leaks():
    target = tiny_model(seed=0)
    draft = _perturbed(target, 0.1, seed=3)
    prompts = _prompts(10, seed=1)
    params = [GREEDY if i % 2 == 0 else PARAMS[i % 4] for i in range(10)]
    eng = _spec_engine(target, draft, k=4, num_blocks=48)
    got = eng.generate(prompts, params)
    assert eng.scheduler.num_preemptions > 0
    ref = _plain_engine(target).generate(prompts, params)
    for i in range(0, 10, 2):  # greedy rows must still match exactly
        assert got[i].output_token_ids == ref[i].output_token_ids
    for o, p in zip(got, params, strict=True):
        assert len(o.output_token_ids) == p.max_tokens or o.finish_reason.name != "MAX_TOKENS"
    assert eng.allocator.num_free == eng.num_blocks
    assert eng.spec is not None and eng.spec.allocator.num_free == eng.num_blocks


def test_max_tokens_respected_when_spec_overshoots():
    target = tiny_model(seed=0)
    eng = _spec_engine(target, tiny_model(seed=0), k=6)  # always accepts k+1 = 7 tokens
    for n in (1, 2, 5, 7, 8, 13):
        out = eng.generate(
            [[1, 2, 3]], SamplingParams(temperature=0, max_tokens=n, ignore_eos=True)
        )[0]
        assert len(out.output_token_ids) == n


# ----------------------------------------------------------------- distribution preservation


def _chi2(counts: torch.Tensor, probs: torch.Tensor) -> float:
    n = counts.sum()
    mask = probs > 0
    assert counts[~mask].sum() == 0, "sampled a token with zero target probability"
    exp = n * probs[mask]
    return (((counts[mask] - exp) ** 2) / exp).sum().item()


# df = 5 categories - 1; critical value at p = 0.001
CHI2_CRIT_DF4 = 18.47


@pytest.mark.parametrize("k", [1, 3])
def test_rejection_sampling_preserves_target_distribution(k):
    """Toy setup with fixed per-position distributions: sample drafts from q, run the
    acceptance rule, and check that the 1st and 2nd emitted tokens follow p_1 and p_2."""
    torch.manual_seed(0)
    v, trials = 5, 40000
    p = torch.softmax(torch.randn(k + 1, v) * 1.5, -1)
    q = torch.softmax(torch.randn(k, v) * 1.5, -1)
    p[0, 4] = 0.0  # a token the target never emits but the draft proposes often
    p[0] /= p[0].sum()
    q[0, 4] += 0.5
    q[0] /= q[0].sum()

    g = torch.Generator().manual_seed(1)
    drafts = torch.stack(
        [torch.multinomial(q[i], trials, replacement=True, generator=g) for i in range(k)], 1
    )
    gens = [torch.Generator().manual_seed(i) for i in range(trials)]
    n_acc, final = rejection_sample(
        p.expand(trials, -1, -1), q.expand(trials, -1, -1), drafts, gens
    )
    emitted0 = torch.where(n_acc >= 1, drafts[:, 0], final)
    c0 = torch.bincount(emitted0, minlength=v).float()
    assert _chi2(c0, p[0]) < CHI2_CRIT_DF4

    # 2nd emitted token exists in every trial (if a=0 it is the next step's, so only
    # look at trials where the 1st draft was accepted): it should follow p_2.
    sel = n_acc >= 1
    emitted1 = torch.where(n_acc[sel] >= 2, drafts[sel, 1] if k >= 2 else final[sel], final[sel])
    c1 = torch.bincount(emitted1, minlength=v).float()
    assert _chi2(c1, p[1]) < CHI2_CRIT_DF4

    # Acceptance rate matches theory: E[accept] = sum_x min(p(x), q(x)).
    theory = torch.minimum(p[0], q[0]).sum().item()
    assert abs((n_acc >= 1).float().mean().item() - theory) < 0.01


def test_rejection_sampling_greedy_onehot():
    p = torch.zeros(1, 3, 4)
    p[0, 0, 2] = p[0, 1, 1] = p[0, 2, 3] = 1.0
    q = torch.zeros(1, 2, 4)
    q[0, 0, 2] = q[0, 1, 0] = 1.0
    n, f = rejection_sample(p, q, torch.tensor([[2, 0]]), [torch.Generator()])
    assert n.item() == 1 and f.item() == 1  # accept d1=2, reject d2=0, emit argmax 1
