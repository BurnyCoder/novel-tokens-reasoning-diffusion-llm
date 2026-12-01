"""Exact trajectory calculus, common random numbers and intervention checks."""
import itertools
import torch
from novel_tokens.policy import advantages, choose, reveal_order
from novel_tokens.analysis import paired_interval, verdict, fallback_reason


def test_rloo_matches_enumerated_expected_reward_gradient():
    theta=torch.tensor(0.35,dtype=torch.double,requires_grad=True)
    prob=theta.sigmoid()
    estimator=theta*0
    for pair in itertools.product((0,1), repeat=2):
        x=torch.tensor(pair,dtype=torch.double)
        p=torch.where(x.bool(),prob,1-prob)
        estimator=estimator+p.prod().detach()*(advantages(x.reshape(1,2)).flatten()*p.log()).mean()
    assert torch.allclose(torch.autograd.grad(estimator,theta)[0],prob.detach()*(1-prob.detach()))


def test_sampling_replay_and_common_noise():
    logits=torch.tensor([[0.2,0.3,1.3],[-1.,2.,0.]])
    u=torch.tensor([0.41,0.82])
    action,logp=choose(logits,u)
    assert torch.equal(action,choose(logits,u)[0])
    assert torch.allclose(logp,logits.log_softmax(-1).gather(-1,action[:,None])[:,0])
    order=reveal_order(5,torch.Generator().manual_seed(7),"cpu")
    assert torch.equal(order.sort(-1).values,torch.arange(8).expand_as(order))


def test_decision_rules():
    assert paired_interval([1.,1.,1.,1.]) == (1.,1.)
    assert verdict([0.02,0.07]) == "inconclusive"
    assert fallback_reason(.3,[{"accuracy":.3,"delta":.1},{"accuracy":.29,"delta":.09}])
    assert fallback_reason(.3,[{"accuracy":.4,"delta":0},{"accuracy":.4,"delta":.01}])
    assert fallback_reason(.3,[{"accuracy":.4,"delta":.09},{"accuracy":.42,"delta":.1}]) is None


def test_odd_secondary_panels_use_only_other_traces():
    from novel_tokens.evaluation import paired_donors, donor_blocks
    for n in (2, 3, 5, 6, 21, 1319, 4096):
        donors = paired_donors(n, 711)
        assert sorted(donors) == list(range(n))
        assert all(i != donor for i, donor in enumerate(donors))
        groups = donor_blocks(donors)
        assert sorted(i for group in groups for i in group) == list(range(n))
        expected_sizes = [2] * (n // 2) if n % 2 == 0 else [2] * ((n - 3) // 2) + [3]
        assert sorted(map(len, groups)) == expected_sizes
        assert all({donors[i] for i in group} == set(group) for group in groups)
    assert paired_interval([1., 1/3], block_sizes=[2, 3]) == (1/3, 1.)
