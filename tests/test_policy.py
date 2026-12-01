"""Exact trajectory calculus, common random numbers and intervention checks."""
import itertools
import torch
from novel_tokens.policy import advantages, choose, reveal_order
from novel_tokens.analysis import paired_interval, verdict, fallback_reason


def test_rloo_matches_enumerated_expected_reward_gradient():
    # One writer bit and one answer bit give four possible trajectories per rollout.
    # The reader's two logits intentionally differ, giving the writer a causal gradient.
    theta=torch.tensor([.35,-.7,.8],dtype=torch.double,requires_grad=True)
    z,a=torch.tensor(list(itertools.product((0,1),repeat=2))).T
    writer=theta[0].sigmoid()
    reader=theta[1:][z].sigmoid()
    prob=torch.where(z.bool(),writer,1-writer)*torch.where(a.bool(),reader,1-reader)
    exact=torch.autograd.grad((prob*a).sum(),theta,retain_graph=True)[0]
    groups=torch.tensor(list(itertools.product(range(len(prob)),repeat=4)))
    likelihood=prob[groups]
    rewards=a[groups].double()
    score=(advantages(rewards)*likelihood.log()).mean(dim=1)
    expected_estimator=(likelihood.prod(dim=1).detach()*score).sum()
    assert torch.allclose(torch.autograd.grad(expected_estimator,theta)[0],exact,atol=1e-12,rtol=0)


def test_fresh_numeric_reader_exposes_only_committed_digits():
    from types import SimpleNamespace
    from novel_tokens.model import Canvas
    from novel_tokens.policy import answer_states
    mask=99
    seen=[]

    def logits(canvas,positions,mode):
        seen.append((canvas.ids.clone(),positions.clone()))
        return torch.zeros((1,1,13))

    model=SimpleNamespace(device="cpu",tok=SimpleNamespace(mask_token_id=mask,pad_token_id=0,
                          encode=lambda *args,**kwargs:[8]),constant=lambda ids,n:torch.tensor(ids).expand(n,-1),
                          logits=logits,support=lambda mode:torch.arange(13))
    reader=Canvas(torch.tensor([[33,34]]),torch.ones(1,2,dtype=torch.long))
    machine=answer_states(model,reader,torch.tensor([[23,24]]),numeric=True)
    first,_,_=next(machine)
    assert first[0,12].isneginf() and first[0,11].isneginf()
    machine.send(torch.tensor([7]))
    assert seen[0][0].tolist()==[[33,34,23,24,8]+[mask]*12]
    assert seen[1][0].tolist()==[[33,34,23,24,8,7]+[mask]*11]
    assert [pos.item() for _,pos in seen]==[5,6]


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
