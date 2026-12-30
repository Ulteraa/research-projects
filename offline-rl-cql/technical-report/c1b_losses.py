#!/usr/bin/env python3
"""C1, second part: our updates against d3rlpy 2.8.1. Both start from the same weights and get the same real batches and the same random numbers (a fixed table replaces the random draws).
After each of five updates all weights are compared. Writes out/c1b_losses.json (largest difference of any weight, and the largest change of any weight as a scale)."""
import warnings; warnings.filterwarnings("ignore")
import offline
from offline import *
import d3rlpy
from d3rlpy.torch_utility import TorchMiniBatch
d3rlpy.logging.LOG.setLevel("ERROR") if hasattr(d3rlpy.logging.LOG, "setLevel") else None
B, STEPS = 256, 5; g = torch.Generator().manual_seed(5); D = Data(episodes("walker2d")[:60], "right"); lib = {}
n, a = 10, D.da; T1, T2, T3 = torch.randn(B, n, a, generator=g), torch.randn(B, a, generator=g), torch.rand(B, n, a, generator=g) * 2 - 1
# the library draws Normal(...).rsample((n,)), Normal(...).rsample() and tensor.uniform_(); ours draws torch.randn and torch.rand. All of them read from the tables here.
torch.distributions.Normal.rsample = lambda s, shape=(): s.loc + (T1.transpose(0, 1) if len(shape) else T2) * s.scale
_uniform = torch.Tensor.uniform_; torch.Tensor.uniform_ = lambda s, lo=0, hi=1, **k: s.copy_(T3.reshape(s.shape)) if s.shape == (B * n, a) else _uniform(s, lo, hi, **k)
_randn, _rand = torch.randn, torch.rand
offline.torch.randn = lambda *q, **k: (T1 if len(q[0]) == 3 else T2) if isinstance(q[0], tuple) else _randn(*q, **k)
offline.torch.rand = lambda *q, **k: (T3 + 1) / 2 if q == (B, n, a) else _rand(*q, **k)
offline.torch.randn_like = lambda x: T2
torch.randn_like = lambda x, **k: T2
lin = lambda m: [x for x in m.modules() if isinstance(x, nn.Linear)]


def put(dst, src):
    """Copy our layers into the library's layers (the last layer of a Gaussian policy is split into two there)."""
    d, s = lin(dst), lin(src)
    for x, y in zip(d[:2], s[:2]): x.weight.data.copy_(y.weight.data); x.bias.data.copy_(y.bias.data)
    if len(d) == 3: d[2].weight.data.copy_(s[2].weight.data); d[2].bias.data.copy_(s[2].bias.data)
    else:
        for i in (0, 1): d[2 + i].weight.data.copy_(s[2].weight.data[i * a:(i + 1) * a]); d[2 + i].bias.data.copy_(s[2].bias.data[i * a:(i + 1) * a])


def far(dst, src):
    d, s = lin(dst), lin(src); f = lambda p, q: float((p - q).abs().max()); o = [max(f(x.weight, y.weight), f(x.bias, y.bias)) for x, y in zip(d[:2], s[:2])]
    return max(o + ([f(d[2].weight, s[2].weight), f(d[2].bias, s[2].bias)] if len(d) == 3 else [f(d[2 + i].weight, s[2].weight[i * a:(i + 1) * a]) for i in (0, 1)] + [f(d[2 + i].bias, s[2].bias[i * a:(i + 1) * a]) for i in (0, 1)]))


C = dict(bc=lambda: d3rlpy.algos.BCConfig(batch_size=B), td3bc=lambda: d3rlpy.algos.TD3PlusBCConfig(), iql=lambda: d3rlpy.algos.IQLConfig(), cql=lambda: d3rlpy.algos.CQLConfig(alpha_threshold=5.0, conservative_weight=1.0)); out = {}
for name in C:
    torch.manual_seed(1); ours = ALGOS[name](D); L = C[name]().create(device="cpu:0"); L.create_impl((D.do,), D.da); m = L.impl._modules; pol = m.policy if hasattr(m, "policy") else m.imitator; nets = [(pol, ours.pi)]
    if name != "bc": nets += list(zip(m.q_funcs, ours.Q)) + list(zip(m.targ_q_funcs, ours.tQ))
    if name == "td3bc": nets += [(m.targ_policy, ours.tpi)]
    if name == "iql": nets += [(m.value_func, ours.V)]
    [put(x, y) for x, y in nets]; first = [[p.detach().clone() for p in y.parameters()] for _, y in nets]; k = torch.Generator().manual_seed(9); worst = []
    for step in range(STEPS):
        o, b, r, nx, d = D.batch(B, k); z = torch.zeros(B, 1); mb = TorchMiniBatch(observations=o, actions=b, rewards=r[:, None], next_observations=nx, next_actions=b, returns_to_go=z, terminals=d[:, None], intervals=z + 1, device="cpu:0")
        L.impl.inner_update(mb, step); ours.step(o, b, r, nx, d); worst.append(max(far(x, y) for x, y in nets))
    move = max(float((p - q).abs().max()) for (_, y), f in zip(nets, first) for p, q in zip(y.parameters(), f)); extra = {}
    if name == "cql": extra = dict(log_temp=[float(ours.lt), float(m.log_temp._parameter if hasattr(m.log_temp, "_parameter") else next(m.log_temp.parameters()))], log_alpha=[float(ours.la), float(next(m.log_alpha.parameters()))])
    if name == "iql": extra = dict(log_std=float((ours.ls - pol._logstd).abs().max()))
    out[name] = dict(largest_difference=worst, largest_change=move, **extra); print(name, out[name], flush=True)
json.dump(out, open(f"{H}/out/c1b_losses.json", "w"), indent=1)
