#!/usr/bin/env python3
"""The scaling of the inputs without the demonstrations.
Data (arm.py) computes mean and spread of the inputs from the demonstrations. Every checkpoint of the project stores the same two vectors, so that stored policies can also be played when the demonstrations are not at hand.
Environment: ARM_SCALE = folder with checkpoints of the project, named lift.pt and can.pt (keys state_norm_mean, state_norm_std)."""
from arm import *


class Scale(Data):
    """Looks like Data for the player, but holds no transitions."""

    def __init__(s, task, cams=(), drop=()):
        c = torch.load(f"{os.environ['ARM_SCALE']}/{task}.pt", map_location="cpu", weights_only=False); f = lambda v: np.asarray(v, dtype=np.float32).reshape(-1); s.task, s.cams, s.drop = task, list(cams), tuple(drop); s.mean, s.std = f(c["state_norm_mean"]), f(c["state_norm_std"]); s.block = {}; a = 0
        for q, k in zip(KEYS, (3, 4, 2, 7, 7, 2, len(s.mean) - 25)): s.block[q] = (a, a + k); a += k
        s.x, s.a = torch.zeros(1, len(s.mean)), torch.zeros(1, 7)


def inputs(task, **kw): return Data(task, cams=(), **kw) if os.path.exists(f"{os.environ.get('ARM_DATA', '')}/{task}_low_dim.hdf5") else Scale(task, **kw)


def stored(data, name, actor=None):
    """Networks of a stored policy: encoder, cloned policy, and if they are stored the adapted actor and the critics."""
    n = nets(data); w = torch.load(f"{W}/pol/{name}.pt", weights_only=True); w = w.get(40, w); [n[k].load_state_dict(w[k]) for k in ("bc_encoder", "bc_policy", "actor", "critics") if k in w]
    return {k: v.requires_grad_(False).eval() for k, v in n.items()}


def gradient(net, z, a):
    """Mean value of the critics at the action a and its gradient."""
    with torch.enable_grad(): a = a.detach().clone().requires_grad_(True); q = net["critics"](z, a).mean(0); g = torch.autograd.grad(q.sum(), a)[0]
    return q.detach(), g
