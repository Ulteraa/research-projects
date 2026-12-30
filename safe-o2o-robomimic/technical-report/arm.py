#!/usr/bin/env python3
"""Library of the arm tests: data, training with the project's own classes, and rollouts from fixed start states.

The networks and the trainer are imported from the project (safe_o2o_robomimic.py), so the tests run the project's code and not a copy.
Environment: ARM_PROJECT = folder of safe_o2o_robomimic.py, ARM_DATA = official low-dimensional files, ARM_WORK = working folder (pictures of a0, weights)."""
import copy, json, os, sys, time, warnings
warnings.filterwarnings("ignore"); sys.dont_write_bytecode = True
import h5py, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.environ["ARM_PROJECT"]]
from safe_o2o_robomimic import CriticEnsemble, DeterministicPolicy, ObservationEncoder, SafeOfflineTrainer, SafetyConfig, SafetyFilter, set_seed
from a0_render import ENV, KEYS, make, picture
D, W = os.environ["ARM_DATA"], os.environ["ARM_WORK"]; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
STEPS = dict(lift=100, can=150)                                       # limits of the project's evaluator


class Data:
    """All transitions of one task, as the project's data class gives them. images: list of cameras (may be empty: then black pictures of 84 x 84 are not made at all)."""

    def __init__(s, task, cams=("agentview",), drop=()):
        f = h5py.File(f"{D}/{task}_low_dim.hdf5", "r")["data"]; demos = sorted(f, key=lambda k: int(k[5:])); g = lambda k, o: np.concatenate([np.concatenate([f[d][o][q][:] for q in KEYS], 1) for d in demos]) if k is None else np.concatenate([f[d][k][:] for d in demos])
        s.task, s.cams, s.drop = task, list(cams), tuple(drop); x, y = g(None, "obs").astype(np.float32), g(None, "next_obs").astype(np.float32); s.mean, s.std = x.mean(0), x.std(0); s.std = np.where(s.std < 1e-6, 1, s.std).astype(np.float32); s.n = len(x); s.T = np.array([len(f[d]["actions"]) for d in demos]); s.demo = np.repeat(np.arange(len(demos)), s.T); s.t = np.concatenate([np.arange(k) for k in s.T])
        s.block = {}; a = 0
        for q in KEYS: k = f[demos[0]]["obs"][q].shape[1]; s.block[q] = (a, a + k); a += k
        s.x, s.y = (torch.from_numpy(s.norm(v)) for v in (x, y)); s.a, s.r, s.d = (torch.from_numpy(g(k, None).astype(np.float32)) for k in ("actions", "rewards", "dones")); s.img = s.nxt = None
        if cams:
            Z = np.load(f"{W}/{task}_images.npz"); I = np.stack([Z[c] for c in cams], 1); L = np.stack([Z[c + "_last"] for c in cams], 1); assert len(I) == s.n; J = np.concatenate([I[1:], I[:1]]); J[np.cumsum(s.T) - 1] = L; s.img, s.nxt = (torch.from_numpy(np.ascontiguousarray(v.transpose(0, 1, 4, 2, 3))) for v in (I, J))

    def norm(s, x):
        """The project's normalisation; the blocks in drop are replaced by their mean (0), so that the policy never sees them."""
        z = ((x - s.mean) / s.std).astype(np.float32)
        for q in s.drop: z[..., s.block[q][0]:s.block[q][1]] = 0
        return z

    def batch(s, i):
        im = lambda v: v[i].float().div_(255) if v is not None else torch.zeros(len(i), 0)
        return dict(images=im(s.img), robot_state=s.x[i], action=s.a[i], reward=s.r[i], done=s.d[i], next_images=im(s.nxt), next_robot_state=s.y[i])


class StateOnly(torch.nn.Module):
    """The project's encoder without a camera: only its branch for the numbers."""

    def __init__(s, dim, out=128):
        super().__init__(); from safe_o2o_robomimic import RobotStateEncoder; s.net = RobotStateEncoder(dim, out_dim=out); s.output_dim = out

    def forward(s, images, x): return s.net(x)


def nets(data, critics=2):
    dim, act, v = data.x.shape[1], data.a.shape[1], len(data.cams); enc = lambda: ObservationEncoder(v, dim) if v else StateOnly(dim); e = enc(); o = e.output_dim
    return dict(bc_encoder=e, bc_policy=DeterministicPolicy(o, act), rl_encoder=enc(), actor=DeterministicPolicy(o, act), critics=CriticEnsemble(critics, o, act))


def trainer(data, critics=2, **kw):
    """The project's trainer with the settings of its Lift script; kw changes single settings."""
    c = dict(actor_lr=2e-5, critic_lr=3e-4, bc_lr=3e-4, gamma=0.99, tau=5e-3, lambda_bc=20.0, lambda_unc=0.1, actor_update_freq=4, freeze_rl_encoder=True, device=torch.device("cpu")); c.update(kw); return SafeOfflineTrainer(**nets(data, critics), **c)


def loader(data, rng, batch=64):
    p = rng.permutation(data.n); return [torch.from_numpy(p[k:k + batch]) for k in range(0, data.n - batch + 1, batch)]


def fit_bc(tr, data, rng, epochs=40, log=None):
    L = []
    for e in range(epochs): L.append(float(np.mean([tr.train_bc_step(data.batch(i))["bc_loss"] for i in loader(data, rng)]))); log and log(f"bc {e + 1} {L[-1]:.6f}")
    return L


def starts(task, n, first=1000):
    """n start states: episode k uses its own random generator, so every policy meets the same scenes."""
    return [first + k for k in range(n)]


def seed_env(env, k):
    """All samplers of the simulator share env.rng, so its state is replaced in place."""
    env.rng.bit_generator.state = np.random.default_rng(k).bit_generator.state; np.random.seed(k)


class Player:
    """Rollouts. act(images, state) -> action; the pictures are turned upright only if upright=True (the project's evaluator does not turn them)."""

    def __init__(s, data, cams=None):
        s.data = data; s.cams = data.cams if cams is None else cams; s.env = make(data.task, images=bool(s.cams), sensor=False); s.steps = STEPS[data.task]; s.k = None; own = s.env._reset_internal

        def inner():                                                  # the random numbers after the scene is built are kept, so a second policy can start in the same scene without building it again
            if s.env.hard_reset: s.after = copy.deepcopy(s.env.rng.bit_generator.state)
            else: s.env.rng.bit_generator.state = copy.deepcopy(s.after)
            own()
        s.env._reset_internal = inner

    def start(s, k):
        """Start k. The first call builds the scene (about 1 s), later calls for the same k put everything back."""
        s.env.hard_reset = k != s.k
        if s.env.hard_reset: seed_env(s.env, k)
        s.k = k; return s.env.reset()

    def look(s, o, upright=False, image="camera"):
        x = np.concatenate([np.asarray(o["object-state" if q == "object" else q], np.float32).reshape(-1) for q in KEYS]); x = torch.from_numpy(s.data.norm(x)[None]); im = None
        if s.cams:
            im = np.stack([picture(s.env, c)[::-1] if upright else picture(s.env, c) for c in s.cams]).astype(np.float32) / 255; im = np.zeros_like(im) if image == "black" else im; im = torch.from_numpy(np.ascontiguousarray(im.transpose(0, 3, 1, 2)))[None]
        return im, x

    @torch.no_grad()
    def play(s, act, k, steps=None, upright=False, image="camera", watch=None):
        """One episode from start k. Returns (success, steps)."""
        o = s.start(k)
        for t in range(steps or s.steps):
            im, x = s.look(o, upright, image); a = act(im, x); a = a[0].numpy() if torch.is_tensor(a) else a
            if watch is not None: watch(t, im, x, a, o)
            o, _, _, _ = s.env.step(a)
            if s.env._check_success(): return True, t + 1
        return False, steps or s.steps


def save(tr, f): torch.save({k: getattr(tr, k).state_dict() for k in ("bc_encoder", "bc_policy", "rl_encoder", "actor", "critics")}, f)


def load(tr, f):
    for k, v in torch.load(f, weights_only=True).items(): getattr(tr, k).load_state_dict(v)
    return tr


# ---- the adaptation stage on stored codes ------------------------------------------------------------------------------------------------
@torch.no_grad()
def codes(tr, data, chunk=512):
    """With a frozen encoder the code of every row never changes, so it is computed once: code, code of the next row, action of the cloned policy."""
    q = [(tr.rl_encoder(b["images"], b["robot_state"]), tr.rl_encoder(b["next_images"], b["next_robot_state"])) for b in (data.batch(torch.arange(k, min(k + chunk, data.n))) for k in range(0, data.n, chunk))]
    z, z2 = (torch.cat([p[i] for p in q]) for i in (0, 1)); return z, z2, tr.bc_policy(z)


def adapt(tr, data, rng, epochs=10, sign=1.0, code=None, watch=None):
    """The project's critic and actor updates (train_rl_step), but on stored codes. sign=-1 turns the critic's advice round, sign=0 removes it.
    Call tr.initialize_rl_from_bc() first. a1_check compares this function with the project's own step."""
    import torch.nn.functional as F
    z, z2, b = code or codes(tr, data); M = []
    for e in range(epochs):
        for i in loader(data, rng):
            tr.update_index += 1; q = tr.critics(z[i], data.a[i])
            with torch.no_grad(): y = data.r[i] + tr.gamma * (1 - data.d[i]) * tr.target_critics(z2[i], tr.target_actor(z2[i])).mean(0)
            loss = ((q - y[None]) ** 2).mean(); tr.critic_opt.zero_grad(set_to_none=True); loss.backward(); tr.critic_opt.step()
            if tr.update_index % tr.actor_update_freq == 0:
                a = tr.actor(z[i]); q = tr.critics(z[i], a); l = -sign * q.mean(0).mean() + tr.lambda_bc * F.mse_loss(a, b[i]) + tr.lambda_unc * q.std(0, unbiased=False).mean(); tr.actor_opt.zero_grad(set_to_none=True); l.backward(); tr.actor_opt.step(); tr._soft_update(tr.actor, tr.target_actor, tr.tau)
            tr._soft_update(tr.critics, tr.target_critics, tr.tau); M.append(float(loss))
        if watch: watch(e + 1, tr, z, b)
    return M


def policy(tr, name):
    """name: bc or actor -> act(images, state)"""
    e, p = (tr.bc_encoder, tr.bc_policy) if name == "bc" else (tr.rl_encoder, tr.actor); [m.eval() for m in (e, p)]; return lambda im, x: p(e(im, x))


def evaluate(P, acts, ks, kws=None, log=None, limit=None):
    """acts: name -> policy; kws: name -> options of play; limit: name -> number of starts (default: all). Policies play the same starts in the same order. Returns name -> dict(success, steps)."""
    out = {n: dict(success=[], steps=[]) for n in acts}
    for j, k in enumerate(ks):
        for n, f in acts.items():
            if j >= (limit or {}).get(n, len(ks)): continue
            a, b = P.play(f, k, **((kws or {}).get(n, {}))); out[n]["success"].append(int(a)); out[n]["steps"].append(b)
        if log and (j + 1) % 25 == 0: log(f"{j + 1} starts " + " ".join(f"{n} {100 * np.mean(v['success']):.0f}%" for n, v in out.items()))
    return out
