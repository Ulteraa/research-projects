#!/usr/bin/env python3
"""C5: how much does the best checkpoint of a run flatter the method? Usage: c5_retest.py <folder with the saved policies> [new episodes = 40]      -> out/c5_retest.json
Every run was tested m times during training with n episodes. All saved policies are tested again with new start states. For every run: reported best (first test), the same checkpoint in the second test, the last checkpoint,
and the value that the formula of the report expects if all checkpoints were equally good."""
import glob, re
from offline import *


def load(f):
    z = np.load(f); n = sum(k.startswith("w") for k in z.files); L = [(z[f"w{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)) for i in range(n)]; mu, sd, lo, hi, da = z["mu"], z["sd"], z["lo"], z["hi"], int(z["da"])
    def g(o):
        x = ((o - mu) / sd).astype(np.float32)
        for i, (w, b) in enumerate(L): x = w @ x + b; x = np.maximum(x, 0) if i < n - 1 else x
        return np.clip((np.tanh(x[:da]) + 1) / 2 * (hi - lo) + lo, -1, 1)
    return g


if __name__ == "__main__":
    folder = sys.argv[1]; new = int(sys.argv[2]) if len(sys.argv) > 2 else 40; F_ = f"{H}/out/c5_retest.json"; out = json.load(open(F_)) if os.path.exists(F_) else {}; rng = np.random.default_rng(0); z = rng.normal(size=(200000, 40))
    for r in sorted(glob.glob(f"{H}/out/runs/*.json")):
        tag = os.path.basename(r)[:-5]; d = json.load(open(r)); T = [h["returns"] for h in d["history"] if "returns" in h]; T = [(d["steps"] * (i + 1) // len(T), x) for i, x in enumerate(T)]          # the tests are equally spaced (every 1,500 updates); the log has one line per 1,000 updates and holds a test in the last line before it
        if tag in out or d["algo"] == "bc" or len(T) < 8: continue
        t0 = time.time(); first = [float(np.mean(x[:20])) for _, x in T]; sd = [float(np.std(x)) for _, x in T]; second = [float(np.mean(rollout(load(f"{folder}/{tag}_{s}.npz"), d["env"], new, 9000000 + 1000 * d["seed"])[0])) for s, _ in T]; b = int(np.argmax(first))
        out[tag] = dict(env=d["env"], algo=d["algo"], mode=d["mode"], seed=d["seed"], options=d["options"], steps=[s for s, _ in T], first=first, second=second, episode_sd=sd, best=b, reported=first[b], retest=second[b], last=second[-1], best_second=float(np.max(second)), expected=float(np.sqrt(np.mean(np.square(sd))) / math.sqrt(20) * z[:, :len(T)].max(1).mean()), seconds=time.time() - t0)
        print(tag, {k: round(v) for k, v in out[tag].items() if k in ("reported", "retest", "last", "expected")}, round(time.time() - t0), "s", flush=True); json.dump(out, open(F_, "w"), indent=1)
