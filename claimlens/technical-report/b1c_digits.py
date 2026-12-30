#!/usr/bin/env python3
"""B1c: asks some direct questions again and stores the logarithm of the probabilities. b1_retest.py stored six digits, and a very sure model gives values below 5e-7, which became 0. If both joint hypotheses of a pair (first claim right, second claim right) are 0, the direction cannot be read.
Only those pairs are asked again (same server program, same question, same evidence). The six digits must agree with the first run; the script reports the largest difference.
Usage: b1c_digits.py <test_set.jsonl> <folder with paper_figures> <llama-server> <model folder> <2B|4B|8B> [threads] [port]     -> out/b1c_<model>_full.jsonl"""
import subprocess, sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cl_lib import *
data, figs, server, models, size = sys.argv[1:6]; threads = sys.argv[6] if len(sys.argv) > 6 else "4"; port = sys.argv[7] if len(sys.argv) > 7 else "8112"
D = {(r["id"], r["fig"], r["q"]): r for r in map(json.loads, open(f"{H}/out/b1_{size}_full.jsonl"))}; T = [t for t in triplets(data) if t["part"] != "dev"]; J = []
for t in T:
    for f in ("own", "other"):
        a, b = (np.array(D[(t["id"], f, q)]["p"]) for q in ("single_1", "single_2"))
        if "lp" not in D[(t["id"], f, "single_1")] and a[0] * b[1] == 0 and a[1] * b[0] == 0 and (f == "own" or a[2] * b[2] == 0): J.append((t, f))      # for the other figure only the answer NEUTRAL counts
J.sort(key=lambda x: x[0][x[1]])                                       # the same figure one after the other: its picture is encoded once
print(size, "pairs to ask again:", len(J), flush=True)
if not J: sys.exit()
env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(os.path.dirname(os.path.dirname(server)), "lib"), LLAMA_ARG_CACHE_RAM="0")
srv = subprocess.Popen([server, "-m", f"{models}/Qwen3VL-{size}-Instruct-Q8_0.gguf", "--mmproj", f"{models}/mmproj-Qwen3VL-{size}-Instruct-F16.gguf", "-c", "8192", "-np", "1", "-t", threads, "-tb", threads, "--port", port, "--host", "127.0.0.1", "--no-webui"], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env)
try:
    for _ in range(600):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)).get("status") == "ok": break
        except Exception: time.sleep(1)
    C = Client(port); worst = 0
    with open(f"{H}/out/b1c_{size}_full.jsonl", "w") as out:
        for k, (t, f) in enumerate(J):
            fig, cap = t[f]; img, _ = picture(f"{figs}/{fig}"); Q, _ = questions(t)
            for q in ("single_1", "single_2"):
                p, mass = read(C.ask(img, cap, Q[q]), q); worst = max(worst, float(np.abs(np.array(list(p.values())) - np.array(D[(t["id"], f, q)]["p"])).max())); out.write(json.dumps(dict(id=t["id"], fig=f, q=q, p=[round(x, 6) for x in p.values()], lp=[round(float(np.log(x)), 4) for x in p.values()], mass=round(mass, 4))) + "\n")
            out.flush()
            if k % 20 == 0: print(k + 1, "of", len(J), "largest difference to the first run", worst, flush=True)
    print("DONE", len(J), "largest difference to the first run", worst)
finally:
    srv.terminate()
