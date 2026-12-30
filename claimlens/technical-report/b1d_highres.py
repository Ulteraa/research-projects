#!/usr/bin/env python3
"""B1d: does a larger picture change the direction? The re-test shows a figure with at most 640 cells of 32 x 32 pixels (the limit of the project), and most figures of the benchmark are much larger. Here the own figures are shown again with a higher limit.
Added after the caption-only answers of the 4B model were known. Only pairs whose figure is larger than the new limit, in a random order (fixed seed); six questions for each pair (both single claims, blind and both shown in both orders). Answers are appended to out/b1d_<model>_<cells>.jsonl, so a stopped run goes on.
Usage: b1d_highres.py <test_set.jsonl> <folder with paper_figures> <llama-server> <model folder> <2B|4B|8B> <cells> <pairs> [threads] [port]"""
import collections, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cl_lib import *
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; data, figs, server, models, size = sys.argv[1:6]; cells, pairs = map(int, sys.argv[6:8]); threads = sys.argv[8] if len(sys.argv) > 8 else "8"; port = sys.argv[9] if len(sys.argv) > 9 else "8111"
T = [t for t in triplets(data) if t["part"] != "dev"]; native = lambda f: (lambda s: s[0] / 32 * s[1] / 32)(Image.open(f"{figs}/{f}").size); T = [t for t in T if native(t["own"][0]) >= cells]; print(len(T), "pairs with a figure of at least", cells, "cells"); T = [T[i] for i in np.random.default_rng(21).permutation(len(T))][:pairs]
name = f"{H}/out/b1d_{size}_{cells}.jsonl"; done = {(d["id"], d["fig"], d["q"]) for d in map(json.loads, open(name))} if os.path.exists(name) else set(); jobs = collections.OrderedDict()
for t in T:
    for q, text in questions(t)[0].items():
        if (t["id"], "own", q) not in done: jobs.setdefault(t["own"], []).append((t["id"], q, text))
N = sum(map(len, jobs.values())); print(f"{size}, {cells} cells: {N} questions about {len(jobs)} figures, {len(done)} already there", flush=True)
if not N: sys.exit()
env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(os.path.dirname(os.path.dirname(server)), "lib"))
srv = subprocess.Popen([server, "-m", f"{models}/Qwen3VL-{size}-Instruct-Q8_0.gguf", "--mmproj", f"{models}/mmproj-Qwen3VL-{size}-Instruct-F16.gguf", "-c", "8192", "-np", "1", "-t", threads, "-tb", threads, "--port", port, "--host", "127.0.0.1", "--no-webui"], stdout=open(f"{H}/out/server_{size}_{cells}.log", "w"), stderr=subprocess.STDOUT, env=env)
try:
    for _ in range(600):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)).get("status") == "ok": break
        except Exception: time.sleep(1)
    C = Client(port); t0 = time.time(); k = 0
    with open(name, "a") as out:
        for (fig, cap), J in jobs.items():
            img, shown = picture(f"{figs}/{fig}", cells)
            for tid, q, text in J:
                r = C.ask(img, cap, text); p, mass = read(r, q); tm = r.get("timings", {})
                out.write(json.dumps(dict(id=tid, fig="own", q=q, p=[round(x, 6) for x in p.values()], lp=[round(float(np.log(x)), 4) for x in p.values()], mass=round(mass, 4), first=r["content"], n=tm.get("prompt_n"), cached=tm.get("cache_n"), cells=shown)) + "\n"); k += 1
            out.flush(); print(f"{k}/{N}  {(time.time()-t0)/k:.2f} s per question, {(time.time()-t0)/k*(N-k)/60:.0f} min left; {shown} cells, {tm.get('cache_n', 0) + tm.get('prompt_n', 0)} tokens", flush=True)
finally:
    srv.terminate()
