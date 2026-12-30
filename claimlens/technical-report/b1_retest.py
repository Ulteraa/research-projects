#!/usr/bin/env python3
"""B1: the re-test on a CPU. Starts llama-server with one Qwen3-VL model and asks every question once; the answer is read as three probabilities from the first token.
Conditions: full (figure + caption), caption (caption only), text (neither; only the comparison questions). Results are appended to out/b1_<model>_<condition>.jsonl, so a stopped run goes on.
Usage: b1_retest.py <test_set.jsonl> <folder with paper_figures> <llama-server> <model folder> <2B|4B|8B> <full|caption|text> <dev|test> [threads] [port]"""
import collections, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cl_lib import *
data, figs, server, models, size, cond, part = sys.argv[1:8]; threads = sys.argv[8] if len(sys.argv) > 8 else "8"; port = sys.argv[9] if len(sys.argv) > 9 else "8111"
T = [t for t in triplets(data) if (t["part"] == "dev") == (part == "dev")]
if size == "8B": T = [T[i] for i in np.random.default_rng(8).permutation(len(T))]          # random order, so that an unfinished run is a random sample of the triplets
name = f"{H}/out/b1_{size}_{cond}{'_dev' if part == 'dev' else ''}.jsonl"; done = {(d["id"], d["fig"], d["q"]) for d in map(json.loads, open(name))} if os.path.exists(name) else set()
jobs = collections.defaultdict(list)
for t in T:
    Q, info = questions(t)
    for f in (("own", "other") if cond != "text" else ("none",)):
        for q, text in Q.items():
            if cond == "text":
                if q.startswith("single"): continue
                text = text.split("\n\nJudge only")[0] + "\n\nNo figure is available. Which " + ("option" if q.startswith("blind") else "statement") + " is more likely to be right?\nAnswer with one letter (A or B)."
            if (t["id"], f, q) not in done: jobs[t[f] if f != "none" else ("none", "")].append((t["id"], f, q, text))
N = sum(map(len, jobs.values())); print(f"{size} {cond} {part}: {N} questions about {len(jobs)} figures, {len(done)} already there", flush=True)
if not N: sys.exit()
env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(os.path.dirname(os.path.dirname(server)), "lib"))
srv = subprocess.Popen([server, "-m", f"{models}/Qwen3VL-{size}-Instruct-Q8_0.gguf", "--mmproj", f"{models}/mmproj-Qwen3VL-{size}-Instruct-F16.gguf", "-c", "8192", "-np", "1", "-t", threads, "-tb", threads, "--port", port, "--host", "127.0.0.1", "--no-webui"],
                       stdout=open(f"{H}/out/server_{size}_{cond}.log", "w"), stderr=subprocess.STDOUT, env=env)
try:
    for _ in range(600):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)).get("status") == "ok": break
        except Exception: time.sleep(1)
    C = Client(port); t0 = time.time(); k = 0
    with open(name, "a") as out:
        for (fig, cap), J in jobs.items():
            img, cells = picture(f"{figs}/{fig}") if cond == "full" else (None, 0)
            for tid, f, q, text in J:
                r = C.ask(img, cap if cond != "text" else None, text); p, mass = read(r, q); tm = r.get("timings", {})
                out.write(json.dumps(dict(id=tid, fig=f, q=q, p=[round(x, 6) for x in p.values()], lp=[round(float(np.log(x)), 4) for x in p.values()], mass=round(mass, 4), first=r["content"], n=tm.get("prompt_n"), cached=tm.get("cache_n"), ms=round(tm.get("prompt_ms", 0)))) + "\n"); k += 1
            out.flush()
            if k % 60 < len(J): print(f"{k}/{N}  {(time.time()-t0)/k:.2f} s per question, {(time.time()-t0)/k*(N-k)/60:.0f} min left", flush=True)
finally:
    srv.terminate()
