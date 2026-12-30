#!/usr/bin/env python3
"""B1f: which part of the prompt explains why the direct judge of the re-test is better than the direct baseline of the frozen run? Added on 30 December, after b1e_form.py had shown that neither the form of the answer nor the answer ABSTAIN is the reason.
All questions want one word and offer SUPPORT, CONTRADICT or NEUTRAL. Two properties change, the text of the instructions and the place of the claim:
project_claim_first     the project's prompt for the direct baseline (instructions, claim, caption) without the lines about ABSTAIN; the first step away from `word` of b1e_form.py
project_caption_first   the same text, but the caption comes before the claim
short_claim_first       the question of the re-test, but the claim comes before the caption
(short_caption_first    is the direct judge of the re-test itself; its answers are in out/b1_8B_full.jsonl)
Same 300 examples, model, figures and random order of the figures as b1e_form.py. Results: out/b1f_prompt.jsonl.
Usage: b1f_prompt.py <folder with paper_figures> <llama-server> <model folder> <folder claimlens/src of the project> [threads] [port]"""
import json, os, subprocess, sys, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np
from b1e_form import ask, prompt, figs, server, models, threads, port
from cl_lib import Client, picture, questions
ONE = "Answer with one word (SUPPORT, CONTRADICT or NEUTRAL)."


def three(r):
    """Text after the figure, and text before the figure, of the three questions."""
    c, cap = r["claim"], r["caption"]; full = prompt(c, cap); a = "- ABSTAIN: relevant evidence should be present but is unreadable, or the process failed."; assert full.count("\n" + a) == 1
    full = full.replace("\n" + a, ""); i = full.index("Allowed source IDs are"); block = f"Claim:\n{c}\n\nCaption:\n{cap[:9000]}\n\n"; assert full[:i].endswith(block) and "ABSTAIN" not in full[:i]; head = full[:i][:-len(block)]
    t = questions(dict(true=c, false=c + " x"))[0]["single_1"]; assert t.startswith(f"Claim: {c}\n\n") and t.endswith(ONE); rest = t[len(f"Claim: {c}\n\n"):]
    return dict(project_claim_first=("Visual source FULL:", head + block + ONE + "\n"), project_caption_first=("Visual source FULL:", head + f"Caption:\n{cap[:9000]}\n\nClaim:\n{c}\n\n" + ONE + "\n"), short_claim_first=("", f"Claim: {c}\n\nCaption of the figure:\n{cap}\n\n{rest}"))


def short_caption_first(r):
    return "", f"Caption of the figure:\n{r['caption']}\n\n" + questions(dict(true=r["claim"], false=r["claim"] + " x"))[0]["single_1"]


def put(C, img, before, text):
    """`ask` of b1e_form.py writes 'Visual source FULL:' before the figure; the short question has nothing there."""
    class D: u, marker = C.u, C.marker
    if before: return ask(D, img, text, "")
    p = f"<|im_start|>user\n{C.marker}{text}<|im_end|>\n<|im_start|>assistant\n"; d = dict(prompt=dict(prompt_string=p, multimodal_data=[img]), n_predict=1, n_probs=80, temperature=0.0, cache_prompt=True, post_sampling_probs=False)
    top = json.load(urllib.request.urlopen(urllib.request.Request(C.u, json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=1800))["completion_probabilities"][0]["top_logprobs"]; N = ("SUPPORT", "CONTRADICT", "NEUTRAL", "ABSTAIN"); q = dict.fromkeys(N, 0.0); low = min(x["logprob"] for x in top)
    for x in top:
        t = x["token"].strip().upper()
        for n in N:
            if t and n.startswith(t): q[n] += float(np.exp(x["logprob"])); break
    mass = sum(q.values()); return {n: float(np.log(max(v, np.exp(low) / 2) / max(mass, 1e-12))) for n, v in q.items()}, mass


if __name__ == "__main__":
    R = [r for r in map(json.loads, open(f"{H}/project_results/heldout300_v4_3/predictions.jsonl")) if r["system"] == "baseline"]; name = f"{H}/out/b1f_prompt.jsonl"; done = {(d["id"], d["q"]) for d in map(json.loads, open(name))} if os.path.exists(name) else set()
    F = sorted({r["image_path"] for r in R}); F = {f: i for i, f in zip(np.random.default_rng(12).permutation(len(F)), F)}; R.sort(key=lambda r: F[r["image_path"]]); check = {r["claim_id"] for r in R[::30]}; N = 3 * len(R) + len(check) - len(done); print(N, "questions,", len(done), "already there", flush=True)
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(os.path.dirname(os.path.dirname(server)), "lib")); srv = subprocess.Popen([server, "-m", f"{models}/Qwen3VL-8B-Instruct-Q8_0.gguf", "--mmproj", f"{models}/mmproj-Qwen3VL-8B-Instruct-F16.gguf", "-c", "8192", "-np", "1", "-t", threads, "-tb", threads, "--port", port, "--host", "127.0.0.1", "--no-webui"], stdout=open(f"{H}/out/server_8B_prompt.log", "w"), stderr=subprocess.STDOUT, env=env)
    try:
        for _ in range(600):
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)).get("status") == "ok": break
            except Exception: time.sleep(1)
        C = Client(port); t0 = time.time(); k = 0; last = None
        with open(name, "a") as out:
            for f in dict.fromkeys(r["image_path"] for r in R):          # one figure after the other; per kind of question, so that the server can keep the common beginning
                E = [r for r in R if r["image_path"] == f]; img = None
                for q in ("project_caption_first", "project_claim_first", "short_claim_first", "short_caption_first"):
                    for r in E:
                        if (r["claim_id"], q) in done or (q == "short_caption_first" and r["claim_id"] not in check): continue
                        if img is None: img, _ = picture(f"{figs}/{f.split('/MuSciClaims/')[1]}".replace("jacs_data_", "chem_"))
                        before, text = short_caption_first(r) if q == "short_caption_first" else three(r)[q]; lp, mass = put(C, img, before, text); k += 1
                        out.write(json.dumps(dict(id=r["claim_id"], base=r["base_claim_id"], paper=r["paper_id"], truth=r["ground_truth"], q=q, lp={n: round(v, 4) for n, v in lp.items()}, mass=round(mass, 4))) + "\n"); out.flush()
                        if k % 30 == 0: print(f"{k}/{N}  {(time.time()-t0)/k:.2f} s per question, {(time.time()-t0)/k*(N-k)/60:.0f} min left", flush=True)
    finally: srv.terminate()
