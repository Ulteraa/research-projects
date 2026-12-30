#!/usr/bin/env python3
"""B1e: does the form of the answer explain why the direct judge of the re-test (one word) is better than the direct baseline of the frozen run (evidence first, verdict last), with the same model, figures, captions and 300 examples?
Three questions about each example, each read as four probabilities from the first token of the verdict. The text is the project's own prompt for the direct baseline and changes only after the claim and the caption, where the prompt says how to answer:
word     the answer is one word
first    the same JSON object, but the verdict is its first field
replay   the project's exact prompt, followed by the evidence that the model wrote in the frozen run; only the verdict is asked again. This also tests whether the local model (8 bits, llama.cpp) gives the recorded verdicts.
The figures come in a random order (fixed seed), so an unfinished run is a random sample. Results are appended to out/b1e_form.jsonl, so a stopped run goes on. Added on 30 December after the direct accuracy of the 8B model on the held-out triplets was known.
Usage: b1e_form.py <folder with paper_figures> <llama-server> <model folder> <folder claimlens/src of the project> [threads] [port]"""
import os, re, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from cl_lib import *
figs, server, models, src = sys.argv[1:5]; threads = sys.argv[5] if len(sys.argv) > 5 else "4"; port = sys.argv[6] if len(sys.argv) > 6 else "8111"; NAMES = LAB + ("ABSTAIN",) if isinstance(LAB, tuple) else list(LAB) + ["ABSTAIN"]
sys.dont_write_bytecode = True; sys.path.insert(1, src); from claimlens import prompts                     # the prompts of the project
FORM = json.dumps(prompts._decision_schema(), indent=2)


def prompt(claim, caption):
    class E: pass
    E.claim, E.caption = claim, caption; return prompts.baseline_prompt(E)


def ask(C, img, text, prefix):
    p = f"<|im_start|>user\nVisual source FULL:{C.marker}{text}<|im_end|>\n<|im_start|>assistant\n{prefix}"
    d = dict(prompt=dict(prompt_string=p, multimodal_data=[img]), n_predict=1, n_probs=80, temperature=0.0, cache_prompt=True, post_sampling_probs=False)
    top = json.load(urllib.request.urlopen(urllib.request.Request(C.u, json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=1800))["completion_probabilities"][0]["top_logprobs"]; q = dict.fromkeys(NAMES, 0.0); low = min(x["logprob"] for x in top)
    for x in top:
        t = x["token"].strip().upper()
        for n in NAMES:
            if t and n.startswith(t): q[n] += float(np.exp(x["logprob"])); break
    mass = sum(q.values()); return {n: float(np.log(max(v, np.exp(low) / 2) / max(mass, 1e-12))) for n, v in q.items()}, mass


def three(r):
    """The three questions of one stored example: text and beginning of the answer."""
    full = prompt(r["claim"], r["caption"]); raw = r["prediction"]["raw_output"]; end = [m.end() for m in re.finditer(r'"label"\s*:\s*"', raw)]; assert len(end) == 1
    i = full.index("Allowed source IDs are"); word = full[:i] + "Answer with one word (SUPPORT, CONTRADICT, NEUTRAL or ABSTAIN).\n"
    lab = '  "label": "<SUPPORT | CONTRADICT | NEUTRAL | ABSTAIN>"'; assert FORM.count(",\n" + lab) == 1 and full.count(FORM) == 1; first = full.replace(FORM, "{\n" + lab + ",\n" + FORM.replace(",\n" + lab, "")[2:])
    return dict(word=(word, ""), first=(first, '{\n  "label": "'), replay=(full, raw[:end[0]]))


if __name__ == "__main__":
    R = [r for r in map(json.loads, open(f"{H}/project_results/heldout300_v4_3/predictions.jsonl")) if r["system"] == "baseline"]; name = f"{H}/out/b1e_form.jsonl"; done = {(d["id"], d["q"]) for d in map(json.loads, open(name))} if os.path.exists(name) else set()
    F = sorted({r["image_path"] for r in R}); F = {f: i for i, f in zip(np.random.default_rng(12).permutation(len(F)), F)}; R.sort(key=lambda r: F[r["image_path"]]); N = 3 * len(R) - len(done); print(N, "questions,", len(done), "already there", flush=True)
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(os.path.dirname(os.path.dirname(server)), "lib")); srv = subprocess.Popen([server, "-m", f"{models}/Qwen3VL-8B-Instruct-Q8_0.gguf", "--mmproj", f"{models}/mmproj-Qwen3VL-8B-Instruct-F16.gguf", "-c", "8192", "-np", "1", "-t", threads, "-tb", threads, "--port", port, "--host", "127.0.0.1", "--no-webui"], stdout=open(f"{H}/out/server_8B_form.log", "w"), stderr=subprocess.STDOUT, env=env)
    try:
        for _ in range(600):
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)).get("status") == "ok": break
            except Exception: time.sleep(1)
        C = Client(port); t0 = time.time(); k = 0; last = None
        with open(name, "a") as out:
            for r in R:
                path = f"{figs}/{r['image_path'].split('/MuSciClaims/')[1]}".replace("jacs_data_", "chem_")
                if path != last: img, _ = picture(path); last = path
                for q, (text, prefix) in three(r).items():
                    if (r["claim_id"], q) in done: continue
                    lp, mass = ask(C, img, text, prefix); out.write(json.dumps(dict(id=r["claim_id"], base=r["base_claim_id"], paper=r["paper_id"], truth=r["ground_truth"], recorded=r["prediction"]["label"], q=q, lp={n: round(v, 4) for n, v in lp.items()}, mass=round(mass, 4))) + "\n"); out.flush(); k += 1
                    if k % 30 == 0: print(f"{k}/{N}  {(time.time()-t0)/k:.2f} s per question, {(time.time()-t0)/k*(N-k)/60:.0f} min left", flush=True)
    finally: srv.terminate()
