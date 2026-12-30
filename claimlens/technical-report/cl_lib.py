"""Shared parts of the CPU re-test (B series): the clean triplets, the masked statements, the four questions, and a small client for llama-server."""
import base64, collections, difflib, io, json, os, re, urllib.request
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); LAB = ("SUPPORT", "CONTRADICT", "NEUTRAL")
TOK = re.compile(r"\w+(?:[./-]\w+)*|[^\w\s]", re.UNICODE)


def join(t):
    return re.sub(r"([\(\[\{])\s+", r"\1", re.sub(r"\s+([,.;:!?%\)\]\}])", r"\1", " ".join(t))).strip()


def mask(c1, c2):
    """Token difference of two claims -> masked statement and the hidden spans of both claims (empty span = '<ABSENT>')."""
    a, b = TOK.findall(c1), TOK.findall(c2); out, v1, v2 = [], [], []
    for op, i, j, k, l in difflib.SequenceMatcher(None, [x.casefold() for x in a], [x.casefold() for x in b], autojunk=False).get_opcodes():
        x, y = join(a[i:j]) or "<ABSENT>", join(b[k:l]) or "<ABSENT>"
        if op == "equal" or x.casefold() == y.casefold(): out += a[i:j]; continue
        v1.append(x); v2.append(y); out.append(f"[P{len(v1)}]")
    return join(out), v1, v2


def triplets(path):
    """All clean triplets: true claim, false claim, own figure, other figure (each with its caption)."""
    bad = set(json.load(open(f"{H}/out/a1_conflict_ids.json"))); T = collections.defaultdict(dict); fig = lambda p: p.replace("jacs_data_", "chem_")
    for l in open(path):
        r = json.loads(l)
        if r["base_claim_id"] not in bad: T[r["base_claim_id"]][r["label_3class"].upper()] = r
    held = {json.loads(l)["base_claim_id"] for l in open(f"{H}/project_results/heldout300_v4_3/selection.jsonl")}; dev = {json.loads(l)["base_claim_id"] for l in open(f"{H}/project_results/dev21_v4_3/selection.jsonl")}; out = []
    for k, t in T.items():
        s, c, n = (t[x] for x in LAB); assert n["claim_text"].strip() == s["claim_text"].strip(), k
        out.append(dict(id=k, true=s["claim_text"].strip(), false=c["claim_text"].strip(), own=(fig(s["associated_figure_filepath"]), s["caption"].strip()), other=(fig(n["associated_figure_filepath"]), n["caption"].strip()),
                        domain=s["domain"], paper=s["paper_id"], part="dev" if k in dev else "held-out" if k in held else "new"))
    return out


def questions(t):
    """The questions about one figure. Order 1 puts the claim that comes first in lexical order at A, order 2 is the reverse; the labels never enter."""
    c1, c2 = sorted((t["true"], t["false"]), key=str.casefold); m, v1, v2 = mask(c1, c2)
    val = lambda v: "; ".join(f'[P{i+1}] = {"(no word)" if x == "<ABSENT>" else chr(34) + x + chr(34)}' for i, x in enumerate(v))
    single = lambda c: (f"Claim: {c}\n\nJudge the claim only by the figure and its caption. SUPPORT: the figure or caption shows what the claim says. CONTRADICT: the figure or caption shows the opposite of at least one part of the claim. "
                        "NEUTRAL: the figure and caption do not address the claim.\nAnswer with one word (SUPPORT, CONTRADICT or NEUTRAL).")
    blind = lambda x, y: (f"Statement with hidden parts: {m}\nOption A: {val(x)}\nOption B: {val(y)}\n\nJudge only by the figure and its caption which option is right. Answer N if the figure and caption do not address the statement.\nAnswer with one letter (A, B or N).")
    both = lambda x, y: (f"Statement A: {x}\nStatement B: {y}\n\nJudge only by the figure and its caption which statement is right. Answer N if the figure and caption do not address the statements.\nAnswer with one letter (A, B or N).")
    return dict(single_1=single(c1), single_2=single(c2), blind_12=blind(v1, v2), blind_21=blind(v2, v1), pair_12=both(c1, c2), pair_21=both(c2, c1)), dict(first_is_true=c1 == t["true"], masks=len(v1), masked=m, v1=v1, v2=v2)


def picture(path, tokens=640):
    """Figure on white, at most `tokens` cells of 32 x 32 pixels (the project's limit), sides multiples of 32."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None; im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"): im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, "white"); im = Image.alpha_composite(bg, im)
    im = im.convert("RGB"); w, h = im.size; f = min(1.0, (tokens / ((w / 32) * (h / 32))) ** 0.5); W, Hh = max(1, int(w * f / 32)), max(1, int(h * f / 32))
    im = im.resize((W * 32, Hh * 32), Image.LANCZOS); b = io.BytesIO(); im.save(b, "PNG"); return base64.b64encode(b.getvalue()).decode(), W * Hh


class Client:
    def __init__(self, port):
        self.u = f"http://127.0.0.1:{port}/completion"; self.marker = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=60)).get("media_marker", "<__media__>")

    def ask(self, img, caption, q, k=80):
        p = "<|im_start|>user\n" + (self.marker if img else "") + (f"Caption of the figure:\n{caption}\n\n" if caption else "") + f"{q}<|im_end|>\n<|im_start|>assistant\n"
        d = dict(prompt=dict(prompt_string=p, multimodal_data=[img]) if img else p, n_predict=1, n_probs=k, temperature=0.0, cache_prompt=True, post_sampling_probs=False)
        r = json.load(urllib.request.urlopen(urllib.request.Request(self.u, json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=1800))
        return r


def read(r, kind):
    """Probabilities of the three allowed answers from the first answer token (sum over spellings that begin an allowed answer)."""
    top = r["completion_probabilities"][0]["top_logprobs"]; names = LAB if kind.startswith("single") else ("A", "B", "N"); p = dict.fromkeys(names, 0.0); low = min(x["logprob"] for x in top)
    for x in top:
        t = x["token"].strip().upper()
        if not t: continue
        for n in names:
            if (n.startswith(t) if len(n) > 1 else t == n): p[n] += float(np.exp(x["logprob"])); break
    mass = sum(p.values()); p = {n: max(v, np.exp(low) / 2) for n, v in p.items()}; s = sum(p.values()); return {n: v / s for n, v in p.items()}, mass
