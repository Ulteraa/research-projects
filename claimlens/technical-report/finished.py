"""Which triplets can be analysed for a model? The 8B model asks the triplets in a fixed random order, so that an unfinished run is a random sample. The rule (only triplets that are complete with figure and caption and with the caption only) was decided before any of its answers was analysed (out/b_plan_notes.txt).
In the end all 388 triplets are complete for every model, so this file changes no result of the report."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); Q = ("single_1", "single_2", "blind_12", "blind_21", "pair_12", "pair_21")


def there(tag, cond):
    f = f"{H}/out/b1_{tag}_{cond}.jsonl"; return {(r["id"], r["fig"], r["q"]) for r in map(json.loads, open(f))} if os.path.exists(f) else None


def finished(T, tag, text=False):
    """The triplets of the list T that are complete for the model `tag` (text=True: also without figure and caption)."""
    D = [d for d in (there(tag, "full"), there(tag, "caption")) if d is not None]; T = [t for t in T if all((t["id"], f, q) in d for d in D for f in ("own", "other") for q in Q)]
    if text: d = there(tag, "text") or set(); T = [t for t in T if all((t["id"], "none", q) in d for q in Q[2:])]
    return T
