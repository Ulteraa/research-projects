#!/usr/bin/env python3
"""Measures the finished fields again from their stored weights (one definition for all runs). Usage: GSSDF=... rescore.py   -> out/final_space.json, out/final_plane.json: {run: {measure: value}}"""
import glob, importlib, json, os, re, sys, torch
H = os.path.dirname(os.path.abspath(__file__)); import field, flat
R = json.load(open(f"{H}/out/final_space.json")) if os.path.exists(f"{H}/out/final_space.json") else {}; seen = {}
for w in sorted(glob.glob(f"{H}/out/f2w/*.pt")):
    t = os.path.basename(w)[:-3]; j = f"{H}/out/f2/{t}.json"
    if not os.path.exists(j) or (t in R and R[t]["time"] == os.path.getmtime(w)): continue
    r = json.load(open(j)); f = field.Field(0, width=r["width"], latent=r["latent"]); W = torch.load(w); f.net.load_state_dict(W["net"]); f.z = W["z"]; k = (r["shape"], r["seed"])
    if k not in seen: g = torch.Generator().manual_seed(100 + r["seed"]); seen[k] = field.cloud(r["shape"], 20000, g)
    m = field.measure(f, r["shape"], seen[k]); R[t] = dict(time=os.path.getmtime(w), shape=r["shape"], variant=r["variant"], seed=r["seed"], steps=r["steps"], **{a: round(b, 5) for a, b in m.items()})
json.dump(R, open(f"{H}/out/final_space.json", "w"), indent=0)
R = json.load(open(f"{H}/out/final_plane.json")) if os.path.exists(f"{H}/out/final_plane.json") else {}
for w in sorted(glob.glob(f"{H}/out/flat/*.pt")):
    t = os.path.basename(w)[:-3]; j = w[:-3] + ".json"
    if not os.path.exists(j) or (t in R and R[t]["time"] == os.path.getmtime(w)): continue
    r = json.load(open(j)); W = torch.load(w); f = flat.Field(0, W[[k for k in W if k.endswith("weight")][0]].shape[0], r["latent"]); f.net.load_state_dict(W); g = torch.Generator().manual_seed(100 + r["seed"]); m = flat.measure(f, r["shape"], flat.cloud(r["shape"], 5000, g)); R[t] = dict(time=os.path.getmtime(w), shape=r["shape"], variant=r["variant"], seed=r["seed"], steps=r["steps"], **{a: round(b, 5) for a, b in m.items()})
json.dump(R, open(f"{H}/out/final_plane.json", "w"), indent=0)
