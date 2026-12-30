"""Hybrid GS + SDF prototype: a small CPU test of the SDF losses.

Usage:  python -I -B f0_losses.py <copy of the folder hybrid-gs-sdf> [steps, default 29000 = the script's 30,000 iterations minus the first 1,000 without SDF losses; about 90 minutes on 4 processor threads]
The class SDFDecoder and the loss and sampling functions are taken from the project's own file
train_unified_world_model.py (only these pieces: the file as a whole needs the 3D Gaussian Splatting
repository and a graphics card). The data is a made-up sphere. Nothing is written.
"""
import sys, os, ast, math, time, types
from typing import Tuple, List, Dict
import torch, torch.nn as nn, torch.nn.functional as F
root = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 29000
src = open(os.path.join(root, "train_unified_world_model.py"), encoding="utf-8").read()
want = ["SDFDecoder", "point_bbox", "sample_surface_points", "nearest_distance", "sample_outside_points", "surface_zero_loss", "outside_positive_loss", "eikonal_loss", "gaussian_surface_consistency_loss"]
tree = ast.parse(src); ns = dict(torch=torch, nn=nn, F=F, Tuple=Tuple, List=List, Dict=Dict, GaussianModel=object)
found = []
for node in tree.body:
    if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in want:
        exec(compile(ast.Module(body=[node], type_ignores=[]), "prototype", "exec"), ns); found.append(node.name)
print("== pieces taken from the project's file:", found)
torch.manual_seed(0); torch.set_num_threads(4)
R = 0.5
pts = torch.randn(20000, 3); pts = R * pts / pts.norm(dim=1, keepdim=True)            # a closed surface: a sphere of radius 0.5
dec = ns["SDFDecoder"](latent_dim=256, hidden_dim=256, n_layers=6); z = torch.zeros(1, 256)
opt = torch.optim.Adam(dec.parameters(), lr=1e-4)                                      # --lr_main 1e-4, as in the script
W = dict(surface=1.0, outside=0.2, eik=0.05)                                           # the script's default weights
t0 = time.time()
pool = torch.cat([ns["sample_outside_points"](pts, n=2048, margin=0.03, bbox_expand=0.20) for _ in range(40)], 0)   # 40 calls of the project's sampler, made once
out_pts = pool
print(f"   a pool of {len(pool)} 'outside' points was drawn with the project's own sampler ({time.time()-t0:.0f} s); the training loop below draws from this pool to save time")
inside_share = float((out_pts.norm(dim=1) < R).float().mean())
print(f"RESULT the sampler for 'outside' points: {100*inside_share:.1f}% of its points lie inside the closed sphere (the sphere fills {100*(4/3*math.pi*R**3)/(2*R*1.2)**3:.1f}% of the sampling box); it only asks for a distance of more than 0.03 from the point cloud")
def probe(tag):
    with torch.no_grad():
        g = torch.linspace(-0.6, 0.6, 41); grid = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3); rr = grid.norm(dim=1)
        f = dec(grid, z).squeeze(-1); centre = float(dec(torch.zeros(1, 3), z)); surf = float(dec(pts[:4000], z).abs().mean())
        inner = f[rr < 0.40]; outer = f[(rr > 0.60) & (rr < 0.75)]
        sys.stdout.flush(); print(f"   {tag}: value at the centre of the sphere {centre:+.3f} (a signed distance would be {-R:+.3f}, an unsigned distance {R:+.3f}); mean |f| on the surface {surf:.3f}; inside the sphere: mean {float(inner.mean()):+.3f}, share of points with a negative value {100*float((inner<0).float().mean()):.1f}%; outside: mean {float(outer.mean()):+.3f}, negative {100*float((outer<0).float().mean()):.1f}%; negative anywhere in the box: {100*float((f<0).float().mean()):.2f}%")
        return centre, float((inner < 0).float().mean()), float((f < 0).float().mean())
probe("before training")
t0 = time.time()
for step in range(1, STEPS + 1):
    surf = ns["sample_surface_points"](pts, 2048); outp = pool[torch.randint(0, len(pool), (2048,))]
    l_s = ns["surface_zero_loss"](dec, surf, z); l_o = ns["outside_positive_loss"](dec, outp, z, margin=0.03)
    l_e = ns["eikonal_loss"](dec, torch.cat([surf + 0.01 * torch.randn_like(surf), outp], 0), z)
    loss = W["surface"] * l_s + W["outside"] * l_o + W["eik"] * l_e
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if step % max(1, STEPS // 8) == 0: probe(f"after {step} steps (losses: surface {float(l_s):.4f}, outside {float(l_o):.4f}, eikonal {float(l_e):.4f})")
centre, neg_in, neg_any = probe("final")
print(f"RESULT after {STEPS} steps with the script's losses, weights and step size: value at the centre of the closed sphere = {centre:+.3f}; points inside with a negative value = {100*neg_in:.1f}%; negative anywhere = {100*neg_any:.2f}%  [{time.time()-t0:.0f} s]")
print("== the coupling loss on Gaussian centres")
xyz = (0.5 * torch.randn(4096, 3)).requires_grad_(True); gs = types.SimpleNamespace(get_xyz=xyz)
for p in dec.parameters(): p.grad = None
l = ns["gaussian_surface_consistency_loss"](dec, gs, z, n_gauss=4096); l.backward()
gdec = math.sqrt(sum(float((p.grad ** 2).sum()) for p in dec.parameters() if p.grad is not None))
print(f"RESULT coupling loss = {float(l):.4f}; gradient reaches the Gaussian centres: {xyz.grad is not None and float(xyz.grad.norm()) > 0} (norm {float(xyz.grad.norm()):.4f}); gradient reaches the SDF network too: {gdec > 0} (norm {gdec:.4f}); so the loss pulls the centres toward the zero set and pulls the zero set toward the centres")
with torch.no_grad():
    zs = [float(dec(torch.zeros(1, 3), z + s * torch.randn(1, 256))) for s in (0.0, 0.1, 0.5, 1.0)]
print(f"   value at the centre when the scene code changes by noise of size 0, 0.1, 0.5, 1.0: {', '.join(f'{v:+.3f}' for v in zs)}")
