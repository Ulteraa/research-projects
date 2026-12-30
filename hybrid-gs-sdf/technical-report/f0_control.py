"""Hybrid GS + SDF prototype: two control runs for f0_losses.py.

Usage:  python -I -B f0_control.py <copy of the folder hybrid-gs-sdf> [steps, default 3000; about 25 minutes on 4 processor threads]
Run B: the project's own SDFDecoder, the same optimizer and step size, but a loss that knows the truth
       (the signed distance to the sphere). It shows whether the network and the step size can learn the shape at all.
Run C: the project's own three losses, with the weight of the Eikonal loss raised from 0.05 to 1.0.
       It shows whether the weights decide the result.
The data is a made-up sphere of radius 0.5. Nothing is written.
"""
import sys, os, ast, math, time
from typing import Tuple, List, Dict
import torch, torch.nn as nn, torch.nn.functional as F
root = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
src = open(os.path.join(root, "train_unified_world_model.py"), encoding="utf-8").read()
want = ["SDFDecoder", "point_bbox", "sample_surface_points", "nearest_distance", "sample_outside_points", "surface_zero_loss", "outside_positive_loss", "eikonal_loss"]
ns = dict(torch=torch, nn=nn, F=F, Tuple=Tuple, List=List, Dict=Dict, GaussianModel=object)
for node in ast.parse(src).body:
    if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in want:
        exec(compile(ast.Module(body=[node], type_ignores=[]), "prototype", "exec"), ns)
torch.set_num_threads(4); R = 0.5
def probe(dec, z, pts, tag):
    with torch.no_grad():
        g = torch.linspace(-0.6, 0.6, 41); grid = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3); rr = grid.norm(dim=1)
        f = dec(grid, z).squeeze(-1); centre = float(dec(torch.zeros(1, 3), z)); surf = float(dec(pts[:4000], z).abs().mean())
        inner = f[rr < 0.40]; outer = f[(rr > 0.60) & (rr < 0.75)]
        err_signed = float((f - (rr - R)).abs().mean()); err_unsigned = float((f - (rr - R).abs()).abs().mean())
        print(f"   {tag}: value at the centre {centre:+.3f} (signed distance: {-R:+.3f}, unsigned: {R:+.3f}); mean |f| on the surface {surf:.3f}; inside: mean {float(inner.mean()):+.3f}, negative {100*float((inner<0).float().mean()):.1f}%; "
              f"outside: mean {float(outer.mean()):+.3f}, negative {100*float((outer<0).float().mean()):.1f}%; mean error against the signed distance {err_signed:.3f}, against the unsigned distance {err_unsigned:.3f}", flush=True)
        return centre, float((inner < 0).float().mean()), err_signed, err_unsigned, surf
def fresh():
    torch.manual_seed(0)
    pts = torch.randn(20000, 3); pts = R * pts / pts.norm(dim=1, keepdim=True)
    dec = ns["SDFDecoder"](latent_dim=256, hidden_dim=256, n_layers=6); z = torch.zeros(1, 256)
    return pts, dec, z, torch.optim.Adam(dec.parameters(), lr=1e-4)

print(f"== run B: the same network and step size, a loss that knows the true signed distance ({STEPS} steps)")
pts, dec, z, opt = fresh(); probe(dec, z, pts, "before training"); t0 = time.time()
for step in range(1, STEPS + 1):
    x = (torch.rand(4096, 3) - 0.5) * 1.2
    loss = (dec(x, z).squeeze(-1) - (x.norm(dim=1) - R)).abs().mean()
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if step % max(1, STEPS // 3) == 0: probe(dec, z, pts, f"after {step} steps (loss {float(loss):.4f})")
c, neg, es, eu, sf = probe(dec, z, pts, "final")
print(f"RESULT run B ({time.time()-t0:.0f} s): with a loss that knows the truth, the same network and step size reach a value of {c:+.3f} at the centre (true {-R:+.3f}); {100*neg:.1f}% of the inside points are negative; mean error {es:.3f}")

print(f"== run C: the project's three losses, Eikonal weight 1.0 in place of 0.05 ({STEPS} steps)")
pts, dec, z, opt = fresh()
pool = torch.cat([ns["sample_outside_points"](pts, n=2048, margin=0.03, bbox_expand=0.20) for _ in range(10)], 0)
probe(dec, z, pts, "before training"); t0 = time.time()
for step in range(1, STEPS + 1):
    surf = ns["sample_surface_points"](pts, 2048); outp = pool[torch.randint(0, len(pool), (2048,))]
    l_s = ns["surface_zero_loss"](dec, surf, z); l_o = ns["outside_positive_loss"](dec, outp, z, margin=0.03)
    l_e = ns["eikonal_loss"](dec, torch.cat([surf + 0.01 * torch.randn_like(surf), outp], 0), z)
    loss = 1.0 * l_s + 0.2 * l_o + 1.0 * l_e
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if step % max(1, STEPS // 3) == 0: probe(dec, z, pts, f"after {step} steps (losses: surface {float(l_s.detach()):.4f}, outside {float(l_o.detach()):.4f}, eikonal {float(l_e.detach()):.4f})")
c, neg, es, eu, sf = probe(dec, z, pts, "final")
kind = ("close to the true signed distance" if es < 0.05 else "close to an unsigned distance (positive on both sides)" if eu < 0.05 else f"not a distance to the sphere (mean |f| on the surface {sf:.3f})" if sf > 0.1 else "almost zero everywhere")
print(f"RESULT run C ({time.time()-t0:.0f} s): with the Eikonal weight at 1.0 the field is {kind}: value at the centre {c:+.3f}; {100*neg:.1f}% of the inside points are negative; mean error against the signed distance {es:.3f}, against the unsigned distance {eu:.3f}")
