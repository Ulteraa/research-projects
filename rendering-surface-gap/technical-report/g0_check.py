#!/usr/bin/env python3
"""G0: does the flat renderer do what the text says? Splitting a splat is invisible; the Jacobian agrees with finite differences."""
from flatland import *
P = make(60, 0.15); a, C = cameras(9, 20); I = render(P, a, C); print("image range", float(I.min()), float(I.max()), "coverage", float((1 - render(P * 0 + P, a, C, 1.0) + I).mean()))
o = torch.sigmoid(P[:, 5]); l = -torch.log(1 - o); m = 4; Q = P.repeat_interleave(m, 0); print("opacity logits of the parts are chosen so that the optical thickness at the centre is l/m")
# exact split of the thickness at every pixel needs alpha_k(u) = 1 - (1 - alpha(u))^(1/m)
al, Z, col, _ = splat(P, a, C); ak = 1 - (1 - al) ** (1 / m); T = torch.cumprod(torch.cat([torch.ones_like(al[:, :1]), 1 - ak.repeat_interleave(m, 1)], 1), 1); J = (T[:, :-1] * ak.repeat_interleave(m, 1) * col.repeat_interleave(m, 1)[..., None]).sum(1); print("split into 4, exact in thickness: largest pixel change", float((J - I).abs().max()))
Q[:, 5] = torch.logit(1 - torch.exp(-l / m)).repeat_interleave(m); K = render(Q, a, C); print("split into 4 Gaussian splats with the same thickness at the centre: RMS", float((K - I).pow(2).mean().sqrt()), "max", float((K - I).abs().max()))
Jc = jacobian(P, a, C); d = torch.randn_like(P) * 1e-5; print("Jacobian against differences", float(((render(P + d, a, C) - render(P - d, a, C)).reshape(-1) / 2 - (Jc * d).sum((1, 2))).norm() / (Jc * d).sum((1, 2)).norm()))
