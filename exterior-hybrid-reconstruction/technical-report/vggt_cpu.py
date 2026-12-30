"""VGGT-1B on a CPU: cameras, depth maps and depth confidence for a list of images (point and track heads are not used)."""
import os, sys, time
import numpy as np
import torch
SRC, WEIGHTS = os.environ["VGGT_SRC"], os.environ["VGGT_WEIGHTS"]          # folder of the public code, model.safetensors
sys.path.insert(0, SRC)
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from safetensors.torch import load_file


class Runner:
    def __init__(self, threads):
        torch.set_num_threads(threads); torch.set_grad_enabled(False); t = time.time(); self.m = VGGT(enable_point=False, enable_track=False); sd = load_file(WEIGHTS)
        r = self.m.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("point_head", "track_head"))}, strict=True); self.m.eval(); del sd; print(f"model loaded in {time.time()-t:.0f} s {r}", flush=True)

    def __call__(self, paths):
        x = load_and_preprocess_images(list(map(str, paths))); t = time.time()                  # width 518, height by aspect ratio
        with torch.autocast("cpu", dtype=torch.bfloat16): tok, ps = self.m.aggregator(x[None])
        tok = [a.float() if a is not None else None for a in tok]; pose = self.m.camera_head(tok)[-1]; E, K = pose_encoding_to_extri_intri(pose, x.shape[-2:]); d, c = self.m.depth_head(tok, x[None], ps)
        return dict(extrinsic=E[0].numpy().astype(np.float64), intrinsic=K[0].numpy().astype(np.float64), depth=d[0, ..., 0].numpy().astype(np.float32), conf=c[0].numpy().astype(np.float32), size=np.array(x.shape[-2:]), seconds=time.time() - t)


if __name__ == "__main__":
    R = Runner(int(sys.argv[2])); o = R(sys.argv[3:]); np.savez_compressed(sys.argv[1], names=np.array([os.path.basename(p) for p in sys.argv[3:]]), **o); print({k: getattr(v, "shape", v) for k, v in o.items()})
