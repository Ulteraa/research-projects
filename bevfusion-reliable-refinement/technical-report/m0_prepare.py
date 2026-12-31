#!/usr/bin/env python3
"""M0: index files of nuScenes mini with the public converter. Usage: m0_prepare.py"""
from bev_model import *
from tools.dataset_converters import nuscenes_converter as nc
from tools.dataset_converters.update_infos_to_v2 import update_pkl_infos
nc.create_nuscenes_infos(NUS, "nuscenes", version="v1.0-mini", max_sweeps=10)
os.makedirs(f"{WORK}/cwd/data", exist_ok=True); os.chdir(f"{WORK}/cwd"); os.path.exists("data/nuscenes") or os.symlink(os.path.abspath(NUS), "data/nuscenes")      # the converter looks for data/nuscenes in the current folder
for s in ("train", "val"): update_pkl_infos("nuscenes", out_dir=NUS, pkl_path=f"{NUS}/nuscenes_infos_{s}.pkl")
