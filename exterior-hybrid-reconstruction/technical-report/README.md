# Supplement: Hybrid Exterior Reconstruction from Few Photographs

Scripts and result files of the repeat and of the controlled tests in the report. Every script writes a JSON file to `out/`; the figures and tables of the report are made from these files.

## What is needed

- Python 3 with numpy, scipy, PyTorch (CPU), Pillow, safetensors and pycolmap 4
- the public code of VGGT (commit a288dd0) and the weights VGGT-1B (CC BY-NC 4.0)
- the training scenes of ETH3D "high-res multi-view" (undistorted photos, scans, reference cameras; CC BY-NC-SA 4.0)
- for x0, x8 and x9: the archived results of the project (`exterior-hybrid-reconstruction/results` in the public repository)

Environment variables: `ETH3D` (folder with the scenes), `EXT_WORK` (large intermediate files), `VGGT_SRC`, `VGGT_WEIGHTS`. Neither photographs, scans, weights nor depth maps are part of this archive.

## Scripts

| Script | Section | What it does |
|---|---|---|
| `x1_subsets.py <scene>` | 6.1 | photo sets with a controlled overlap, measured with the laser scan |
| `x2_vggt_runs.py`, `run_x2.sh`, `vggt_cpu.py` | 5, 6 | the network on all sets |
| `x3_classical.py`, `run_x3.sh` | 5, 6.1 | COLMAP with SIFT on all sets |
| `x4_hybrid.py`, `run_x4.sh` | 3, 6.1 | network as the start, bundle adjustment with a robust loss; rules frozen in `out/x4_frozen.txt` |
| `x5_poses.py` | 6.1 | errors of the relative poses of all pairs |
| `x10_when.py` | 6.1 | when the refinement helps or harms (made after the results were known) |
| `x0_check_project.py`, `x9_cameras_p12.py` | 5 | camera errors on the twelve photographs of the recorded study |
| `x8_project_protocol.py` | 5 | dense result of the repeat with the evaluation of the recorded study |
| `x6_dense.py <scene> <set>`, `run_x6.sh` | 6.2, 6.3 | dense result for five ways to place the depth maps, with and without the filter |
| `x7_blind.py` | 6.3 | a wrong scale on perfect depth maps |
| `x11_summary.py` | 6.2, 6.3 | summary over the scenes with bootstrap intervals |
| `x12_connected.py` | 6.2 | the check of the connection that was added after the results were known; `out/x6_playground_c12_connected.json` is the dense result with it |
| `x13_classical_focal.py`, `run_x13.sh` | 6.1 | classical reconstruction with three first focal lengths (default of the program, network, known calibration) and three seeds |
| `x14_baseline_scores.py` | 6.1 | scores of these runs, compared with the network and the hybrid |
| `x15_checks.py focal`, `x15_checks.py protocol` | 5, 6.2 | the dense test with the focal lengths of the network; the recorded study with the sampling and the weights of the project |

Order: x1, x2, x3, x4, then the others.

## Note

An AI assistant (Claude, Anthropic) helped to write the scripts and to draft the text of the report; the author is responsible for the content.
