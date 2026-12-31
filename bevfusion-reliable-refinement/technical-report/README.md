# Supplement: Reliable Camera-LiDAR Fusion in the Bird's-Eye View

Scripts and result files of the report. Every script writes a JSON file to `out/`; the figures and numbers of the report are made from these files. Neither images, laser scans, weights nor feature maps are part of this archive.

## What is needed

- Python 3 with PyTorch, mmengine, mmcv, mmdet, numba, the nuScenes devkit and the public code of MMDetection3D 1.4.0
- nuScenes v1.0-mini (non-commercial licence of the data set)
- the public camera+LiDAR checkpoint of BEVFusion from the MMDetection3D project page (`bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-5239b1af.pth`)
- the public project code, for the fuser: `bevfusion-reliable-refinement/src/transfusion_head.py`

Environment variables: `MMDET3D` (public code), `NUS` (data), `BEV_CKPT` (checkpoint), `BEV_WORK` (large intermediate files), `PROJECT_HEAD` (file with the project's fuser).

## Scripts

| Script | Section | What it does |
|---|---|---|
| `bev_model.py` | all | the public detector; two of its steps are replaced by our own versions |
| `m0_prepare.py`, `m0_check.py` | all | index files; checks of the two replaced steps |
| `m1_features.py`, `run_m1.sh` | 5, 6, 7 | runs the detector on the 81 validation frames, on 247 of the 323 training frames, and on validation frames with changed inputs; stores the maps |
| `m3_baseline.py`, `m_eval.py` | 5 | scores of the public detector, of the true boxes, noise of the two scenes (official evaluation code) |
| `m5_mirror.py` | 4.2 | the reading position of the recorded refinement head, for all cells and for all true objects |
| `m2_data.py` | 6 | proposals, targets and patches, read in the recorded and in the repaired way |
| `m2_jitter.py [seeds]` | 6.1 | what a patch knows about the position of an object |
| `m2_refine.py [seeds]` | 6.2 | the refinement head on top of the frozen public detector, all variants |
| `m4_fusers.py train/test ...`, `run_m4.sh <python> <runs at the same time> [train\|test]` | 7 | the fusers: gate and convolution, with and without failures in the training, tested with complete and with missing sensors |
| `m6_pairs.py [condition]` | 5, 7 | the noise of a difference between two fusers on the same frames; every module against the public fuser, with intervals (Figure 10). Conditions: `clean@2`, `no camera map`, `no laser map`, `no laser map in front`, `cam_black`, `lidar_front` |

Order: m0, m1, m3, m5, m2, m4, m6.

The results in `out/m4/` cover all six conditions for the first random start of every fuser. The second random start was tested with complete inputs, without the camera map and without the LiDAR map. All tests use every second frame (41 of 81).

The refinement head in the public code was corrected after these tests. `m2_data.py` keeps both ways of reading (`recorded` and `repaired`), so the tests can still be repeated.

In `out/m2_refine.json`, `frames` counts all frames of a split. The layers were trained on 247 of the 323 training frames.

## Note

An AI assistant (Claude, Anthropic) helped to write the scripts and to draft the text of the report; the author is responsible for the content.
