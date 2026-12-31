# Supplementary archive: Learning-Guided Interior SLAM

Scripts and result files behind the tables and figures of the report. "Recorded" values come from the public project
files in `project_results/`. "Controlled" values are produced by the scripts below from public recordings.

Needs: Python 3.10, NumPy, SciPy, Open3D 0.19, OpenCV, Matplotlib.
Data: recordings of the TUM RGB-D benchmark (https://cvg.cit.tum.de/data/datasets/rgbd-dataset, CC BY 4.0), unpacked into
one folder; set the environment variable `TUM_DATA` to this folder.

| Script | What it does | Used in |
|---|---|---|
| `e0_*.py` | exact error split and stability of the recorded scale factor, from the project files only | Section 4, 5.2, Fig. 4 |
| `e1_scale_controlled.py` | known scale factor, one pass and two passes, 13 cases x 5 factors | Section 5.3, Fig. 5 |
| `e1b_start_dependence.py`, `e1b_analyse.py` | same pair from several start lengths (first remedy) | Section 5.4 |
| `e1d_revised_anchor.py`, `e1d_analyse.py` | the revised rule; script fixed before the unseen recordings were used (`out/e1d_rule_frozen.txt`) | Section 5.4, Fig. 6, Fig. 7, Table 2 |
| `e1f_bootstrap.py` | is the error that remains larger than the noise of the pairs? bootstrap over keyframes | Section 5.4 |
| `e2_surface_vs_scale.py` | surface error caused by scale alone | Section 6, Fig. 9 |
| `e3_*.py`, `gatelib.py` | reference room, 57 maps, four answer policies | Section 7 and 8, Fig. 11a, Fig. 15, Fig. 16, Table 3 |
| `e2b_visibility.py` | the spread along the normals, only for cameras that see a point; used for the model in Fig. 9 | Section 6, Fig. 9 |
| `e4_*.py` | audit of the accepted opening | Section 7, Fig. 11b, Fig. 13 |
| `e5_room_mesh_accuracy.py` | released Room mesh against the reference map | Section 6, Fig. 10 |

`tumlib.py` holds the shared functions (reading, odometry, fusion, surface metric). The result folder `out/` contains the
JSON files that the report quotes. The first version of the revised rule, which used only the minimum baseline and failed on
the design data, is kept in `out/e1d_v1_baseline_only/`.

## Note

An AI assistant (Claude, Anthropic) helped to write the scripts and to draft the text of the report; the author is responsible for the content.

Not in this folder: 1 binary data file(s) (`*.npz`, `*.pt`, for example saved fields or weights). They are in the supplementary archive of the report, and the scripts write them again.
