# Supplementary archive: Learning-Guided Interior SLAM

Scripts and result files behind the tables and figures of the report. "Recorded" values come from the public project
files in `project_results/`. "Controlled" values are produced by the scripts below from public recordings.

Needs: Python 3.10, NumPy, SciPy, Open3D 0.19, OpenCV, Matplotlib.
Data: recordings of the TUM RGB-D benchmark (https://cvg.cit.tum.de/data/datasets/rgbd-dataset, CC BY 4.0), unpacked into
one folder; set the environment variable `TUM_DATA` to this folder. The scripts `e6_*.py` read the two rooms of ICL-NUIM
(https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html, CC BY 3.0), see below.

Sections, figures and tables are those of the paper "Learning-Guided Interior SLAM: Reconstruct the Space, Know When to
Abstain".

| Script | What it does | Used in |
|---|---|---|
| `e0_*.py` | exact error split and stability of the recorded scale factor, from the project files only | Section 4, 5.2, Fig. 4 |
| `e1_scale_controlled.py` | known scale factor, one pass and two passes, 13 cases x 5 factors | Section 5.3, Fig. 5 |
| `e1b_start_dependence.py`, `e1b_analyse.py` | same pair from several start lengths (first remedy) | Section 5.4 |
| `e1d_revised_anchor.py`, `e1d_analyse.py` | the revised rule; script fixed before the unseen recordings were used (`out/e1d_rule_frozen.txt`) | Section 5.4, Fig. 6, Fig. 7, Table 2 |
| `e1f_bootstrap.py` | is the error that remains larger than the noise of the pairs? bootstrap over keyframes | Section 5.4 |
| `e1g_disturbance.py` | the revised rule on one recording with other random pose errors, and without any | Section 5.4 |
| `e1h_rule_parts.py` | which part of the revised rule does the work, and how critical are its three limits? uses the stored measurements of all 105 cases | Section 8.3, Fig. 17, Table 4 |
| `e2_surface_vs_scale.py` | surface error caused by scale alone | Section 6, Fig. 9 |
| `e3_*.py`, `gatelib.py` | reference room, 57 maps, four answer policies, signs of a right box | Section 7 and 8, Fig. 11a, Fig. 15 to 17, Table 3 |
| `e3_rejected_planes.py` | why some walls of the gate stand too far inside: the rejected planes outside them, on 24 maps and the recorded Room run | Section 8.3, Fig. 18 |
| `e2b_visibility.py` | the spread along the normals, only for cameras that see a point; used for the model in Fig. 9 | Section 6, Fig. 9 |
| `e4_*.py` | audit of the accepted opening: rays through the wall, votes against the reference map, the limit of 18 cm | Section 7, Fig. 11b, Fig. 13 |
| `e5_*.py` | released Room mesh against the reference map: accuracy, completeness, height of the floor | Section 6, Fig. 10 |
| `e6_prepare.py`, `e6_reference_rooms.py`, `e6_wall_check.py` | the two rooms of ICL-NUIM: recordings in the format of the other scripts, the real walls (`e6_walls.json`) and how exact they are; plan of the test in `out/e6_plan.txt` | Section 8.4 |
| `e6_second_rooms.py`, `e6_evaluate.py` | the unchanged gate on 132 maps of these rooms: four answer policies, signs of a right box, rejected planes | Section 8.4, Fig. 19, Table 5 |
| `e6_scale_parts.py`, `e6_joint_maps.py` | the unchanged scale rule on 40 cases from these rooms; joint map of each room for the pictures | Section 8.4, Fig. 19, Table 6 |
| `e6_refused_maps.py`, `e6_height_limit.py` | after the results were known, not part of the plan: why the gate refused (real walls that were not seen or rejected), and how critical the limit of 1.50 m for the height of a wall is; uses the stored planes of `out/e6_maps/` and `out/e3c_*.json` | Section 8.4, Table S13 |

`tumlib.py` holds the shared functions (reading, odometry, fusion, surface metric). The result folder `out/` contains the
JSON files that the report quotes. The first version of the revised rule, which used only the minimum baseline and failed on
the design data, is kept in `out/e1d_v1_baseline_only/`.

## Run the scripts

These scripts need no recording, because they read the stored results in `out/` and `project_results/`:

```bash
python e0_stored_records.py
python e1_analyse.py
python e1b_analyse.py
python e1d_analyse.py
python e1f_bootstrap.py
python e1h_rule_parts.py
python e3_score.py
python e3_policies.py
python e3_risk_coverage.py
python e3_rejected_planes.py
python e4_opening_cells.py
```

The two scripts `e5_room_mesh_accuracy.py` and `e5_room_completeness.py` compare the released mesh
`dense_reconstruction_200k.glb` (on the project page) with the reference map `out/ref_room.ply`, which
`e3_reference_room.py` writes. Their first argument is the file of the mesh. With the same argument `e3_rejected_planes.py`
also measures again at which heights the right wall of Room was seen; without it, the stored heights are used.

The others read recordings. The first argument is the name of the recording, for example:

```bash
export TUM_DATA=$HOME/tum                          # holds rgbd_dataset_freiburg1_desk, rgbd_dataset_freiburg1_360, ...
python e1_scale_controlled.py freiburg1_desk 1.113          # known factor 1.113, one pass and two passes
python e1d_revised_anchor.py freiburg1_desk 1.113           # the final rule
python e1g_disturbance.py freiburg1_desk 1.113 report none 1 2 3 4 5 6 7 8    # the same with other pose errors
python e2_surface_vs_scale.py freiburg1_desk desk13         # the 13 keyframes of the recorded run
python e3_gate_runs.py freiburg1_360 prefix                 # the gate after 5, 10, 15, ... keyframes
python e3_reference_room.py desk room desk2 360 xyz rpy floor plant teddy
```

The rooms of ICL-NUIM need eight archives (`living_room_traj0n_frei_png.tar.gz` to `traj3n`, `traj0n_frei_png.tar.gz` to
`traj3n`), each unpacked into a folder with its name (`living_room_traj0n`, ..., `traj3n`):

```bash
python e6_prepare.py icl_archives icl_tum                   # index files in the TUM format, usual axes of camera and world
export TUM_DATA=icl_tum CAMERA_K=481.2,480.0,319.5,239.5
for i in 0 1 2 3; do python e6_reference_rooms.py living map $i; done
python e6_reference_rooms.py living align                   # the four recordings of a room have different coordinate frames
python e6_reference_rooms.py living planes                  # the walls were then marked by hand in e6_walls.json
python e6_reference_rooms.py living walls
python e6_second_rooms.py icl_living_0 growing              # then 0, 1, 3, 4, ... 11: the other choices of keyframes
python e1d_revised_anchor.py icl_living_0 1.113             # the scale rule; its result belongs into out/e6_scale
python e6_evaluate.py && python e6_scale_parts.py           # these four need only the stored results
python e6_refused_maps.py && python e6_height_limit.py
```

Each script overwrites its own file in `out/`. `gatelib.py` runs the gate of the project, the unchanged script
`assess_room_positive_control_fullmesh_envelope_confidence.py` in the folder `src` next to this folder. If this folder
stands alone, set the environment variable `GATE_SCRIPT` to that file.
