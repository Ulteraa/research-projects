# Learning-Guided Interior SLAM

**Reconstruct the space, know when to abstain.**

A learned SLAM system recovers the shape of a room from colour images. Two questions stay open before the result can be used as a measurement. Is the scale right? Was enough of the room seen to state a room model at all? This project answers both with rules that can be checked. If the evidence is too weak, the program says `NO ANSWER` and gives the reason.

<p align="center">
  <img src="figures/paper/room_turntable.gif" width="620" alt="Rotating view of the reconstructed office with its room model as a blue box">
</p>
<p align="center"><sub>Room recording of the TUM RGB-D benchmark: the reconstructed mesh and the room model of the project (blue), 5.60 × 4.35 × 2.90 m. Walls between the viewer and the room are left out.</sub></p>

[Quick start](#quick-start) · [Your own recording](#your-own-recording) · [How it works](#how-it-works) · [Results](#results) · [Repeat the paper](#repeat-the-paper) · [Limits](#limits) · [Project page](https://ulteraa.github.io/projects/learning-guided-interior-slam.html)

![Overview: colour gives the shape but not the size, a few depth motions give the metres, and a room is stated only with evidence](figures/paper/overview.png)

## Quick start

Python 3.10 or 3.11. The three steps need no training and no model weights.

```bash
git clone https://github.com/Ulteraa/research-projects.git
cd research-projects/learning-guided-interior-slam
pip install -r requirements.txt
python interior_slam.py demo
```

The demo needs no download. It makes a small synthetic recording of a furnished room of 5.0 × 4.0 × 2.7 m, with a camera path that is 1.15 times too small, and runs the three steps on it. This takes a minute or two.

![Demo: the synthetic images, the answer for all images, and the refusal for the first six images](figures/paper/demo.png)

This is the output, without the lines that name the saved files:

```text
1. Metric scale
$ python interior_slam.py scale --sequence demo --trajectory demo/slam.txt --reference demo/groundtruth.txt --out demo/metric.txt
36 poses, 36 with a colour and a depth image, 36 keyframes
ANSWER: multiply the trajectory by 1.1478
69 of 69 image pairs count, 23 are needed; the middle half of them lies between 1.139 and 1.161
reference trajectory: 1.1499, error of the answer -0.19%

2. Surface
$ python interior_slam.py fuse --sequence demo --trajectory demo/metric.txt --out demo/mesh.ply
36 depth images fused: 370239 vertices, turned upright by 109.5 degrees

3. Room model, whole walk
$ python interior_slam.py room --mesh demo/mesh.ply --out demo/room
ANSWER (room): 4.00 x 5.00 m, height 2.70 m, floor 20.00 m2
walls: x_min strong, x_max strong, y_min strong, y_max strong

4. The same after the first 6 images only: too little was seen
$ python interior_slam.py fuse --sequence demo --trajectory demo/metric.txt --first 6 --out demo/mesh_6.ply
6 depth images fused: 135450 vertices, turned upright by 109.4 degrees
$ python interior_slam.py room --mesh demo/mesh_6.ply --out demo/room_6
NO ANSWER: no pair of opposite walls across x; no pair of opposite walls across y
```

## Your own recording

You need an RGB-D recording and a camera path from a SLAM system.

1. **The recording** is a folder in the format of the TUM RGB-D benchmark: `rgb.txt` and `depth.txt` with the lines `timestamp filename`, and the images. Depth images are 16-bit PNG files, 5000 units for one metre (`--depth-factor` changes this). [data/README.md](data/README.md) shows the layout.
2. **The camera path** is a text file with the lines `timestamp tx ty tz qx qy qz qw`, camera to world, with the time stamps of `rgb.txt`. [MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM) and most other systems write this format. The unit does not matter, because the first step finds the scale.
3. **The camera matrix** is given as `--intrinsics FX FY CX CY` in pixels. The default is the one of the TUM benchmark.

```bash
python interior_slam.py scale --sequence my_room --trajectory slam.txt   --out metric.txt
python interior_slam.py fuse  --sequence my_room --trajectory metric.txt --out mesh.ply
python interior_slam.py room  --mesh mesh.ply --out room
```

| File | Content |
|---|---|
| `metric.txt` | the camera path in metres |
| `mesh.ply` | the coloured surface, turned so that z points up |
| `room/room.png` | floor plan with the evidence of each wall |
| `room/room_box.ply` | the accepted room as a box, in the frame of the mesh |
| `room/room.json` | all numbers and reasons |

`scale` and `room` end with exit code 0 if they answer and with exit code 2 if they do not, so a script can react. `python interior_slam.py scale --help` lists all options.

### If the program does not answer

| Message | Meaning | What helps |
|---|---|---|
| `moved less than 20 cm` | The camera mostly turned. Rotation does not show the scale. | Walk while you film. |
| `only repeat their start value` | The two depth images of a pair hardly overlap or hold too little depth, so the odometry returned its start value. | Move more slowly, and check `--depth-factor` and `--intrinsics`. |
| `no pair of opposite walls` | Only a part of the room was seen. | Film all four walls from the floor to the ceiling. |
| `only weak evidence`, `no sufficient evidence` | Furniture, glass or a door hides much of this wall. | Film this wall again from another place. |
| `floor plan only` | No ceiling was seen, so the height is unknown. | Tilt the camera up once. |
| `the mesh is too coarse` | The thresholds count vertices and were set for 2 cm voxels. | Use the mesh of `fuse`, not a simplified one. |

Use `room --strict` if a wrong room is worse for you than no room. It answers only if all four walls have strong evidence.

### Try it on a public recording

Two recordings of the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) are enough (344 MB and 418 MB):

```bash
mkdir -p ~/tum
for name in desk 360; do
  curl -L https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_$name.tgz | tar -xz -C ~/tum
done
```

**Scale.** The motion-capture path stands in for a SLAM path. `--shrink 1.15` makes it 1.15 times too small, and the program has to find this factor.

```bash
DESK=~/tum/rgbd_dataset_freiburg1_desk
python interior_slam.py scale --shrink 1.15 --sequence $DESK --trajectory $DESK/groundtruth.txt
```

```text
2335 poses, 596 with a colour and a depth image, 29 keyframes
ANSWER: multiply the trajectory by 1.1360
39 of 55 image pairs count, 19 are needed; the middle half of them lies between 1.105 and 1.158
```

The answer is 1.2% too small. In the other recording, `freiburg1_360`, the camera mostly turns, and the same command refuses:

```text
NO ANSWER: 7 of 83 image pairs count, 28 are needed
not measured: 21, moved less than 20 cm: 36, only repeat their start value: 28
```

**Room.** This recording shows the whole office, so with the motion-capture path a room model is possible:

```bash
OFFICE=~/tum/rgbd_dataset_freiburg1_360
python interior_slam.py fuse --keyframes --keep-axes --sequence $OFFICE --trajectory $OFFICE/groundtruth.txt --out office.ply
python interior_slam.py room --mesh office.ply --out office
```

```text
ANSWER (room): 4.50 x 5.55 m, height 2.96 m, floor 24.97 m2
walls: x_min strong, x_max strong, y_min strong, y_max strong
```

<p align="center">
  <img src="figures/paper/room_public_recording.png" width="380" alt="Floor plan of the office with four strong walls">
</p>
<p align="center"><sub><code>office/room.png</code>: the vertical surfaces from above and the accepted walls (green).</sub></p>

`--keep-axes` is right here because the z axis of the motion-capture system points up already. Every step takes about a minute.

## How it works

![Architecture: a learned backend gives the shape, depth odometry gives the scale, and fusion, planes and an acceptance gate give the room model or a refusal](figures/paper/architecture.png)

**Scale.** For pairs of nearby keyframes, RGB-D odometry measures the motion in metres, starting from the motion of the SLAM system. The scale is a robust median over these pairs. A single run can fail silently: if the two depth images share no valid point, the odometry returns its start value and reports success. Therefore every pair is measured twice, from two different starts. It counts only if both runs end at nearly the same motion and if the camera moved at least 20 cm. The scale is refused if fewer than six pairs, or fewer than one third of all pairs, remain. No reference pose is used.

**Surface.** The depth images are fused along the metric camera path (truncated signed distance function, 2 cm voxels, 6 cm truncation).

**Room model and acceptance gate.** Floor and ceiling come from the histogram of heights, the walls from vertical planes along two common directions. The gate accepts a room only if both pairs of opposite walls were found, the floor is visible, at least three walls have strong evidence and no wall is unsupported.

![What the gate sees: the four walls of the Room recording with the seen columns and rows, three strong and one weak](figures/paper/gate_evidence.png)
<sub>The four walls of Room, seen from inside. The strips mark the columns and rows of 15 cm that count as seen. Grey: surfaces that only the reference map has.</sub>

## Results

All numbers come from public recordings: the TUM RGB-D benchmark and, for the [test in two other rooms](#two-other-rooms), ICL-NUIM. "Recorded" results belong to the original runs of the project with MASt3R-SLAM. "Controlled" tests use motion-capture poses with a known scale factor.

### Scale

Almost the whole error of the learned path on the Desk recording is scale (97.2% of the squared error). The scale from the depth images is 1.0991. The best factor from the motion-capture poses is 1.1132, so the answer is 1.3% too small.

| Desk, recorded | Error of the camera path | Error of the surface (RMSE) | Surface within 2 cm |
|---|---:|---:|---:|
| Learned path, no correction | 8.95 cm | 4.405 ± 0.015 cm | 33.4% |
| **Scale from the depth images** | **1.86 cm** | **2.106 ± 0.008 cm** | **71.0%** |
| Best scale from the motion capture | 1.50 cm | 2.267 ± 0.074 cm | 69.8% |

The surface error compares fusions of the same depth images with different poses. It shows the effect of the poses and is not a comparison with a laser scan.

With a known scale factor the reason for the two starts becomes visible:

![Error of the scale after one pass and after two passes, and the error of single depth motions](figures/paper/known_scale.png)
<sub>Controlled test on twelve recordings. (a) One pass keeps a part of a wrong start. (b) A second pass removes it. In the two recordings with mostly rotation (orange) both fail, and no usual check notices it. (c) The error of a single depth motion does not shrink with its length, so short motions cannot show the scale.</sub>

The rule was fixed on these twelve recordings and then tested on eight new ones, with five scale factors each:

| Eight new recordings, 40 cases, controlled | Answers | Median error | Largest error |
|---|---:|---:|---:|
| One pass, always answer | 40 | 2.5% | 14.6% |
| **Two starts and the rule** | **30** | **1.9%** | **5.1%** |

<p align="center"><img src="figures/paper/rule.png" width="430" alt="Error of the scale for every recording, with and without the rule"></p>
<p align="center"><sub>Error of the scale for every recording and start value. Blue: the rule answers. Grey: one pass without the rule. The rule refuses all four recordings in which the camera mainly rotates.</sub></p>

The test adds a small random pose error to the start motions, drawn once for each recording. On `freiburg1_desk` the error of the answer is −0.4% with this draw and between −0.6% and −2.6% with eight others, so a single value can change by about two points.

### Room model

57 maps of one office were made from growing parts of three recordings, from different keyframes and from complete recordings. An answer is wrong if its overlap (IoU) with the reference room is below 0.9.

| Policy, controlled | Answers | Wrong answers |
|---|---:|---:|
| Always answer with the outermost planes | 55 | 48 (87%) |
| Large vertical planes, no wall test | 36 | 21 (58%) |
| **Gate**, one weak wall allowed | 14 | 1 (7%) |
| **Gate, `--strict`**, four strong walls | 12 | 0 |

![All answers of the four policies, drawn over the reference map](figures/paper/footprints.png)
<sub>All answers of the four policies over the reference map (grey). Green: right. Red: wrong. Many answers lie on top of each other.</sub>

The gate is careful: it also refuses many maps, among them two whose room would have been right. All 12 answers of the strict gate come from one recording. One weak wall was allowed only after the Room recording had failed the strict gate.

![The released mesh of Room with the surfaces that it lacks, the reference map, and the distance between them](figures/paper/room_mesh.png)
<sub>Room, recorded. (a) The released mesh in colour, and in grey the surfaces that it lacks. (b) Reference map from nine recordings. (c) Distance of the mesh to this map: median 2.4 cm, 77% within 5 cm. (d) The other way round, only 38% of the map lies within 5 cm of the mesh. The mesh is exact where it exists, but it is not complete. (e) Height of the floor: one piece is 11 cm too low.</sub>

The recorded room model measures 5.60 × 4.35 × 2.90 m. Its overlap with the reference room is 0.946, and its short side is 0.20 m too short. The one opening that the system accepted is real, but nothing shows that it is a window.

![Reference room, recorded room model and the answer without a gate; the wall with the accepted opening](figures/paper/room_audit.png)
<sub>(a) Vertical surfaces of the reference map from above, with the reference room (green), the recorded room model (blue) and the answer without a gate (orange). (b) The wall with the accepted opening: dark blue means that no surface was found behind the wall plane.</sub>

### Two other rooms

The tests above show one office. So both rules were tested again in two rooms that were not used before, the living room and the office of [ICL-NUIM](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html). The images are synthetic, with simulated sensor noise, and each room has four recordings. The [plan](technical-report/out/e6_plan.txt) was written before the first image was opened, and no rule was changed afterwards.

| Policy, controlled, 132 maps | Answers | Wrong answers |
|---|---:|---:|
| Always answer with the outermost planes | 131 | 78 (60%) |
| Large vertical planes, no wall test | 67 | 0 |
| **Gate**, one weak wall allowed | 50 | 0 |
| **Gate, `--strict`**, four strong walls | 42 | 0 |

![Maps of the two rooms with an accepted room model, and all answers of the four policies from above](figures/paper/newrooms.png)
<sub>Top: maps of both rooms without ceiling and front wall, with an accepted room model (green). White: not seen. Bottom: all answers of the four policies. Green: right. Red: wrong.</sub>

The scale rule answers in 26 of 40 cases, with a largest error of 1.5%. One pass without the rule is wrong by up to 14.5%.

This test has limits. The 50 answers come from four of the eight recordings. Both rooms are plain boxes, and the synthetic images are easier to measure: the error of a single depth motion has a median of 0.7 cm, compared with 2.0 cm in the real recordings. It was also close in five maps of the office, where a tall surface inside the room had already taken the place of a wall.

## Repeat the paper

| File or folder | Content |
|---|---|
| [`interior_slam.py`](interior_slam.py) | the program described above: the final scale rule and the gate in one file |
| [`technical-report/`](technical-report) | the scripts behind the tables and figures of the paper, with all result files |
| [`src/`](src) | the original scripts of the recorded runs with MASt3R-SLAM, including the test for openings |
| [`results/`](results), [`figures/`](figures) | metrics and pictures of the recorded runs |
| [`configs/`](configs), [`docs/`](docs) | MASt3R-SLAM commit and settings, order of the original steps |

Meshes, logs and all metrics of the recorded runs are in one [archive](https://ulteraa.github.io/downloads/interior-slam-v1.tar.gz) on the project page.

Several scripts need no recording, because the result files are included:

```bash
cd technical-report
python e0_stored_records.py                       # how much of the error is scale
python e1d_analyse.py                             # the scale rule on 20 recordings
python e3_score.py && python e3_policies.py       # the four policies on the 57 maps
python e6_evaluate.py && python e6_scale_parts.py # both rules in the two other rooms
```

The others read the TUM recordings, or for the scripts `e6_*` the recordings of ICL-NUIM, from the folder in the environment variable `TUM_DATA`. The [table of the scripts](technical-report/README.md) names the figure or table that each one belongs to.

The original scripts in `src/` expect the folder `/workspace/interior-slam`. Set `INTERIOR_SLAM_ROOT` to use another one. [docs/experiment_protocol.md](docs/experiment_protocol.md) gives the order.

## Limits

- The learned backend was run on two recordings, the scale step on Desk and the room model on Room. The whole chain was tested as one system only on the synthetic demo.
- The gate was tested in one real office and in two synthetic rooms. A test in a second real building is missing. The thresholds were set by hand.
- The room model is one box with right angles. Other shapes are outside the model.
- The gate tests what was seen, not the scale. A complete room with a wrong scale would pass, so both steps are needed.
- The reference map comes from the same type of depth sensor. No laser scan exists for these recordings.
- The demo, the step that turns the mesh upright, and the check of the mesh density are additions of `interior_slam.py`. They are not part of the paper.

## Licence, data and citation

The code has the [MIT licence](LICENSE): you may use and change it if you keep the copyright notice. The pictures and tests use the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (Sturm et al., IROS 2012, CC BY 4.0) and [ICL-NUIM](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html) (Handa et al., ICRA 2014, CC BY 3.0). MASt3R-SLAM is by Murai et al., CVPR 2025. Neither the recordings nor the learned models are part of this repository. The figures with data of these benchmarks stay under their licences, see [THIRD_PARTY.md](THIRD_PARTY.md).

If this work helps you, please cite:

```bibtex
@misc{taherkhani2026interiorslam,
  title        = {Learning-Guided Interior {SLAM}: Reconstruct the Space, Know When to Abstain},
  author       = {Taherkhani, Fariborz},
  year         = {2026},
  howpublished = {\url{https://github.com/Ulteraa/research-projects/tree/main/learning-guided-interior-slam}}
}
```
