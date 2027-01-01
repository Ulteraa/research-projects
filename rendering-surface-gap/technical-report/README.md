# Supplement: The Rendering-Surface Gap in Gaussian Splatting

Scripts and result files of the new tests in the report. Python 3 with numpy, scipy, matplotlib, OpenCV and PyTorch is enough. Every script writes a JSON file to `out/`.

| Script | Section | What it does |
|---|---|---|
| `r1_recorded.py <results/raw>` | 7 | reads the archived files of the project (folder `rendering-surface-gap/results/raw` of the public repository) again: scale, image change, gain, projection, paired intervals, window between the two probes |
| `flatland.py`, `g0_check.py` | 3, 5 | small exact splatting model in the plane and its checks |
| `g1_law.py` | 5.1 | displaced painted curve, best paint by sparse least squares, six set-ups |
| `g1b_real_cameras.py <results/raw> <image>` | 5.2 | the law for the 42 training cameras of DTU Scan 24, with the texture of a ground-truth image of the scan |
| `g1c_fewer_cameras.py <results/raw>` | 5.2 | the law for random subsets of these cameras |
| `g2_signature.py` | 5.3 | displacement read from degree-one colours |
| `g4_train.py <degree> <seed>` | 5.4 | training from the start with the schedule of 3D Gaussian Splatting |
| `g4b_late.py <degree> <seed> [first steps] [repair steps]`, `run_g4b_long.sh <python> <parallel runs>` | 5.4 | late repair of a displaced surface; the long versions (40,000 repair steps, or a first phase of 30,000 steps) |
| `g7_trained_signature.py` | 5.4 | the signature of the displacement in the trained splats |
| `g3_steps.py <splats>` | 5.5 | motion inside an image budget, positions only and with colours |
| `g5_extraction.py` | 5.6 | thresholds for the depth of a ray |
| `g6_small.py` | 3, 5 | small numbers for the text |
| `world3d.py`, `splat3d.py`, `train3d.py` | 6 | the painted jar with its exact surface; a small trainer for splats in space with exact gradients (`python splat3d.py` checks them); training runs and offsets |
| `g9_jar.py ceiling [width of the images]`, `g9_jar.py hold <case> <degree> <gloss>`, `g9_jar.py repair <case> <degree> <gloss>`, `g9_jar.py many <runs at a time> law\|repair\|gloss` | 6.1, 6.3 | best paint on displaced surfaces; splats that are held on a wrong surface; the same splats released in four ways |
| `g10_sink.py theory\|test\|cause\|learn\|inner\|lift` | 6.2 | the calculated sinking; equal splats with the true paint; the two causes; training from the true surface; finished models lifted by the calculation |
| `g11_read.py <runs at a time>`, `g11_read.py <runs at a time> gloss` | 6.3 | the surface read from the renderings of a finished model; the same for the jar with a glaze |
| `g12_controls.py` | 6.3, S7 | controls for this reading, from its stored files: common shifts of all splats, the surface of the median depth, the share of a displacement that is found |
| `bird3d.py`, `g14_bird.py photos <width>\|learn <width> <distance> <degree>\|hold <distance> <degree>\|read <model>` | 6.2, 6.3, S7 | the painted bird, the second object, with the same tests: sinking, held splats, reading |
| `g13_centre.py theory\|train <right\|middle> <degree> [width] [steps]\|views <results/raw>` | 7.5, S9 | the jar photographed with the optical centre of DTU and trained with the right and with a wrong centre; the calculated shift of every held-out view against its recorded PSNR |
| `r2_centre.py <results/raw> <media>` | 7.5, S9 | the optical centre of the archived photographs, and the shift of every archived rendering against its photograph |
| `g8_transfer.py` | S7 | an earlier way to read a surface, in the plane |

The tests of Section 6 also need open3d and numba, the file `cameras.json` of the archived run VP-0 (variable `DTU_CAMERAS`) and two folders for the models and the baked jar (`WORK3D`, `JAR_CACHE`). The plan `out/plan_3d.txt` was written before the runs and continued between them; it keeps the expectations that failed.

The DTU images and the trained models are not included; `r2_centre.py` reads the few pictures that the folder `media` of the public repository shows. The numbers of Table 1 are the recorded results of the project.
