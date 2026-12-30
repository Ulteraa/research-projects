# Supplement: The Rendering-Surface Gap in Gaussian Splatting

Scripts and result files of the new tests in the report. Python 3 with numpy, scipy, matplotlib, OpenCV and PyTorch (CPU) is enough. Every script writes a JSON file to `out/`.

| Script | Section | What it does |
|---|---|---|
| `r1_recorded.py <results/raw>` | 6 | reads the archived files of the project (folder `rendering-surface-gap/results/raw` of the public repository) again: scale, image change, gain, projection, paired intervals, window between the two probes |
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

The DTU images and the trained models are not included. The numbers of Table 1 are the recorded results of the project.

## Note

An AI assistant (Claude, Anthropic) helped to write the scripts and to draft the text of the report; the author is responsible for the content.
