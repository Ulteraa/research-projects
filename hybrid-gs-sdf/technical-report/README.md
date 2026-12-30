# Supplement: Gaussian Splatting Meets Implicit Geometry

Scripts and result files of the report. The decoder class and the loss functions are taken from the project's file `train_unified_world_model.py` at run time (only these pieces; the rest of that file needs the repository of Gaussian splatting and a graphics card).

## What is needed

Python 3 with numpy and PyTorch (CPU), and the public project code. Environment variable `GSSDF` = path of `train_unified_world_model.py`.

## Scripts

| Script | What it does |
|---|---|
| `field.py` | four closed shapes in space with exact distances, sampling, the project's network and losses, measures |
| `f1_values.py`, `f1b_collapse.py` | values of the losses for exact, unsigned, flat and plane fields; the condition for the collapse |
| `f0_losses.py`, `f0_control.py` | the network, batch and weights of the project on a sphere for 29,000 steps; controls with the exact distance as target and with a larger Eikonal weight; the printed results are in `out/f0_*.txt` |
| `f5_checks.py` | values of the terms for the right, the wrong and the unsigned distance, start values of the network, effect of the size of the scene on the Eikonal weight |
| `f5b_signs_plane.py` | values of the losses for the right and the exchanged sign in the plane |
| `f6_plane_rule.py` | the plane rule for all eight shapes, compared with the stored runs |
| `f6b_slab.py <h> <seed>`, `f6b_slab.py curve`, `run_f6b.sh <python>` | the test of the plane rule with boxes of different thickness; prediction without training |
| `f2_train.py <shape> <variant> <seed> [steps]` | training in space with a smaller network and batch; the head of the file explains the variants and the settings for the strength of the coordinates |
| `flat.py`, `f2_flat.py <shape> <variant> <seeds>` | the same study in the plane |
| `rescore.py` | measures all finished fields again from their weights with one definition (only inside the box in which a field is trained); `out/final_space.json` and `out/final_plane.json` are the numbers of the report |
| `f3_flat.py <shape> <seeds>` | the coupling loss alone, with a trained field and 1,000 centres |
| `f4_flatland.py <shape> <variant> <seeds>` | the whole system in the plane: images, splats, field and coupling |

Files in `out/f2/` and `out/flat/` have the name `<shape>_<variant>_<seed>`; the additions `_l<n>` and `_g<x>` give the number of inputs for the scene code and the factor on the start weights of the coordinates.

## Note

An AI assistant (Claude, Anthropic) helped to write the scripts and to draft the text of the report; the author is responsible for the content.

Not in this folder: 338 binary data file(s) (`*.npz`, `*.pt`, for example saved fields or weights). They are in the supplementary archive of the report, and the scripts write them again.
