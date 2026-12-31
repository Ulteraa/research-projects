# Supplement: Conservative Policy Adaptation from Demonstrations

Scripts and result files of the report. The networks and the trainer are imported from the project (`safe_o2o_robomimic.py`), so the tests run the project's code and not a copy.

## What is needed

- Python 3 with numpy, PyTorch, h5py, robosuite 1.5.2, MuJoCo 3.6.0, and EGL for pictures without a screen
- the folder `safe-o2o-robomimic` of the public project code
- the official low-dimensional demonstrations of robomimic 1.5, `lift/ph` and `can/ph`, saved as `lift_low_dim.hdf5` and `can_low_dim.hdf5`

Environment variables: `ARM_PROJECT` (folder of `safe_o2o_robomimic.py`), `ARM_DATA` (folder with the demonstrations), `ARM_WORK` (working folder for pictures and weights), `MUJOCO_GL=egl`. Only `scale.py` and `a13_stored.py` need `ARM_SCALE` (folder with two checkpoints of the project, which are not part of this supplement: `can.pt`, the recorded run on Can with two cameras, and `lift.pt`, an earlier version on Lift).

## Scripts

| Script | Section | What it does |
|---|---|---|
| `arm.py` | all | data, training with the project's classes, fixed start states, rollouts |
| `a0_render.py <lift\|can>` | 5.5 | renders the camera pictures from the stored simulator states and compares the simulator with the stored numbers |
| `a1_check.py` | 5 | tests of the test bench: same batches as the project's loader, same start number gives the same scene |
| `a2_seed.py <setting> <seed>` | 5.1, 5.2, 5.4, 5.5 | one training seed on Lift with all variants of the report; settings: `state` (numbers only), `image` (with the camera), `imgnoobj` (camera, without the position of the cube), `noobj` (neither) |
| `a2c_camera.py <image\|imgnoobj> <seed> [starts]` | 5.5 | the tests of the policies with a camera: pictures as in the project's evaluator, upright pictures and black pictures (100 starts; `a2_seed.py` trained and stored these policies; their first tests were not complete, so they were tested again from the first start on) |
| `a4_can.py <seed>` | 5.6 | cloning on Can for different training lengths |
| `a5_summary.py` | 4.4, 5 | the analysis of the plan: paired differences and bootstrap intervals over seeds and starts; also longer cloning on Can against 40 epochs on the same starts |
| `a6_after.py direction <seed>` | 5.2 | added later: steps in a constant direction; how constant the gradient is |
| `a6_after.py inputs <task> <seed>` | 5.4, 5.6 | added later: cloning without the joints and the finger speeds |
| `a7_after_summary.py` | 5.2, 5.4, 5.6 | summary of these two tests |
| `a8_thresholds.py [seed ...]` | 6 | thresholds with which the filter would act in one percent of the states |
| `a9_critic.py <seed> [starts]` | 5.3 | added later: the recorded recipe with a critic of 160 instead of 10 epochs |
| `a10_checks.py <seeds>` | 4.2, 5.1, 5.2 | small facts of the text: length of the demonstrations, step against the bound, length of the steps after the cut to the range of the actions |
| `a9b_split.py <seed> [starts]` | 5.3 | added later: the change of the adapted actor (160 epochs) split into the rotation of the hand and the rest; checks also that 25 starts give the same results again |
| `a11_critic_summary.py` | 5.3 | summary of `a9_critic.py` and `a9b_split.py` |
| `a12_paths.py <seed> [starts]` | 5.2, 5.3 | for the drawings: distance and angle to the hand of the cloned policy |
| `a13_stored.py play <can\|lift> <bc\|actor> <evaluator\|upright\|black> <first> <last>` | 5.7 | added later: the networks that the project itself stored play the starts of the other tests; also the step of the actor and the disagreement of the critics |
| `a13_stored.py values <policy> <epochs>` | 5.7 | added later: the values that the recorded critic on Can gives along successful episodes of the policies of `a4_can.py` |
| `a13b_summary.py` | 5.7 | summary of `a13_stored.py`: successes, intervals, differences on the same starts, and the values against the law |

The trained policies of `a2_seed.py state <seed>` are stored in `ARM_WORK`; `a6_after.py direction`, `a8_thresholds.py`, `a9_critic.py`, `a9b_split.py`, `a10_checks.py` and `a12_paths.py` read them (`a12_paths.py` also needs the actor that `a9b_split.py` stores).

`scale.py` reads the scaling of the inputs from a checkpoint of the project, for tests with stored policies when the demonstrations are not at hand. `a12_paths.py` was run in this way. The last digits differ from the scaling of the demonstrations, so that single episodes end differently: of 100 starts, 94 to 100 gave the same result as in the first tests, for each policy and training (`equal_to_the_stored_results` in `out/a12`).

`out/plan.txt` is the plan with our expectations, written before the runs. `out/frozen.txt` has the check sums of the scripts at that time. `out/plan_after.txt` is the plan of the added tests. Fewer seeds were run than planned; the report gives the number for every result.

## Note

An AI assistant (Claude, Anthropic) helped to write the scripts and to draft the text of the report; the author is responsible for the content.
