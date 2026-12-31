# Supplement: Beyond Stable Training Losses

Scripts and result files of the report. Every script writes a JSON file to `out/`; the tables and figures of the report are made from these files.

## What is needed

- Python 3 with numpy, PyTorch, h5py, scikit-learn, gymnasium 1.0.0 with MuJoCo (we used mujoco 3.6.0); for `c1_check.py` and `c1b_losses.py` also d3rlpy 2.8.1 and minari
- the data sets `mujoco/walker2d/medium-v0` and `mujoco/hopper/medium-v0` of Minari (`minari download ...`); the variable `MINARI_DATASETS_PATH` names the folder if it is not the usual one

## Scripts

| Script | Section | What it does |
|---|---|---|
| `offline.py <env> <method> <pairs> <seed> <updates> <test every>` | 6 | small versions of BC, TD3+BC, IQL and CQL; `<pairs>` is `right`, `library` or `shift<k>`. Options follow as `name=value`, for example `n=20 sub=64` for CQL with the settings that the project had at the time of the study, and `n=20 sub=64 weight=10 alr=0` for CQL with the fixed weight of the library's script |
| `c1_check.py` | 4 | compares every episode of the library with the files, and our copy of the fault with the library |
| `c1b_losses.py` | 6 | five updates of our methods against the same updates of the library |
| `c2_audit.py`, `c2b_lag.py` | 7 | the tests of the data |
| `c3_summary.py` | 6 | summary of all training runs, makes the table of returns |
| `c4_reference.py` | 6, 8 | returns of constant and random actions and of the data, normalised score |
| `c5_retest.py <folder with saved policies>` | 8 | tests all saved policies again |
| `c5b_select.py` | 8 | how much luck is in the best test of a run: the second tests against the simple rule of the report and against a simulation |
| `c6_ends.py` | 6 | how much of the critic loss comes from falls that the state does not announce |
| `c7_checks.py <folder with saved policies>` | 5, 6 | numbers of the analysis: what the action tells about the reward, how much the right answer changes within one step, where the states of the library come from, what the policy of IQL does after a training with the wrong pairs |
| `c9_penalty.py <folder with saved policies>` | 5 | the smallest penalty that CQL can reach with both kinds of pairs, from estimated entropies |
| `c10_distance.py` | 4 | how far the state that the library joins to an action lies from the right state, for every episode |
| `c12_relation.py <folder with saved policies>` | 5, 6 | are state and action independent in the pairs of the library: how the relation comes back after one stride, what boosted trees find on test episodes from the whole file, how much the output of the clones varies |
| `c11_cart.py` | 5 | the small example of the cart on a line, with the same fault; needs no data |
| `c8_values.py` | 6 | are the predicted values possible: the discounted return of every recorded state against the mean value that the critics predict |

`out/runs/` has one file for each training run with all losses and all test returns. The names contain the options and end with the random seed. The runs of CQL have 15,000 updates for seed 0 and 10,000 for the other seeds.

## Note

An AI assistant (Claude, Anthropic) helped to write the scripts and to draft the text of the report; the author is responsible for the content.
