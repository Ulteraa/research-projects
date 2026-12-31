# Supplement: ClaimLens

Scripts, plan and result files of the audit, of the analysis of the stored answers and of the controlled re-test. The figures and tables of the report are made from the files in `out/`.

## What is needed

- Python 3 with numpy and Pillow
- the file `test_set.jsonl` and the figures of MuSciClaims (CC BY 4.0), dataset commit `9134142`
- for the re-test: llama.cpp (`llama-server`) and the official GGUF files of Qwen3-VL-2B/4B/8B-Instruct (Q8_0 and the picture encoder in F16)

`project_results/` holds the stored answers of the frozen run of the project, copied from the public project repository. The figures of the papers are not part of this archive.

## Scripts

| Script | What it does |
|---|---|
| `a1_benchmark_audit.py` | finds inputs with two labels in the benchmark; `out/a1_conflict_ids.json` lists the affected examples |
| `a2_stored_answers.py` | all scores, intervals and error counts of the frozen run |
| `a3_design_checks.py` | checks of the masks and of the propositions on the stored answers |
| `cl_lib.py`, `b0_check_masks.py` | triplets, masked statements, questions, client; test that a question does not depend on the claim under test |
| `b1_retest.py`, `run_b1.sh` | asks all questions of the re-test |
| `b2_analyse.py` | the planned analysis: systems, differences, intervals over papers |
| `b1c_digits.py` | asks 38 pairs of the 4B model again, see below |
| `a4_afc.py` | threshold, choice and common difficulty: where the gain from the pair comes from (added after the results were known) |
| `a5_text.py` | the choice with evidence and without figure and caption (condition planned, intervals added later) |
| `a6_checks.py` | further checks after an independent reading: contrasts that isolate the hiding, results without the held-out set, parts of the gain, the frozen run without the text rule |
| `a7_caption.py` | what the figure adds to its caption (the caption-only control was planned, this comparison was written later) |
| `b1d_highres.py` | the 4B model with larger pictures of the same figures (added later) |
| `a8_highres.py` | compares the larger pictures with the normal ones and with the caption alone, for the same pairs (written before its answers were there) |
| `b1e_form.py` | asks the 8B model again on the 300 held-out examples with the prompt of the frozen baseline, which changes only in the lines that say how to answer: one word, verdict first, and the recorded evidence with a new verdict (added later) |
| `a9_form.py` | compares these answers with the frozen run and with the re-test on the same examples (written before the answers were there; the refusals and the comparison of the direct judge with ClaimLens on right triplets and foreign figures were added afterwards) |
| `b1f_prompt.py` | asks the same 300 examples again with one word and without ABSTAIN: the text of the project or the short text of the re-test, claim before or after the caption (added after the result of `b1e_form.py`) |
| `a10_prompt.py` | compares these four questions (written before any of the answers was looked at) |
| `finished.py` | which triplets are complete for a model; it was needed while the run of the 8B model was not finished, now all 388 are complete for every model |

## Plan and changes

`PROTOCOL_RETEST.md` is the plan. `out/b_plan_frozen.txt` has its check sum and those of the scripts, taken before the first question. `out/b_plan_notes.txt` lists every later change with time and reason. The most important one: the first version stored probabilities with six digits. For the 4B model many were below that and became zero, and 38 pairs could not be decoded. These pairs were asked again with the logarithm, and the analysis uses 5e-7 for the other zeros. The frozen versions are kept as `b1_retest_frozen.py` and `b2_analyse_frozen.py`.

## Note

An AI assistant (Claude, Anthropic) helped to write the scripts and to draft the text of the report; the author is responsible for the content.
