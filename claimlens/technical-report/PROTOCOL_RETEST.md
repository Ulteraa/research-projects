# Plan of the CPU re-test (B series), fixed before the first test question

Question: the project's agent asks a blind question about a pair of claims; the direct model judges every claim alone. Two things change at once:
the pair is known (exactly one of two claims is right) and the claim under test is hidden. Which of the two makes the difference, and does hiding help the model to see?

- Models: Qwen3-VL-2B, 4B and 8B Instruct, official GGUF files, Q8_0 weights, F16 vision part, llama.cpp 13751, CPU. The project's run used the 8B model in bfloat16 with transformers.
- Data: the 388 clean MuSciClaims triplets that are not in the project's development set: its 100 held-out triplets and 288 triplets that no version of the project has used.
  The seven development triplets were used to test that the program works; the wording of the questions was not changed after that.
- Same evidence for every system: the full figure (at most 640 image tokens) and the caption. No text recognition, no crops.
- One-token answers; the probabilities of the three allowed answers are read from the first token.
- Systems D (direct), Dc (the same direct answers decoded as a pair), B (blind probe, both orders averaged), B1 (one order), P (both statements shown).
- Measures: three-way accuracy as in the project; forced polarity (right direction when NEUTRAL is not allowed); relevance (area under the ROC curve, own against other figure).
- Main contrasts: C1 polarity Dc-D (knowing the pair), C2 polarity B-Dc (hiding the claim), C3 accuracy B-D (the project's comparison), C4 relevance B-D, C5 polarity P-B (masks or full statements).
- Intervals: 95% percentile bootstrap over papers (10,000 draws; 1,000 for relevance). No contrast is dropped, all three models are reported.
- Controls: caption only; no figure and no caption (which statement sounds more likely).
- Expected before the run, from signal detection theory and from the stored answers: C1 clearly above zero, C2 near zero.
