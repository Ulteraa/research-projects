# RunPod quickstart for ClaimLens v0.4.3

Use the existing NVIDIA A40 pod. v4.3 still uses Qwen3-VL-8B-Instruct, so the checkpoint downloaded for
v4.2 should remain in `/workspace/hf_cache`. The dataset and prior outputs remain untouched.

## 1. Install the v4.3 source

Upload `ClaimLens_RunPod_v0.4.3.zip` to `/workspace`, preserve the v0.4.2 source, and extract v4.3:

```bash
cd /workspace
mv -T ClaimLens ClaimLens_v042_backup_20260829
python3 -m zipfile -e ClaimLens_RunPod_v0.4.3.zip /workspace
cd /workspace/ClaimLens

unset HF_HUB_OFFLINE
bash scripts/bootstrap_runpod.sh
```

If the backup name already exists, choose a different name rather than overwriting it. The bootstrap
keeps RunPod's CUDA-enabled PyTorch and installs only the project dependencies plus Tesseract/zip.

## 2. Run only the corrected clean development audit

```bash
bash scripts/run_preflight.sh
```

The selector first excludes all 110 base claims touching exact cross-label input conflicts, then chooses
seven clean domain-balanced triplets. There are 35 initial VLM transactions: 21 direct baseline calls
and 14 unique blinded measurements. Each SUPPORT/CONTRADICT pair shares one persisted probe outcome;
its NEUTRAL figure receives a separate measurement. A transaction gets at most one schema-only repair
attempt. A direct observation/opposite-option disagreement is resolved by a symmetric host
normalization and logged without another generation. The absolute worst case is 35 additional repair
generations. The progress bar still records 42
predictions because cached paired measurements count as two evaluated examples. No planner fallback is
used.

Upload:

```text
/workspace/claimlens_outputs/dev21_v4_3/claimlens_dev21_v4_3_results.zip
```

Do not run the 300 yet. The archive must satisfy:

- zero input-label conflicts;
- agent schema validity and trace completeness at least 90%;
- counterfactual prompt invariance 7/7;
- every valid A/B answer has an exact, consistent `observed_option`;
- every semantic normalization is logged and manually checked against the cited figure;
- CONTRADICT recall at least 5/7 and pair separation at least 6/7;
- agent accuracy no lower than the direct baseline;
- correct NEUTRAL cases produced by `NOT_ADDRESSED` rather than parser failures;
- no unresolved answer/observation contradiction, fabricated attribution, or prompt contamination in
  the manual audit; ordinary perception errors remain counted in accuracy.

Crop usage is audited but not forced as a performance claim: if all rows still cite `FULL`, the project
must report that the crop component showed no attributable use.

## 3. Held-out run after approval

Only after the uploaded v4.3 archive passes:

```bash
bash scripts/run_pilot300.sh
```

This requires `/workspace/claimlens_outputs/dev21_v4_3/selection.jsonl`, excludes all seven development
base claims, reapplies the global conflict filter, and selects 100 different clean triplets. The result:

```text
/workspace/claimlens_outputs/heldout300_v4_3/claimlens_heldout300_v4_3_results.zip
```

Both stages are resumable by rerunning the identical command.

## Monitoring

```bash
watch -n 2 nvidia-smi
tail -n 2 /workspace/claimlens_outputs/dev21_v4_3/predictions.jsonl
du -sh /workspace/hf_cache /workspace/claimlens_outputs
```

If the 8B model is already complete in cache, an offline retry is possible:

```bash
export HF_HUB_OFFLINE=1
bash scripts/run_preflight.sh
unset HF_HUB_OFFLINE
```

Use a new output directory if the source bundle, model, prompt, source policy, seed, phase, selection,
or exclusion policy changes. ClaimLens rejects a conflicting resume configuration.
