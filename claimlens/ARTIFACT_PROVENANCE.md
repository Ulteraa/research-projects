# Artifact provenance

This portfolio package combines the unchanged ClaimLens v0.4.3 inference source with the native
development and frozen held-out outputs, plus reporting-only documentation and one reproducible chart.

## Frozen experiment

| Item | SHA-256 |
|---|---|
| Frozen RunPod source bundle | `5c295967ff786b247c61ffcc23cbd5c5643e4852f1ce9143b5351a78d4016927` |
| Native v4.3 development result archive | `f202b138bb2773e6480e0dc96eac38ff5a0d73f86f8c86bcf498e851514b9801` |
| Frozen v4.3 held-out result archive | `7dc35b792f2f0410cd294f335aeb260774a4aad3990ab627483aa98c90829450` |

The source behavior was frozen before the 300-example run. The new README, audit, portfolio copy, and
chart do not alter inference or scoring.

## Held-out result files

| File | SHA-256 |
|---|---|
| `results/heldout300_v4_3/REPORT.md` | `1bab8608a9cefe59b6757cb9af1c13c4094cabcfc58be59e6ac004f56e752c34` |
| `results/heldout300_v4_3/metrics.json` | `e7b3f053db824ba39eedac2bcbb7f01a6d076fd8e8dc98a831ca5728526fde2d` |
| `results/heldout300_v4_3/predictions.jsonl` | `86ae55e6a036437b1836efd732414f288a226fa2034ecd91b751493cc937ac01` |
| `results/heldout300_v4_3/run_config.json` | `2cb794db77840d2a235e67c40546a43573134c9da1b186eda2dc535c1c43787e` |
| `results/heldout300_v4_3/selection.jsonl` | `6394580aa8cf4f0db86f92130473f79ec76afb6a2528a7c56dd23dac247cac09` |

## Reporting-only files

| File | SHA-256 |
|---|---|
| `README.md` | `8df37f482812e35ddeec0f7d02d29b18b7da57b3323757e573bcc3694a8d1ee5` |
| `FROZEN_HELDOUT_AUDIT.md` | `4e2e95e2e39df2a52eb1d44d18522e1b1134ca89a3dc6cd7a1058d783c763904` |
| `PORTFOLIO_COPY.md` | `16a687a4855c9c17677287abac4e05e09d24b59a0c0de42a9093664a79cd44c4` |
| `PROTOCOL.md` | `93fae492621b30b30e3bebf00cc4ea75d2403cd98526a8b14c03340b78d1644c` |
| `DEV_AUDIT_21.md` | `65292b6b07d11d4106eb878a85c02717ab8e4e175db488a3144c60b74f8086b8` |
| `assets/heldout_scorecard.png` | `cdfb9dbfb36613e3a4f87f77ca3d851d971b21f68b21044eef4456d0a7545fe4` |

## Execution environment

| Component | Value |
|---|---|
| GPU | NVIDIA A40, 44.4 GiB visible VRAM |
| PyTorch | 2.4.1+cu124 |
| Transformers | 4.57.6 |
| Model | Qwen/Qwen3-VL-8B-Instruct |
| OCR | Tesseract |
| Run date | 2026-08-29 |

## Regenerate the chart

```bash
python3 scripts/make_portfolio_chart.py
```

The script uses only the frozen aggregate values printed in
`results/heldout300_v4_3/metrics.json`.
