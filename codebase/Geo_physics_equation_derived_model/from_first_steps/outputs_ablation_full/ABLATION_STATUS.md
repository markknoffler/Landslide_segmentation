# Ablation status (2026-10-22 14:56:05)

Anchors (same-protocol B4 full, not A100 and not compact): Bijie F1≳0.91 (ok>0.85); L4S F1≳0.70 (ok>0.60).
Protocol: tf_efficientnet_b4, C=64, LoRA r=8, Prithvi-100M, 256, batch 1, FP32, workers 2, Tversky 0.3/0.7, seed 42.

| Dataset | Variant | Best val F1 | Status |
|---------|---------|-------------|--------|
| bijie | full | 0.242312 | done |
| bijie | no_fs_gate | — | pending |
| bijie | no_mpef | — | pending |
| bijie | no_cmb | — | pending |
| bijie | no_mao | — | pending |
| bijie | no_tteb | — | pending |
| bijie | no_prithvi | — | pending |
| bijie | path_a_only | — | pending |
| bijie | no_pgdi | — | pending |
| l4s | full | — | pending |
| l4s | no_fs_gate | — | pending |
| l4s | no_mpef | — | pending |
| l4s | no_cmb | — | pending |
| l4s | no_mao | — | pending |
| l4s | no_tteb | — | pending |
| l4s | no_prithvi | — | pending |
| l4s | path_a_only | — | pending |
| l4s | no_pgdi | — | pending |
