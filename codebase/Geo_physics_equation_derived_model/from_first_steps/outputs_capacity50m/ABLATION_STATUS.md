# Ablation status (2026-11-28 12:01:36)

Foundation models stay frozen. Learned stack is fusion C=288 (~46M trainable). Full model on both datasets runs before ablations.
Protocol: tf_efficientnet_b4 frozen, Prithvi-100M frozen + LoRA r=8, C=288, 256, batch 1, amp=True, activation_checkpoint=True, workers 2, Tversky 0.3/0.7, seed 42.

| Dataset | Variant | Best val F1 | Status |
|---------|---------|-------------|--------|
| l4s | full | 0.568204 | done |
| l4s | no_fs_gate | 0.570825 | done |
| l4s | no_mpef | 0.568684 | done |
| l4s | no_cmb | 0.514950 | done |
| l4s | no_mao | 0.526040 | done |
| l4s | no_tteb | 0.603334 | done |
| l4s | no_prithvi | 0.354343 | done |
| l4s | path_a_only | 0.601192 | done |
| l4s | no_pgdi | 0.568029 | done |
| bijie | full | — | pending |
| bijie | no_fs_gate | 0.208521 | done |
| bijie | no_mpef | 0.206520 | done |
| bijie | no_cmb | 0.722022 | done |
| bijie | no_mao | 0.222818 | done |
| bijie | no_tteb | 0.813129 | done |
| bijie | no_prithvi | 0.817427 | done |
| bijie | path_a_only | 0.875560 | done |
| bijie | no_pgdi | 0.855376 | done |
