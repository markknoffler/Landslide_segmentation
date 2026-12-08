# Ablation status (2026-10-25 13:45:39)

Foundation models stay frozen. Learned stack is fusion C=448 (~108M trainable). Full model on both datasets runs before ablations.
Protocol: tf_efficientnet_b4 frozen, Prithvi-100M frozen + LoRA r=8, C=448, 256, batch 1, amp=True, activation_checkpoint=True, workers 2, Tversky 0.3/0.7, seed 42.

| Dataset | Variant | Best val F1 | Status |
|---------|---------|-------------|--------|
| bijie | full | 0.200649 | done |
| bijie | no_fs_gate | — | pending |
| bijie | no_mpef | — | pending |
| bijie | no_cmb | — | pending |
| bijie | no_mao | — | pending |
| bijie | no_tteb | — | pending |
| bijie | no_prithvi | — | pending |
| bijie | path_a_only | — | pending |
| bijie | no_pgdi | — | pending |
| l4s | full | 0.545809 | running_or_partial |
| l4s | no_fs_gate | — | pending |
| l4s | no_mpef | — | pending |
| l4s | no_cmb | — | pending |
| l4s | no_mao | — | pending |
| l4s | no_tteb | — | pending |
| l4s | no_prithvi | — | pending |
| l4s | path_a_only | — | pending |
| l4s | no_pgdi | — | pending |
