# Literature failure → module → ablation

PDFs in this directory were downloaded and read locally before the full-capacity queue. The leave-one-out matrix below is locked. It was not contradicted by those PDFs.

## Sources read

- `digate_dual_stream_islam.pdf` — Islam et al., CMC 2025, DOI 10.32604/cmc.2025.072550. Dual-stream optical+DEM, cross-attention, **learned gated fusion**, attention-gated skips. Reports Bijie F1 0.911 / IoU 0.884. States early CNNs fail on heterogeneous, sparse, fragmented scars and that gated fusion plus gated skips cut false positives. Gates are free attention parameters, not a slope-stability ratio. This is the fusion baseline the codebase tracks.
- `landslide4sense_arxiv_2206.00515.pdf` — Ghorbanzadeh et al., TGRS 2022. 3,799 patches, Sentinel-2 **plus DEM and slope**. Four regions and dates (Iburi, Kodagu, Gorkha, Taiwan). Optical-only borders are the stated failure; 11 segmenters (U-Net, DeepLabv3+, LinkNet, …) treat the stack as extra channels. ResU-Net wins. This is the **hard / cross-region** regime.
- `prithvi_eo_2_arxiv_2412.02732.pdf` — Szwarcman et al. Prithvi-EO-2.0 is a global HLS foundation model (temporal and location embeddings). It is not a geotechnical cell. Using it as a raw extra encoder does not tie planetary context to local failure energy. LoRA (`lora_arxiv_2106.09685.pdf`) is how the frozen 100M tower is adapted without shrinking depth.
- `dahal_pinn_landslide_arxiv_2407.06785.pdf` — Dahal & Lombardo. Physics enters as a **Newmark loss** on regional susceptibility, not as a dense-mask operator. Removing our FS gate tests in-neuron stability against a plain convolution, which is the gap relative to loss-only PINNs.
- `deeplabv3plus_arxiv_1802.02611.pdf`, `unet_arxiv_1505.04597.pdf` — boundary-aware encode–decode with no DEM and no factor of safety. Landslide4Sense already shows these families on stacked optical+topo channels.
- `hfm_ablation_template_arxiv_2602.20479.pdf` — table *role* only (component on/off and mechanism swaps on both easy and hard sets). The task is unrelated.
- `infinite_slope_fs_highland_bobrowsky.pdf` — USGS OFR 2007-1188. Slope is treated as a first-order control on earthquake landslides. Skempton & DeLory 1957 (London Clay infinite-slope FS) has no open PDF from the ISSMGE host (HTTP 522). The ratio ablated in code is the Taylor-stabilized form in `physics/pixel_cell.py` and `decoder/mechanistic_path_fusion.py`.

## Bijie paper

Ji et al., Landslides 2020, DOI 10.1007/s10346-020-01353-2, is **closed** on Semantic Scholar (`openAccessPdf.status = CLOSED`). No legal OA file was available. The publisher abstract (single Bijie city, 770 interpreted landslides, optical+DEM, attention CNN, best F1 96.62% on their split) is why Bijie stays the **easy, large-polygon** column. Dataset card: https://gpcv.whu.edu.cn/data/Bijie_pages.html

## Locked removals (full B4, C=64, LoRA 8, Prithvi-100M)

| Variant | Flag | Literature gap | Expected move |
|---------|------|----------------|---------------|
| full | none | matched reference for every Δ | Bijie high F1; L4S lower ceiling |
| no_fs_gate | `--no_mechanistic_gating` | segmenters and PINNs never gate features by an FS ratio | precision / F1 drop where steep stable slopes look like scars |
| no_cmb | `--no_cmb` | CNN texture and physics proxies disagree; DiGATe gates are not a resonance test | both sets, milder than dropping Prithvi |
| no_prithvi | `--no_prithvi` | L4S scars are small and cross-region; global context is not in EfficientNet | **L4S F1 drops hardest** |
| no_mao | `--no_mao` | foundation maps concatenated, not queried from a physics anchor | both sets; L4S if context is mis-routed |
| no_tteb | `--no_tteb` | U-Net skips have no stability map δ | boundary IoU / F1 |
| no_mpef | `--mpef_mode mean` | DiGATe-style equal blend instead of failure-energy softmax | both sets vs full |
| path_a_only | `--path_mode path_a` | DEM stream never decodes its own proxies | **Bijie more than L4S** (large polygons, DEM authority) |
| no_pgdi | `--no_pgdi` | DiGATe attention-gates skips; we inject them through a latent FS cell. Flag keeps the gate and adds the raw skip, dropping only `LatentMechanisticCell` | skip-scale F1 / IoU |

Deltas are versus the **same-protocol** `full` row, not the A100 headline and not the old compact B0 runs.
