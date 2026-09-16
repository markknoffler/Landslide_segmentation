# GeoPhysicsLandslideNet (PS-GPLNet) — Complete Model Architecture

**Purpose of this document:** recreate the entire active model from scratch using only this file. Every equation, tensor shape, convolution, skip, and data-flow edge below is taken from the live implementation under `from_first_steps/`.

| Item | Value |
|------|--------|
| Active class | `GeoPhysicsLandslideNet` |
| Active file | `model.py` |
| Training imports | `training.py`, `train_bijie.py` → `from model import GeoPhysicsLandslideNet` |
| Aliases (same class) | `DualStreamGateNet`, `DiGATe_Unet` |
| Task | Binary landslide mask from dual streams (RGB + topo/aux) |
| Default resolution | \(H = W = 256\) |
| Default fusion width | \(C = 64\) (`fusion_channels`) |
| Compact preset | EfficientNet-B0, \(C = 32\), LoRA rank \(\le 4\) (`compact_config.py`) |

**Not the active model:** `model_backup.py` (legacy DiGATe GateFuse), `model_new.py`, `model_new_v2.py` / `training_new.py`. Do not recreate those for PS-GPLNet.

---

## 0. Plain-language overview (how data moves)

1. **Two input tensors** enter: `x1` (RGB, 3 channels) and `x2` (either DEM×3 on Bijie, or NDVI/slope/DEM on Landslide4Sense).
2. From those streams the model builds **normalized physics proxies** (slope \(s\), DEM \(d\), vegetation \(v\)) and maps them to geotechnical variables \((\alpha, h, m)\) twice (RGB-path mapper and DEM-path mapper).
3. **Five encoder towers** run in parallel:
   - EfficientNet RGB on `x1`
   - EfficientNet DEM on the 1-channel DEM
   - PhysicsEncoder RGB (FS-gated cells on RGB + \((\alpha_r,h_r,m_r)\))
   - PhysicsEncoder DEM (same cells on DEM + \((\alpha_d,h_d,m_d)\))
   - Optional Prithvi foundation encoder on a 6-band observed stack
4. At each EfficientNet scale, **CMB** mixes CNN features with aligned physics features into hybrid pyramids `p_rgb`, `p_dem`. Foundation features become `t_fm`.
5. **TTEB** builds four skip maps from the tri-stream (rgb/dem/fm) across neighbouring scales.
6. **MAO-GeoEGCA** fuses at 32² and 16²: physics (RGB∥DEM) is the query anchor; Prithvi is key/value; a geomechanics-tied gate modulates attention.
7. **Dual PhysicsDecoders** decode path A (RGB proxies + RGB bottleneck residual) and path B (DEM proxies + DEM bottleneck residual), injecting TTEB skips via **PGDI**, and applying a final **pixel FS gate**.
8. **MPEF** merges path logits using relative classical failure energy (generalized FS), not a learned GateFuse.
9. Outputs: main logits + two deep-supervision aux heads + three MPEF entropy regularizers.

The central scientific change vs a standard U-Net head is that **standard scalar / GateFuse fusion is replaced by generalized infinite-slope factor-of-safety operators** at the pixel inlet, in latent cells, and at the final dual-path merge (MPEF).

---

## 1. File map (what to implement)

```
model.py                          GeoPhysicsLandslideNet, TimmEncoder, proxies, Prithvi stack builders
physics/params.py                 positive_scale
physics/proxy_mapper.py           PhysicsProxyMapper
physics/pixel_cell.py             PixelMechanisticCell  (classical FS gate)
physics/latent_cell.py            LatentMechanisticCell (latent FS, no trig)
encoders/physics_encoder.py       PhysicsEncoder
encoders/projector.py             StreamProjector
prithvi_encoder.py                PrithviFoundationEncoder + LoRALinear
fusion/hybrid_stream_bridge.py    ComplementaryModalityBridge (CMB)
fusion/mao_geo_egca.py            MAOGeoEGCA
fusion/tteb.py                    TriTemporalTriStreamBridge (TTEB)
fusion/pyramid_utils.py           match_spatial (bilinear align)
decoder/physics_decoder.py        PhysicsDecoder
decoder/pgdi.py                   PhysicsGatedDecoderInjection
decoder/dual_physics_decoder.py   DualPhysicsDecoder
decoder/mechanistic_path_fusion.py MechanisticPathEquilibriumFusion (MPEF)
losses.py                         TverskyLoss, DualStreamLoss
```

---

## 2. Notation

| Symbol | Meaning |
|--------|---------|
| \(B\) | Batch size |
| \(C\) | Unified width (`fusion_channels`, default 64) |
| \(H,W\) | Spatial size at a stage |
| \(i \in \{0,\ldots,4\}\) | EfficientNet feature index |
| \(\alpha\) | Slope angle (radians) |
| \(h\) | Positive column / elevation proxy |
| \(m\) | Moisture–vegetation proxy in \((0,1)\) |
| \(\odot\) | Element-wise product |
| \([\,\cdot\,\|\,\cdot\,]\) | Channel concatenation |
| \(\sigma\) | Sigmoid |
| \(\varepsilon\) | \(10^{-6}\) in code |
| `LN2d(C)` | `GroupNorm(1, C)` in `model.py` |
| `GN8(C)` | `GroupNorm(8, C)` when \(C \ge 8\) |

**Legacy alignment constant** (physics/Prithvi pyramid index used at EffNet level \(i\)):

\[
\texttt{LEGACY\_LEVEL\_FOR\_EFFNET} = (1,2,3,4,4)
\]

So EffNet levels \(0..4\) consume physics/Prithvi levels \(1,2,3,4,4\) (EffNet@8² reuses physics@16² downsampled).

**MAO levels:** EffNet indices \(2,3\) (32² and 16²).  
**TTEB levels:** EffNet indices \(0,1,2,3\) (no TTEB at 8²).

---

## 3. Inputs, dataset layouts, and proxy extraction

### 3.1 Model call signature

```text
main, aux2, aux3, dec_reg = model(x1, x2)
```

- `x1`: `(B, 3, H, W)` RGB  
- `x2`: `(B, 3, H, W)` stream B  
- `main, aux2, aux3`: logits `(B, 1, H, W)` after final interpolate  
- `dec_reg`: `(reg_main, reg_aux2, reg_aux3)` scalar tensors (zeros if `path_mode="path_a"`)

### 3.2 Detect Bijie vs Landslide4Sense layout

`_is_replicated_dem_stream(x2)` is true if mean absolute channel diffs \(< 10^{-3}\) (DEM copied to 3 channels).

| | Bijie | Landslide4Sense |
|---|--------|-----------------|
| DEM channel | `x2[:, 0:1]` | `x2[:, 2:3]` |
| Slope proxy | Sobel from DEM, per-sample min–max to \([0,1]\) | `x2[:, 1:2]` |
| Veg / NDVI | \((G-R)/(G+R)\), clamp, per-sample min–max | `x2[:, 0:1]` |

Sobel slope (`_sobel_slope_norm`): for each batch item, `gy,gx = torch.gradient(dem)`, `slope=√(gx²+gy²)`, min–max normalize.

### 3.3 Prithvi 6-band stack (`observed_stack_from_streams`)

Then per-channel batch min–max to \([0,1]\):

- **L4S:** `[R, G, B, NDVI, slope, DEM]`
- **Bijie:** `[R, G, B, DEM, slope(DEM), veg(RGB)]`

### 3.4 Physics proxies for mappers

`physics_proxies_from_streams` returns `(slope, dem, ndvi)` each `(B,1,H,W)` for `PhysicsProxyMapper`.

---

## 4. The generalized factor-of-safety equations (core novelty)

### 4.1 Classical textbook infinite-slope FS (motivation)

For an infinite slope with seepage parallel to the surface, resisting / driving yields a classical FS. The deployed **pixel** and **MPEF** cells use a **learned-material, Taylor-stable ratio** of the same algebraic skeleton (positive materials via `positive_scale`, moisture moved into the driving term, \(\varepsilon\) floor), not a free GateFuse scalar.

### 4.2 Bounded positive materials (`physics/params.py`)

\[
\mathrm{positive\_scale}(p)=\exp\bigl(\mathrm{clamp}(p,-8,\texttt{max\_log})\bigr),\quad \texttt{max\_log}=8
\]

Prevents \(\exp\) blow-up while keeping \(c,\phi,\gamma,w_m > 0\).

### 4.3 Proxy mapper (`PhysicsProxyMapper`)

Learnable scalars \(w_\alpha,b_\alpha,w_h,b_h,w_m,b_m\) (init: weights 1, biases 0). \(\alpha_{\max}=\pi/2\).

\[
\alpha = \alpha_{\max}\,\sigma(w_\alpha\,s + b_\alpha)
\]
\[
h = \mathrm{softplus}(w_h\,d + b_h)+10^{-4}
\]
\[
m = \sigma(w_m\,v + b_m)
\]

Two independent mappers: `proxy_rgb` → \((\alpha_r,h_r,m_r)\), `proxy_dem` → \((\alpha_d,h_d,m_d)\). Same inputs \((s,d,v)\); parameters diverge in training.

### 4.4 Pixel mechanistic cell — classical FS gate (`PixelMechanisticCell`)

**Layers / params**

- `feature_map`: `Conv2d(in → out, 1×1, bias=False)`
- Materials: `w_c, w_phi, w_gamma, w_m` each shape `(1,out,1,1)`, init \(\mathcal{N}(0,0.02^2)\)
- Threshold `psi`: ones `(1,out,1,1)`
- Flag `mechanistic_gating` (if false: return features only)

**Forward** (bilinear-align \(\alpha,h,m\) to `x` spatial size first):

\[
c=\mathrm{pos}(w_c),\ \phi=\mathrm{pos}(w_\phi),\ \gamma=\mathrm{pos}(w_\gamma),\ w_{\mathrm{moist}}=\mathrm{pos}(w_m)
\]
\[
\cos^2\alpha=\cos^2(\alpha),\quad \sin\alpha\cos\alpha=\sin(\alpha)\cos(\alpha)
\]
\[
R = c + \phi\, h\, \cos^2\alpha
\]
\[
D = \gamma\, h\, \sin\alpha\cos\alpha + w_{\mathrm{moist}}\, m + 10^{-6}
\]
\[
\mathrm{FS} = R / D
\]
\[
\mathrm{features} = \mathrm{Conv}_{1\times1}(x)
\]
\[
\mathrm{FE}_{\mathrm{cell}} = \psi - \mathrm{FS},\quad
\mathrm{gate}=\sigma(\mathrm{FE}_{\mathrm{cell}}),\quad
y = \mathrm{features}\odot\mathrm{gate}
\]

This is the **pixel-level generalized FS head**: features are admitted where failure energy is high (FS below \(\psi\)).

### 4.5 Latent mechanistic cell — continuum FS without angles (`LatentMechanisticCell`)

Used deeper in PhysicsEncoder and inside decoder / PGDI. Same resisting/driving **ratio skeleton**, but maps are learned from features (no \(\sin/\cos\)):

- `to_resisting`, `to_driving`: `Conv2d(C→C, 1×1, bias=True)`
- `psi`: ones `(1,C,1,1)`
- `out_layer`: `Conv2d(C→C, 3×3, padding=1, bias=False)`

\[
R=\mathrm{softplus}(\texttt{to\_resisting}(h)),\quad
D=\mathrm{softplus}(\texttt{to\_driving}(h))
\]
\[
\mathrm{FS}_{\mathrm{lat}}=R/(D+10^{-6}),\quad
\mathrm{stress}=\psi-\mathrm{FS}_{\mathrm{lat}}
\]
\[
y=\mathrm{Conv}_{3\times3}\bigl(\mathrm{LeakyReLU}_{0.2}(\mathrm{stress})\bigr)
\]

### 4.6 MPEF failure energy — final-layer path routing (`MechanisticPathEquilibriumFusion`)

Shared scalar materials `w_c,w_phi,w_gamma,w_m` init **zeros** → `pos(0)=1`. Same FS ratio as the pixel cell, then:

\[
\mathrm{FE}=\mathrm{ReLU}(1-\mathrm{FS})
\]

**Mode `mpef` (default):**

\[
[w_A;w_B]=\mathrm{softmax}([\mathrm{FE}_A;\mathrm{FE}_B],\ \mathrm{dim}=1)
\]
\[
\mathrm{blended}=w_A\,\ell_A+w_B\,\ell_B
\]
\[
y=\mathrm{blended}+\mathrm{Conv}_{1\times1}([\ell_A\|\,\ell_B])
\]
\[
\mathcal{R}=-\mathbb{E}\bigl[w_A\log w_A+w_B\log w_B\bigr]
\]

(entropy regularizer encourages decisive routing)

**Mode `mean` (ablation):** \(0.5(\ell_A+\ell_B)+\mathrm{Conv}_{1\times1}([\ell_A\|\,\ell_B])\), \(\mathcal{R}=0\).

Three independent MPEF modules: `fuse_main`, `fuse_aux2`, `fuse_aux3`.

---

## 5. CNN encoders (`TimmEncoder`)

### 5.1 Construction

- `timm.create_model(name, features_only=True, out_indices=(0,1,2,3,4), in_chans=...)`
- Optional `InputAdapter`: `Conv1×1(in→3) → BN → ReLU` if `use_input_adapter` and channels ≠ 3
- Optional local `pretrained_path` with stem weight adaptation for non-3-channel DEM
- `freeze_backbone=True` (default): freeze all `net` parameters

### 5.2 Default B4 geometry @ \(256\times256\)

| Level \(i\) | Channels | Spatial | Reduction |
|-------------|----------|---------|-----------|
| 0 | 24 | 128×128 | 2 |
| 1 | 32 | 64×64 | 4 |
| 2 | 56 | 32×32 | 8 |
| 3 | 160 | 16×16 | 16 |
| 4 | 448 | 8×8 | 32 |

B0 compact: channels `[16,24,40,112,320]`, same reductions.

### 5.3 Dual towers in the net

- `encoder_rgb`: `n_channels=3`
- `encoder_dem`: `n_channels=1` on `_extract_dem_channel(x2)`
- Deepest maps `a5 = rgb_feats[4]`, `b5 = dem_feats[4]` feed decoder bottleneck residuals

---

## 6. PhysicsEncoder (5-level FS pyramid)

File: `encoders/physics_encoder.py`.

Channel schedule for unified \(C\):

\[
c_0=\max(8,C/4),\quad c_1=\max(8,C/2),\quad c_2=c_3=c_4=C
\]

For \(C=64\): **16 → 32 → 64 → 64 → 64**, each projected to \(C\) by `StreamProjector` = `Conv1×1 → GN8 → ReLU`.

### 6.1 Blocks

| Name | Op |
|------|-----|
| `_Down(in,out)` | `Conv3×3 s=2 p=1 bias=F → GN8 → ReLU` |
| `stem` | `Conv3×3 p=1 bias=F → GN8 → ReLU` on \(c_0\) |

### 6.2 Forward

```text
f0 = stem( PixelMechanisticCell(x, α,h,m) )          # ~H×W
f1 = LatentMechanisticCell( down1(f0) )               # /2
f2 = LatentMechanisticCell( down2(f1) )
f3 = LatentMechanisticCell( down3(f2) )
f4 = LatentMechanisticCell( down4(f3) )
return [proj0(f0), ..., proj4(f4)]                    # all C channels
```

Spatial for \(C=64\), input 256: **256, 128, 64, 32, 16**.

Two instances: `enc_phys_rgb(x1, α_r,h_r,m_r)`, `enc_phys_dem(dem, α_d,h_d,m_d)`.

---

## 7. Complementary Modality Bridge (CMB)

File: `fusion/hybrid_stream_bridge.py`.  
One CMB per EffNet level per modality: `hybrid_rgb[i]`, `hybrid_dem[i]`.

### 7.1 Layers

- `cnn_proj`: Identity if `cnn_ch==C`, else `Conv1×1 → GN8 → ReLU`
- `cnn_cal`, `physics_cal`: GroupNorm
- `coherence`: `Conv(C→C/4,1×1) → GELU → Conv(C/4→1,1×1) → Sigmoid`
- `blend`: `Conv(2C→C,1×1,bias=F)`

### 7.2 Forward

Align physics to CNN spatial size. Let \(e=\mathrm{GN}(\mathrm{cnn\_proj}(\mathrm{cnn}))\).

If `enabled=False` (ablation `--no_cmb`): return \(e\).

Else \(p=\mathrm{GN}(\mathrm{physics})\),

\[
g=\sigma(\mathrm{MLP}(e\odot p)),\quad
\mathrm{mixed}=\mathrm{Conv}_{1\times1}([e\|p])
\]
\[
y = g\,p + (1-g)\,e + \mathrm{mixed}
\]

High resonance \(g\) trusts physics more; low \(g\) keeps CNN texture; `mixed` is a residual concat mix.

### 7.3 Hybrid pyramid construction (`_hybrid_pyramids`)

For each EffNet level \(i\):

1. Align physics map at legacy index `LEGACY_LEVEL_FOR_EFFNET[i]` to `rgb_feats[i]` / `dem_feats[i]`
2. `p_rgb[i] = hybrid_rgb[i](rgb_feats[i], phys_rgb_aligned, enabled=use_cmb)`
3. Same for DEM → `p_dem[i]`

Shapes: `(B, C, H_i, W_i)` matching EffNet spatials (128…8).

---

## 8. Prithvi foundation encoder

File: `prithvi_encoder.py`. Loaded only if `enable_prithvi and use_prithvi` (default True). Requires `prithvi_snapshot`.

### 8.1 Snapshot defaults (from HF `config.json`)

`img_size=224`, `num_frames=4`, `patch_size=[1,16,16]`, `in_chans=6`, `embed_dim=768`, `depth=12`, `num_heads=12`. Decoder weights deleted after load. Base frozen; LoRA trainable.

### 8.2 LoRA (`LoRALinear`)

On every encoder block `attn.qkv` and `attn.proj`:

\[
y = W_{\mathrm{base}}x + B(Ax)\cdot(\alpha/r),\quad \alpha=16,\ r=\texttt{lora\_rank}\ (\mathrm{default\ }8)
\]

### 8.3 Forward outline

1. Normalize with `input_normalization="observed_rasters"`: `(x-0.5)/0.25`
2. Resize to 224; unsqueeze time; repeat to 4 frames
3. Take tokens at blocks `[2,5,8,11]`
4. Tokens → spatial maps → `Conv1×1(768→C)` → interpolate to legacy sizes `(128,64,32,16)`
5. `l0 = upsample(l1 → 256)`; five `StreamProjector`s → 5-level list

### 8.4 Alignment into EffNet grid (`_fusion_pyramids`)

Also builds unused `rgb_to_fusion` / `dem_to_fusion` projections (Identity or `Conv1×1→LN2d→ReLU`). For FM:

\[
t_{\mathrm{fm}}[i]=\mathrm{fm\_align}[i]\bigl(\mathrm{match}(\mathrm{fm\_raw}[\mathrm{LEGACY}[i]],\ \mathrm{rgb}_i)\bigr)
\]

`fm_align[i]`: `Conv1×1(C→C)→LN2d→ReLU`.

If Prithvi off: `t_fm[i] = zeros_like(p_rgb[i])` (zeros shaped like fusion RGB proj).

---

## 9. MAO-GeoEGCA (bottleneck fusion)

File: `fusion/mao_geo_egca.py`. Instances: `fuse3` (level 2 / 32²), `fuse4` (level 3 / 16²). Then `post_fuse3 = Conv1×1(C→C)` on fuse3 only.

### 9.1 Layers

- `physics_blend`: `Conv1×1(2C→C)`
- `q_proj,k_proj,v_proj`: `Conv1×1(C→C)`
- `gate_net`: depthwise `Conv3×3 groups=C` → `Conv1×1(C→C/4)` → LeakyReLU0.2 → `Conv1×1→1` → Sigmoid
- `out_project`: `Conv3×3 p=1`
- `num_heads=4`, `head_dim=C/4`

### 9.2 Forward

\[
x_{\mathrm{phys}}=\mathrm{Conv}_{1\times1}([x_{\mathrm{rgb}}\|x_{\mathrm{dem}}])
\]
\[
\mathrm{gate}=\mathrm{gate\_net}(t_{\mathrm{fm}}\odot x_{\mathrm{phys}})
\]
\[
Q=\mathrm{q}(x_{\mathrm{phys}}),\ K=\mathrm{k}(t_{\mathrm{fm}}),\ V=\mathrm{v}(t_{\mathrm{fm}})
\]
\[
K' = K \odot \mathrm{normalize}_{L2}(Q)\quad\text{(per token)}
\]
Multi-head attention with scale \(\mathrm{head\_dim}^{-1/2}\):

\[
\mathrm{context}=\mathrm{Attn}(Q,K',V)
\]
\[
y=\mathrm{out\_project}(\mathrm{context}\odot\mathrm{gate})+x_{\mathrm{phys}}
\]

### 9.3 Ablation (`use_mao=False`)

`simple_fuse3/4`: `cat(p_rgb, p_dem, t_fm) → Conv1×1(3C→C)→LN2d→ReLU` (+ `post_fuse3` on level 2).

Canonical path:

```text
f3_fused = post_fuse3( fuse3(t_fm[2], p_rgb[2], p_dem[2]) )   # (B,C,32,32)
f4_fused = fuse4(t_fm[3], p_rgb[3], p_dem[3])                 # (B,C,16,16)
```

---

## 10. TTEB skips

File: `fusion/tteb.py`. Four modules `skips[0..3]` for levels \(0..3\).

### 10.1 Gather

At `level`, for streams `{p_rgb, p_dem, t_fm}`:

- present = level  
- prev = level−1 (clamped), next = level+1 (clamped)  
- All spatially aligned to present RGB size

### 10.2 Anchor and context

\[
\mathrm{anchor}=\mathrm{Conv}_{1\times1}([\mathrm{rgb}\|\mathrm{dem}\|\mathrm{fm}]_{\mathrm{present}})
\]

Off-diagonal stack (8 maps): `prev_rgb,prev_dem,prev_fm, next_rgb,next_dem,next_fm, present_rgb, present_fm`

\[
\mathrm{context}=\mathrm{context\_mix}(\mathrm{cat}(\mathrm{off\_diag}))
\]

`context_mix`: depthwise `Conv3×3 groups=C` on \(8C\) → `Conv1×1→C` → ReLU.

### 10.3 Latent stability map (FS analogue)

\[
r=\mathrm{softplus}(\texttt{stability\_r}(\mathrm{anchor})),\ 
d=\mathrm{softplus}(\texttt{stability\_d}(\mathrm{anchor}))
\]
\[
\delta=\bigl|\psi - r/(d+10^{-6})\bigr|
\]

### 10.4 Attention

Q from anchor, K/V from context; `K ← K + mean(stream_phase)`.  
If \(H\cdot W > \texttt{attn\_low\_res\_max}\) (default 4096), attend at \(\approx 64\times64\) then upsample. Chunked softmax with `attn_chunk_size` (default 1024).

Temporal router:

\[
\tau=\mathrm{softmax}(\texttt{temporal\_router}(\delta))\ \text{then mean over }H,W
\]
\[
\mathrm{out}\leftarrow\mathrm{out}\cdot(1+\tau_{[:,1:2]})
\]
\[
y=\mathrm{anchor}+\mathrm{Conv}_{3\times3}\bigl(\mathrm{out}\odot\sigma(\delta)\bigr)
\]

### 10.5 Ablation (`use_tteb=False`)

`_simple_skip`: `cat(p_rgb[level], p_dem, t_fm) → Conv1×1(3C→C)→LN2d→ReLU`.

---

## 11. Dual PhysicsDecoder + PGDI

### 11.1 Single `PhysicsDecoder`

File: `decoder/physics_decoder.py`.

**Modules:** `latent4/3/2`, `up3/2/1/0`, `pgdi3/2/1/0`, `pixel_out`, heads `head/aux2_head/aux3_head`.

`_Up`: bilinear ×2 → `Conv3×3 p=1 → GN8 → ReLU`.

Head bias init **−2.0**.

**Forward:**

```text
d4 = latent4(fused4)                         # 16×16
d3 = latent3(up3(d4))
d3 = d3 + match(fused3)                      # residual from MAO@32
d3 = pgdi3(d3, skips[3]);  aux3 = aux3_head(d3)

d2 = latent2(up2(d3))
d2 = pgdi2(d2, skips[2]);  aux2 = aux2_head(d2)

d1 = up1(d2);  d1 = pgdi1(d1, skips[1])
d0 = up0(d1);  d0 = pgdi0(d0, skips[0])

if mechanistic_gating:
    d0 = pixel_out(d0, α, h, m)              # final classical FS gate
main = head(d0)
```

**Skip index ↔ stage** (after ups from 16² bottleneck):

| Stage | ~Spatial | Skip |
|-------|----------|------|
| after up3 | 32 | `skips[3]` (TTEB@16 aligned) |
| after up2 | 64 | `skips[2]` |
| after up1 | 128 | `skips[1]` |
| after up0 | 256 | `skips[0]` |

### 11.2 PGDI (`PhysicsGatedDecoderInjection`)

\[
\beta=\sigma\bigl(\mathrm{MLP}([\mathrm{decoder\_state}\|\mathrm{skip}])\bigr)
\]

MLP: `Conv(2C→C,1×1)→ReLU→Conv(C→1,1×1)→Sigmoid`.

\[
y=\mathrm{decoder\_state}+\beta\cdot\mathrm{LatentMechanisticCell}(\mathrm{skip})
\]

### 11.3 `DualPhysicsDecoder`

File: `decoder/dual_physics_decoder.py`.

- Path A: `f4_a = f4 + match(bn_proj_a(a5))` then `decoder_a(..., α_r,h_r,m_r)`
- Path B: same with `bn_proj_b(b5)` and `α_d,h_d,m_d`
- `bn_proj_*`: `Conv1×1(bottleneck_ch→C)→LN2d→ReLU` (`bottleneck_ch=448` for B4)

If `path_mode="path_a"`: return A logits only; regs = zeros.

Else MPEF merge main/aux2/aux3 independently → `(main, aux2, aux3, (reg_m, reg_a2, reg_a3))`.

---

## 12. Full forward (ordered checklist)

Assume default flags, \(H=W=256\), \(C=64\), B4.

1. `dem = _extract_dem_channel(x2)` → `(B,1,256,256)`
2. `slope, dem_norm, ndvi = physics_proxies_from_streams(x1,x2)`
3. `rgb_feats = encoder_rgb(x1)` — 5 maps  
4. `dem_feats = encoder_dem(dem)` — 5 maps  
5. `a5,b5 = rgb_feats[4], dem_feats[4]` — `(B,448,8,8)`
6. If Prithvi: `fm_raw = encoder_fm(observed_stack_from_streams(x1,x2))`
7. `_,_,t_fm = _fusion_pyramids(...)` — five `(B,64,·)` aligned to EffNet
8. `(α_r,h_r,m_r)=proxy_rgb(...)`; `(α_d,h_d,m_d)=proxy_dem(...)`
9. `phys_rgb = enc_phys_rgb(x1,...)`; `phys_dem = enc_phys_dem(dem,...)`
10. `p_rgb,p_dem = _hybrid_pyramids(...)` — CMB hybrids
11. `tteb_skips[i] = skips[i](p_rgb,p_dem,t_fm,level=i)` for \(i=0..3\)
12. MAO → `f3_fused` `(B,64,32,32)`, `f4_fused` `(B,64,16,16)`
13. `main,aux2,aux3,dec_reg = physics_decoder(f4,f3,tteb_skips,a5,b5,α_r,h_r,m_r,α_d,h_d,m_d)`
14. Bilinear upsample any head ≠ `(H,W)` to input size
15. Return `(main, aux2, aux3, dec_reg)`

---

## 13. Loss (`losses.py`)

**Tversky** (\(\alpha=0.3\), \(\beta=0.7\), FN-heavy): sigmoid clamp to \([10^{-4},1-10^{-4}]\), then

\[
L_{\mathrm{Tv}}=1-\frac{\mathrm{TP}+\varepsilon}{\mathrm{TP}+\alpha\,\mathrm{FP}+\beta\,\mathrm{FN}+\varepsilon}
\]

**DualStreamLoss:**

\[
L=w_m L(\mathrm{main})+w_2 L(\mathrm{aux2})+w_3 L(\mathrm{aux3})+\lambda\sum_i\mathcal{R}_i
\]

Defaults: \(w_m=1\), \(w_2=0.6\), \(w_3=0.4\), \(\lambda=10^{-3}\). Targets nearest-resized per head.

---

## 14. Constructor defaults and ablation switches

| Arg | Default | Ablation / notes |
|-----|---------|------------------|
| `backbone` | `tf_efficientnet_b4` | compact → B0 |
| `fusion_channels` | 64 | compact → 32 |
| `freeze_backbone` | True | |
| `lora_rank` | 8 | compact ≤4 |
| `mechanistic_gating` | True | `--no_mechanistic_gating` |
| `use_cmb` | True | `--no_cmb` |
| `use_mao` | True | `--no_mao` |
| `use_tteb` | True | `--no_tteb` |
| `use_prithvi` | True | `--no_prithvi` (zeros `t_fm`) |
| `mpef_mode` | `"mpef"` | `"mean"` |
| `path_mode` | `"dual"` | `"path_a"` |
| `enable_physics_encoders` | True | **must stay True** |
| `share_backbone` | False | ignored (warns) |
| `tteb_attn_chunk` | 1024 | |
| `tteb_attn_low_res_max` | 4096 | |

---

## 15. Every convolution / norm summary

| Location | Structure |
|----------|-----------|
| InputAdapter | Conv1×1 → BN → ReLU |
| EffNet | timm features_only |
| `_to_fusion` / `fm_align` | Conv1×1 → LN2d → ReLU (or Identity) |
| CMB cnn_proj | Identity or Conv1×1→GN8→ReLU |
| CMB coherence | Conv C→C/4 → GELU → Conv→1 → Sigmoid |
| CMB blend | Conv 2C→C 1×1 |
| Physics `_Down` | Conv3×3 s=2 p=1 → GN8 → ReLU |
| Physics stem | Conv3×3 p=1 → GN8 → ReLU |
| StreamProjector | Conv1×1 → GN8 → ReLU |
| Pixel cell | Conv1×1 + FS gate |
| Latent cell | 2×Conv1×1 + Conv3×3 |
| MAO | blend 2C→C; q/k/v 1×1; DWConv3 + gate MLP; out Conv3×3 |
| TTEB | anchor 3C→C; context DW on 8C; q/k/v; stability 1×1; out Conv3×3; router C→3 |
| simple_fuse / simple_skip | Conv 3C→C → LN2d → ReLU |
| post_fuse3 | Conv1×1 C→C |
| Decoder `_Up` | ×2 bilinear + Conv3×3→GN8→ReLU |
| PGDI gate | Conv 2C→C → ReLU → Conv→1 → Sigmoid |
| Heads | Conv1×1 C→n_classes, bias −2 |
| bn_proj | Conv1×1 bott→C → LN2d → ReLU |
| MPEF correction | Conv 2·n_classes → n_classes 1×1 |
| Prithvi spatial_projs | Conv 768→C 1×1 |

---

## 16. Skip / residual connection inventory

| Edge | From → To |
|------|-----------|
| CMB | EffNet\(_i\) + physics\(_\mathrm{LEGACY}[i]\) → hybrid `p_*[i]` |
| FM align | Prithvi legacy → EffNet spatial → `t_fm[i]` |
| MAO residual | `out_project(context⊙gate) + x_physics` |
| TTEB residual | `anchor + out(...)` |
| Decoder neck | `d3 ← d3 + fused3` |
| Bottleneck | `f4 ← f4 + bn_proj(a5 or b5)` (8²→16² align) |
| PGDI | `state + β·latent(skip)` at four scales |
| MPEF | FE-weighted logits + 1×1 correction |
| Pixel inlet / outlet | features ⊙ σ(ψ − FS) |

There is **no** GateFuse chain in the active forward path.

---

## 17. Recreate-from-scratch implementation order

1. Implement `positive_scale`, `PhysicsProxyMapper`, `PixelMechanisticCell`, `LatentMechanisticCell`.
2. Implement `PhysicsEncoder` + `StreamProjector`.
3. Implement `TimmEncoder` dual towers (RGB 3-ch, DEM 1-ch).
4. Implement CMB; wire `_hybrid_pyramids` with `LEGACY_LEVEL_FOR_EFFNET`.
5. Implement Prithvi+LoRA wrapper + `observed_stack_from_streams` + `fm_align`.
6. Implement MAO-GeoEGCA at levels 2 and 3; `post_fuse3`.
7. Implement TTEB for levels 0–3 (chunked / low-res attention).
8. Implement PGDI, `PhysicsDecoder`, `DualPhysicsDecoder`, MPEF.
9. Wire `GeoPhysicsLandslideNet.forward` exactly as §12.
10. Attach `DualStreamLoss` with deep supervision + MPEF regs.
11. Verify ablation flags match §14.

---

## 18. Source-of-truth reminder

If this document and the code ever disagree, **trust the `.py` files listed in §1**, especially:

- `physics/pixel_cell.py` and `decoder/mechanistic_path_fusion.py` for the generalized FS equations  
- `model.py` `forward` for call order  
- `decoder/physics_decoder.py` for skip indexing  

*Document generated from a full parse of the active PS-GPLNet tree under `from_first_steps/` (canonical `model.py`).*
