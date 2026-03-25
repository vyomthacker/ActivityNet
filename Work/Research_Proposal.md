# EgoTemporalFormer: Hierarchical Multi-Scale Transformer for Egocentric Natural Language Query Localization

## Research Proposal — Ego4D NLQ Benchmark

---

## 1. Introduction and Motivation

Episodic memory — the ability to recall specific past experiences anchored in time and space — is fundamental to human cognition. The **Natural Language Query (NLQ)** task in the **Ego4D Episodic Memory Benchmark** operationalizes this capability for AI systems: given a long, untrimmed egocentric video $V$ and a natural language query $Q$, the system must localize a temporally contiguous response track $r = [t_s, t_e] \subset V$ from which the answer to $Q$ can be deduced.

This task is uniquely challenging because:
- Videos are **long** (~8 minutes at 30 fps ≈ 14,400 frames), far exceeding clips in typical moment retrieval benchmarks (ActivityNet Captions: ~2 min, TACoS: ~5 min, Charades-STA: ~30 sec).
- Videos are **egocentric**, exhibiting rapid viewpoint changes, frequent self-occlusions, hand-object interactions, and a predominantly first-person camera motion profile that is absent in third-person datasets.
- Queries are **episodic** and diverse (e.g., *"Where did I put the screwdriver?"*, *"What did the man hand me?"*), requiring both visual grounding and temporal reasoning over a long history.

Two influential approaches form the current state of the art for temporal sentence grounding, the foundational task underlying NLQ:

### 1.1 2D-TAN (Zhang et al., 2020)

**Key Contributions:**
- Introduces a **2D Temporal Adjacent Network** that enumerates all candidate moments as cells in a 2D temporal map $\mathbf{M} \in \mathbb{R}^{N \times N}$, where $\mathbf{M}[i,j]$ represents the candidate moment spanning clips $i$ to $j$.
- Applies **temporal adjacent convolutions** over the 2D map to model structural relationships between neighboring candidate moments, enabling contextual scoring.
- Achieves strong results on ActivityNet Captions (R@1, IoU=0.5: 44.51%) and TACoS (R@1, IoU=0.5: 37.29%).

**Limitations Identified:**
1. **Quadratic complexity**: The 2D map requires $O(N^2)$ memory and computation, where $N$ is the number of video clips. For Ego4D's long videos ($N$ can exceed 500 clips at typical feature extraction rates), this becomes prohibitively expensive. Sparse sampling mitigates but sacrifices fine-grained temporal resolution.
2. **Static candidate representation**: Each candidate moment's feature is a simple max-pooled aggregation over constituent clip features, without query-aware filtering. Irrelevant visual content within a moment dilutes the representation.
3. **No egocentric priors**: The architecture treats all video frames identically, ignoring egocentric signals (hand presence, object manipulation, ego-motion patterns) that are strong indicators of event boundaries and activity types.
4. **Limited cross-modal interaction**: Query-video fusion occurs late (after moment feature extraction), preventing the query from guiding which visual features to attend to during moment construction.

### 1.2 VSLNet (Zhang et al., 2020)

**Key Contributions:**
- Reformulates temporal grounding as a **span-based QA problem**, predicting start and end probabilities over clip positions — analogous to extractive QA in NLP.
- Introduces **Query-Guided Highlighting (QGH)**: a lightweight gating mechanism that modulates clip features based on query relevance before span prediction, suppressing irrelevant clips.
- Uses **Context-Query Attention (CQA)** to learn fine-grained cross-modal alignments between video clips and query words.
- Achieves competitive performance on Charades-STA, ActivityNet Captions, and TACoS.

**Limitations Identified:**
1. **Single-scale temporal reasoning**: The model operates on a fixed temporal resolution. Queries may reference events at vastly different scales — a brief glance at an object vs. a multi-minute cooking procedure — yet VSLNet applies uniform-resolution span prediction.
2. **Limited long-range dependencies**: The underlying LSTM/attention layer for context modeling has difficulty capturing dependencies across hundreds of clips in long egocentric videos, leading to imprecise boundary predictions for distant events.
3. **Independence of start/end predictions**: While the conditional decoder helps, the model does not explicitly reason about moment *duration* or the structural coherence of the predicted span.
4. **No egocentric-specific encoding**: Like 2D-TAN, VSLNet does not incorporate ego-centric visual priors that could guide localization in first-person video.

---

## 2. Research Gap Analysis

| Dimension | 2D-TAN | VSLNet | Gap for Ego4D NLQ |
|---|---|---|---|
| **Scalability to long videos** | $O(N^2)$ 2D map; impractical for $N > 200$ | Linear but weak long-range modeling | Both degrade on Ego4D's ~8-min untrimmed videos |
| **Multi-scale temporal reasoning** | Fixed temporal granularity via pooling | Single-scale span prediction | Cannot handle queries spanning diverse temporal scales |
| **Cross-modal interaction depth** | Late fusion only | CQA + QGH (moderate) | Insufficient for complex episodic queries requiring iterative reasoning |
| **Egocentric-specific modeling** | None | None | Ignores hand-object interaction, ego-motion, and viewpoint-specific cues |
| **Moment coherence** | Structural via 2D adjacency | Conditional start/end | Neither explicitly models temporal coherence of predicted segments |
| **Computational efficiency** | Quadratic | Linear but LSTM-bottlenecked | Need efficient architecture for deployment on long video features |

### Precise Research Gap Statement

> **Existing temporal sentence grounding methods (2D-TAN, VSLNet) suffer from three compounding limitations when applied to egocentric NLQ: (1) inability to efficiently process long video sequences without quadratic cost or loss of long-range temporal context, (2) absence of multi-scale temporal reasoning required to localize events of varying duration within long episodic videos, and (3) lack of egocentric-aware cross-modal fusion that leverages first-person visual priors. No existing method jointly addresses all three challenges.**

---

## 3. Proposed Method: EgoTemporalFormer

We propose **EgoTemporalFormer**, a hierarchical multi-scale Transformer architecture for egocentric NLQ that addresses each identified gap through three novel components.

### 3.1 Architecture Overview

```
Input Video V (clip features)  +  Query Q (word tokens)
       │                                │
       ▼                                ▼
┌─────────────────┐           ┌──────────────────┐
│ Ego-Aware Visual│           │  Query Encoder   │
│ Feature Encoder │           │  (Frozen LLM or  │
│ (SlowFast +     │           │   GloVe + BiLSTM)│
│  Hand/Object +  │           └────────┬─────────┘
│  Ego-Motion)    │                    │
└────────┬────────┘                    │
         │                             │
         ▼                             ▼
┌──────────────────────────────────────────────┐
│     Multi-Scale Temporal Feature Pyramid      │
│  Scale 1: N clips    (fine-grained)           │
│  Scale 2: N/2 clips  (medium)                 │
│  Scale 3: N/4 clips  (coarse)                 │
│  Scale 4: N/8 clips  (global context)         │
└────────────────────┬─────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────┐
│   Iterative Cross-Modal Fusion Transformer    │
│   (Deformable Attention across scales)        │
│     × L layers                                │
└────────────────────┬─────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────┐
│   Scale-Aware Span Predictor                  │
│   Predict (t_start, t_end) per scale          │
│   + Cross-Scale Consistency Loss              │
└──────────────────────────────────────────────┘
                     │
                     ▼
              Final Prediction r = [t_s, t_e]
```

### 3.2 Component 1: Ego-Aware Visual Feature Encoder

**Motivation**: Egocentric videos contain rich signals beyond RGB appearance — hand positions, object interaction states, camera wearer's head/body motion — that are highly indicative of episodic events.

**Design**:
- **Base features**: Extract clip-level features using a pre-trained SlowFast or EgoVLP backbone (frozen or lightly fine-tuned).
- **Hand-object interaction features**: Use an off-the-shelf hand-object detector (e.g., from Ego4D's hand-object interaction annotations) to extract per-clip hand state vectors (hand detected, contact state, object category).
- **Ego-motion features**: Compute optical-flow-derived ego-motion magnitude per clip as a scalar signal (high ego-motion correlates with transitions/searching behavior).
- **Concatenation + projection**: Fuse all modalities via concatenation followed by a linear projection layer:

$$\mathbf{v}_i = \text{Linear}([\mathbf{f}_i^{\text{rgb}}; \mathbf{f}_i^{\text{hand}}; \mathbf{f}_i^{\text{motion}}])$$

where $\mathbf{v}_i \in \mathbb{R}^{d}$ is the enriched clip feature for clip $i$.

### 3.3 Component 2: Multi-Scale Temporal Feature Pyramid with Efficient Attention

**Motivation**: 2D-TAN's 2D map is $O(N^2)$; VSLNet's single-scale processing misses temporal granularity. We need multi-scale representation with sub-quadratic cost.

**Design**:

**Step A — Build Temporal Feature Pyramid:**

Given $N$ clip features $\{\mathbf{v}_1, \ldots, \mathbf{v}_N\}$, construct a $K$-level pyramid:
- **Level 1** (finest): Original $N$ clip features
- **Level $k$** ($k = 2, \ldots, K$): Apply 1D temporal convolution with stride 2 to Level $k-1$, yielding $N/2^{k-1}$ features

Each level captures temporal events at different granularities. Fine levels resolve brief events ("What color was the cup I picked up?"), while coarse levels capture extended activities ("Where did I put the groceries?").

**Step B — Intra-Scale Efficient Self-Attention:**

At each pyramid level, apply **sliding-window self-attention** (window size $w$) augmented with a small number of **global tokens** (cls-like tokens per level):

$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}} \cdot \mathbf{M}_{\text{local+global}}\right)\mathbf{V}$$

This yields $O(N \cdot w)$ complexity per level — linear in $N$ — while preserving long-range context via global tokens. Inspired by Longformer's efficient attention pattern.

**Step C — Cross-Scale Feature Propagation:**

Use **deformable cross-attention** to enable each level to attend to informative positions in adjacent levels:
- Level $k$ can attend to a sparse set of reference points in Level $k-1$ (finer) and Level $k+1$ (coarser)
- Reference points are predicted via a lightweight linear layer, enabling content-adaptive sampling

This allows fine-grained evidence from lower levels to inform coarse-level context, and vice versa.

### 3.4 Component 3: Iterative Cross-Modal Fusion Transformer

**Motivation**: Both 2D-TAN (late fusion) and VSLNet (single-pass CQA) perform limited cross-modal interaction. Egocentric NLQ requires iterative reasoning — e.g., resolving "the red tool I used after cutting the wood" requires first grounding "cutting the wood" and then searching forward.

**Design**:

Stack $L$ Transformer layers, each containing:

1. **Multi-Scale Visual Self-Attention**: Intra-scale and cross-scale attention as described above.
2. **Text Self-Attention**: Standard multi-head self-attention over query tokens.
3. **Cross-Modal Attention (Video → Text)**: Each visual token attends to all query tokens to accumulate linguistic guidance.
4. **Cross-Modal Attention (Text → Video)**: Each query token attends to all visual tokens (across all scales) to ground linguistic concepts in visual evidence.

After $L$ layers of iterative refinement, the visual representations at each scale are query-conditioned and temporally contextualized.

$$\mathbf{h}_i^{(l+1)} = \text{FFN}(\text{CrossAttn}(\text{SelfAttn}(\mathbf{h}_i^{(l)}), \mathbf{q}^{(l)}))$$

### 3.5 Component 4: Scale-Aware Span Predictor with Consistency Regularization

**Motivation**: VSLNet predicts a single span at one scale. Our pyramid naturally supports predicting spans at multiple resolutions. We enforce cross-scale consistency to improve robustness.

**Design**:

- At each pyramid level $k$, apply two linear heads to predict start and end probabilities:

$$P_k^{\text{start}}(i) = \text{softmax}(\mathbf{W}_s^k \mathbf{h}_i^k), \quad P_k^{\text{end}}(j) = \text{softmax}(\mathbf{W}_e^k \mathbf{h}_j^k)$$

- The final prediction is a **weighted combination** across scales:

$$P^{\text{start}}(t) = \sum_{k=1}^{K} \alpha_k \cdot P_k^{\text{start}}(\text{map}_k(t))$$

where $\alpha_k$ are learned scale-importance weights and $\text{map}_k(\cdot)$ maps absolute timestamps to scale-$k$ indices.

- **Cross-Scale Consistency Loss**: Enforce that predictions from different scales agree on the same temporal window:

$$\mathcal{L}_{\text{consist}} = \sum_{k=1}^{K-1} D_{\text{KL}}(P_k^{\text{start}} \| P_{k+1}^{\text{start}}\!\uparrow) + D_{\text{KL}}(P_k^{\text{end}} \| P_{k+1}^{\text{end}}\!\uparrow)$$

where $\uparrow$ denotes upsampling to match resolutions.

### 3.6 Training Objective

$$\mathcal{L} = \mathcal{L}_{\text{span}} + \lambda_1 \mathcal{L}_{\text{consist}} + \lambda_2 \mathcal{L}_{\text{highlight}}$$

- $\mathcal{L}_{\text{span}}$: Cross-entropy loss for start/end position classification at each scale.
- $\mathcal{L}_{\text{consist}}$: Cross-scale consistency regularization (Sec. 3.5).
- $\mathcal{L}_{\text{highlight}}$: Binary cross-entropy auxiliary loss on per-clip query-relevance scores (extending VSLNet's QGH idea with multi-scale supervision).

---

## 4. Research Objectives

### Objective 1: Design and implement an efficient multi-scale temporal Transformer for long egocentric video grounding

**Measurable outcome**: Reduce computational complexity from $O(N^2)$ (2D-TAN) to $O(N \cdot w \cdot K)$ (linear in video length) while maintaining or improving temporal grounding accuracy. Measure FLOPs and wall-clock inference time on Ego4D NLQ validation set for videos of varying length ($N = 100, 200, 500$).

### Objective 2: Incorporate egocentric-specific visual priors into the video representation

**Measurable outcome**: Ablation study comparing:
1. RGB-only features (baseline)
2. RGB + hand-object features
3. RGB + ego-motion features
4. Full ego-aware features (RGB + hand-object + ego-motion)

Report improvement in R@1 (IoU=0.3) and R@1 (IoU=0.5) on Ego4D NLQ validation and test sets for each variant.

### Objective 3: Develop an iterative cross-modal fusion mechanism with multi-scale span prediction

**Measurable outcome**: Compare single-scale (VSLNet-style), multi-scale without cross-scale consistency, and full EgoTemporalFormer with consistency loss. Report:
- R@1, R@5 at IoU thresholds {0.3, 0.5}
- Mean IoU
- Per-query-type breakdown (what/where/when queries)

### Objective 4: Achieve state-of-the-art performance on the Ego4D NLQ benchmark

**Measurable outcome**: Surpass the current best-published results on the Ego4D NLQ challenge leaderboard (v1/v2) across standard metrics. Target ≥ 2-point improvement in R@1 (IoU=0.3) and ≥ 1.5-point improvement in R@1 (IoU=0.5) over the best existing method.

### Objective 5: Conduct comprehensive ablation and qualitative analysis

**Measurable outcome**: Deliver:
- Full ablation table isolating each proposed component's contribution
- Qualitative visualization of multi-scale attention maps showing how different pyramid levels attend to different temporal regions
- Error analysis categorizing failure modes (query ambiguity, visual similarity, temporal boundary precision)
- Inference speed comparison (FPS, memory usage) against 2D-TAN and VSLNet baselines

---

## 5. Methodology

### 5.1 Dataset

**Ego4D NLQ v2** (or latest available split):
- ~10,000+ annotated queries over ~1,000+ egocentric video clips
- Each video is ~8 minutes (untrimmed)
- Ground-truth: temporal window $[t_s, t_e]$ per query
- Official train/val/test splits

### 5.2 Visual Feature Extraction

| Feature | Extractor | Dimension | Rate |
|---------|-----------|-----------|------|
| RGB appearance | EgoVLP (ViT-B/16) or SlowFast-R50 (pre-trained on Ego4D) | 768 or 2304 | 1 feature per 2-second clip |
| Hand-object state | Hand-Object Detector (Ego4D pre-trained) | 32 (hand state + object embedding) | Per-clip |
| Ego-motion | RAFT optical flow → magnitude statistics | 4 (mean, max, std, entropy) | Per-clip |

### 5.3 Text Feature Extraction

- GloVe 300d + BiLSTM (for fair comparison with 2D-TAN/VSLNet baselines)
- **Additionally**: CLIP text encoder or DeBERTa (for stronger variant)

### 5.4 Implementation Details

- **Pyramid levels**: $K = 4$ (scales: $N, N/2, N/4, N/8$)
- **Sliding window size**: $w = 32$ clips
- **Transformer layers**: $L = 4$
- **Hidden dimension**: $d = 256$
- **Optimizer**: AdamW, learning rate $3 \times 10^{-4}$, cosine schedule with warmup
- **Batch size**: 32 (query-video pairs)
- **Training**: ~50 epochs on Ego4D NLQ train split
- **Hardware**: 4× NVIDIA A100 GPUs (or equivalent)

### 5.5 Baselines for Comparison

| Method | Type | Reference |
|--------|------|-----------|
| 2D-TAN | Proposal-based (2D map) | Zhang et al., AAAI 2020 |
| VSLNet | Span-based QA | Zhang et al., ACL 2020 |
| Moment-DETR | DETR-style detection | Lei et al., NeurIPS 2021 |
| EgoVLP (NLQ fine-tuned) | Video-Language Pre-training | Lin et al., NeurIPS 2022 |
| InternVideo-Ego4D | Large-scale pre-training | Chen et al., CVPR 2023 |
| ReLER@ZJU (NLQ winners) | Ensemble/competition | Ego4D challenge entries |

### 5.6 Evaluation Metrics

Standard Ego4D NLQ metrics:
- **R@1, IoU=0.3**: Recall at rank 1 with IoU threshold 0.3
- **R@1, IoU=0.5**: Recall at rank 1 with IoU threshold 0.5
- **R@5, IoU=0.3**: Recall at rank 5 with IoU threshold 0.3
- **R@5, IoU=0.5**: Recall at rank 5 with IoU threshold 0.5
- **Mean R@1**: Average of R@1 at IoU=0.3 and IoU=0.5

---

## 6. Expected Contributions and Impact

### 6.1 Tangible Deliverables

1. **EgoTemporalFormer model**: Open-source PyTorch implementation of the full architecture, training scripts, and pre-trained checkpoints.
2. **Ego-aware feature extraction pipeline**: Code for extracting and fusing RGB, hand-object, and ego-motion features from Ego4D videos.
3. **Comprehensive evaluation results**: Benchmark numbers on Ego4D NLQ (val + test), comparison tables against all baselines, and ablation studies.
4. **Qualitative analysis toolkit**: Visualization scripts for multi-scale attention maps and temporal prediction analysis.

### 6.2 Scientific Contributions

| Contribution | Addresses |
|---|---|
| Multi-scale temporal feature pyramid with efficient attention for video grounding | Scalability gap (Sec. 2) |
| Ego-aware multimodal feature encoding | Egocentric modeling gap (Sec. 2) |
| Iterative cross-modal Transformer with deformable cross-scale attention | Cross-modal interaction depth gap (Sec. 2) |
| Scale-aware span prediction with cross-scale consistency loss | Multi-scale reasoning + moment coherence gap (Sec. 2) |

### 6.3 Expected Performance Improvement

Based on the analysis of limitations and the targeted design:
- **R@1, IoU=0.3**: Expected ≥ 2-3 point improvement over best published baseline (current SOTA ~10-13% on Ego4D NLQ v2)
- **R@1, IoU=0.5**: Expected ≥ 1.5-2 point improvement
- **Inference speed**: Expected 3-5× faster than 2D-TAN on long videos due to linear vs. quadratic scaling
- **Qualitative**: Improved localization for multi-scale queries and ego-specific events (hand-object interactions, navigation-related queries)

---

## 7. Novelty Summary

| Aspect | What exists (SOTA) | What we propose (Novel) |
|--------|-------|---------|
| Temporal representation | 2D map (2D-TAN) or single-scale sequence (VSLNet) | Multi-scale temporal feature pyramid |
| Attention complexity | $O(N^2)$ or flat self-attention | Sliding-window + global + deformable cross-scale: $O(Nw)$ |
| Cross-modal fusion | Late fusion (2D-TAN) or single-pass CQA (VSLNet) | $L$-layer iterative cross-modal Transformer |
| Visual features | Generic RGB features | Ego-aware features (RGB + hand-object + ego-motion) |
| Span prediction | Single scale, independent start/end | Multi-scale span prediction with cross-scale consistency loss |
| Designed for | Short, third-person videos | Long, egocentric episodic videos (Ego4D) |

---

## 8. Risk Mitigation

| Risk | Mitigation |
|------|------------|
| Hand-object detector unavailable/noisy | Ego4D provides hand-object annotations; if detector is noisy, ego-motion alone provides improvement (ablation Obj. 2) |
| Multi-scale pyramid adds too many parameters | Share weights across scales; use lightweight 1D conv for downsampling |
| Cross-scale consistency loss destabilizes training | Warm up $\lambda_1$ from 0 over first 10 epochs; if needed, fall back to single-scale prediction |
| GPU memory for long videos | Gradient checkpointing; sliding-window attention caps memory at $O(Nw)$; mixed-precision training |

---

## 9. Timeline (Suggested)

| Phase | Tasks |
|-------|-------|
| Phase 1 | Feature extraction pipeline (EgoVLP/SlowFast + hand/motion features); Dataset preparation |
| Phase 2 | Implement multi-scale temporal pyramid + efficient attention; Baseline reproduction (2D-TAN, VSLNet on Ego4D) |
| Phase 3 | Implement iterative cross-modal Transformer + scale-aware span predictor |
| Phase 4 | Training, hyperparameter tuning, ablation studies |
| Phase 5 | Comprehensive evaluation, qualitative analysis, paper writing |

---

## 10. References

1. Zhang, S., Peng, H., Fu, J., & Luo, J. (2020). Learning 2D Temporal Adjacent Networks for Moment Localization with Natural Language. *AAAI 2020*. [arXiv: 1912.03590]
2. Zhang, H., Sun, A., Jing, W., & Zhou, J. T. (2020). Span-based Localizing Network for Natural Language Video Grounding. *ACL 2020*. [arXiv: 2004.13931]
3. Grauman, K., et al. (2022). Ego4D: Around the World in 3,000 Hours of Egocentric Video. *CVPR 2022*. [arXiv: 2110.07058]
4. Lei, J., et al. (2021). Detecting Moments and Highlights in Videos via Natural Language Queries. *NeurIPS 2021*.
5. Lin, K., et al. (2022). EgoVLP: Egocentric Video-Language Pretraining. *NeurIPS 2022*.
6. Zhu, X., et al. (2021). Deformable DETR: Deformable Transformers for End-to-End Object Detection. *ICLR 2021*.
7. Beltagy, I., Peters, M. E., & Cohan, A. (2020). Longformer: The Long-Document Transformer. *arXiv: 2004.05150*.
