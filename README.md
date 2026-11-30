# Cost-Aware Deepfake Detection: Sequential Cascades vs. Parallel Fusion

**Undergraduate capstone project, Department of Information Management, National Taiwan University (2026)**
Advisor: Prof. Frank Yeong-Sung Lin · Project lead: Liang-Chieh (Nia) Lee

Deepfake detectors each have different strengths, and running several of them together usually improves accuracy at the cost of latency. This project asks how to combine detectors so that a system meets an error-rate requirement while spending as little computation as possible. Building on the BMMA-GPT framework for multimodal biometric authentication [1], we compare two ways of combining three frozen detectors (Xception, UCF, and SBI) on FaceForensics++, Celeb-DF-v2, and DFDC:

- a **sequential double-threshold cascade**, which stops as soon as one detector is confident and forwards only uncertain videos to the next stage, and
- **parallel weighted fusion**, which runs every detector and thresholds a weighted score, optimized with **mixed-integer linear programming (MILP)**.

**Main findings**

1. In accuracy alone, the two architectures are close. Minimizing FAR + FRR, the cascade is slightly better on 4 of 5 test sets (by 0.01–0.02); parallel fusion is slightly better on FF++ (0.048 vs. 0.050).
2. In latency, the cascade usually wins because most videos never reach the slowest detector. On Celeb-DF-v2, the best cascade reaches **FAR + FRR = 0.3354 at 1,234 ms** per video, while the MILP-optimal parallel fusion reaches 0.3519 at 2,676 ms, **a 54% reduction in latency with a lower error rate**.
3. Estimating a cascade's error by multiplying single-detector curves assumes the detectors fail independently. They do not: measured per video, 11 of 12 such configurations exceeded their predicted FAR, by up to 8.5×. All results below are counted video by video.
4. The geometric-programming (GP) approximation FRR = C / FAR is a valid upper bound per dataset, but the pooled C values used by the GP were too conservative, so GP-selected thresholds were worse than the measured optimum at the same FAR.
5. Parameters tuned on one half of the data often violate their FAR limit on the other half. We report held-out results for this reason.

---

## 1. Introduction

Generative models can now produce face-swap and lip-sync videos that are hard to distinguish from real footage. No single detector is reliable across manipulation methods and datasets, but running several detectors on every video multiplies inference cost, which matters for content moderation, digital forensics, and real-time protection.

**Research question.** How should multiple deepfake detectors be ordered, weighted, and thresholded so that the combined system satisfies a limit on detection errors while minimizing computational cost and latency?

## 2. Framework

![FAR–FRR trade-off](docs/img/FAR-FRR_tradeoff.drawio.png)

Each detector outputs a score in [0, 1], where 0 means real and 1 means fake. We use one definition throughout:

- **FAR** (false acceptance rate) = fake videos accepted as real / all fake videos
- **FRR** (false rejection rate) = real videos rejected as fake / all real videos

### 2.1 Sequential double-threshold cascade

Detectors run in a chosen order. At every stage except the last, a video with score `< L` is accepted as real, a video with score `≥ H` is rejected as fake, and anything in between is forwarded to the next detector. The last stage uses a single threshold `T`. A stage with `L = H` ends the cascade, so one- and two-stage cascades are special cases. The decision variables are the detector order and the thresholds.

### 2.2 Parallel weighted fusion

All selected detectors run on every video. The fused score is a weighted sum `q = α·s_Xception + β·s_UCF + (1−α−β)·s_SBI`, and a video is classified as fake when `q ≥ γ`. A detector with weight 0 does not need to run.

## 3. Methodology

### 3.1 Detector characterization (`detectors/`)

For each detector and dataset, we sweep the decision threshold and record FAR, FRR, the equal error rate (EER), and average inference time. These curves are the input to the GP model.

### 3.2 Cascade optimization with geometric programming (`sequential-cascade/gp/`)

Following BMMA-GPT [1], each detector's trade-off is approximated by a hyperbola `FRR = C / FAR`. To avoid underestimating FRR, we use a conservative bound `C* = max_j (FAR_j · FRR_j)` over observed operating points, so that every observed point satisfies `FRR_j ≤ C* / FAR_j`. The resulting problem

```
minimize    FRR
subject to  FAR ≤ α,   L_i ≤ H_i for every stage
```

is solved as a geometric program for each detector ordering. The resulting operating points are mapped back to thresholds and validated on the full cascade. Because the order is discrete, every permutation is solved and compared.

### 3.3 Cascade optimization by exhaustive search (`experiments/cascade-vs-parallel/src/cascade.py`)

As a reference, we enumerate all cascades on a 5% threshold grid: 21 values per threshold with `L ≤ H`, giving 231 × 231 × 21 = 1,120,581 configurations per order and **6,723,486** in total for the six orders. Counts are accumulated with histograms, so the full search on DFDC (4,704 videos) takes about 0.4 s. A unit test checks 400 random configurations against a video-by-video simulation.

### 3.4 Parallel fusion with MILP (`parallel-fusion/milp/`)

The weights `α, β` and threshold `γ` are continuous; each video has a binary prediction variable. The objective is to minimize FAR + FRR. We solve the MILP with HiGHS and added four improvements to the original formulation:

- a **MIP start** from the best grid solution, so the solver never returns a worse answer than the grid;
- **per-sample Big-M** constants instead of a global `M = 1`;
- **dominance constraints**: if video *a* scores at least as high as video *b* on every detector, then *a* cannot be classified real while *b* is classified fake (on DFDC, 6.48 million dominance pairs reduce to 88,842 constraints after transitive reduction);
- logging of **solver status, bound, and gap**, so that a feasible solution from an unfinished run is never reported as a proven optimum.

Before the MILP, the weights and threshold are searched on a grid (`experiments/cascade-vs-parallel/src/parallel.py`): first a 1% grid, then a finer search with 100 steps per parameter within ±10% (and ±20% as a check) of the best grid point. Two simple baselines, average score and relative majority vote (`parallel-fusion/baseline/`), are reported for comparison.

### 3.5 Product-of-curves search (`sequential-cascade/product-of-curves/`)

An earlier version of the project estimated cascade FAR and FRR by multiplying single-detector sweep curves. We keep this code because Section 5.3 uses it to show why per-video counting is necessary.

## 4. Experimental Setup

**Datasets.** We use per-video scores on three public benchmarks:

| Dataset | Real | Fake | Notes |
|---|---:|---:|---|
| FaceForensics++ (FF++) | 140 | 560 | Four manipulation methods; standard benchmark [2] |
| Celeb-DF-v2 | 178 | 340 | High-quality face swaps with few visible artifacts [3] |
| DFDC | 2,315 | 2,389 | Many swap methods and perturbations; closest to real-world conditions [4] |
| `balanced_pooled` | 2,633 | 2,633 | Each dataset balanced, then pooled (DFDC is 88%) |
| `balanced_equal_source` | 420 | 420 | 140 real + 140 fake from each dataset |

Sampling uses a fixed seed (0).

**Detectors.** Xception [6], UCF [5], and SBI [7], all pretrained and frozen. Average inference time per video (ms):

| | FF++ | Celeb-DF-v2 | DFDC |
|---|---:|---:|---:|
| Xception | 114.7 | 158.8 | 106.2 |
| UCF | 224.8 | 166.9 | 170.8 |
| SBI | 1,035.1 | 2,676.2 | 365.5 |

Cascade latency is the average over the stages each video actually reaches. Parallel latency assumes the detectors run concurrently (the slowest selected detector), which favors parallel fusion.

**Objectives.** O1: minimize FAR + FRR. O2: minimize FRR subject to FAR ≤ α. O3: minimize average latency subject to limits on both FAR and FRR.

## 5. Results

### 5.1 Cascade vs. parallel fusion (O1: minimize FAR + FRR)

| Test set | Cascade order | Cascade FAR / FRR | Cascade FAR + FRR | Cascade latency (ms) | Parallel weights X / U / S, γ | Parallel FAR / FRR | Parallel FAR + FRR | Parallel latency (ms), concurrent / one thread |
|---|---|---:|---:|---:|---|---:|---:|---:|
| FF++ | Xception → UCF → SBI | 0.0500 / 0.0000 | 0.0500 | **153** | 0.56 / 0.44 / 0, γ = 0.74 | 0.0339 / 0.0143 | **0.0482** | 225 / 340 |
| Celeb-DF-v2 | UCF → SBI → Xception | 0.1500 / 0.1854 | **0.3354** | **1,234** | 0.09 / 0.41 / 0.50, γ = 0.50 | 0.2059 / 0.1461 | 0.3519 | 2,676 / 3,002 |
| DFDC | UCF → SBI → Xception | 0.3478 / 0.2346 | **0.5824** | 432 | 0.15 / 0.18 / 0.67, γ = 0.312 | 0.3951 / 0.1970 | 0.5921 | **366** / 643 |
| balanced_pooled | UCF → SBI → Xception | 0.2833 / 0.2719 | **0.5553** | **476** | 0.23 / 0.20 / 0.57, γ = 0.374 | 0.3806 / 0.1842 | 0.5648 | 557 / 841 |
| balanced_equal_source | UCF → SBI → Xception | 0.2262 / 0.1095 | **0.3357** | **984** | 0.33 / 0.29 / 0.37, γ = 0.472 | 0.1905 / 0.1619 | 0.3524 | 1,359 / 1,673 |

Parallel values are the best of the refined grid and the MILP: MILP on Celeb-DF-v2 (proven optimal) and DFDC (gap 7.2%), refined grid on the other three. Parallel latency is shown for two settings: all selected detectors run at the same time (the slowest one sets the latency), or they run one after another on a single thread (latencies add up). The cascade has one latency because its stages always run in order. Source: `experiments/cascade-vs-parallel/results/objectives.csv`.

Except on FF++ (Xception → UCF → SBI), the best cascade order is UCF → SBI → Xception. Under the O1 objective, 39–66% of videos reach SBI on Celeb-DF, DFDC, and the balanced sets, but only 1.4% on FF++; when the FAR limit is relaxed or latency is the objective, the share is usually below 15%.

![FAR–FRR frontier](experiments/cascade-vs-parallel/results/figures/far_frr_frontier.png)
![Latency frontier](experiments/cascade-vs-parallel/results/figures/latency_frontier.png)

On the FAR–FRR frontier the two architectures nearly overlap. On the latency–error frontier, the cascade reaches a lower error at the same latency almost everywhere, because it avoids running the slowest detector on most videos.

**Comparison with simple baselines** (from `experiments/cascade-vs-parallel/results/method_table.md`):

| Dataset | MILP fusion | Average score | Relative majority | Cascade |
|---|---:|---:|---:|---:|
| FF++ | **0.0482** | 0.0929 | 0.0982 | 0.0500 |
| Celeb-DF-v2 | 0.3519 | 0.4028 | 0.4314 | **0.3354** |
| DFDC | 0.5921 | 0.6447 | 0.6435 | **0.5824** |

Parameters optimized on FF++ transfer poorly: applied to Celeb-DF-v2 and DFDC, the FF++ MILP solution yields FAR + FRR of 0.6575 and 0.7241.

### 5.2 MILP improvements

Each step of the parallel search improves on the previous one (FAR + FRR):

| Dataset | 5% grid (earlier) | 1% grid | 1% grid + ±10% refinement | MILP |
|---|---:|---:|---:|---:|
| FF++ | 0.0536 | 0.0482 | 0.0482 | **0.0482** (proven optimal) |
| Celeb-DF-v2 | 0.3659 | 0.3549 | 0.3549 | **0.3519** (proven optimal) |
| DFDC | 0.5974 | 0.5940 | 0.5925 | **0.5921** (gap 7.2%) |

| Dataset | Original MILP | Improved MILP | Lower bound | Gap | Status |
|---|---:|---:|---:|---:|---|
| FF++ | 0.0482 | **0.0482** | 0.0482 | 0% | Proven optimal (1.7 s) |
| Celeb-DF-v2 | 0.3519 | **0.3519** | 0.3519 | 0.009% | Proven optimal (~1.5 min) |
| DFDC | 0.5980 | **0.5921** | 0.550 | 7.2% | Not proven (1 h, 4 threads) |

Ablation on DFDC (20 min each, single thread):

| Configuration | Solution | Lower bound | Gap |
|---|---:|---:|---:|
| Original (no start, M = 1, no dominance) | 0.5972 | 0.450 | 24.6% |
| + MIP start | 0.5921 | 0.454 | 23.3% |
| + MIP start + per-sample Big-M | 0.5921 | 0.438 | 26.1% |
| + MIP start + per-sample Big-M + dominance | 0.5921 | **0.538** | **9.1%** |

The MIP start removes the risk of losing to the grid; dominance constraints are the only change that substantially tightens the lower bound. The optimal DFDC value therefore lies between 0.550 and 0.5921.

### 5.3 Why per-video counting matters

| Dataset | Method | Claimed FAR | Measured FAR | Measured FRR | Best measured FRR at the same FAR |
|---|---|---:|---:|---:|---:|
| DFDC | Product of curves, FAR ≤ 0.01 | 0.0097 | **0.0825** | 0.637 | 0.631 |
| DFDC | Product of curves, FAR ≤ 0.05 | 0.0485 | **0.132** | 0.532 | 0.522 |
| Celeb-DF-v2 | Product of curves, FAR ≤ 0.05 | 0.049 | **0.100** | 0.298 | 0.247 |
| FF++ | GP (forensic, α = 0.3) | 0.190 | 0.016 | 0.164 | **0.057** |
| Celeb-DF-v2 | GP (forensic, α = 0.3) | 0.190 | 0.256 | 0.264 | **0.112** |
| DFDC | GP (forensic, α = 0.3) | 0.190 | 0.270 | 0.356 | **0.322** |

Fake videos that fool one detector tend to fool the others, so treating detectors as independent underestimates system FAR. The GP solution was feasible but conservative because its C values were taken as the pointwise maximum over three datasets.

Conservative bound C = max(FAR × FRR) per detector and dataset:

| | FF++ | Celeb-DF-v2 | DFDC |
|---|---:|---:|---:|
| Xception | 0.0041 | 0.0783 | 0.1253 |
| UCF | 0.0032 | 0.0873 | 0.1093 |
| SBI | 0.0403 | 0.0709 | 0.1134 |

Because the first stage's FAR is at least C, the GP has no solution whenever C > α. For example, at α = 0.05 the GP is infeasible on Celeb-DF-v2 and DFDC, even though the measured curves contain operating points with FAR ≤ 0.05 (at FRR between 0.45 and 0.85).

### 5.4 Held-out evaluation (50/50 stratified split)

| Test set | Cascade test FAR + FRR | Parallel test FAR + FRR |
|---|---:|---:|
| FF++ | 0.196 | **0.171** |
| Celeb-DF-v2 | **0.360** | 0.376 |
| DFDC | **0.588** | 0.608 |
| balanced_pooled | **0.564** | 0.575 |
| balanced_equal_source | **0.376** | 0.395 |

With only 140 real videos, FF++ results are unstable on held-out data. Under O2 with FAR ≤ 0.05 on the tuning half, the test FAR rises to 0.065–0.077 on Celeb-DF-v2, DFDC, and the equal-source set.

### 5.5 Search-space growth with the number of detectors *m*

| m | Cascade configurations (5% grid) | Parallel configurations (1% grid) | Ratio |
|---:|---:|---:|---:|
| 2 | 9,702 | 10,201 | 0.95 |
| 3 | 6,723,486 | 520,251 | 13 |
| 4 | 6.2 × 10⁹ | 1.8 × 10⁷ | 348 |
| 5 | 7.2 × 10¹² | 4.6 × 10⁸ | 15,451 |

The cascade space grows as m! · (G(G+1)/2)^(m−1) · G because of detector permutations and two thresholds per stage. With three detectors, both spaces can be enumerated in under a second; beyond four detectors, the cascade needs a solver or heuristic search.

## 6. Conclusion

A sequential cascade with double thresholds matches parallel fusion in accuracy and is usually faster, because confident videos exit early and only uncertain ones reach the expensive detector. Two methodological lessons matter as much as the headline result: system error must be counted video by video, because detector errors are correlated, and optimized thresholds must be validated on held-out data, because score distributions differ across datasets.

**Limitations and future work.**
- Xception, UCF, and SBI are commonly trained on FF++, so FF++ results may be in-domain; we have not verified the training data of the released weights.
- Latency uses per-dataset average inference times, not per-video measurements. SBI's 2,676 ms on Celeb-DF-v2 is much slower than on other datasets and should be checked for cold-start effects.
- Next steps: dataset-specific or pooled C values for the GP instead of a pointwise maximum, cross-validation instead of a single split, and additional public datasets such as DeeperForensics-1.0, WildDeepfake, and FakeAVCeleb.

## 7. Repository Structure

```
detectors/                     Single-detector characterization
├── threshold-sweep/           Per-video scores (input-csvs/), FAR/FRR sweeps, EER, score densities
├── far-frr-relation/          Curve fitting of the FAR–FRR relation and FAR×FRR products
└── latency/                   Average inference time per detector and dataset
sequential-cascade/            Cascade with double thresholds
├── gp/                        BMMA-GPT geometric-programming lookup table and C-value analysis
└── product-of-curves/         Earlier curve-product search (kept for the comparison in §5.3)
parallel-fusion/               Weighted parallel fusion
├── *_fusion.csv               Merged per-video scores of the three detectors
├── milp/                      HiGHS MILP solver, results, and tests
├── exhaustive/                Grid search over weights and threshold
└── baseline/                  Average-score and relative-majority baselines
experiments/cascade-vs-parallel/
├── src/                       Test-set construction, cascade/parallel search, GP check, plots
├── results/                   Objective tables, frontiers, held-out results, figures
└── tests/                     Per-video verification of the cascade counter
docs/                          Original project notes (Traditional Chinese) and figures
```

Several sub-folders contain the team's original notes in Traditional Chinese.

## 8. Reproducing the Results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Cascade vs. parallel study (about 2–3 minutes)
cd experiments/cascade-vs-parallel/src
python build_test_set.py && python run_study.py && python gp_check.py
python complexity.py && python make_table.py && python plot.py
cd ../../..

# Parallel-fusion MILP (20-minute limit per dataset by default)
python parallel-fusion/milp/run_milp.py

# GP lookup table
cd sequential-cascade/gp && python build_lookup_table.py && cd ../..

# Tests
python -m pytest experiments/cascade-vs-parallel/tests parallel-fusion/milp/tests parallel-fusion/exhaustive/tests sequential-cascade/product-of-curves
```

All per-video scores are included, so no GPU is needed to reproduce the optimization results.

## 9. Team and Acknowledgements

This repository consolidates the team's work from [yucheng105/far-frr-graph](https://github.com/yucheng105/far-frr-graph) and [nia1003/far-frr-graph-UCF](https://github.com/nia1003/far-frr-graph-UCF); see those repositories for the full commit history. Six students contributed under the supervision of Prof. Frank Yeong-Sung Lin; on GitHub, the work was committed by @yucheng105, @IchbinJasmine, @panisleepy, and @nia1003. Liang-Chieh (Nia) Lee led the team.

We thank the creators of FaceForensics++, Celeb-DF, and DFDC for making their data publicly available.

## References

[1] Y.-S. Lin et al., "Advancing Biometric Authentication With Dual-Threshold Multi-Modal Systems and Geometric Programming for Enhanced Digital Security," *IEEE Transactions on Dependable and Secure Computing*, 2026. doi:10.1109/TDSC.2025.3620382.
[2] A. Rössler et al., "FaceForensics++: Learning to Detect Manipulated Facial Images," in *ICCV*, 2019.
[3] Y. Li et al., "Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics," in *CVPR*, 2020.
[4] B. Dolhansky et al., "The DeepFake Detection Challenge (DFDC) Dataset," *arXiv:2006.07397*, 2020.
[5] Z. Yan et al., "UCF: Uncovering Common Features for Generalizable Deepfake Detection," in *ICCV*, 2023.
[6] F. Chollet, "Xception: Deep Learning with Depthwise Separable Convolutions," in *CVPR*, 2017.
[7] K. Shiohara and T. Yamasaki, "Detecting Deepfakes with Self-Blended Images," in *CVPR*, 2022.
