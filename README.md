# E000048 — Do the CIFAR-10 verdicts on ternary CNNs survive 100 epochs of training instead of 30? Training length by weight precision

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000048 |
| Techniques | training length (30 against 100 epochs), absmean ternary weights (BitNet b1.58), independent tuning draws per cell, same-length tuning proxy, equivalence test (TOST) with Holm |
| References | [1], [2], [3], [4], [5] |
| Pros / cons | + Same-length tuning for every cell (8 independent trials of 2 tuning seeds at 30 and at 100 epochs) with matched schedules, so the penalty at each length is measured against a dense network tuned equally; 8 final seeds per cell with spreads of 0.14 to 0.21 pp; Answers a question that every CIFAR-10 verdict of this repository depends on: the ternary penalty is not stable with the training length, 0.87 pp at 30 epochs and 1.48 pp at 100, because the dense network gains 1.78 pp from the extra epochs and the ternary one 1.17 pp; Pre-registered equivalence tests with Holm: the failure of C1 and the success of C2 are read with intervals, not only verdicts, and the exploratory marker and the reduced protocol were written down before the first run / − Exploratory by design: 8 seeds and 8 trials of 2 tuning seeds per cell instead of 10 and 12 of 3, so the tuned optimum is noisy and the intervals wider than planned; several selected weight decays sit at an edge of the search range (dense at 100 epochs 0.098, upper edge 0.1; the others below 1e-4, near the lower edge), so the penalty at each length depends partly on the range; One small CNN (0.36M parameters), one dataset (CIFAR-10), two lengths (30 and 100 epochs) and standard augmentation only; the Muon, Wav-KAN and WHT-head findings of E000011 and E000013 were not rerun, so nothing is said about whether those verdicts change with the length; The one-cycle schedule scales with the number of epochs, so the two lengths differ in the learning-rate path as well as in the number of steps; a 300-epoch or a different schedule could move the penalty again |
| Potential benefits | A caution for reading the 30-epoch proxy results of this repository and of other low-bit studies: on this small CNN the ternary penalty at 100 epochs (1.48 pp) was larger than at 30 epochs (0.87 pp), so a short proxy can make weight ternarization look cheaper than it is |
| Processing time | 03:39:06 |
| Conclusion | Suggestive, exploratory (8 seeds and 8 trials of 2 tuning seeds per cell instead of 10 and 12 of 3): H1 is not supported. C1 fails: at 100 epochs the ternary (absmean) CNN is 1.48 pp [1.29, 1.66] below the dense one on CIFAR-10 (89.69% against 91.16%), so equivalence within +-1 pp is not shown (TOST p = 0.9999; the whole 90% interval, -1.63 to -1.33, lies beyond the margin). C2 is shown: the change of the penalty between 30 and 100 epochs, D = -0.61 pp [-0.88, -0.33] (90% interval -0.83 to -0.38), lies inside +-1 pp (Holm p = 0.0066), i.e. the penalty grew by 0.4 to 0.9 pp but not by 1 pp or more. The 30-epoch cells give an exploratory penalty of 0.87 pp [0.65, 1.09] (88.51% against 89.38%) under this tuning protocol, larger than the 0.7 pp of E000007 and not shown equivalent within 1 pp either (TOST p = 0.11). The dense network gains 1.78 pp [1.59, 1.98] from 30 to 100 epochs and the ternary network 1.17 pp [0.96, 1.38], so the 30-epoch proxy understates the cost of ternary weights on CIFAR-10 in this setup. The expectation written before the run (penalty at 100 epochs near 0.7 pp like at 30, H1 about even odds, C1 the likeliest failure) was right about the failure and wrong about its size. No run diverged (32 final runs). Limits: several selected weight decays sit at an edge of the search range (dense at 100 epochs 0.098 against the upper edge 0.1; the others below 1e-4, near the lower edge 1e-5), so the tuned optima are partly set by the range, and the reduced protocol widens the intervals. |
| Concluded on | 2026-12-27 |
| Fields that may benefit | image classification, low-bit neural networks |
| Relevance at conclusion | 2.03 |
| Relevance at last commit | 2.03 |
| DOI (Zenodo) | [10.5281/zenodo.25693933](https://doi.org/10.5281/zenodo.25693933) (all versions); v1.0.0: [10.5281/zenodo.25693934](https://doi.org/10.5281/zenodo.25693934) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000048](https://huggingface.co/datasets/Vigomba/experimentsAI-E000048) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-27 · ERS at conclusion: 2.03 · ERS at last commit: 2.03 · Total processing time: 03:39:06 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · EXPLORATORY (reduced protocol: 8 seeds, 8 tuning draws; full protocol: 10 seeds, 12 tuning draws) · Queue of 2026-12-25 (replication check) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000048` before the first tuning run.

## 1. Intention and hypothesis

Every CIFAR-10 verdict of this repository was measured at 30 epochs, a proxy length chosen for cost. E000007 found the absmean-ternary CNN within 1 pp of the dense one at that length (0.7 pp below). Ternary networks may need longer to converge, because their latent weights must cross the quantization thresholds, so the penalty could shrink at 100 epochs; or the dense network could profit more from the extra epochs and the penalty could grow. The two searches of 2026-12-26 found a ternary-weight paper that reports the gap shrinking with model size, not with training length [1], ternary ResNets that match full precision with long schedules, where the reported gaps depend on the baseline run [2], and a scaling-law study of quantization-aware training budgets that does not cover ternary-from-scratch CNNs [3]; none measures the penalty of the same ternary CNN at two training lengths with equal tuning per length. This experiment measures it, on the CNN of E000007.

- **Data and model:** CIFAR-10 (50 000 training and 10 000 test images, per-channel normalisation, flip-and-crop augmentation), the CNN of E000007 (conv 64-64-128-128 with batch norm and max-pooling, a 2-layer head of width 256, linear classifier; about 0.36 million parameters), AdamW with one-cycle schedule (15% warm-up), batch 256, bf16 autocast. Precisions: `fp` (dense) and `absmean` (every layer except the first convolution and the classifier has ternary weights by the BitNet b1.58 absmean quantizer with a straight-through estimator, latent weights in fp32).
- **Cells:** 2 precisions × 2 training lengths (30 and 100 epochs) = 4. **Tuning (equal budget per cell, same length as the final run):** 8 independent random-search trials per cell (own random stream; lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 0.1], head-initialization multiplier log-U[0.1, 3]), each trained with the 2 tuning seeds 1000 and 1001 for the cell's own number of epochs on the fixed 45k/5k split, score = mean validation accuracy. 4 × 16 = 64 tuning runs.
- **Final runs:** 8 seeds per cell (0 to 7) on the full 50k training set, test accuracy at the last epoch; a diverged run is scored 10.0 (chance) and counted; 32 runs. Train accuracy on 5 000 training images is recorded.
- **EXPLORATORY (reduced protocol):** the full protocol would use 10 seeds and 12 trials of 3 tuning seeds per cell, about 7 GPU hours because the 100-epoch cells cost about 3.3 times a 30-epoch cell; this version uses 8 seeds and 8 trials of 2 tuning seeds per cell (at least the floor of the exploratory policy of 2026-12-24 in `docs/rigor-checklist.md`). The tuning run has the same length as the final run, tuning is independent per cell, thresholds are not relaxed. The result is suggestive, not confirmed, whatever the verdict.
- **Confirmatory (Holm over 2), each by two one-sided Welch-Satterthwaite tests (TOST) against a margin of ±1.0 pp:** Delta_L = mean test accuracy of the ternary network minus that of the dense network at length L. **C1:** Delta_100 inside ±1.0 pp. **C2:** D = Delta_100 − Delta_30 inside ±1.0 pp (the penalty does not change by 1 pp or more with the training length; weighted sum of four independent group means). The p-value of a TOST is the larger of its two one-sided p-values. **H1** = C1 and C2 both shown (Holm-adjusted p < 0.05).
- **Exploratory (uncorrected):** Delta_30 under this tuning protocol (does the equivalence of E000007 replicate at 30 epochs?), the gain of each precision from 30 to 100 epochs, train accuracy, divergences, seconds per run, selected learning rates.
- **Expectation written before the run:** the dense network should gain about 1 to 1.5 pp from 100 epochs and the ternary one about the same, so I expect Delta_100 near −0.7 pp, like Delta_30 (E000007: −0.7 pp), and D near 0. With 8 seeds the 90% interval of Delta has a half-width of about 0.3 pp, so C1 is shown only if the penalty at 100 epochs is below about 0.7 pp; I put the chance of H1 at about one in two, with the likeliest failure being C1 (a penalty at 100 epochs near or above 0.8 pp), and the experiment can tell that from a change with the training length by the interval of D.
- **Disclosure:** the analysis was tested on synthetic data; after the pre-registration commit and before any tuning or final run I ran a 2-epoch test of each of the 4 cells with one fixed untuned configuration (accuracies in `logs/runs.jsonl`, not used for any decision); I know the E000007 results at 30 epochs (dense 89.64%, absmean 88.96%) and the E000086 results for the `std` level (dense 89.25%, absmean 88.66%, tuned at 15 epochs and run for 30).
- **Literature (two real searches, 2026-12-26):** ternary-versus-full-precision accuracy gap and training length on CIFAR-10 [1, 2]; quantization-aware training needs more epochs or a different budget split [3]; none gives a controlled comparison of the same ternary CNN at two training lengths with equal tuning per length.

## 2. Methodology

### 2.1 Data
CIFAR-10, downloaded by torchvision on first use (about 170 MB); the tuning split is the fixed 45k/5k split of E000007 (permutation seed 12345).

### 2.2 Models and schedule
As described above (`src/model.py`, `src/data.py`, `src/main.py`): AdamW, one-cycle schedule, batch 256, bf16 autocast, the number of epochs of the cell for both tuning and final runs.

### 2.3 Reproduce
```bash
cd experiments/E000048-training-length-ternary-cnn
uv sync --frozen && bash scripts/reproduce.sh
```
CIFAR-10 (about 170 MB) is downloaded by torchvision on first use.

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

**Suggestive, exploratory (reduced protocol: 8 seeds, 8 tuning draws; full protocol: 10 seeds, 12 tuning draws).** Numbers from `scripts/analyze.py` (`results/summary.md`). 32 final runs (8 seeds in each of 4 cells), 0 diverged; 4 cells x 8 trials x 2 tuning seeds = 64 tuning runs at the cell's own length; tuned configurations in `configs/best_*.yaml`. Delta_L is the mean test accuracy of the ternary network minus that of the dense network at length L.

### 3.1 Test accuracy by cell and the confirmatory contrasts

Test accuracy (%), mean +- std over 8 seeds; train accuracy (%) on 5000 training images; seconds per run

| Precision | Epochs | Test acc. | Train acc. | Train s / run | Diverged | Tuning best val / median val |
|---|---|---|---|---|---|---|
| fp | 30 | 89.38 +- 0.21 | 97.00 | 67 | 0 | 89.18 / 88.70 |
| absmean | 30 | 88.51 +- 0.19 | 95.18 | 68 | 0 | 88.31 / 86.32 |
| fp | 100 | 91.16 +- 0.14 | 99.26 | 222 | 0 | 91.18 / 89.23 |
| absmean | 100 | 89.69 +- 0.20 | 98.96 | 227 | 0 | 89.36 / 88.38 |

Contrasts (pp)

| Contrast | Estimate [95% CI] | 90% CI | TOST p | p (Holm) | Inside +-1 pp? |
|---|---|---|---|---|---|
| C1 Delta_100 (ternary - dense, 100 epochs) | -1.48 [-1.66, -1.29] | [-1.63, -1.33] | 0.9999 | 0.9999 | no |
| C2 D = Delta_100 - Delta_30 | -0.61 [-0.88, -0.33] | [-0.83, -0.38] | 0.00329 | 0.006579 | yes |
| Delta_30 (ternary - dense, 30 epochs; exploratory) | -0.87 [-1.09, -0.65] | [-1.05, -0.69] | 0.1096 | (exploratory) | no |
| Gain dense 30 -> 100 epochs (exploratory) | +1.78 [+1.59, +1.98] | [+1.62, +1.94] | 1 | (exploratory) | no |
| Gain ternary 30 -> 100 epochs (exploratory) | +1.17 [+0.96, +1.38] | [+1.00, +1.35] | 0.951 | (exploratory) | no |

H1 (C1 and C2 both shown, Holm over 2): **not supported**


**Reading by the pre-registered rule:** C1 (Delta_100 inside +-1 pp) is **not shown**: Delta_100 = -1.48 pp [-1.66, -1.29] and the 90% interval lies wholly beyond the margin (TOST p = 0.9999). C2 (the change of the penalty between 30 and 100 epochs inside +-1 pp) is **shown** (D = -0.61 pp [-0.88, -0.33]; Holm p = 0.0066). H1 needs both, so **H1 is not supported**; the result is suggestive because of the reduced protocol.

### 3.2 Exploratory comparisons (uncorrected)
- At 30 epochs the penalty under this tuning protocol is Delta_30 = -0.87 pp [-1.09, -0.65] (88.51% against 89.38%), larger than the 0.7 pp of E000007 (89.64% dense, 88.96% ternary) and not shown equivalent within 1 pp (TOST p = 0.11; the 90% interval reaches -1.05).
- Gain from 30 to 100 epochs: dense +1.78 pp [+1.59, +1.98]; ternary +1.17 pp [+0.96, +1.38]. The extra epochs help the dense network 0.61 pp more.
- Train accuracy on 5 000 training images: 97.0 (dense) and 95.2 (ternary) at 30 epochs, 99.3 and 99.0 at 100 epochs: the ternary network fits the training set less at 30 epochs and almost as well at 100, yet its test accuracy gap widens.
- Seconds per run: 67 and 68 at 30 epochs, 222 and 227 at 100 epochs (the ternary quantization adds about 2%).
- Selected configurations: learning rates 0.0067 to 0.0099 (all cells in the upper half of the range); weight decay 4.1e-5 (dense, 30 epochs), 0.098 (dense, 100 epochs), 6.3e-5 and 1.6e-5 (ternary, 30 and 100 epochs): the dense 100-epoch optimum sits at the upper edge of the range (0.1) and the others near the lower edge (1e-5), so the penalty at each length depends partly on the search range.
- Tuning medians (validation accuracy): 88.7 and 86.3 (dense, ternary, 30 epochs), 89.2 and 88.4 (100 epochs); the ternary network is more sensitive to the hyperparameters at 30 epochs.

#### Exploratory and unexpected findings
- The penalty is not constant: it is 0.87 pp at 30 epochs and 1.48 pp at 100 epochs in this setup, while E000007 reported 0.7 pp at 30. The 30-epoch value moved with the tuning protocol (E000007 used a fixed hyperparameter set), which is itself a caution for single-protocol penalties.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 8 final seeds vary the initialization, the order of the training batches and the random augmentation draws; the train/test split is the fixed CIFAR-10 split (there is no random split to vary), so the intervals do not cover other splits or datasets. The tuning seeds vary the same things on the fixed 45k/5k validation split.
- **Tuning.** Every (precision, length) cell has its own 8 independent tuning draws (random-search trials) with 2 tuning seeds, at the same length as its final run (no proxy), an equal number of trials per cell; with 8 trials the tuned optimum is noisy, more so for the 100-epoch cells, where a trial costs 3.3 times as much; the one-cycle schedule scales with the length, so the two lengths differ in the learning-rate path and not only in the number of steps.
- **Reduced protocol.** 8 seeds and 8 trials per cell (full protocol 10 and 12): intervals are wider and the tuned optimum noisier than planned; the result is exploratory.
- **Scope.** One small CNN, one dataset (CIFAR-10), two training lengths, standard augmentation only; no claim about larger networks, other datasets, other lengths or other optimizers (Muon, the Wav-KAN head and the WHT head of E000011 and E000013 are not rerun).
- **Ternary scheme.** One scheme (absmean, first convolution and classifier in full precision, activations in bf16); a different scheme or binary weights could behave differently with the length.
- **Threshold.** The 1.0 pp margin is the one of E000007; the point estimates with intervals are reported so that other margins can be read.
- **Multiple comparisons.** Holm over the 2 confirmatory contrasts; the other comparisons are exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Results-time caveats.** Several selected weight decays lie at an edge of the search range; with 8 trials of 2 tuning seeds the tuned optimum is noisy. The one-cycle schedule scales with the length, so the lengths differ in the learning-rate path. Only the E000007 claim was retested (not the Muon, Wav-KAN or WHT-head verdicts). The result is suggestive, not confirmed.

### 3.5 Findings registered
- **F-197 (positive, suggestive, exploratory):** at 100 epochs the ternary CNN is 1.48 pp [1.29, 1.66] below the dense one (equivalence within 1 pp not shown), while the change of the penalty from 30 to 100 epochs stays inside 1 pp (-0.61 pp, Holm p = 0.0066).
- **F-198 (positive, exploratory):** dense +1.78 pp and ternary +1.17 pp from 30 to 100 epochs; the penalty grows from 0.87 to 1.48 pp, so the 30-epoch proxy understates the ternary cost here.

## 4. Paper draft

**Abstract.** Short training runs are a common proxy for low-bit networks, but the accuracy cost of ternary weights may depend on the training length. We trained a small CIFAR-10 CNN, dense or with absmean ternary weights, for 30 and for 100 epochs, each of the 4 cells tuned at its own length with 8 independent trials of 2 seeds and evaluated on 8 final seeds (exploratory, reduced protocol). The ternary network was 0.87 pp below the dense one at 30 epochs (88.51% against 89.38%) and 1.48 pp [1.29, 1.66] below at 100 epochs (89.69% against 91.16%), so the pre-registered equivalence within 1 pp at 100 epochs was not shown, while the change of the penalty between the lengths stayed inside 1 pp (-0.61 pp [-0.88, -0.33]). The dense network gained 1.78 pp from the extra epochs and the ternary one 1.17 pp. Scope is one small CNN, one dataset, two lengths and the reduced protocol; the result is suggestive.

**Discussion.** The data suggest that the cost of ternary weights on this small CNN is larger at 100 epochs than at 30: the dense network profits more from the extra epochs. The verdict of E000007 (equivalence within 1 pp at 30 epochs) was measured at a short proxy length, and in this reduced replication it is not shown at either length under a common tuning protocol (0.87 and 1.48 pp). Several tuned optima sit at the edge of the search range, and the Muon, Wav-KAN and WHT-head verdicts were not retested. A full-protocol rerun, other lengths and other datasets would settle it.

**Conclusion.** The pre-registered claim (the equivalence within 1 pp survives 100 epochs, and the penalty does not change by 1 pp) is not supported, as a suggestive, exploratory result: the penalty at 100 epochs is 1.48 pp [1.29, 1.66].

## 5. Relevance score

Both dates: 2026-12-27. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; a replication and extension of the repository's own finding along the training-length axis, with the searches finding no controlled comparison but little new in method, scored 1.5; E: exploratory reduced protocol, so capped at 2.5, with 8 seeds, a failed equivalence at 100 epochs, one dataset and tuned optima at range edges, scored 2.5; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3; a hint for reading short-proxy results on one small network, scored 1.0; C: "active topic" = 3; quantization-aware training budgets are active, with a 2025 and a 2026 paper among the results, scored 3.0). Hand computation: 0.25·1.5 + 0.25·2.5 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·3.0 = 0.375 + 0.625 + 0.450 + 0.125 + 0.150 + 0.300 = 2.025. ERS = **2.03** (N 1.5, E 2.5, R 3.0, T 1.25, A 1.0, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.5 | The two 2026-12-27 searches (snippet-level) found a ternary-weight paper that relates the gap to full precision to model size, ternary ResNets matching full precision with long schedules, and a scaling-law study of quantization-aware training budgets, but no controlled comparison of the same ternary CNN against its dense twin at two training lengths with equal tuning per length: a replication and extension of the repository's own finding along one axis, with little new in method. |
| E evidence | 2.5 | Exploratory evidence, capped at 2.5: 8 seeds and 8 trials of 2 tuning seeds per cell (full protocol 10 and 12 of 3); the interaction-type contrast C2 is shown inside 1 pp (Holm p = 0.0066) but the equivalence at 100 epochs (C1) is not confirmed, the penalty being 1.48 pp [1.29, 1.66] and the 90% interval lying wholly beyond the margin; one small CNN, one dataset and two lengths, and some selected weight decays at the range edges. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit 8531ffdf); one-command script; CIFAR-10 downloads from the standard source; 03:39:06 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small CNN; no application. |
| A applicability | 1.0 | A narrow practical hint for reading short-proxy results on small ternary CNNs (the ternary penalty grew from 0.87 to 1.48 pp between 30 and 100 epochs), on one network and one dataset and without a recommendation for any deployment, so it is a hint for a design, not a validated rule. |
| C timeliness | 3.0 | Quantization-aware training budgets and schedules are active: the searches returned a 2025 scaling-law paper and a 2026 extended-training study of 4-bit networks next to the 2016 ternary papers, so the question of how training length changes the low-bit penalty is current though not central. |

Search queries: "ternary weight networks training length epochs accuracy gap to full precision shrinks with longer training CIFAR-10 quantization-aware training schedule"; "low-bit quantization-aware training needs more epochs than full precision, short training schedule underestimates quantized network accuracy".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000038 | 2.5 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.48 |
| E000040 | 3.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.60 |
| E000041 | 2.5 | 2.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000042 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.20 |
| E000043 | 3.0 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.73 |
| **E000048 (this)** | 1.5 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.03 |

- WARN: R: sentence identical to E000038: "no clean-clone run and no third-party reproduction...."  [+4 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Ternary Weight Networks (arXiv:1605.04711).
2. Trained Ternary Quantization (arXiv:1612.01064).
3. Compute-Optimal Quantization-Aware Training (arXiv:2509.22935).
4. E000007 (this repository), parent.
5. E000086 (this repository), training script and tuning protocol.
