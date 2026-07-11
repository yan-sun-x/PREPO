# PREPO Rebuttal Figures and Evidence

This note summarizes the additional figures prepared for the rebuttal. The figures use the paper-level metrics from Table 1 where applicable, and use TensorBoard timing traces only for system/wall-clock accounting.

---

## 1. Accuracy vs. Rollout Budget

**Reviewer concern.** Report accuracy-vs-rollout curves or comparisons instead of relying only on best-checkpoint values.

**Figure.**

![Accuracy vs. Rollout Budget](./rebuttal_accuracy_vs_rollouts_table1.svg)

**What it shows.** This figure uses the submitted paper's Table 1 metrics: **Avg (%)** on the y-axis and **# Rollouts** on the x-axis. It compares PREPO with Dynamic Sampling, Random Selection, and GRESO across the Qwen model settings.

**Key message.** PREPO reaches comparable or better paper-level average performance with substantially fewer rollouts, e.g. on Qwen2.5-Math-7B, **39.59 Avg with 540K rollouts** versus Dynamic Sampling's **39.55 Avg with 1664K rollouts**.

---

## 2. Wall-Clock / System Breakdown

**Reviewer concern.** Report wall-clock or system-efficiency evidence, not only rollout counts.

**Figure.**

![Wall-clock System Breakdown](./rebuttal_wallclock_system_breakdown.svg)

**What it shows.** This figure summarizes TensorBoard timing/performance metrics for PREPO and Dynamic Sampling under the same 7B backbone, reward pipeline, and training infrastructure.

**Key message.** PREPO has lower mean step time (**178.44s** vs. **282.31s**) and higher logged throughput (**1316.4** vs. **1051.9**), while using more peak allocated memory (**127.1GB** vs. **112.3GB**), reflecting the memory-for-generation-time trade-off of the larger candidate pool.

---

## 3. Prompt-PPL Scoring Overhead

**Reviewer concern.** Clarify the "near-zero additional cost" claim and report the cost of PPL scoring.

**Figure.**

![Prompt-PPL Scoring Overhead](./rebuttal_ppl_scoring_overhead.svg)

**What it shows.** The left panel follows Appendix L.5 / Figure 17: in the full 1280-candidate PREPO setting, prompt-PPL scoring takes **13-15s**, while rollout generation takes **115-145s**. The right panel reports TensorBoard step-time fractions across PREPO/PPL-schedule settings.

**Key message.** PPL scoring is about **10% of rollout-generation time** in Figure 17 and **4-9% of total step time** in TensorBoard traces. This is the intended meaning of "near-zero additional cost": low scoring overhead relative to rollout generation, not literally zero.

---

## Artifact Location

This anonymous artifact includes the following files:

```text
rebuttal/
  rebuttal_figures.md
  rebuttal_accuracy_vs_rollouts_table1.svg
  rebuttal_wallclock_system_breakdown.svg
  rebuttal_ppl_scoring_overhead.svg
```

They can be referenced from the rebuttal as additional rollout-budget and wall-clock visualizations.
