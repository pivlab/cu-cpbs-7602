# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: all,-execution,-papermill,-trusted
#     formats: ipynb,py//py:percent
#     notebook_metadata_filter: -jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
#
# # Lecture 9: Multiple Testing and Permutations
#
# __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Announcements

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# # Lecture feedback
#
# **Thank you** for providing feedback!

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Agenda
#
# ### Part 1: The Multiple Testing Problem
# - Why testing many hypotheses creates problems
# - Type I and Type II errors
#
# ### Part 2: Family-Wise Error Rate (FWER) Methods
# - Bonferroni correction
#
# ### Part 3: False Discovery Rate (FDR) Methods
# - FDR definition and motivation
# - Benjamini-Hochberg procedure
#
# ### Part 4: Permutation and Resampling Tests
# - Non-parametric approach to hypothesis testing
# - Permutation tests for complex dependencies
#
# ### Hands-on Exercise
# - Apply multiple testing corrections to simulated GWAS data

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
#
# # Part 1
#
# ## The Multiple Testing Problem
#
# The multiple testing problem is the increased risk of a Type I error (a false positive) that occurs when multiple statistical tests are performed on the same dataset.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Review: Type I and Type II Errors
#
# Two ways our test can be wrong:
#
# |                     | **$H_0$ is TRUE**          | **$H_0$ is FALSE**         |
# |---------------------|-------------------------|-------------------------|
# | **Reject $H_0$** | **Type I Error ($\alpha$)**    | ✅ Correct (Power)      |
# | **Fail to reject** | ✅ Correct (1-$\alpha$)        | **Type II Error ($\beta$)**   |

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * **Type I error (False Positive):** Reject $H_0$ when it's actually true
#   * Probability = $\alpha$ (significance level)
#   * Example: Approve ineffective drug
#
# * **Type II error (False Negative):** Fail to reject $H_0$ when it's actually false
#   * Probability = $\beta$
#   * Example: Reject effective drug

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# At an $\alpha = 0.05$ threshold, **a single statistical test** carries a 5% risk of producing a false positive conclusion.
#
# * The threshold is somewhat arbitrary, but it's widely used.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * However, **multiple tests** rack up a much greater (and ultimately unacceptable) risk.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Why is Multiple Testing a Problem?
#
# * If we perform $m$ hypothesis tests, what is the probability of at least one false positive?
#
# $$
# \begin{aligned}
# \textrm{P(making an error)} &= \alpha \\
# \textrm{P(not making an error)} &= 1 - \alpha \\
# \textrm{P(not making an error in $m$ tests)} &= (1 - \alpha)^m \\
# \textrm{P(making at least 1 error in $m$ tests)} &= 1 - (1 - \alpha)^m
# \end{aligned}
# $$

# %% editable=true slideshow={"slide_type": "subslide"} tags=["to-remove"]
import numpy as np
import matplotlib.pyplot as plt

# range of m values (x-axis)
m_values = np.arange(1, 51)  # m = 1, 2, ..., 50

# choose some alpha values to plot
alphas = [
    # 0.01,
    0.05,
    # 0.1,
]

plt.figure(figsize=(8, 5))

for alpha in alphas:
    y = 1 - (1 - alpha) ** m_values
    plt.plot(m_values, y, marker='o', linestyle='-', label=r'$\alpha$ = ' + f'{alpha}')

plt.xlabel('m')
plt.ylabel(r'$1 - (1 - \alpha)^m$')
plt.title(r'Plot of $1 - (1 - \alpha)^m$ as a function of $m$')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Example: Genome-Wide Association Studies (GWAS)
#
# **Goal:** Find genetic variants associated with a disease or trait
#
# - Usually test millions of single nucleotide polymorphisms (SNPs)
# - Each SNP is tested for association with the phenotype with a linear (or logistic) regression model:
#
# $$
# \begin{aligned}
# y &= \theta x + e\\
#  &= \beta x + e
# \end{aligned}
# $$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# **Problem:** With so many tests, many "significant" results occur by chance.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Example: Testing 500,000 SNPs
#
# - Suppose we test 500,000 SNPs for association with diabetes

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# - Each test uses significance level $\alpha = 0.05$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# - **If all SNPs are actually unrelated to diabetes**, how many will appear "significant" by chance?

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# **Answer:** Expected number of false positives = $500,000 \times 0.05 = 25,000$ SNPs!
#
# This is not good: we'd be chasing 25,000 false leads.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## The Multiple Testing Problem
#
# When we perform **many** statistical tests simultaneously:
#
# - **Type I error rate** (false positive rate) accumulates
# - More tests = more chances to get false positives
# - Standard significance threshold ($\alpha = 0.05$) applies to **each individual test**, not the entire study

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Visualizing the Problem
#
# Let's simulate testing many hypotheses when the null hypothesis is true (no real effect):

# %% editable=true slideshow={"slide_type": "skip"} tags=[]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# set random seed for reproducibility
np.random.seed(0)

# set figure size
plt.rcParams["figure.figsize"] = [12, 4]

# %% editable=true slideshow={"slide_type": "slide"} tags=[]
# simulate 1000 hypothesis tests under the null (no effect)
n_tests = 1000
n_samples = 100

# generate random data for two groups (no real difference)
p_values = []
for i in range(n_tests):
    group1 = np.random.normal(0, 1, n_samples)
    group2 = np.random.normal(0, 1, n_samples)  # same distribution
    _, p_val = stats.ttest_ind(group1, group2)
    p_values.append(p_val)

p_values = np.array(p_values)

# count "significant" results
alpha = 0.05
n_significant = np.sum(p_values < alpha)

print(f"Number of tests: {n_tests}")
print(f"Number of 'significant' results (p < {alpha}): {n_significant}")
print(f"Expected number: {int(n_tests * alpha)}")

# %% editable=true slideshow={"slide_type": "slide"} tags=[]
# plot histogram of p-values
fig, axes = plt.subplots(figsize=(8, 4))

# p-value distribution
axes.hist(p_values, bins=50, edgecolor="black", alpha=0.7)
axes.axvline(alpha, color="red", linestyle="--", linewidth=2, label=r'$\alpha$ = ' + f'{alpha}')
axes.set_xlabel("P-value")
axes.set_ylabel("Frequency")
axes.set_title("Distribution of p-values under the null hypothesis")
axes.legend()

plt.tight_layout()
plt.show();

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# Under the null, p-values have a **uniform distribution**.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## QQ Plot: Another Way to Visualize P-value Distributions
#
# **QQ (Quantile-Quantile) plots** compare the distribution of our p-values to the expected uniform distribution:
#
# - **X-axis**: Expected -log10(p-values) from uniform distribution
# - **Y-axis**: Observed -log10(p-values)
# - **Interpretation**: Points should fall on the diagonal line if p-values are uniformly distributed
# - **Deviations** from the diagonal indicate departure from the expected distribution
# - **-log10 scale** emphasizes small p-values (large -log10 values indicate strong significance)

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
# QQ plot for p-values under the null
fig, ax = plt.subplots(figsize=(5, 3))

# sort p-values
sorted_pvals = np.sort(p_values)
n = len(sorted_pvals)
# expected p-values from uniform [0, 1]
expected_pvals = np.linspace(1/n, 1, n)

# convert to -log10 scale
observed_log = -np.log10(sorted_pvals)
expected_log = -np.log10(expected_pvals)

# plot QQ plot
ax.scatter(expected_log, observed_log, alpha=0.6, s=20, label="Observed p-values")
ax.plot([0, expected_log.max()], [0, expected_log.max()], 'r--', linewidth=2, label="Expected (uniform)")
ax.set_xlabel("Expected -log10(p-value)")
ax.set_ylabel("Observed -log10(p-value)")
ax.set_title("QQ Plot: P-values Under the Null Hypothesis")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Key Observations
#
# 1. **Under the null hypothesis**, p-values are uniformly distributed
# 2. At $\alpha = 0.05$, we expect **5% of tests** to be false positives
# 3. With 1000 tests, we expect ~50 false positives
# 4. **We need correction methods** to control false positive rates

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Review: Type I and Type II Errors
#
# |                     | **$H_0$ is TRUE**          | **$H_0$ is FALSE**         |
# |---------------------|-------------------------|-------------------------|
# | **Reject $H_0$** | **Type I Error ($\alpha$)**    | ✅ Correct (Power)      |
# | **Fail to reject** | ✅ Correct (1-$\alpha$)        | **Type II Error ($\beta$)**   |
#
# - **Type I error ($\alpha$)**: False positive (claiming an effect when there is none)
# - **Type II error ($\beta$)**: False negative (missing a real effect)
# - **Power (1 - $\beta$)**: Probability of detecting a real effect

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Goals of Multiple Testing Correction
#
# We need to control error rates while maintaining **power** to detect real effects:
#
# 1. **Family-Wise Error Rate (FWER)**: Probability of making **at least one** Type I error
# 2. **False Discovery Rate (FDR)**: Expected proportion of false positives among **all discoveries**
#
# **Trade-off:** Stronger control of errors → lower power to detect real effects

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Summary: Part 1
#
# - Multiple testing causes false positive rates to accumulate
# - With many tests, chance alone produces many "significant" results
# - We need correction methods to control error rates
# - Two main approaches: FWER and FDR

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
#
# # Part 2
#
# ## Family-Wise Error Rate (FWER) Methods

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Family-Wise Error Rate (FWER)
#
# **Definition:** The probability of making **at least one Type I error** in a family (i.e., a set) of tests
#
# $$\text{FWER} = P(\text{at least one false positive})$$
#
# **Goal:** Control FWER at level $\alpha$ (typically 0.05)
#
# - Very **stringent** criterion
# - Guarantees strong control over false positives
# - Appropriate when **any false positive is serious**

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Bonferroni Correction
#
# **Idea:** Make each individual test more stringent to control overall FWER
#
# - If we perform $m$ tests, use significance level $\alpha / m$ for each test
# - **Adjusted p-value:** $p_{\text{adj}} = \min(m \times p, 1)$
#
# **Example:** 1000 tests with $\alpha = 0.05$
# - Each test must have $p < 0.05 / 1000 = 0.00005$ to be significant
# - Very conservative

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Bonferroni: Example
#
# Let's apply Bonferroni correction to our simulated data:

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# apply Bonferroni correction
from statsmodels.stats.multitest import multipletests

# original significant results
n_significant_orig = np.sum(p_values < alpha)

# Bonferroni correction
reject_bonf, pvals_bonf, _, _ = multipletests(p_values, alpha=alpha, method="bonferroni")
n_significant_bonf = np.sum(reject_bonf)

print(f"Original significance level: alpha = {alpha}")
print(f"Bonferroni significance level: alpha = {alpha / n_tests:.6f}")
print(f"\nSignificant results without correction: {n_significant_orig}")
print(f"Significant results with Bonferroni: {n_significant_bonf}")

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Bonferroni: Pros and Cons
#
# **Pros:**
# - Simple to understand and implement
# - Guarantees strong FWER control
#   - Important when *any false positive is costly*

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# **Cons:**
# - **Very conservative**: loses power with many tests
# - May miss real effects (high Type II error rate)

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Summary: Part 2
#
# - **FWER** controls probability of **any** false positive
# - **Bonferroni correction**: Divide $\alpha$ by number of tests; very conservative
# - FWER methods are **stringent** but lose power with many tests

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
#
# # Part 3
#
# ## False Discovery Rate (FDR) Methods

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## False Discovery Rate (FDR)
#
# **Definition:** Expected proportion of false positives among **all rejected hypotheses**
#
# $$\text{FDR} = E\left[\frac{\text{False Positives}}{\text{Total Rejections}}\right]$$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# **Example:** If we reject 100 hypotheses with FDR = 0.05:
# - We expect **5 false positives** among those 100
# - **95% of our discoveries are expected to be true**

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## FDR vs FWER
#
# | Criterion | Controls | Stringency | Power | Use Case |
# |-----------|----------|------------|-------|----------|
# | **FWER** | Any false positive | Very high | Lower | Few tests, costly FP |
# | **FDR** | Proportion of FP | Moderate | Higher | Many tests, exploratory |
#
# - FDR is **less conservative** than FWER
# - FDR allows some false positives, but controls the **rate**
# - FDR has **higher power** to detect real effects

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Benjamini-Hochberg (BH) Procedure
#
# **Most widely used FDR control method**
#
# **Algorithm:**
# 1. Sort p-values: $p_{(1)} \leq p_{(2)} \leq \ldots \leq p_{(m)}$
# 2. Find largest $i$ such that: $p_{(i)} \leq \frac{i}{m} \alpha$
# 3. Reject hypotheses $1, 2, \ldots, i$

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Benjamini-Hochberg: Visual Explanation

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
sorted_p = np.sort(p_values)
m = len(sorted_p)
bh_threshold = (np.arange(1, m + 1) / m) * alpha

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(range(1, m + 1), sorted_p, "o", markersize=3, label="Sorted p-values", alpha=0.6)
ax.plot(range(1, m + 1), bh_threshold, "r-", linewidth=2, label=r"BH threshold ($\alpha$=" + f"{alpha})")
ax.set_xlabel("Rank")
ax.set_ylabel("P-value")
ax.set_title("Benjamini-Hochberg Procedure")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Benjamini-Hochberg: Example

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# apply Benjamini-Hochberg FDR correction
reject_fdr, pvals_fdr, _, _ = multipletests(p_values, alpha=alpha, method="fdr_bh")
n_significant_fdr = np.sum(reject_fdr)

print("Comparison of methods:")
print(f"  No correction:       {n_significant_orig} significant")
print(f"  Bonferroni:          {n_significant_bonf} significant")
print(f"  Benjamini-Hochberg:  {n_significant_fdr} significant")

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## FDR with Real Effects: Simulation
#
# Let's simulate a more realistic scenario with **some true effects**:

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# simulate with 10% true effects
n_tests = 1000
n_true_effects = 100  # 10% of tests have real effects
n_samples = 100

p_values_mixed = []
true_effects = np.zeros(n_tests, dtype=bool)
true_effects[:n_true_effects] = True
np.random.shuffle(true_effects)

for i in range(n_tests):
    group1 = np.random.normal(0, 1, n_samples)
    if true_effects[i]:
        # real effect: shift mean by 0.5 standard deviations
        group2 = np.random.normal(0.5, 1, n_samples)
    else:
        # no effect
        group2 = np.random.normal(0, 1, n_samples)

    # calcluate a T-test for the means of the two groups
    _, p_val = stats.ttest_ind(group1, group2)
    
    p_values_mixed.append(p_val)

p_values_mixed = np.array(p_values_mixed)

# %% editable=true slideshow={"slide_type": "slide"} tags=[]
# compare methods with real effects
reject_none = p_values_mixed < alpha
reject_bonf_mixed, _, _, _ = multipletests(p_values_mixed, alpha=alpha, method="bonferroni")
reject_fdr_mixed, _, _, _ = multipletests(p_values_mixed, alpha=alpha, method="fdr_bh")

# calculate true positives and false positives
def calculate_performance(rejections, true_effects):
    tp = np.sum(rejections & true_effects)
    fp = np.sum(rejections & ~true_effects)
    fn = np.sum(~rejections & true_effects)
    tn = np.sum(~rejections & ~true_effects)

    fdr = fp / np.sum(rejections) if np.sum(rejections) > 0 else 0
    power = tp / np.sum(true_effects) if np.sum(true_effects) > 0 else 0

    return tp, fp, fn, tn, fdr, power

results = {
    "No correction": calculate_performance(reject_none, true_effects),
    "Bonferroni": calculate_performance(reject_bonf_mixed, true_effects),
    "BH (FDR)": calculate_performance(reject_fdr_mixed, true_effects),
}

print(f"True number of effects: {n_true_effects}\n")
for method, (tp, fp, fn, tn, fdr, power) in results.items():
    print(f"{method:15} - Discoveries: {tp + fp:3d}, True: {tp:3d}, False: {fp:3d}, FDR: {fdr:.3f}, Power: {power:.3f}")

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# ## Key Insights from Simulation
#
# - **No correction**: Many discoveries but high FDR (many false positives)
# - **Bonferroni**: Very few false positives but low power (misses many real effects)
# - **BH (FDR)**: Balanced approach; controls FDR while maintaining reasonable power

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Visualizing P-value Distributions

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# compare p-value distributions
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# nulls only
axes[0].hist(p_values, bins=50, edgecolor="black", alpha=0.7, color="skyblue")
axes[0].axhline(n_tests / 50, color="red", linestyle="--", label="Expected (uniform)")
axes[0].set_xlabel("P-value")
axes[0].set_ylabel("Frequency")
axes[0].set_title("All null hypotheses true")
axes[0].legend()

# with true effects
axes[1].hist(p_values_mixed, bins=50, edgecolor="black", alpha=0.7, color="coral")
axes[1].axhline(n_tests / 50, color="red", linestyle="--", label="Expected (uniform)")
axes[1].set_xlabel("P-value")
axes[1].set_ylabel("Frequency")
axes[1].set_title("10% true effects (peak at low p-values)")
axes[1].legend()

plt.tight_layout()
plt.show()

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## QQ Plots: Comparing Null vs True Effects

# %% editable=true slideshow={"slide_type": ""} tags=["to-remove"]
# QQ plots comparing null vs true effects
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# left: null-only
sorted_pvals_null = np.sort(p_values)
n_null = len(sorted_pvals_null)
expected_pvals_null = np.linspace(1/n_null, 1, n_null)

# convert to -log10 scale
observed_log_null = -np.log10(sorted_pvals_null)
expected_log_null = -np.log10(expected_pvals_null)

axes[0].scatter(expected_log_null, observed_log_null, alpha=0.6, s=20, color="skyblue", label="Observed")
axes[0].plot([0, expected_log_null.max()], [0, expected_log_null.max()], 'r--', linewidth=2, label="Expected (uniform)")
axes[0].set_xlabel("Expected -log10(p-value)")
axes[0].set_ylabel("Observed -log10(p-value)")
axes[0].set_title("All null hypotheses true")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# right: with true effects
sorted_pvals_mixed = np.sort(p_values_mixed)
n_mixed = len(sorted_pvals_mixed)
expected_pvals_mixed = np.linspace(1/n_mixed, 1, n_mixed)

# convert to -log10 scale
observed_log_mixed = -np.log10(sorted_pvals_mixed)
expected_log_mixed = -np.log10(expected_pvals_mixed)

axes[1].scatter(expected_log_mixed, observed_log_mixed, alpha=0.6, s=20, color="coral", label="Observed")
axes[1].plot([0, expected_log_mixed.max()], [0, expected_log_mixed.max()], 'r--', linewidth=2, label="Expected (uniform)")
axes[1].set_xlabel("Expected -log10(p-value)")
axes[1].set_ylabel("Observed -log10(p-value)")
axes[1].set_title("10% true effects (deviation at high -log10 p-values)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Check out lecture notebook for Python code

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Inflated P-value Distribution (QQ Plot)
#
# <center><img width=55% src="img/gwas-inflated-pvalues.png"></img>></center>
#
# <p style="font-size: 0.75em; text-align: right">From <a href="https://hail.is/docs/0.2/tutorials/01-genome-wide-association-study.html">Hail GWAS tutorial</a>.</p>

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# The observed p-values drift away from the expectation immediately.
#
# In GWAS, this is a clear example of confounding.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Inflated P-value Distribution (Manhattan Plot)
#
# <center><img width=75% src="img/gwas-inflated-manhattan-plot.png"></img>></center>
#
# <p style="font-size: 0.75em; text-align: right">From <a href="https://hail.is/docs/0.2/tutorials/01-genome-wide-association-study.html">Hail GWAS tutorial</a>.</p>

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Confounding: Population Stratification
#
# Sample ancestry is a confounder. When we plot the PCA of the genotype matrix, we can see the different ancestry groups.
#
# <center><img width=65% src="img/gwas-inflated-ancestry-pca.png"></img>></center>
#
# <p style="font-size: 0.75em; text-align: right">From <a href="https://hail.is/docs/0.2/tutorials/01-genome-wide-association-study.html">Hail GWAS tutorial</a>.</p>

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## We Can Use Genetic Ancestry as a Covariate
#
# $$
# \begin{aligned}
# y &= \theta_1 x + \sum_{i=2}^{10+1} \theta_i \mathrm{PC}_i + e,
# \end{aligned}
# $$
#
# where $x$ is the genotype, and $\mathrm{PC}_i$ the (top 10) principal components.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## QQ Plot After Adjusting for Genetic Ancestry
#
# <center><img width=55% src="img/gwas-inflated-corrected-pvalues.png"></img>></center>
#
# <p style="font-size: 0.75em; text-align: right">From <a href="https://hail.is/docs/0.2/tutorials/01-genome-wide-association-study.html">Hail GWAS tutorial</a>.</p>

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Manhattan Plot After Adjusting for Genetic Ancestry
#
# <center><img width=75% src="img/gwas-inflated-corrected-manhattan-plot.png"></img>></center>
#
# <p style="font-size: 0.75em; text-align: right">From <a href="https://hail.is/docs/0.2/tutorials/01-genome-wide-association-study.html">Hail GWAS tutorial</a>.</p>

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Summary: Part 3
#
# - **FDR** controls the expected proportion of false discoveries
# - Less conservative than FWER, more power to detect real effects
# - **Benjamini-Hochberg** is the standard FDR method
# - Well-suited for high-throughput genomics studies

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
#
# # Part 4
#
# ## Permutations Tests

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Why Permutation Tests?
#
# Standard parametric tests (t-test, chi-square) make assumptions:
# - Data follows specific distributions (normal, etc.)
# - Independence of samples
# - Homogeneity of variance

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# **Permutation tests** are **non-parametric**:
# - Make **minimal assumptions** about data distributions
# - Generate null distribution empirically
# - Particularly useful when data violates parametric assumptions

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Permutation Test: Basic Idea
#
# **Null hypothesis:** The group labels are irrelevant (no association)
#
# **Procedure:**
# 1. Calculate test statistic on observed data
# 2. **Shuffle** group labels randomly (permutation)
# 3. Recalculate test statistic on permuted data
# 4. Repeat many times (e.g., 10,000 permutations)
# 5. P-value = proportion of permuted statistics ≥ observed statistic
#
# **Intuition:** If labels don't matter, shuffling shouldn't change the statistic much

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Permutation Test: Example

# %% editable=true slideshow={"slide_type": "skip"} tags=[]
np.random.seed(42)

# %% editable=true slideshow={"slide_type": ""} tags=[]
# generate two groups with a real difference
group1 = np.random.normal(0, 1, 50)
group2 = np.random.normal(0.6, 1, 50)  # mean shifted by 0.6

# observed test statistic: difference in means
observed_stat = np.abs(np.mean(group1) - np.mean(group2))

# perform permutation test
n_permutations = 10_000
combined = np.concatenate([group1, group2])
n1 = len(group1)

# p-value should never be zero, so we add this case
perm_stats = [observed_stat]

for _ in range(n_permutations):
    # randomly shuffle and split
    permuted = np.random.permutation(combined)
    perm_stat = np.abs(np.mean(permuted[:n1]) - np.mean(permuted[n1:]))
    perm_stats.append(perm_stat)

perm_stats = np.array(perm_stats)

# calculate p-value
p_value_perm = np.mean(perm_stats >= observed_stat)

print(f"Observed difference in means: {observed_stat:.4f}")
print()
print(f"Sample of mean diffs from permuted data: {perm_stats[-5:]}")
print(f"Permutation test p-value:\t{p_value_perm:.10f}")
print(f"Parametric t-test p-value:\t{stats.ttest_ind(group1, group2)[1]:.10f}")

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Visualizing the Permutation Distribution

# %% editable=true slideshow={"slide_type": ""} tags=[]
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(
    perm_stats, bins=50, edgecolor="black",
    alpha=0.7, density=True, label="Permutation distribution"
)
ax.axvline(
    observed_stat, color="red", linewidth=2,
    linestyle="--", label=f"Observed statistic ({observed_stat:.3f})"
)
ax.set_xlabel("Difference in means")
ax.set_ylabel("Density")
ax.set_title(f"Permutation Test Distribution (p-value = {p_value_perm:.4f})")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# ## Permutation Tests for Multiple Testing
#
# Permutation tests can be combined with multiple testing correction:
#
# **MaxT (Maximum T) procedure:**
# - For each permutation, calculate test statistic for **all** tests
# - Record the **maximum** statistic across all tests
# - Use distribution of maximum statistics to adjust p-values
# - Accounts for correlation structure between tests

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Pros and Cons of Permutation Tests
#
# **Pros:**
# - **No distributional assumptions**; works with any test statistic
# - Can use **custom test statistics** tailored to your problem

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# **Cons:**
# - **Computationally intensive** (many permutations needed)
# - Requires **exchangeability** (data is IID under null)
#   - ❌ different variances under treatment and control groups
#   - ❌ observations are autocorrelated or clustered (i.e, repeated measures from same subject)
#   - Solution: stratify (permute within blocks or sub-groups)

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Summary: Part 4
#
# - **Permutation tests** generate null distributions empirically
# - Shuffle labels many times, recalculate test statistic
# - **Non-parametric**: minimal assumptions about data
# - Computationally intensive but flexible

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Practical Recommendations (May Vary Across Fields)
#
# 1. **Small number of tests:** Use FWER methods (Bonferroni)
# 1. **Large number of tests:** Use FDR methods (Benjamini-Hochberg)
# 1. **Exploratory research:** FDR is usually appropriate
# 1. **Confirmatory research:** FWER for strong control
# 1. **Always:** Think about the cost of false positives vs false negatives

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Hands-on:
#
# There are several files for you to play with:
# * Lecture's examples:
#   * `lecture09-multiple_testing_permutations.ipynb` (Python)
#   * `lecture09-lecture_code-R.ipynb` (R)
# * Hands-on exercise on permutations:
#   * `lecture09-Python-hands_on-permutations.ipynb`
#   * `lecture09-R-hands_on-permutations.ipynb`
# * Hands-on exercise on multiple testing and GWAS:
#   * `lecture09-gwas-hands_on-empty.ipynb`
