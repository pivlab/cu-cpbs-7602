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

# %% [markdown] colab_type="text" editable=true id="i_f5u2x9nn6I" slideshow={"slide_type": ""} tags=[]
# <style type="text/css">
# .reveal h1 {
#     font-size: 2em;
# }
# </style>
#
# ![cu_logo.png](attachment:92529bb8-d574-495a-8bbc-d55dcf728b9a.png)
#
# # Lecture 9, hands-on: permutations
# *(CPBS 7602: Introduction to Big Data in the Biomedical Sciences)*
#
# By __Lauren Vanderlinden__ and __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Data setup
# - Make sure your environment has the following packages:
#   - `python=3.12.*`
#   - `numpy`
#   - `pandas`
#   - `scipy`
#   - `matplotlib`
#   - `seaborn`
# - Download these files and place them somewhere (`/tmp/` folder used below):
#   - `permutations_arraydata.txt` from [this link](https://www.dropbox.com/scl/fi/e4si92dnroq2dnzkjdx84/permutations_arraydata.txt?rlkey=7g0xu530c9avhqkf2i8vrmr1d&st=uyc6w3v1&dl=0).
#   - `permutations_genenames.txt` from [this link](https://www.dropbox.com/scl/fi/ving1wxzsmydkq95gvlno/permutations_genenames.txt?rlkey=6grtzbitwlzbfgqy9uhgezcku&st=vpn4859h&dl=0).

# %% editable=true slideshow={"slide_type": ""} tags=[]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from itertools import combinations

# Set random seed for reproducibility
np.random.seed(7602)

# Set plot style
sns.set_style("whitegrid")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Example 1: GRE Scores Between 20 Years
#
# GRE score data was collected over 2 different years (2000 and 2020) to test our main research question: have GRE scores changed significantly over 20 years?

# %%
# Create mock example data on GRE scores
year1 = np.array([500, 450, 600, 700, 550, 551, 552])
year2 = np.array([560, 460, 620, 720, 540, 600, 750])

# %%
# Create dataframe for plotting
df_gre = pd.DataFrame({
    'score': np.concatenate([year1, year2]),
    'year': ['2000'] * len(year1) + ['2020'] * len(year2)
})

# Plot the data
plt.figure(figsize=(8, 6))
sns.boxplot(data=df_gre, x='year', y='score', hue="year", palette='Set2', legend=False)
sns.stripplot(data=df_gre, x='year', y='score', color='black', alpha=0.5, size=6)
plt.title('GRE Scores: 2000 vs 2020')
plt.ylabel('GRE Score')
plt.xlabel('Year')
plt.show()

# %%
# Run the t-test
t_stat, p_value = stats.ttest_ind(year1, year2)
print(f"T-test results:")
print(f"  T-statistic: {t_stat:.4f}")
print(f"  P-value: {p_value:.4f}")

# %%
# Calculate degrees of freedom
df = len(year1) + len(year2) - 2
print(f"  Degrees of freedom: {df}")

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Two-tailed p-value using t-distribution
p_value_manual = 2 * stats.t.cdf(-abs(t_stat), df)
print(f"  P-value (manual calculation): {p_value_manual:.4f}")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Permutation test for GRE scores

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Permutation test
pool_data = np.concatenate([year1, year2])
m = len(year1)
n = len(year2)
total_n = m + n

# Number of permutations
B = 1000

# Generate permutations
perm_t = np.zeros(B)

for i in range(B):
    if (i + 1) % 20 == 0:
        print(f"Iteration: {i + 1}")

    # Randomly sample m indices for group 1
    group1_idx = np.random.choice(total_n, m, replace=False)
    group2_idx = np.setdiff1d(np.arange(total_n), group1_idx)

    # Calculate t-statistic for this permutation
    perm_t[i], _ = stats.ttest_ind(pool_data[group1_idx], pool_data[group2_idx])

# %%
# Create histogram
plt.figure(figsize=(10, 6))
plt.hist(perm_t, bins=50, edgecolor='black', alpha=0.7)
plt.axvline(t_stat, color='red', linestyle='--', linewidth=2,
            label=f'Observed t-statistic = {t_stat:.2f}')
plt.xlabel('Permutation Test Statistics')
plt.ylabel('Frequency')
plt.title('Distribution of Permutation T-statistics')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Calculate permutation p-value
n_extreme = np.sum(np.abs(perm_t) > np.abs(t_stat))
perm_p_value = n_extreme / B

print(f"\nPermutation test results:")
print(f"  Number of extreme values: {n_extreme}")
print(f"  Permutation p-value: {perm_p_value:.4f}")
print(f"  Parametric p-value: {p_value:.4f}")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Example 2: Apolipoprotein AI and Liver Expression in Mice
#
# We are interested in testing whether there are genes that are differentially expressed between the control and knock-out group for each gene. Obtain the p-values from a two-sided t-test for differential expression using permutations (B=12870 possibilities), where the labels of the two mouse groups are shuffled. How many genes are significant at the 0.01 level? Print out a table with the top 10 genes, their t-statistics, permutation p-value and fold change. Data is already normalized and log transformed.

# %%
# Set working directory where data files are located
wd = "/tmp/"

# Read in data
ApoAI = pd.read_csv(f"{wd}permutations_arraydata.txt", sep="\t")
# rows: genes, columns: samples (1-8: control, 9-16: knockout)

# %%
ApoAI.shape

# %%
ApoAI.head()

# %%
n_genes = ApoAI.shape[0]
n_samples = ApoAI.shape[1]

# %%
# Read gene names (don't skip genes without annotation)
with open(f"{wd}permutations_genenames.txt", 'r') as f:
    ApoAInames = [line.strip() for line in f]

# %%
ApoAInames[:10]

# %% editable=true slideshow={"slide_type": ""} tags=[]
print(f"Dataset dimensions:")
print(f"  Number of genes: {n_genes}")
print(f"  Number of samples: {n_samples}")
print(f"  Control samples: 0-7")
print(f"  Knockout samples: 8-15")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Calculate observed t-statistics

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Calculate observed t-statistics for all genes
t_statistic = np.zeros(n_genes)

# We'll also compute the analytical p-value to compare with the permuted-one
t_statistic_pval = np.zeros(n_genes)

for i in range(n_genes):
    control = ApoAI.iloc[i, 0:8].values
    knockout = ApoAI.iloc[i, 8:16].values
    t_statistic[i], t_statistic_pval[i] = stats.ttest_ind(control, knockout)

# Check first gene as example
i = 0
control_sample = ApoAI.iloc[i, 0:8].values
knockout_sample = ApoAI.iloc[i, 8:16].values
t_test_result = stats.ttest_ind(control_sample, knockout_sample)

print(f"Example - First gene:")
print(f"  Gene name: {ApoAInames[i]}")
print(f"  T-statistic: {t_test_result.statistic:.4f}")
print(f"  P-value: {t_test_result.pvalue:.4f}")
print(f"  Mean control: {np.mean(control_sample):.4f}")
print(f"  Mean knockout: {np.mean(knockout_sample):.4f}")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Permutation test for differential expression
#
# We'll perform permutation tests for all genes. For computational efficiency, we'll use a subset of all possible permutations.

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Number of ways to select 8 samples out of 16
from math import comb
n_possible_perms = comb(16, 8)
print(f"Total possible permutations: {n_possible_perms:,}")

# For this example, we'll use B=100 permutations for speed
# In practice, you might want to use all 12,870 permutations or a larger B
B = 100

# Create matrix to store permutation t-statistics
tstat_mat = np.zeros((n_genes, B))

# Generate combinations (or use random permutations)
labels = np.arange(16)

print(f"\nRunning {B} permutations...")
for i in range(B):
    if (i + 1) % 20 == 0:
        print(f"  Permutation: {i + 1}")

    # Randomly select 8 samples for group 1
    group1_idx = np.random.choice(16, 8, replace=False)
    group2_idx = np.setdiff1d(labels, group1_idx)

    # Calculate t-statistic for each gene with this permutation
    for g in range(n_genes):
        gene_data = ApoAI.iloc[g, :].values
        tstat_mat[g, i], _ = stats.ttest_ind(
            gene_data[group1_idx],
            gene_data[group2_idx]
        )

print("Permutation testing complete!")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Analyze first gene's permutation distribution

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Check first gene
i = 0

plt.figure(figsize=(10, 6))
plt.hist(tstat_mat[i, :], bins=30, edgecolor='black', alpha=0.7)
plt.axvline(t_statistic[i], color='red', linestyle='--', linewidth=2,
           label=f'Observed t-statistic = {t_statistic[i]:.2f}')
plt.xlabel('T-statistic')
plt.ylabel('Frequency')
plt.title(f'Distribution of Permutation T-statistic for Gene: {ApoAInames[i]}')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Calculate p-value for first gene
n_extreme = np.sum(np.abs(tstat_mat[i, :]) >= np.abs(t_statistic[i]))
perm_p_first = n_extreme / B
print(f"Gene: {ApoAInames[i]}")
print(f"  Number of extreme values: {n_extreme}")
print(f"  Permutation p-value: {perm_p_first:.4f}")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Calculate permutation p-values for all genes

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Calculate permutation p-values for all genes
p_value_perm = np.zeros(n_genes)

for i in range(n_genes):
    p_value_perm[i] = np.sum(np.abs(tstat_mat[i, :]) >= np.abs(t_statistic[i])) / B

# Count significant genes at 0.01 level
n_significant = np.sum(p_value_perm <= 0.01)
print(f"Number of genes significant at 0.01 level: {n_significant}")

# Get gene names for significant genes
significant_genes = [ApoAInames[i] for i in range(n_genes) if p_value_perm[i] <= 0.01]
print(f"\nSignificant genes:")
for gene in significant_genes[:20]:  # Show first 20
    print(f"  {gene}")
if len(significant_genes) > 20:
    print(f"  ... and {len(significant_genes) - 20} more")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Create summary table of top 10 genes

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Calculate fold change (difference in means for log-transformed data)
fold_change = np.zeros(n_genes)
mean_control = np.zeros(n_genes)
mean_knockout = np.zeros(n_genes)

for i in range(n_genes):
    mean_control[i] = np.mean(ApoAI.iloc[i, 0:8].values)
    mean_knockout[i] = np.mean(ApoAI.iloc[i, 8:16].values)
    fold_change[i] = mean_knockout[i] - mean_control[i]  # log fold change

# Create results dataframe
results_df = pd.DataFrame({
    'Gene': ApoAInames,
    'T-statistic': t_statistic,
    'Perm_P-value': p_value_perm,
    'Log_Fold_Change': fold_change,
    'Mean_Control': mean_control,
    'Mean_Knockout': mean_knockout
})

# Sort by p-value and get top 10
top_10_genes = results_df.sort_values(['Log_Fold_Change', 'Perm_P-value'], ascending=[True, True]).head(10)

print("\nTop 10 genes by permutation p-value:")
print(top_10_genes.to_string(index=False))

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Visualize results

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### Using permuted-data based p-values

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Create volcano plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle("Permutation-based based p-values")

# Volcano plot
log_p = -np.log10(p_value_perm + 1e-10)  # Add small value to avoid log(0)
significant_mask = p_value_perm <= 0.01

ax1.scatter(fold_change[~significant_mask], log_p[~significant_mask],
           c='gray', alpha=0.5, s=20, label='Not significant')
ax1.scatter(fold_change[significant_mask], log_p[significant_mask],
           c='red', alpha=0.7, s=30, label='Significant (p ≤ 0.01)')
ax1.axhline(-np.log10(0.01), color='blue', linestyle='--', linewidth=1,
           label='p = 0.01 threshold')
ax1.set_xlabel('Log Fold Change (Knockout - Control)')
ax1.set_ylabel('-log10(Permutation P-value)')
ax1.set_title('Volcano Plot: Gene Expression Changes')
ax1.legend()
ax1.grid(True, alpha=0.3)

# P-value distribution
ax2.hist(p_value_perm, bins=50, edgecolor='black', alpha=0.7)
ax2.axvline(0.01, color='red', linestyle='--', linewidth=2,
           label='Significance threshold (0.01)')
ax2.set_xlabel('Permutation P-value')
ax2.set_ylabel('Frequency')
ax2.set_title('Distribution of Permutation P-values')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### Using ttest_ind based p-values

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Create volcano plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle("ttest_ind based p-values")

# Volcano plot
log_p = -np.log10(t_statistic_pval + 1e-10)  # Add small value to avoid log(0)
significant_mask = t_statistic_pval <= 0.01

ax1.scatter(fold_change[~significant_mask], log_p[~significant_mask],
           c='gray', alpha=0.5, s=20, label='Not significant')
ax1.scatter(fold_change[significant_mask], log_p[significant_mask],
           c='red', alpha=0.7, s=30, label='Significant (p ≤ 0.01)')
ax1.axhline(-np.log10(0.01), color='blue', linestyle='--', linewidth=1,
           label='p = 0.01 threshold')
ax1.set_xlabel('Log Fold Change (Knockout - Control)')
ax1.set_ylabel('-log10(Permutation P-value)')
ax1.set_title('Volcano Plot: Gene Expression Changes')
ax1.legend()
ax1.grid(True, alpha=0.3)

# P-value distribution
ax2.hist(t_statistic_pval, bins=50, edgecolor='black', alpha=0.7)
ax2.axvline(0.01, color='red', linestyle='--', linewidth=2,
           label='Significance threshold (0.01)')
ax2.set_xlabel('Permutation P-value')
ax2.set_ylabel('Frequency')
ax2.set_title('Distribution of Permutation P-values')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Alternative: Using all possible permutations (computationally intensive)
#
# **Note**: The code below is commented out as it's computationally intensive. With 12,870 permutations and thousands of genes, this can take significant time. Use only if needed.

# %% editable=true slideshow={"slide_type": ""} tags=[]
# OPTIONAL: Run with all possible permutations (commented out for speed)
# Warning: This will take considerable time!

# from itertools import combinations
#
# # Generate all possible combinations
# perms = list(combinations(range(16), 8))
# n_perms = len(perms)
# print(f"Total permutations: {n_perms}")
#
# # Initialize array to count extreme values
# sum_extreme = np.zeros(n_genes)
#
# for i in range(n_perms):
#     if (i + 1) % 1000 == 0:
#         print(f"Permutation: {i + 1}/{n_perms}")
#
#     group1_idx = np.array(perms[i])
#     group2_idx = np.setdiff1d(np.arange(16), group1_idx)
#
#     # Calculate t-statistics for all genes
#     for g in range(n_genes):
#         gene_data = ApoAI.iloc[g, :].values
#         perm_tstat, _ = stats.ttest_ind(
#             gene_data[group1_idx],
#             gene_data[group2_idx]
#         )
#
#         # Count if this permutation's t-stat is more extreme
#         if np.abs(t_statistic[g]) <= np.abs(perm_tstat):
#             sum_extreme[g] += 1
#
# # Calculate exact permutation p-values
# perm_p_exact = sum_extreme / n_perms
#
# print(f"\nNumber of genes significant at 0.01 level: {np.sum(perm_p_exact < 0.01)}")

# %%
