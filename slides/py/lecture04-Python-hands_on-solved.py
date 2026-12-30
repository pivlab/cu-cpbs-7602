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

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Lecture 4: Statistical Testing - Hands-on Exercises
#
# In this hands-on exercise, you'll apply the statistical testing concepts learned in the lecture.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Setup

# %% editable=true slideshow={"slide_type": ""} tags=[]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.power import tt_solve_power

plt.rcParams["figure.figsize"] = [10, 5]

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 1: Blood Pressure Clinical Trial
#
# Analyze data from a clinical trial testing a new blood pressure medication.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 1.1 Load and Explore Data

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Load the data
bp_data = pd.read_csv('_datasets/blood_pressure_trial.csv')

# Display first few rows
print(bp_data.head())
print(f"\nDataset shape: {bp_data.shape}")
print(f"\nGroups: {bp_data['group'].value_counts()}")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 1.2 Visualize the Data

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Create boxplot
plt.figure(figsize=(8, 5))
sns.boxplot(data=bp_data, x='group', y='systolic_bp')
plt.title('Systolic Blood Pressure by Group')
plt.ylabel('Systolic BP (mmHg)')
plt.show()

# Summary statistics
print(bp_data.groupby('group')['systolic_bp'].describe())

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 1.3 Check Assumptions
#
# Before performing a t-test, check if data is approximately normal.

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Shapiro-Wilk test for normality
control_bp = bp_data[bp_data['group'] == 'control']['systolic_bp']
treatment_bp = bp_data[bp_data['group'] == 'treatment']['systolic_bp']

stat_control, p_control = stats.shapiro(control_bp)
stat_treatment, p_treatment = stats.shapiro(treatment_bp)

print("Shapiro-Wilk Test for Normality:")
print(f"Control:   W={stat_control:.4f}, p={p_control:.4f}")
print(f"Treatment: W={stat_treatment:.4f}, p={p_treatment:.4f}")
print()
if p_control > 0.05 and p_treatment > 0.05:
    print("✅ Both groups appear normally distributed (p > 0.05)")
else:
    print("⚠️  Data may not be normal")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 1.4 Perform Independent T-test

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Independent samples t-test
t_stat, p_value = stats.ttest_ind(treatment_bp, control_bp)

print("="*50)
print("INDEPENDENT SAMPLES T-TEST")
print("="*50)
print(f"t-statistic: {t_stat:.3f}")
print(f"p-value: {p_value:.6f}")
print()
if p_value < 0.05:
    print("✅ SIGNIFICANT (p < 0.05)")
    print("The treatment significantly reduces blood pressure")
else:
    print("❌ NOT SIGNIFICANT (p >= 0.05)")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 1.5 Calculate Effect Size (Cohen's d)

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Cohen's d
pooled_std = np.sqrt((treatment_bp.std()**2 + control_bp.std()**2) / 2)
cohens_d = (treatment_bp.mean() - control_bp.mean()) / pooled_std

print(f"Cohen's d: {cohens_d:.3f}")
print()
if abs(cohens_d) < 0.2:
    print("Effect size: Small")
elif abs(cohens_d) < 0.5:
    print("Effect size: Small to Medium")
elif abs(cohens_d) < 0.8:
    print("Effect size: Medium to Large")
else:
    print("Effect size: Large")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 1.6 Power Analysis
#
# What was the statistical power of this study?

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
from statsmodels.stats.power import ttest_power

alpha = 0.05
n_per_group = len(treatment_bp)

# Calculate achieved power
achieved_power = ttest_power(abs(cohens_d), n_per_group, alpha, alternative='two-sided')
print(f"Achieved statistical power: {achieved_power:.2%}")
print()

# How many subjects needed for 80% power?
required_n = tt_solve_power(effect_size=abs(cohens_d), alpha=alpha,
                            power=0.80, alternative='two-sided')
print(f"Sample size needed per group for 80% power: {np.ceil(required_n):.0f}")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 2: Genetic Association Study
#
# Test whether SNP genotypes are associated with disease status.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 2.1 Load SNP Data

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
snp_data = pd.read_csv('_datasets/snp_disease.csv')
print(snp_data.head())
print(f"\nSample size: {len(snp_data)}")
print(f"Cases: {(snp_data['disease_status'] == 'case').sum()}")
print(f"Controls: {(snp_data['disease_status'] == 'control').sum()}")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 2.2 Test SNP1 Association

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Create contingency table
contingency = pd.crosstab(snp_data['disease_status'], snp_data['SNP1'])
print("Contingency Table: SNP1")
print(contingency)
print()

# Chi-square test
chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
print(f"Chi-square: {chi2:.3f}, df={dof}, p={p_value:.6f}")
if p_value < 0.05:
    print("✅ SNP1 is significantly associated with disease")
else:
    print("❌ No significant association")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 2.3 Test All 10 SNPs - Multiple Testing Preview!
#
# This previews the multiple testing problem we'll cover in Lecture 12.

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Test all SNPs
results = []
for snp_num in range(1, 11):
    snp_col = f'SNP{snp_num}'
    ct = pd.crosstab(snp_data['disease_status'], snp_data[snp_col])
    chi2, p_val, dof, exp = stats.chi2_contingency(ct)
    results.append({'SNP': snp_col, 'chi2': chi2, 'p_value': p_val})

results_df = pd.DataFrame(results)
results_df['significant'] = results_df['p_value'] < 0.05

print(results_df)
print(f"\nNumber of 'significant' SNPs (p < 0.05): {results_df['significant'].sum()}")
print()
print("⚠️  MULTIPLE TESTING PROBLEM:")
print(f"If all 10 SNPs were null (no association), we'd expect")
print(f"{10 * 0.05:.1f} false positives by chance alone!")
print("\nThis is why we need multiple testing corrections (Lecture 12)!")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 3: Paired Data Analysis
#
# Analyze pre/post anxiety treatment data.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 3.1 Load Anxiety Data

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
anxiety_data = pd.read_csv('_datasets/anxiety_treatment.csv')
print(anxiety_data.head(10))
print(f"\nSample size: {len(anxiety_data)}")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 3.2 Visualize Paired Data

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Individual trajectories
for i in range(len(anxiety_data)):
    axes[0].plot([0, 1],
                [anxiety_data.loc[i, 'pre_treatment'],
                 anxiety_data.loc[i, 'post_treatment']],
                'o-', alpha=0.3, color='gray')
axes[0].plot([0, 1],
            [anxiety_data['pre_treatment'].mean(),
             anxiety_data['post_treatment'].mean()],
            'ro-', linewidth=3, markersize=10, label='Mean')
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(['Pre', 'Post'])
axes[0].set_ylabel('Anxiety Score')
axes[0].set_title('Individual Trajectories')
axes[0].legend()

# Distribution of differences
differences = anxiety_data['pre_treatment'] - anxiety_data['post_treatment']
axes[1].hist(differences, bins=12, edgecolor='black', alpha=0.7)
axes[1].axvline(differences.mean(), color='red', linestyle='--', linewidth=2,
               label=f'Mean = {differences.mean():.2f}')
axes[1].axvline(0, color='black', linestyle=':', label='No change')
axes[1].set_xlabel('Difference (Pre - Post)')
axes[1].set_title('Distribution of Differences')
axes[1].legend()

plt.tight_layout()
plt.show()

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 3.3 Perform Paired T-test

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Paired t-test
t_stat, p_value = stats.ttest_rel(anxiety_data['pre_treatment'],
                                   anxiety_data['post_treatment'])

# Effect size
mean_diff = differences.mean()
sd_diff = differences.std()
cohens_d = mean_diff / sd_diff

print("="*50)
print("PAIRED T-TEST")
print("="*50)
print(f"Mean difference: {mean_diff:.2f}")
print(f"t-statistic: {t_stat:.3f}")
print(f"p-value: {p_value:.6f}")
print(f"Cohen's d: {cohens_d:.3f}")
print()
if p_value < 0.05:
    print("✅ SIGNIFICANT: Anxiety decreased after treatment")
else:
    print("❌ NOT SIGNIFICANT")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 3.4 Why Paired vs Independent?

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# What if we incorrectly used independent t-test?
t_wrong, p_wrong = stats.ttest_ind(anxiety_data['pre_treatment'],
                                   anxiety_data['post_treatment'])

print("Comparison: Paired vs Independent T-test")
print(f"Paired t-test:      t={t_stat:.3f}, p={p_value:.6f}")
print(f"Independent t-test: t={t_wrong:.3f}, p={p_wrong:.6f}")
print()
print("Paired test is MORE powerful because it accounts for")
print("individual differences (same subjects measured twice)")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 4: Bayesian vs Frequentist (Optional)
#
# Compare Bayesian credible interval to frequentist confidence interval.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 4.1 Scenario
#
# Treatment success: 7 out of 10 patients improved.
#
# What's the success rate?

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
from scipy.stats import beta as beta_dist

successes = 7
trials = 10
observed_rate = successes / trials

print(f"Observed success rate: {observed_rate:.1%} ({successes}/{trials})")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 4.2 Frequentist Confidence Interval

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Wilson score interval (better than normal approximation for small n)
from statsmodels.stats.proportion import proportion_confint

ci_low, ci_high = proportion_confint(successes, trials, alpha=0.05, method='wilson')

print("FREQUENTIST 95% CONFIDENCE INTERVAL:")
print(f"[{ci_low:.3f}, {ci_high:.3f}]")
print()
print("Interpretation: If we repeated this experiment many times,")
print("95% of confidence intervals would contain the true success rate")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 4.3 Bayesian Credible Interval

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Bayesian with uniform prior Beta(1,1)
# Posterior: Beta(successes+1, failures+1)
posterior_a = successes + 1
posterior_b = (trials - successes) + 1

credible_low, credible_high = beta_dist.interval(0.95, posterior_a, posterior_b)

print("BAYESIAN 95% CREDIBLE INTERVAL:")
print(f"[{credible_low:.3f}, {credible_high:.3f}]")
print()
print("Interpretation: There's a 95% probability that the true")
print("success rate is in this interval")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 4.4 Visualize Both Approaches

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
theta = np.linspace(0, 1, 1000)

# Bayesian posterior
posterior_pdf = beta_dist.pdf(theta, posterior_a, posterior_b)

# Plot
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(theta, posterior_pdf, 'r-', linewidth=2, label='Bayesian Posterior')
ax.axvline(observed_rate, color='green', linestyle=':', linewidth=2,
          label=f'Observed: {observed_rate:.1%}')
ax.axvspan(ci_low, ci_high, alpha=0.2, color='blue',
          label=f'Frequentist CI [{ci_low:.2f}, {ci_high:.2f}]')
ax.axvspan(credible_low, credible_high, alpha=0.2, color='red',
          label=f'Bayesian CI [{credible_low:.2f}, {credible_high:.2f}]')
ax.set_xlabel('Success Rate (θ)')
ax.set_ylabel('Probability Density')
ax.set_title('Bayesian vs Frequentist Inference')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("\nNote: With uniform prior and moderate sample size,")
print("Bayesian and frequentist intervals are very similar!")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Summary
#
# You've now practiced:
# * ✅ Independent t-tests with effect sizes and power analysis
# * ✅ Checking assumptions (normality)
# * ✅ Chi-square tests for categorical associations
# * ✅ Previewed the multiple testing problem (Lecture 12!)
# * ✅ Paired t-tests and why pairing matters
# * ✅ Compared Bayesian vs frequentist approaches
#
# These skills are foundational for:
# * Analyzing biomedical data
# * Understanding Lecture 12 (multiple testing corrections)
# * Reading scientific literature critically

# %% editable=true slideshow={"slide_type": ""} tags=[]
