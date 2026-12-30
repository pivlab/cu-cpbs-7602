# -*- coding: utf-8 -*-
# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: all,-execution,-papermill,-trusted
#     notebook_metadata_filter: -jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .R
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: R
#     language: R
#     name: ir
# ---

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Lecture 4: Statistical Testing - Hands-on Exercises (R version)
#
# In this hands-on exercise, you'll apply the statistical testing concepts learned in the lecture.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Setup

# %% tags=["remove_cell"] editable=true slideshow={"slide_type": ""}
rm(list=ls())  # remove any residual data sets

library(ggplot2)
library(dplyr)
library(pwr)  # for power analysis

# Set seed for reproducibility
set.seed(123)

# %% editable=true slideshow={"slide_type": ""} tags=[]
# load libraries

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 1: Blood Pressure Clinical Trial
#
# Analyze data from a clinical trial testing a new blood pressure medication.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 1.1 Load and Explore Data

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Load the data
bp_data <- read.csv('_datasets/blood_pressure_trial.csv')

# Display first few rows
print(head(bp_data))
cat("\nDataset shape:", nrow(bp_data), "x", ncol(bp_data), "\n")
cat("\nGroups:\n")
print(table(bp_data$group))

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 1.2 Visualize the Data

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Create boxplot
ggplot(bp_data, aes(x = group, y = systolic_bp)) +
  geom_boxplot() +
  labs(title = "Systolic Blood Pressure by Group",
       y = "Systolic BP (mmHg)",
       x = "Group") +
  theme_minimal()

# Summary statistics
cat("\nSummary statistics by group:\n")
bp_data %>%
  group_by(group) %>%
  summarise(
    count = n(),
    mean = mean(systolic_bp),
    sd = sd(systolic_bp),
    min = min(systolic_bp),
    Q1 = quantile(systolic_bp, 0.25),
    median = median(systolic_bp),
    Q3 = quantile(systolic_bp, 0.75),
    max = max(systolic_bp)
  ) %>%
  print()

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 1.3 Check Assumptions
#
# Before performing a t-test, check if data is approximately normal.

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Shapiro-Wilk test for normality
control_bp <- bp_data$systolic_bp[bp_data$group == "control"]
treatment_bp <- bp_data$systolic_bp[bp_data$group == "treatment"]

shapiro_control <- shapiro.test(control_bp)
shapiro_treatment <- shapiro.test(treatment_bp)

cat("Shapiro-Wilk Test for Normality:\n")
cat(sprintf("Control:   W=%.4f, p=%.4f\n", shapiro_control$statistic, shapiro_control$p.value))
cat(sprintf("Treatment: W=%.4f, p=%.4f\n", shapiro_treatment$statistic, shapiro_treatment$p.value))
cat("\n")

if (shapiro_control$p.value > 0.05 && shapiro_treatment$p.value > 0.05) {
  cat("✅ Both groups appear normally distributed (p > 0.05)\n")
} else {
  cat("⚠️  Data may not be normal\n")
}

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 1.4 Perform Independent T-test

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Independent samples t-test
t_test_result <- t.test(treatment_bp, control_bp, var.equal = TRUE)

cat(paste(rep("=", 50), collapse=""), "\n")
cat("INDEPENDENT SAMPLES T-TEST\n")
cat(paste(rep("=", 50), collapse=""), "\n")
cat(sprintf("t-statistic: %.3f\n", t_test_result$statistic))
cat(sprintf("p-value: %.6f\n", t_test_result$p.value))
cat("\n")

if (t_test_result$p.value < 0.05) {
  cat("✅ SIGNIFICANT (p < 0.05)\n")
  cat("The treatment significantly reduces blood pressure\n")
} else {
  cat("❌ NOT SIGNIFICANT (p >= 0.05)\n")
}

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 1.5 Calculate Effect Size (Cohen's d)

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
# Cohen's d
pooled_std <- sqrt((sd(treatment_bp)^2 + sd(control_bp)^2) / 2)
cohens_d <- (mean(treatment_bp) - mean(control_bp)) / pooled_std

cat(sprintf("Cohen's d: %.3f\n", cohens_d))
cat("\n")

if (abs(cohens_d) < 0.2) {
  cat("Effect size: Small\n")
} else if (abs(cohens_d) < 0.5) {
  cat("Effect size: Small to Medium\n")
} else if (abs(cohens_d) < 0.8) {
  cat("Effect size: Medium to Large\n")
} else {
  cat("Effect size: Large\n")
}

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 1.6 Power Analysis
#
# What was the statistical power of this study?

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
alpha <- 0.05
n_per_group <- length(treatment_bp)

# Calculate achieved power
power_result <- pwr.t.test(n = n_per_group, d = abs(cohens_d),
                           sig.level = alpha, type = "two.sample",
                           alternative = "two.sided")

cat(sprintf("Achieved statistical power: %.2f%%\n", power_result$power * 100))
cat("\n")

# How many subjects needed for 80% power?
required_n_result <- pwr.t.test(d = abs(cohens_d), sig.level = alpha,
                                power = 0.80, type = "two.sample",
                                alternative = "two.sided")

cat(sprintf("Sample size needed per group for 80%% power: %.0f\n", ceiling(required_n_result$n)))

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 2: Genetic Association Study
#
# Test whether SNP genotypes are associated with disease status.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 2.1 Load SNP Data

# %% tags=["remove_output"] editable=true slideshow={"slide_type": ""}
snp_data <- read.csv('../_datasets/snp_disease.csv')
print(head(snp_data))
cat(sprintf("\nSample size: %d\n", nrow(snp_data)))
cat(sprintf("Cases: %d\n", sum(snp_data$disease_status == "case")))
cat(sprintf("Controls: %d\n", sum(snp_data$disease_status == "control")))

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### 2.2 Test SNP1 Association

# %% tags=["remove_output"]
# Create contingency table
contingency <- table(snp_data$disease_status, snp_data$SNP1)
cat("Contingency Table: SNP1\n")
print(contingency)
cat("\n")

# Chi-square test
chi_test <- chisq.test(contingency)
cat(sprintf("Chi-square: %.3f, df=%d, p=%.6f\n",
            chi_test$statistic, chi_test$parameter, chi_test$p.value))

if (chi_test$p.value < 0.05) {
  cat("✅ SNP1 is significantly associated with disease\n")
} else {
  cat("❌ No significant association\n")
}

# %% [markdown]
# ### 2.3 Test All 10 SNPs - Multiple Testing Preview!
#
# This previews the multiple testing problem we'll cover in Lecture 12.

# %% tags=["remove_output"]
# Test all SNPs
results <- data.frame()

for (snp_num in 1:10) {
  snp_col <- paste0("SNP", snp_num)
  ct <- table(snp_data$disease_status, snp_data[[snp_col]])
  chi_test <- chisq.test(ct)

  results <- rbind(results, data.frame(
    SNP = snp_col,
    chi2 = as.numeric(chi_test$statistic),
    p_value = chi_test$p.value
  ))
}

results$significant <- results$p_value < 0.05

print(results)
cat(sprintf("\nNumber of 'significant' SNPs (p < 0.05): %d\n", sum(results$significant)))
cat("\n")
cat("⚠️  MULTIPLE TESTING PROBLEM:\n")
cat("If all 10 SNPs were null (no association), we'd expect\n")
cat(sprintf("%.1f false positives by chance alone!\n", 10 * 0.05))
cat("\nThis is why we need multiple testing corrections (Lecture 12)!\n")

# %% [markdown]
# ## Exercise 3: Paired Data Analysis
#
# Analyze pre/post anxiety treatment data.

# %% [markdown]
# ### 3.1 Load Anxiety Data

# %% tags=["remove_output"]
anxiety_data <- read.csv('../_datasets/anxiety_treatment.csv')
print(head(anxiety_data, 10))
cat(sprintf("\nSample size: %d\n", nrow(anxiety_data)))

# %% [markdown]
# ### 3.2 Visualize Paired Data

# %% tags=["remove_output"]
# Create plot data for individual trajectories
plot_data <- anxiety_data %>%
  mutate(id = row_number()) %>%
  tidyr::pivot_longer(cols = c(pre_treatment, post_treatment),
                      names_to = "timepoint",
                      values_to = "anxiety_score") %>%
  mutate(timepoint = factor(timepoint, levels = c("pre_treatment", "post_treatment"),
                           labels = c("Pre", "Post")))

# Plot 1: Individual trajectories
p1 <- ggplot(plot_data, aes(x = timepoint, y = anxiety_score, group = id)) +
  geom_line(alpha = 0.3, color = "gray") +
  geom_point(alpha = 0.3, color = "gray") +
  stat_summary(aes(group = 1), fun = mean, geom = "line",
               color = "red", size = 1.5) +
  stat_summary(aes(group = 1), fun = mean, geom = "point",
               color = "red", size = 4) +
  labs(title = "Individual Trajectories",
       x = "",
       y = "Anxiety Score") +
  theme_minimal()

# Plot 2: Distribution of differences
differences <- anxiety_data$pre_treatment - anxiety_data$post_treatment
diff_df <- data.frame(diff = differences)

p2 <- ggplot(diff_df, aes(x = diff)) +
  geom_histogram(bins = 12, fill = "lightblue", color = "black", alpha = 0.7) +
  geom_vline(xintercept = mean(differences), color = "red",
             linetype = "dashed", size = 1,
             aes(linetype = sprintf("Mean = %.2f", mean(differences)))) +
  geom_vline(xintercept = 0, color = "black", linetype = "dotted") +
  labs(title = "Distribution of Differences",
       x = "Difference (Pre - Post)",
       y = "Count") +
  theme_minimal()

# Display plots
gridExtra::grid.arrange(p1, p2, ncol = 2)

# %% [markdown]
# ### 3.3 Perform Paired T-test

# %% tags=["remove_output"]
# Paired t-test
t_paired <- t.test(anxiety_data$pre_treatment, anxiety_data$post_treatment,
                   paired = TRUE)

# Effect size
mean_diff <- mean(differences)
sd_diff <- sd(differences)
cohens_d <- mean_diff / sd_diff

cat(paste(rep("=", 50), collapse=""), "\n")
cat("PAIRED T-TEST\n")
cat(paste(rep("=", 50), collapse=""), "\n")
cat(sprintf("Mean difference: %.2f\n", mean_diff))
cat(sprintf("t-statistic: %.3f\n", t_paired$statistic))
cat(sprintf("p-value: %.6f\n", t_paired$p.value))
cat(sprintf("Cohen's d: %.3f\n", cohens_d))
cat("\n")

if (t_paired$p.value < 0.05) {
  cat("✅ SIGNIFICANT: Anxiety decreased after treatment\n")
} else {
  cat("❌ NOT SIGNIFICANT\n")
}

# %% [markdown]
# ### 3.4 Why Paired vs Independent?

# %% tags=["remove_output"]
# What if we incorrectly used independent t-test?
t_wrong <- t.test(anxiety_data$pre_treatment, anxiety_data$post_treatment,
                  paired = FALSE, var.equal = TRUE)

cat("Comparison: Paired vs Independent T-test\n")
cat(sprintf("Paired t-test:      t=%.3f, p=%.6f\n", t_paired$statistic, t_paired$p.value))
cat(sprintf("Independent t-test: t=%.3f, p=%.6f\n", t_wrong$statistic, t_wrong$p.value))
cat("\n")
cat("Paired test is MORE powerful because it accounts for\n")
cat("individual differences (same subjects measured twice)\n")

# %% [markdown]
# ## Exercise 4: Bayesian vs Frequentist (Optional)
#
# Compare Bayesian credible interval to frequentist confidence interval.

# %% [markdown]
# ### 4.1 Scenario
#
# Treatment success: 7 out of 10 patients improved.
#
# What's the success rate?

# %% tags=["remove_output"]
successes <- 7
trials <- 10
observed_rate <- successes / trials

cat(sprintf("Observed success rate: %.0f%% (%d/%d)\n",
            observed_rate * 100, successes, trials))

# %% [markdown]
# ### 4.2 Frequentist Confidence Interval

# %% tags=["remove_output"]
# Binomial test gives exact confidence interval
binom_test <- binom.test(successes, trials, conf.level = 0.95)

cat("FREQUENTIST 95% CONFIDENCE INTERVAL:\n")
cat(sprintf("[%.3f, %.3f]\n", binom_test$conf.int[1], binom_test$conf.int[2]))
cat("\n")
cat("Interpretation: If we repeated this experiment many times,\n")
cat("95% of confidence intervals would contain the true success rate\n")

# %% [markdown]
# ### 4.3 Bayesian Credible Interval

# %% tags=["remove_output"]
# Bayesian with uniform prior Beta(1,1)
# Posterior: Beta(successes+1, failures+1)
posterior_a <- successes + 1
posterior_b <- (trials - successes) + 1

# 95% credible interval
credible_interval <- qbeta(c(0.025, 0.975), posterior_a, posterior_b)

cat("BAYESIAN 95% CREDIBLE INTERVAL:\n")
cat(sprintf("[%.3f, %.3f]\n", credible_interval[1], credible_interval[2]))
cat("\n")
cat("Interpretation: There's a 95% probability that the true\n")
cat("success rate is in this interval\n")

# %% [markdown]
# ### 4.4 Visualize Both Approaches

# %% tags=["remove_output"]
theta <- seq(0, 1, length.out = 1000)

# Bayesian posterior
posterior_pdf <- dbeta(theta, posterior_a, posterior_b)

# Create data frame for plotting
plot_df <- data.frame(theta = theta, posterior = posterior_pdf)

# Plot
ggplot(plot_df, aes(x = theta, y = posterior)) +
  geom_line(color = "red", size = 1.5, aes(linetype = "Bayesian Posterior")) +
  geom_vline(xintercept = observed_rate, color = "green",
             linetype = "dotted", size = 1) +
  annotate("rect", xmin = binom_test$conf.int[1], xmax = binom_test$conf.int[2],
           ymin = 0, ymax = Inf, alpha = 0.2, fill = "blue") +
  annotate("rect", xmin = credible_interval[1], xmax = credible_interval[2],
           ymin = 0, ymax = Inf, alpha = 0.2, fill = "red") +
  labs(title = "Bayesian vs Frequentist Inference",
       x = "Success Rate (θ)",
       y = "Probability Density") +
  theme_minimal() +
  theme(legend.position = "bottom")

cat("\nNote: With uniform prior and moderate sample size,\n")
cat("Bayesian and frequentist intervals are very similar!\n")

# %% [markdown]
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
