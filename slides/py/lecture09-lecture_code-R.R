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

# %% [markdown] colab_type="text" editable=true id="i_f5u2x9nn6I" slideshow={"slide_type": ""} tags=[]
# <style type="text/css">
# .reveal h1 {
#     font-size: 2em;
# }
# </style>
#
# ![cu_logo.png](attachment:92529bb8-d574-495a-8bbc-d55dcf728b9a.png)
#
# # Lecture 9, hands-on: multiple testing
# *(CPBS 7602: Introduction to Big Data in the Biomedical Sciences)*
#
# By __Lauren Vanderlinden__ and __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Data setup
# - Make sure your environment has the following packages:
#   - `r-base=4.4.*`
#   - `r-essentials`
#   - `r-irkernel`
#   - `r-ggplot2=4.0.*`
#   - `r-dplyr=1.1.*`
#   - `r-tidyverse=2.0.*`
#   - `r-kableextra=1.4.*`

# %% tags=["remove_cell"] editable=true slideshow={"slide_type": ""}
rm(list=ls())

library(ggplot2)
library(dplyr)
library(tidyverse)
library(kableExtra)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Multiple Testing 
#
# ### Null Hypothesis 
#
# If the null hypothesis is true and there are no true differences in our populations, what would the distributions of p-values look like?

# %% editable=true slideshow={"slide_type": ""} tags=[]

# simulated data for a 2-sample t-test
ngenes <- 5000
nsamples <- 5

pvals.null <- apply(as.matrix(1:ngenes), 
               1, function(a) 
                 t.test(rnorm(n = nsamples),
                   rnorm(n = nsamples), 
                    var.equal = TRUE)$p.value)


ggplot(as.data.frame(pvals.null), aes(x = pvals.null)) +
  geom_histogram(binwidth = 0.05, color = "black", fill = "darkred") +
  labs(title = "Histogram of p-values No True Effect",
       x = "p-values") +
  theme_minimal(base_size=16)


# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Alternative Hypothesis 
#
# If the alternative hypothesis is true and there are true differences in our populations, what would the distributions of p-values look like?
#

# %% editable=true slideshow={"slide_type": ""} tags=[]
# simulated data for a 2-sample t-test
ngenes <- 5000
nsamples <- 5
effectsize <- 1

pvals <- apply(as.matrix(1:ngenes), 
               1, function(a) 
                 t.test(rnorm(n = nsamples),
                   rnorm(n = nsamples, mean=effectsize), 
                    var.equal = TRUE)$p.value)

ggplot(as.data.frame(pvals), aes(x = pvals)) +
  geom_histogram(binwidth = 0.05, color = "black", fill = "steelblue") +
  labs(title = "Histogram of p-values True Effect Size of 2",
       x = "p-values") +
  theme_minimal(base_size=16)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Q-Q Plots

# %% editable=true slideshow={"slide_type": ""} tags=[]
# get a mix of p-values where 15% come from true effect and 85% null  
pvals.mix <- c(sample(x=pvals, size=0.05*ngenes), 
               sample(x=pvals.null, size=0.95*ngenes))

# Order you p-values 
pvals.mix <- pvals.mix[order(pvals.mix)]

# Calculate theoretical quantiles
n <- length(pvals.mix)
theoretical_quantiles <- -log10((1:n) / n)

# Create QQ plot
ggplot(data = NULL, aes(x = theoretical_quantiles, y = -log10(pvals.mix))) +
  geom_point(color = "blue") +
  geom_abline(intercept = 0, slope = 1, color = "red", linetype = "dashed") +
  labs(x = "Theoretical Quantiles",
       y = "Observed -log10(P-values)",
       title = "QQ Plot: Mix of True/Null Effect") +
  theme_minimal()+
   theme(text=element_text(size=20))+
  geom_vline(xintercept = median(theoretical_quantiles), color = "red", size=0.5)


median(theoretical_quantiles)
median(-log10(pvals.mix))

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Genomic Inflation Factor 
#

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:2a3c0939-8b4d-4d10-bab9-147fa1cbc3fb.png)

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Function to calculate lambda
getLambda = function(pvals){
  chisq <- qchisq(1-pvals,1)
  #Calculate lambda gc (λgc)
  lambda = median(chisq)/qchisq(0.5,1)
  return(lambda)
}


getLambda(pvals.mix)

# %% editable=true slideshow={"slide_type": ""} tags=[]
