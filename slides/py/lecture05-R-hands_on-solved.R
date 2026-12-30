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
# # Lecture 5, hands-on: regression examples in R
# *(CPBS 7602: Introduction to Big Data in the Biomedical Sciences)*
#
# By __Lauren Vanderlinden__ and __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% [markdown]
# # Data setup
# - Make sure your environment has the following packages:
#   - `r-base=4.4.*`
#   - `r-essentials`
#   - `r-irkernel`
#   - `r-ggplot2=4.0.*`
#   - `r-dplyr=1.1.*`
#   - `r-tidyverse=2.0.*`
#   - `r-kableextra=1.4.*`
# - Download these files and place them somewhere (`/tmp/` folder used below):
#   - `fungalToxin.txt` from [this link](https://www.dropbox.com/scl/fi/bgmgs5vdgrhbh0fjby5al/fungalToxin.txt?rlkey=33vonkio1v3xjve1jk3ynkxmk&st=hk0h4fmj&dl=0).
#   - `AgeWould_Train.csv` from [this link](https://www.dropbox.com/scl/fi/zkv7ff955uf5t7cz6mvs5/AgeWould_Train.csv?rlkey=oh8ts8rr3mu96gf3mw9tp0uii&st=q0yuiyxz&dl=0).

# %% name="setup" tags=["remove_cell"]
rm(list=ls()) # remove any residual data sets

#knitr::opts_chunk$set(echo = FALSE)
options(dplyr.summarise.inform = FALSE)

library(ggplot2)
library(dplyr)
library(tidyverse)
library(kableExtra)

#location of data files 
# change if needed
wd <- "/tmp/"

# %% [markdown]
# ## Simple Linear Regression
#
# **Nut Fungus Example**
#
# A drug precursor molecule is extracted from a type of nut. The nuts are commonly contaminated by a fungal toxin that is difficult to remove during the purification process. We suspect that the amount of fungus (and hence toxin) depends on the rainfall at the growing site. We would like to predict toxin concentration from rainfall in order to judge whether it would be worth paying additional rental charges for relatively drier sites. We analyze the toxin content in a series of batches of nuts and we know the rainfall at the growing sites during the four months when the nuts are forming.
#
# **rainfall** is measured in centimeters per week and **toxin** is measured in micrograms per 100 grams of nut.

# %% name="read_in"
toxin <- read.table(file=paste0(wd,"fungalToxin.txt"), sep="\t", header=TRUE)

# %%
toxin

# %% results="asis"
# make a table of only the rainfall and toxin levels
# the original code is commented out below; this cell has an implementation that shows the HTML here correctly
# old code:
# ```r
# knitr::kable(toxin[,c("rain", "toxin")], row.names=FALSE, caption="Toxin Content (microgram per 100 grams) By Amount of Rainfall (cm per week)", align=rep("c",ncol(toxin))) %>%
#   kableExtra::kable_styling(bootstrap_options = c("striped", "hover", "condensed"), full_width = F)
# ```

# new code
library(IRdisplay)
library(knitr)
library(kableExtra)

# (1) Load Bootstrap CSS once per notebook so the styling works
display_html('<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@3.4.1/dist/css/bootstrap.min.css">')

# (2) Build the table as HTML
toxin_html <- knitr::kable(
  toxin[, c("rain", "toxin")],
  row.names = FALSE,
  caption = "Toxin Content (microgram per 100 grams) By Amount of Rainfall (cm per week)",
  align = rep("c", 2),
  format = "html"            # IMPORTANT in Jupyter
) |>
  kable_styling(
    bootstrap_options = c("striped", "hover", "condensed"),
    full_width = FALSE
  )

# (3) Display the HTML in the output cell
display_html(as.character(toxin_html))


# %% name="initial_plot"
ggplot(toxin, aes(x=rain, y=toxin)) + geom_point()

# %% editable=true slideshow={"slide_type": ""} tags=[]
simple_regression <- lm(toxin ~ rain, data=toxin)
summary(simple_regression)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:60378558-b83b-413d-a4bd-55d1e391532d.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:10c4fb70-f4a7-4c78-bb56-f2543b4f1f14.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:c93bafca-86bf-4b3e-9142-4a826ee588fc.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Multiple Linear Regression
#
# Let's consider having now 4 potential predictors of concentration of fungal toxin in nuts (μg per 100g).
# 1. rain - average amount of rainfall in cm per week
# 2. noon_temp - average temperature (degrees Celsius) at noon
# 3. sunshine - average number of hours per day of sunshine
# 4. wind_speed - average wind speed in km per hour

# %% results="asis"
# make a table with ALL variables
# the original code is commented out below; this cell has an implementation that shows the HTML here correctly
# old code:
# ```r
# knitr::kable(toxin, row.names=FALSE, caption="Multiple Predictors of Toxin Content (microgram per 100 grams)", align=rep("c",ncol(toxin))) %>%
#   kableExtra::kable_styling(bootstrap_options = c("striped", "hover", "condensed"), full_width = F)
# ```

# new code
library(IRdisplay)
library(knitr)
library(kableExtra)

# (1) Load Bootstrap CSS once per notebook so the styling works
display_html('<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@3.4.1/dist/css/bootstrap.min.css">')

# (2) Build the table as HTML
toxin_html <- knitr::kable(
  toxin,
  row.names = FALSE,
  caption = "Multiple Predictors of Toxin Content (microgram per 100 grams)",
  align = rep("c",ncol(toxin)),
  format = "html"            # IMPORTANT in Jupyter
) |>
  kable_styling(
    bootstrap_options = c("striped", "hover", "condensed"),
    full_width = FALSE
  )

# (3) Display the HTML in the output cell
display_html(as.character(toxin_html))


# %% editable=true slideshow={"slide_type": ""} tags=[]
multiple_regression <- lm(toxin ~ rain + noon_temp + sunshine + wind_speed, data=toxin)
summary(multiple_regression)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:0c56d19f-09c5-43fa-91f3-af584ba99718.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:a1acb713-9168-43f8-a426-4aa33cb6adac.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Model fit in Multiple Regression

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:b2d48290-fa78-4072-a529-da605c99b089.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:a58660ac-e6ee-4935-b0d3-53448862ddd8.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Multiple Regression with Interaction

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:eafa93c4-931d-4e0b-8306-9d1e7f07494c.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:71fab48d-a060-4168-96d1-14060e101efd.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Say we have some prior information that the effect of rainfall on toxin levels is dependent on the temperature (as measured at noon time).  We would put this into the model as an interaction term between rainfall and the noon temperature.  

# %% editable=true slideshow={"slide_type": ""} tags=[]
toxin$temp_binary <- ifelse(toxin$noon_temp>median(toxin$noon_temp), 1, 0)
interaction_regression <- lm(toxin ~ rain*temp_binary, data=toxin)
summary(interaction_regression)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:ecb8ced4-3705-4b22-bb95-e7ac77923d65.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:8fae9298-f7e1-4a7a-9809-b927e0c7d082.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Logistic Regression

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:c30386b4-2ae4-4755-9b2d-f7c5a00eab27.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:082ded44-965e-44e2-b13b-beab8c4c8e7a.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:8e72db68-7227-43dc-9ef8-1034d5fa5754.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:569f05e3-8ba1-4147-a43f-5cacd242b455.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:d82d87bf-f741-4e12-8f02-b66a4eba84b3.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# A questionnaire has been used to gather demographics data from some pharmacists, the data include their age and gender. 
#
# It also asked ‘Would you personally be happy to provide training in the use of the App? (Yes/No)’
#
# We are concerned with the influence of age on pharmacists’ willingness to train patients in use of a phone App.

# %% editable=true slideshow={"slide_type": ""} tags=[]
willing = read.table(file=paste0(wd,"AgeWould_Train.csv"),sep=",",header=TRUE)

# %%
dim(willing)

# %%
head(willing)

# %% results="asis"
# make a table with ALL variables
# the original code is commented out below; this cell has an implementation that shows the HTML here correctly
# old code:
# ```r
# knitr::kable(head(willing,10), row.names=FALSE, caption="10 example observations from study about pharmacists willingness to train patients on device", align=rep("c",ncol(willing))) %>%
#   kableExtra::kable_styling(bootstrap_options = c("striped", "hover", "condensed"), full_width = F)
# ```

# new code
library(IRdisplay)
library(knitr)
library(kableExtra)

# (1) Load Bootstrap CSS once per notebook so the styling works
display_html('<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@3.4.1/dist/css/bootstrap.min.css">')

# (2) Build the table as HTML
toxin_html <- knitr::kable(
  head(willing, 10),
  row.names = FALSE,
  caption = "10 example observations from study about pharmacists willingness to train patients on device",
  align=rep("c",ncol(willing)),
  format = "html"            # IMPORTANT in Jupyter
) |>
  kable_styling(
    bootstrap_options = c("striped", "hover", "condensed"),
    full_width = FALSE
  )

# (3) Display the HTML in the output cell
display_html(as.character(toxin_html))


# %% editable=true slideshow={"slide_type": ""} tags=[]
log_mod <- glm(Would_train ~ Age + Gender, data=willing, family = "binomial")
summary(log_mod)

# %% editable=true slideshow={"slide_type": ""} tags=[]
# get odds ratios and their confidence intervals
exp(cbind(coef(log_mod),confint(log_mod)))
# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ![image.png](attachment:3f0be1a8-5cbb-45be-8c9d-e34f2cc1e269.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
#
