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
# # Lecture 9, hands-on: permutations
# *(CPBS 7602: Introduction to Big Data in the Biomedical Sciences)*
#
# By __Lauren Vanderlinden__ and __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Setup
# - Make sure your environment has the following packages:
#   - `r-base=4.4.*`
#   - `r-essentials`
#   - `r-irkernel`
#   - `r-ggplot2=4.0.*`
#   - `r-ggpubr=0.6.*`
#   - `r-gtools=3.9.*`
# - Download these files and place them somewhere (`/tmp/` folder used below):
#   - `permutations_arraydata.txt` from [this link](https://www.dropbox.com/scl/fi/e4si92dnroq2dnzkjdx84/permutations_arraydata.txt?rlkey=7g0xu530c9avhqkf2i8vrmr1d&st=uyc6w3v1&dl=0).
#   - `permutations_genenames.txt` from [this link](https://www.dropbox.com/scl/fi/ving1wxzsmydkq95gvlno/permutations_genenames.txt?rlkey=6grtzbitwlzbfgqy9uhgezcku&st=vpn4859h&dl=0).

# %% name="setup" tags=["remove_cell"] editable=true slideshow={"slide_type": ""}
rm(list=ls())

library(ggplot2)
library(ggpubr)
library(gtools)
# library(Qtools)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Example 1: GRE Scores Between 20 Years 
#
# GRE score data was collected over 2 different years (2000 and 2020) to test our main research question: have GRE scores changed significantly over 20 years?     
#

# %% editable=true slideshow={"slide_type": ""} tags=[]
# create mock example data on GRE scores
year1 = c(500, 450, 600, 700, 550, 551, 552)
year2 = c(560, 460, 620, 720, 540, 600, 750)

# %% editable=true slideshow={"slide_type": ""} tags=[]
#plot the data
 ggboxplot(
  data.frame(score = c(year1, year2), year = c(rep("2000", length(year1)), rep("2020", length(year2)))), 
   x = "year", y = "score", palette = "jco", color = "year", add = "jitter")

# %% editable=true slideshow={"slide_type": ""} tags=[]
#run the test 
t.test(year1, year2)

# %% editable=true slideshow={"slide_type": ""} tags=[]
#pvalue
2 * pt(-1.0218, 12, lower.tail = T)

# %% editable=true slideshow={"slide_type": ""} tags=[]
# permutation test
pool_data = c(year1, year2)
m = length(year1)
n = length(year2)

# set a seed for reproducibility
set.seed(7602) 
B = 10^3
perms = combinations(14,7) 
labels = 1:14
perm_t = c()
 
 for (i in 1: B){
   
   if(i %% 20 == 0){
     cat(paste0("iteration: ", i, "\n"))
   }
   # we can use the shuffled labels from the combinations() function
   #group1 = perms[i,]
   #group2 = labels[-group1]
   
   # OR alternatively, you can use the sample() function
   
   group1  = sample(m+n, m, replace = FALSE)
   
   perm_t[i] = t.test(pool_data[group1], pool_data[-group1])$statistic
  }

# %% name="example1" editable=true slideshow={"slide_type": ""} tags=[]
# histogram

ggplot(data = data.frame(perm_t), aes(x = perm_t)) + geom_histogram() + xlab("Permutation test statistics")+
  geom_vline(xintercept = t.test(year1, year2)$statistic , color = "red", linetype="dotted", size = 1)+
  theme_bw()

n_extreme = sum(abs(perm_t) > abs(t.test(year1, year2)$statistic))
n_extreme / B

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Example 2: Apolipoprotein AI and Liver Expression in Mice
#
# We are interested in testing whether there are genes that are differentially expressed between the control and knock-out group for each gene. Obtain the p-values from a two sided t-test for differential expression using permutations (B=12870 possibilities), where the labels of the two mouse groups are shuffled. How many genes are significant at the 0.01 level? Print out a table with the top 10 genes, their t-statistics, permutation p-value and fold change.  Data is already normalized and log transformed.  

# %% editable=true slideshow={"slide_type": ""} tags=[]
wd <- "/tmp/"

# Read in data
ApoAI = read.table(paste0(wd, "permutations_arraydata.txt"),  header = T, sep = "\t")
# rows: genes, columns: samples (1-8: control, 9-16: knockout)
# don't skip genes without annotation
ApoAInames = read.table(paste0(wd, "permutations_genenames.txt"),  header = F, blank.lines.skip = FALSE, as.is = TRUE)[,1] 

# %% editable=true slideshow={"slide_type": ""} tags=[]
dim(ApoAI)

# %% editable=true slideshow={"slide_type": ""} tags=[]
n_genes = dim(ApoAI)[1]
n_samples = dim(ApoAI)[2]

# %% editable=true slideshow={"slide_type": ""} tags=[]
head(ApoAI)

# %% editable=true slideshow={"slide_type": ""} tags=[]
length(ApoAInames)

# %% editable=true slideshow={"slide_type": ""} tags=[]
head(ApoAInames)

# %% editable=true slideshow={"slide_type": ""} tags=[]
#observed statistic
t_statistic = c()
p_value =  c()
for (i in 1: n_genes){
  t_statistic[i] =  t.test(ApoAI[i,1:8], ApoAI[i, 9:16])$statistic
  #p_value[i] =  t.test(ApoAI[i,1:8], ApoAI[i, 9:16])$p.value
}

# %% editable=true slideshow={"slide_type": ""} tags=[]
i = 1
t.test(ApoAI[i,1:8], ApoAI[i, 9:16])

# %% editable=true slideshow={"slide_type": ""} tags=[]
# alternatively, use apply function
t_stat = apply(ApoAI, 1, function(x) t.test(x[1:8],x[9:16])$statistic)
#t_pval = apply(ApoAI, 1, function(x) t.test(x[1:8],x[9:16])$p.value) 

# %% editable=true slideshow={"slide_type": ""} tags=[]
head(t_stat)

# %% editable=true slideshow={"slide_type": ""} tags=[]
#number of ways to select 8 samples out of 16: choose(16, 8)
perms = combinations(16,8) 
n = dim(perms)[1]

# %% editable=true slideshow={"slide_type": ""} tags=[]
head(perms)

# %% editable=true slideshow={"slide_type": ""} tags=[]
n

# %% editable=true slideshow={"slide_type": ""} tags=[]
# permutation
labels = 1:16

# number of permutations
B = 100

tstat_mat = matrix(0, n_genes, B)

for (i in 1: B){
  print(i)
#i = 10
group1 = perms[i,]
group2 = labels[-group1]
tstat_mat[, i] = apply(ApoAI, 1 , function(x) t.test(x[group1],x[group2])$statistic)
}

# %% editable=true slideshow={"slide_type": ""} tags=[]
# check 1st gene
i = 1
hist(tstat_mat[i,], main = "Distribution of permutation t-statistic", xlab = "t-statistic")
abline(v = t_stat[i], col = 2)

# %% editable=true slideshow={"slide_type": ""} tags=[]
n_extreme = which(abs(tstat_mat[i,]) >= abs(t_stat[i]))

# %% editable=true slideshow={"slide_type": ""} tags=[]
length(n_extreme)

# %% editable=true slideshow={"slide_type": ""} tags=[]
n_extreme

# %% editable=true slideshow={"slide_type": ""} tags=[]
length(n_extreme) /B

# %% editable=true slideshow={"slide_type": ""} tags=[]
p_value = c()
for (i in 1:n_genes){
  p_value[i] = sum(abs(tstat_mat[i,]) >= abs(t_stat[i]))/B
}

# %% editable=true slideshow={"slide_type": ""} tags=[]
sum(p_value <= 0.01 )
ApoAInames[which(p_value <= 0.01)]

# %% name="example2" editable=true slideshow={"slide_type": ""} tags=[]
# IMPORTANT: the code below runs all the 12k permutations and is slow

# significance level of 0.01: #117
# 1. # differential expressed genes

labels = 1:16
sumt= rep(0, n_genes)
#fullmat = matrix(0, n_genes, n)
for(i in 1:n){
  if(i %% 100 == 0){
    cat(paste0("permutation: ", i, "\n"))
  }
  group1 = perms[i,]
  group2 = labels[-group1]
  perm.tstat = apply(ApoAI,1, function(x) t.test(x[group1],x[group2])$statistic)
  #  fullmat[,i] = perm.tstat #can save the permutation t-stats, not used
  sumt = sumt +  (abs(t_stat) <= abs(perm.tstat))
}

permp = sumt/n
print(sum(permp <0.01))

# %% editable=true slideshow={"slide_type": ""} tags=[]
