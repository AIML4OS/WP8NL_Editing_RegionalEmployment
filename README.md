This script provides the R-code for Machine Learning methods to predict whether or a not a record should be corrected.
Contribution of Statics Netherlands to Workpackage 8 of AIML4OS.


# Purpose 

The study compares three methods to predict the presence of errors in regional employment statistics: 

- Decision rules

- Random Forests

- SIRUS (variant of random forests from interpretable Machine Learning)

The three methods are all supervised Machine Learning methods. 

 

# Background 

The study is motivated by challenges in the Dutch Regional Employment Statistics.

The editing of the micro data is a resource intensive process. At this moment, a top-down approach is followed. First, employment estimates are derived at aggregate level, i.e. for cells defined by municipality and industry code. Then, the cells with the most unexpected outcomes are selected for further inspection. These are cells whose estimates differ unexpectedly much from previous year. All individual records within the suspicious cells are selected for clerical micro-editing. This data editing may result in corrections in the business unit data, but one can also conclude that the provided data of a respondent are correct. The aim of this paper is to find out whether Machine Learning methods can be used for this last step, i.e. for automatically predicting the correctness of selected business units’ responses from the Regional Employment Survey. A successful automation of the data editing might save a lot of time, allowing subject matter experts to allocate their time more efficiently to complicated / influential cases.

 

# Data Availability 

The original data are confidential. These data cannot be publicly shared. 
These data are derived from statistical distributions, e.g. normal distributions.

A label for the target variable is available, which indicates whether or not a record was corrected. This is a binary variable.
The distribution of the numerical and categorical features depend on the labels for the target variable.
The numerical variables are denoted Nx, where x is a number, the categorical features are denoted Cx.



## Structure
The structure of this script is as follows:
 
Step 1:   Reading and preparing data. The data is the raw response of the regional 
          survey on Employment for two years: 2023 and 2024. 
          Bootstrap samples are derived here and split into train and testsets. The test set contains all out-of-bag observations.

Step 2:   Application of decision trees, random forests and SIRUS for the bootstrap replications
          Contains functions for model estimation, parameter tuning, evaluation of results 

Step 3:   Simulation of data and application of the previous functions










