################################################################################
# Introduction
################################################################################

# Author: Jacco Daalmans
# mail:   j.daalmans@cbs.nl
# AI/ML   Project WP8, Use case Data editing, NL

# This script provides the R-code for Machine Learning methods to predict whether
# or a not a record should be corrected
#
# The structure of this script is as follows:
# Step 1:  Reading and preparing data. The data is the raw response of the regional 
#          survey on Employment for two years: 2023 and 2024. 
# Step 2:  Decision trees with the rpart package
# Step 3a: Random Forest with the randomForest package
# Step 3b: Random Forest with the Sirus package
#          The sirus package has been designed to extract decision rules from a 
#          a random forest.
#
# The beginning of the script reads librarys and specifies parameters
# The second part contains the functions for the steps 1 - 3b.
# The third part contains the application of these steps.

################################################################################
# Packages and parameters
################################################################################
library(rcompanion)  
library(rpart)
library(rpart.plot)
library(caret)
library(mlr)
library(parallelMap)
library(randomForest)
library(sirus)

#Parameters 
set.seed(123)

# Location where the results are stored --- CHANGE THIS
outputdir <- 
"d:/"


################################################################################
#
# FUNCTIONS
#
################################################################################

################################################################################
# Functions for Step 1: Read and prepare data
################################################################################
# We cannot publish data. Fake data are used instead -- see below

################################################################################
# Functions for Step 2: Decision Trees using rpart-package
################################################################################
# Functions for estimating and saving results of decision trees from the rpart 
# package

Estimate_tree <- function(d.train, tuned_params=NA){
  # This function estimates a tree. 
  # Hyperparameters can be given in 'tuned_params', default values are chosen if empty. 
  if (is.na(tuned_params[1])) {
    tree_model <- rpart(Y ~ ., 
                        data = d.train,
                        method = "class",  # For classification
                        control = rpart.control(minsplit = 10, cp = 0.01))
  } else {
    tree_model <- rpart(Y ~ ., 
                        data = d.train,
                        method = "class",  # For classification
                        control = tuned_params$x)
  }
  return (tree_model)
}

Plot_tree <- function (tree_model, Year, Type){
  # This function plots an estimated tree and saves it.
  fname = paste0("DATA", Year, "_plottree_", Type, ".png")
  png(file=fname)
  plot_untuned_tree<-rpart.plot(tree_model, box.palette = "auto", nn = TRUE,
                                roundint=FALSE)
  dev.off()
}

Save_VarImportance_tree <- function(tree_model, Year, Type){
  #This function stores variable importance
  fname = paste0("DATA", Year, "_varimportance_",Type,".csv")
  write.csv2(tree_model$variable.importance, fname)
}

Save_ConfusionMatrix <- function(tree_model, test_data, Model_Year, Data_Year, 
                                 Type) {
  # This function stores the confusion matrix and accuracy.
  # Input is an estimated model and testdata.
  predictions <- predict(tree_model, test_data, type = "class")
  Confus <- confusionMatrix(predictions, as.factor(test_data$Y))
  Confustab <- Confus$table
  Confusacc <- Confus$overall[1]
  fname = paste0("DATA", Data_Year, "_confusionMatrix_", Type, 
                 "_Modelfrom_", Model_Year ,".csv")
  write.csv2(Confustab, fname)
  fname = paste0("DATA", Data_Year, "_accuracy_", Type, 
                 "_Modelfrom_", Model_Year ,".csv")
  write.csv2(Confusacc, fname)
}

Derive_tree_results <- function(tree_model, test_data, Model_Year, Data_Year, 
                                Type, OnlyConfusionMatrixResults=FALSE){
  # Function to save all kind of results from estimated tree. 
  if (OnlyConfusionMatrixResults==FALSE) {
    Plot_tree  (tree_model, Year=Model_Year, Type)
    Save_VarImportance_tree (tree_model, Year=Model_Year, Type)
  }
  Save_ConfusionMatrix (tree_model, test_data, Model_Year, Data_Year, Type) 
}

Tune_Parameters_Tree <- function(d.train, maxit=200) {
  #Function for hyperparameter tuning with a random search 
  parallelStartSocket(5)
  TTask <- makeClassifTask (data = d.train, target = "Y") 
  tree <-  makeLearner("classif.rpart")
  # Define the hyperparameter space for tuning
  treeParamSpace <- makeParamSet(
    makeIntegerParam("minsplit", lower = 5, upper = 20),
    makeIntegerParam("minbucket", lower = 3, upper = 10),
    makeNumericParam("cp", lower = 0.01, upper = 0.1),
    makeIntegerParam("maxdepth", lower = 3, upper = 10))
  randSearch <- makeTuneControlRandom(maxit = maxit)
  cvForTuning <- makeResampleDesc("CV", iters = 5)
  tunedTreePars <- tuneParams(tree, task = TTask,
                              resampling = cvForTuning,
                              par.set = treeParamSpace,
                              control = randSearch)
  parallelStop()
  return(tunedTreePars)
}

Prune_Tree <- function(tree_model) {
  # this function prunes an estimated tree. It reduces tree depth for a better 
  # test performance
  optimal_cp <- tree_model$cptable[which.min(tree_model$cptable[, "xerror"]), "CP"]
  pruned_tree <- prune(tree_model, cp = optimal_cp)
  return (pruned_tree)
} 

################################################################################
# Functions for Step 3a: Random forests - randomForest package 
################################################################################
# Functions for estimating and saving results of randomforests using the 
# randomForest package

Estimate_forest <- function(d.train,tuned_params=NA, ntree=500){
# function estimates random forest model. 
# Hyperparameters can be stated in "tuned_params"
# default values are used if empty.  
    if (is.na(tuned_params[1])){
    rf_model <- randomForest(Y ~ ., data = d.train, 
                             ntree = ntree,na.action = na.roughfix)
  } else {
    rf_model <- randomForest(Y ~ ., data = d.train, 
                             ntree = ntree, na.action = na.roughfix, 
                             mtry= tuned_params$opt_mtry, 
                             nodesize=as.numeric(tuned_params$opt_nodesize))
  }
  return (rf_model)
}

Save_VarImportance_forest <- function(rf_model, Year, Type){
  #Stores variable importance
  imp<-importance(rf_model)
  fname = paste0("DATA", Year, "_varimportance_",Type,".csv")
  write.csv2(imp[order(imp,decreasing = T),,drop=F], fname)
}

Derive_forest_results <- function(train_data, rf_model, test_data, Model_Year, 
                                  Data_Year, Type,
                                  OnlyConfusionMatrixResults=FALSE){
  # saves all kind of results from estimated forest 
  #trick to avoid error messages
  test_data <- rbind(train_data[1, ] , test_data)
  test_data <- test_data[-1,]
  if (OnlyConfusionMatrixResults==FALSE) {
    Save_VarImportance_forest (rf_model, Year=Model_Year, Type)
  }
  Save_ConfusionMatrix (rf_model, test_data, Model_Year, Data_Year, Type) 
}

Tune_Parameters_Forest <- function (d.train, maxit=200){
  #Function for hyperparameter tuning with a random search 
  parallelStartSocket(5)
  TTask <- makeClassifTask(data = d.train[, colnames(d.train)!= "beid"], target = "Y")
  tree <- makeLearner("classif.randomForest")
  # Define the hyperparameter space for tuning
  treeParamSpace <- makeParamSet(
    makeIntegerParam("mtry", lower =floor(0.9*sqrt((ncol(d.train)-1))), upper = ncol(d.train)),
    makeIntegerParam("nodesize", lower =1, upper = 30)
  )
  randSearch <- makeTuneControlRandom(maxit = maxit)
  cvForTuning <- makeResampleDesc("CV", iters = 5)
  #Tune hyperparameters
  tunedTreePars <- tuneParams(tree, task = TTask,
                              resampling = cvForTuning,
                              par.set = treeParamSpace,
                              control = randSearch)
  parallelStop()
  # additional tuning for mtry
  TRF<-tuneRF(x=na.roughfix(d.train[, !(colnames(d.train) %in% c( "Y", "beid"))]), 
              y=d.train[, colnames(d.train)== "Y"],
              mtryStart=as.numeric(tunedTreePars$x["mtry"]),stepFactor=0.5, 
              improve=1e-5, ntree=500, doBest=TRUE,
              nodesize=as.numeric(tunedTreePars$x["nodesize"]),plot=F)
  opt_mtry <- TRF$mtry
  opt_nodesize <- tunedTreePars$x$nodesize
  return(list(opt_mtry=opt_mtry,opt_nodesize=opt_nodesize))
}

Save_ConfusionMatrix_probabilities <- function(rf_model,train_data ,test_data, 
                                               Model_Year, Data_Year, Type, 
                                               prob_bound) {
  # This function stores the confusion matrix and accuracy.
  # Input is an estimated model and testdata.
  #trick to ensure that train and test data have exactly the same structure
  test_data <- rbind(train_data[1, ] , test_data)
  test_data <- test_data[-1,]
  # predict values for the test set
  predictions <- data.frame(predict(rf_model, test_data, type = "prob"))
  imputations <- ifelse(predictions$TRUE. > prob_bound, TRUE, FALSE)
  # derive confusionmatrix
  Confus <- confusionMatrix(as.factor(imputations), as.factor(test_data$Y))
  Confustab <- Confus$table
  Confusacc <- Confus$overall[1]
  #store confusionmatrix
  fname = paste0("DATA", Data_Year, "_confusionMatrix_", Type, "_Modelfrom_", Model_Year ,".csv")
  write.csv2(Confustab, fname)
  #store accuracy
  fname = paste0("DATA", Data_Year, "_accuracy_", Type, "_Modelfrom_", Model_Year ,".csv")
  write.csv2(Confusacc, fname)
}

################################################################################
# Functions for Step 3b: Random forests - Sirus package 
################################################################################
# Functions for estimating and saving results of randomforests using the Sirus package
# The Sirus package implements methods for retrieving decision rules from estimated forests

Estimate_Forest_with_Sirus <- function (d.train, ncv=10, number_of_rules=NA){
# This function estimates a random forest model with the aim of decision rule generation
# There are two possibilities:
# 1) user specifies a given number of rules (10 for instance) or
# 2) Number of rules is determined automatically. 
#    First a threshold parameter p0 is estimated by cross-validation. 
#    This is used to derive a number of rules.
#    Here, ncv is the number of repetitions of a cross-validation: 
#    10 is recommended for robust estimation. Smaller values are faster.
# If 'number_of_rules' is NA, then the second option is applied, otherwise the 
# first option is chosen.
  
  d.train$Y <- as.integer(as.logical(d.train$Y))
  if (is.na(number_of_rules)){
    Optimal.po <- sirus.cv(data = d.train[, !(colnames(d.train) %in%  c("Y"))], 
                           y=as.numeric(d.train$Y),
                           type="classif", ncv=ncv)
    Estimated_forest <- sirus.fit(data = d.train[, !(colnames(d.train) %in%  c("Y"))], 
                                 y=as.numeric(d.train$Y),
                                 type="classif", p0=Optimal.po$p0.pred)
  } else {
    Estimated_forest <- sirus.fit(data = d.train[, !(colnames(d.train) %in% c("Y"))], 
                                 y=as.numeric(d.train$Y),
                                 type="classif", num.rule=number_of_rules)
  }
return(Estimated_forest)}
  
Derive_rules_from_Sirus <- function (Estimated_forest, Year){
  #This function retrieves and stores decision rules from an estimated forest
  fname = paste0("DATA", Year, "_rules_sirus.csv")
  write.csv2( sirus.print(Estimated_forest), fname)
}    

Derive_forest_results_Sirus <- function(sirus_model,train_data ,test_data, 
                                        Model_Year, Data_Year, Type, 
                                        prob_bound=0.5) {
  # This function stores the confusion matrix and accuracy.
  # Input is an estimated model and testdata.

  # trick to ensure that train and test data have exactly the same structure
  test_data <- rbind(train_data[1, ] , test_data)
  test_data <- test_data[-1,]
  # predict values for the test set
  predictions <- data.frame(sirus.predict(sirus_model, 
                                          test_data[,!(colnames(test_data) %in% c("Y"))]))
  imputations <- ifelse(predictions > prob_bound, TRUE, FALSE)
  # derive confusionmatrix
  Confus <- confusionMatrix(as.factor(imputations), as.factor(test_data$Y))
  Confustab <- Confus$table
  Confusacc <- Confus$overall[1]
  # store confusionmatrix
  fname = paste0("DATA", Data_Year, "_confusionMatrix_", Type, "_Modelfrom_", 
                 Model_Year ,".csv")
  write.csv2(Confustab, fname)
  #store accuracy
  fname = paste0("DATA", Data_Year, "_accuracy_", Type, "_Modelfrom_", 
                 Model_Year ,".csv")
  write.csv2(Confusacc, fname)
}


################################################################################
#
# APPLICATION
#
################################################################################


################################################################################
# Step 1: Read and prepare <FAKE> data
################################################################################
# Requirements:
# -Target variables should be named Y.  Data type should be factors with two levels: TRUE and FALSE
# -All other variables than Y are features used in the model
# -Features can be numeric or factors

# Below, we create fake data for two years: 2023 and 2024
# We use a data frame, where Y is the target variabele, where TRUE means correction and FALSE no corr.)
# The other variables are numerical or categorical features
# these are derived from normal and binary distributions


# target variable 2023 (binary)
Y23 <-  as.logical(rbinom(n=5000, size=1, prob=0.55))  

# Numerical features 2023
N1 <-  rnorm (5000, mean =1000, sd = 100) + Y23 * rnorm (5000, mean = 50, sd = 50) 
N2 <-  rnorm (5000, mean =1000, sd = 100) + Y23 * rnorm (5000, mean = 20, sd = 50) 
N3 <-  rnorm (5000, mean =1000, sd = 100) + Y23 * rnorm (5000, mean = 10, sd = 70) 
N4 <-  rnorm (5000, mean =1000, sd = 1000) + Y23 * rnorm (5000, mean = 50, sd = 700) 
N5 <-  rnorm (5000, mean =1000, sd = 1000) + Y23 * rnorm (5000, mean = 50, sd = 300) 
N6 <-  rnorm (5000, mean =1000, sd = 1000) + Y23 * rnorm (5000, mean = 100, sd = 200) 
N7 <-  rnorm (5000, mean =1000, sd = 1000) + Y23 * rnorm (5000, mean = 200, sd = 400) 
N8 <-  rnorm (5000, mean =1000, sd = 1000) + Y23 * rnorm (5000, mean = 20, sd = 100) 
N9 <-  rnorm (5000, mean =1000, sd = 10) + Y23 * rnorm (5000, mean = 20, sd = 100) 

# Categorical Features 2023
C1 <- (1-Y23) * rbinom(5000, 1, 0.20) + Y23 * rbinom(5000, 1, 0.80)
C2 <- (1-Y23) * rbinom(5000, 1, 0.40) + Y23 * rbinom(5000, 1, 0.60)
C3 <- (1-Y23) * rbinom(5000, 1, 0.48) + Y23 * rbinom(5000, 1, 0.52)
C4 <- (1-Y23) * rbinom(5000, 1, 0.55) + Y23 * rbinom(5000, 1, 0.80)
C5 <- (1-Y23) * rbinom(5000, 1, 0.10) + Y23 * rbinom(5000, 1, 0.01)

# combine all data for 2023 into d23
d23 <- data.frame(Y=as.factor(Y23), num.1=N1, num.2=N2, num.3=N3, num.4=N4, num.5=N5, num.6=N6, 
                num.7=N7, num.8=N8, num.9=N9, cat.1=as.factor(C1),cat.2=as.factor(C2), 
                cat.3=as.factor(C3), cat.4=as.factor(C4), cat.5=as.factor(C5) )

######### Data for 2024
# target variable
Y24 <-  as.logical(rbinom(n=6000, size=1, prob=0.65))  

# Numerical features 2024 -- parameters slightly different from 2023
N1 <- rnorm (6000, mean =1050, sd = 100) + Y24  * rnorm (6000, mean = 60, sd = 50) 
N2 <- rnorm (6000, mean =1050, sd = 100) + Y24  * rnorm (6000, mean = 10, sd = 50) 
N3 <- rnorm (6000, mean =1050, sd = 100) + Y24  * rnorm (6000, mean = 20, sd = 70) 
N4 <- rnorm (6000, mean =1050, sd = 1000) + Y24 * rnorm (6000, mean = 40, sd = 700) 
N5 <- rnorm (6000, mean =1050, sd = 1000) + Y24 * rnorm (6000, mean = 60, sd = 300) 
N6 <- rnorm (6000, mean =1050, sd = 1000) + Y24 * rnorm (6000, mean = 90, sd = 200) 
N7 <- rnorm (6000, mean =1050, sd = 1000) + Y24 * rnorm (6000, mean = 210,sd = 400) 
N8 <- rnorm (6000, mean =1050, sd = 1000) + Y24 * rnorm (6000, mean = 10, sd = 100) 
N9 <- rnorm (6000, mean =1050, sd = 10)   + Y24 * rnorm (6000, mean = 30, sd = 100) 

# Categorical Features 2024
C1 <- (1-Y24) * rbinom(6000, 1, 0.25) + Y24 * rbinom(6000, 1, 0.75)
C2 <- (1-Y24) * rbinom(6000, 1, 0.45) + Y24 * rbinom(6000, 1, 0.55)
C3 <- (1-Y24) * rbinom(6000, 1, 0.49) + Y24 * rbinom(6000, 1, 0.51)
C4 <- (1-Y24) * rbinom(6000, 1, 0.60) + Y24 * rbinom(6000, 1, 0.75)
C5 <- (1-Y24) * rbinom(6000, 1, 0.15) + Y24 * rbinom(6000, 1, 0.01)

# combine all data into d24
d24 <- data.frame(Y=as.factor(Y24), num.1 = N1, num.2 = N2, num.3 = N3, num.4 = N4, num.5 = N5, 
                  num.6 = N6, num.7 = N7, num.8 = N8, num.9 = N9, cat.1=as.factor(C1),
                  cat.2 = as.factor(C2), cat.3 = as.factor(C3), cat.4 = as.factor(C4), 
                  cat.5 = as.factor(C5))

#create training and test sets
isTrain23 <- createDataPartition(d23$Y, p = 0.8, list = FALSE)
isTrain24 <- createDataPartition(d24$Y, p = 0.8, list = FALSE)
d23.train <- d23[isTrain23, ]   
d23.test  <- d23[-isTrain23, ]     
d24.train <- d24[isTrain24, ]   
d24.test <-  d24[-isTrain24, ]    

#change the directory to the outputdirectory
setwd(outputdir)

################################################################################
# Step 2: Decision Trees using rpart-package
################################################################################

# estimate untuned trees
tree23.untuned <- Estimate_tree(d23.train,  tuned_params=NA)
tree24.untuned <- Estimate_tree(d24.train,  tuned_params=NA)

# # Optional: Save results: tree plots, most important explanatory variables, confusion matrices and accuracy
# # for untuned tree
# # 2023
# Derive_tree_results(tree_model=tree23.untuned, test_data=d23.test, Model_Year=2023, 
#                     Data_Year=2023, Type= "tree_untuned", OnlyConfusionMatrixResults=FALSE)
# # 2024
# Derive_tree_results(tree_model=tree24.untuned, test_data=d24.test, Model_Year=2024, 
#                     Data_Year=2024, Type= "tree_untuned", OnlyConfusionMatrixResults=FALSE)
# # # results 2024 on estimated model 2023
# Derive_tree_results(tree_model=tree23.untuned, test_data=d24.test, Model_Year=2023, 
#                     Data_Year=2024, Type= "tree_untuned", OnlyConfusionMatrixResults=TRUE)

#Tune parameters
Params23_tree <- Tune_Parameters_Tree(d23.train, maxit=200)
Params24_tree <- Tune_Parameters_Tree(d24.train, maxit=200)

# estimate tuned trees
tree23.tuned <- Estimate_tree(d23.train, tuned_params=Params23_tree)
tree24.tuned <- Estimate_tree(d24.train, tuned_params=Params24_tree)

# # Optional: Save results: tree plots, most important explanatory variables, confusion matrices and accuracy
# # for tuned tree
# # 2023
# Derive_tree_results(tree_model=tree23.tuned, test_data=d23.test, Model_Year=2023, Data_Year=2023, Type= "tree_tuned", OnlyConfusionMatrixResults=FALSE)
# # 2024
# Derive_tree_results(tree_model=tree24.tuned, test_data=d24.test, Model_Year=2024, Data_Year=2024, Type= "tree_tuned", OnlyConfusionMatrixResults=FALSE)
# # results 2024 on estimated model 2023
# Derive_tree_results(tree_model=tree23.tuned, test_data=d24.test, Model_Year=2023, Data_Year=2024, Type= "tree_tuned", OnlyConfusionMatrixResults=TRUE)

# estimate pruned trees
tree23.pruned <- Prune_Tree(tree23.tuned)
tree24.pruned <- Prune_Tree(tree24.tuned)

#Save results: tree plots, most important explanatory variables, confusion matrices and accuracy
# 2023 
Derive_tree_results(tree_model=tree23.pruned, test_data=d23.test, Model_Year=2023, 
                    Data_Year=2023, Type= "tree_pruned", OnlyConfusionMatrixResults=FALSE)
# 2024
Derive_tree_results(tree_model=tree24.pruned, test_data=d24.test, Model_Year=2024, 
                    Data_Year=2024, Type= "tree_pruned", OnlyConfusionMatrixResults=FALSE)
# results 2024 on estimated model 2023
Derive_tree_results(tree_model=tree23.pruned, test_data=d24.test, Model_Year=2023, 
                    Data_Year=2024, Type= "tree_pruned", OnlyConfusionMatrixResults=TRUE)

################################################################################
# Step 3a: Random forests - randomForest package 
################################################################################
# estimate unttuned forests
forest23.untuned <- Estimate_forest(d23.train)
forest24.untuned <- Estimate_forest(d24.train)

#Optional: Save results:  most important explanatory variables, confusion matrices and accuracy
# 2023
# Derive_forest_results(train_data=d23.train, rf_model=forest23.untuned, test_data=d23.test, 
#                       Model_Year=2023, Data_Year=2023, Type= "forest_untuned", 
#                       OnlyConfusionMatrixResults=FALSE)
# # 2024
# Derive_forest_results(train_data=d24.train, rf_model=forest24.untuned, test_data=d24.test, 
#                       Model_Year=2024, Data_Year=2024, Type= "forest_untuned", 
#                       OnlyConfusionMatrixResults=FALSE)
# # results 2024 on estimated model 2023
# Derive_forest_results(train_data=d23.train, rf_model=forest23.untuned, test_data=d24.test, 
#                       Model_Year=2023, Data_Year=2024, Type= "forest_untuned", 
#                       OnlyConfusionMatrixResults=TRUE)

#Tune parameters ...# FUNCTION takes some time!
Params23_forest <- Tune_Parameters_Forest(d23.train, maxit=200)
Params24_forest <- Tune_Parameters_Forest(d24.train, maxit=200)

#estimate tuned forests
forest23.tuned <- Estimate_forest(d23.train, Params23_forest)
forest24.tuned <- Estimate_forest(d24.train, Params24_forest)

#Save results:  most important explanatory variables, confusion matrices and accuracy
# 2023
Derive_forest_results(train_data=d23.train, rf_model=forest23.tuned, test_data=d23.test, 
                      Model_Year=2023, Data_Year=2023, Type= "forest_tuned", 
                      OnlyConfusionMatrixResults=FALSE)
# 2024
Derive_forest_results(train_data=d24.train, rf_model=forest24.tuned, test_data=d24.test, 
                      Model_Year=2024, Data_Year=2024, Type= "forest_tuned", 
                      OnlyConfusionMatrixResults=FALSE)
# results 2024 on estimated model 2023
Derive_forest_results(train_data=d23.train, rf_model=forest23.tuned, test_data=d24.test, 
                      Model_Year=2023, Data_Year=2024, Type= "forest_tuned", 
                      OnlyConfusionMatrixResults=TRUE)

# Save results
# alternative approach: first estimate probabilities - then derive imputations based on these probabilities. 
# the "prob_bounds" are used to derive imputations from estimated probabilities.
# lower than prob_bound means 0; higher means one
# Below we consider a stringent variant. If the probability of correction is higher than 0.3 than a record is considered erroneous.
Save_ConfusionMatrix_probabilities (train_data=d23.train,  rf_model=forest23.tuned,  test_data=d23.test, Model_Year=2023, Data_Year=2023,Type= "forest_tuned_stringent", prob_bound=0.3) 
Save_ConfusionMatrix_probabilities (train_data=d24.train,  rf_model=forest24.tuned,  test_data=d24.test, Model_Year=2024, Data_Year=2024,Type= "forest_tuned_stringent", prob_bound=0.3) 

################################################################################
# Step 3b: Random forests - Sinus package 
################################################################################
 
# estimate forest
forest23.sirus <- Estimate_Forest_with_Sirus (d.train=d23.train)
forest24.sirus <- Estimate_Forest_with_Sirus (d.train=d24.train)

# derive rules from estimated forests
Derive_rules_from_Sirus (forest23.sirus, 2023)
Derive_rules_from_Sirus (forest24.sirus, 2024)

#Save results - derive confusion matrix - store matrix and accuracy  
# 2023
Derive_forest_results_Sirus(sirus_model = forest23.sirus, train_data = d23.train,  test_data = d23.test, Model_Year=2023, Data_Year=2023, Type= "forest_sirus")
#2024
Derive_forest_results_Sirus(sirus_model = forest24.sirus, train_data = d24.train,  test_data = d24.test, Model_Year=2024, Data_Year=2024, Type= "forest_sirus")
# model 2023 applied on 2024...
Derive_forest_results_Sirus(sirus_model = forest23.sirus, train_data = d23.train,  test_data = d24.test, Model_Year=2023, Data_Year=2024, Type= "forest_sirus")



