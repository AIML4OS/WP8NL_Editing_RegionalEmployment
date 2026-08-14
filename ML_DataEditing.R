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
outputdir <- "f:/"

#number of bootstrapreplicates
N_bootstrap <- 200
################################################################################
#
# FUNCTIONS
#
################################################################################

################################################################################
# Functions for Step 1: Read and prepare data
################################################################################
# We cannot publish data. Fake data are used instead -- see below

# functions for creating bootstrap samples
# create one bootstrap replicate
Create_Bootstrap_replication <- function (d) {
  return(d[sample(nrow(d), replace = TRUE),] )
}   

Create_Bootstrap_traintest <- function(d, N_bootstrap=200){
  # creates train and testdata for all bootstrap replications of d and 
  # stores them into Traindata and Testdata
  # the testdata are oob-samples
  #initialise objects for test sets for all bootstrap replications
  Testdata <- vector(mode = "list", length = N_bootstrap)
  #initialise objects for train sets for all bootstrap replications
  Traindata <- vector(mode = "list", length = N_bootstrap)
  for (bs in 1: N_bootstrap){
    continue <- TRUE
    while (continue) {
      d.bs <- Create_Bootstrap_replication (d)
      Traindata [[bs]] <- d.bs
      Testdata  [[bs]] <- d[ !(d$ID %in% d.bs$ID),]
      continue <-  nrow(Testdata[[bs]])==0
    }
  }  
  return(list(Traindata=Traindata, Testdata=Testdata))  
}


################################################################################
# Functions for Step 2: Decision Trees using rpart-package
################################################################################
# Functions for estimating and saving results of decision trees from the rpart 
# package


Estimate_trees <- function(Traindata, tuned_params=NA, usePruning=TRUE){
  # This function estimates a tree for each bootstrap sample in Traindata
  #  Hyperparameters can be given in 'tuned_params', default values are chosen if empty. 
  N_bootstrap <- length(Traindata)
  Estimated_Trees <- vector(mode = "list", length = N_bootstrap)
  for (bs in 1: N_bootstrap){
    if (is.na(tuned_params[1])) {
      Estimated_Trees[[bs]] <- rpart(Y ~ ., 
                                     data = Traindata[[bs]][, colnames( Traindata[[bs]])!= "ID"],
                                     method = "class",  # For classification
                                     control = rpart.control(minsplit = 10, cp = 0.01))
    } else {
      Estimated_Trees[[bs]] <- rpart(Y ~ ., 
                                     data =  Traindata[[bs]][, colnames( Traindata[[bs]])!= "ID"],
                                     method = "class",  # For classification
                                     control = tuned_params$x)
      
    }
    if (usePruning) { Estimated_Trees[[bs]] <- Prune_Tree(Estimated_Trees[[bs]])}
  }  
  return (Estimated_Trees)
}

Plot_tree <- function (tree_model, Year, Type){
  # This function plots an estimated tree and saves it.
  fname = paste0("OUT", Year, "_plottree_", Type, ".png")
  png(file=fname)
  plot_untuned_tree<-rpart.plot(tree_model, box.palette = "auto", nn = TRUE, roundint=FALSE)
  dev.off()
}

Save_VarImportance_tree <- function(Tree_models, Year, Type, UseAverage=TRUE){
  #This function stores variable importance
  #if UseAverage=TRUE, the average importance is computed over all bootstrapsamples
  if (UseAverage){
    Importances.BS <- unlist(sapply(Tree_models, function(x) {x$variable.importance}, simplify = TRUE))
    Importances.BS <- data.frame(var=names(Importances.BS), importance=(Importances.BS))
    Importances.BS <- aggregate(importance~var, mean, data=Importances.BS)
    Importances.BS <-  Importances.BS [order(Importances.BS$importance, decreasing = TRUE),]
  } else { Importances.BS <- Tree_models[[1]]$variable.importance }
  fname = paste0("OUT", Year, "_varimportance_",Type,".csv")
  write.csv2(Importances.BS, fname)
}

Save_ConfusionResults <- function(Tree_models, Testdata, Model_Year, Data_Year, 
                                  Type, TargetType="class", prob_bound=NA) {
  # This function summarizes the confusion matrix and accuracy from a bootstrapprocedure
  nrep <- length(Tree_models) #number of bootstrapreplications
  #Create predictions and confusionmatrices for each bootstrapreplication
  Predictions <- vector(mode = "list", length = nrep)
  ConfusionMatrices <- vector(mode = "list", length = nrep)
  for (bs in 1:nrep){
    Predictions[[bs]] <-        predict(Tree_models[[bs]], Testdata[[bs]], type = TargetType)
    if (TargetType == "prob") {
      imputations <- ifelse(Predictions[[bs]][, "TRUE"] > prob_bound, TRUE, FALSE)
      ConfusionMatrices[[bs]]<- confusionMatrix(as.factor(imputations), as.factor(Testdata[[bs]]$Y))
    } else {
      ConfusionMatrices[[bs]] <-  confusionMatrix(Predictions[[bs]], as.factor(Testdata[[bs]]$Y))
    }
  }
  #average confusionmatrix, underbound, upperbound
  Confustab  <- lapply(ConfusionMatrices, function(x) {x$table})
  Confusmean <- apply(simplify2array(Confustab), 1:2, mean)
  
  #average accuracy, underbound, upperbound  
  Accs   <-    simplify2array(lapply(ConfusionMatrices, function(x) {x$overall[1]}))
  Accsmean <-  mean(Accs)  
  AccsUnderb <- quantile(Accs, 0.025)
  AccsUpperb <- quantile(Accs, 0.975)
  AccsInterval <- cbind(AccsUnderb, Accsmean, AccsUpperb)
  
  #recall / sensitivity:  average underbound upperbound
  Recs   <-    simplify2array(lapply(ConfusionMatrices, function(x) {x$byClass[2]}))
  Recsmean <-  mean(Recs)  
  RecsUnderb <- quantile(Recs, 0.025)
  RecsUpperb <- quantile(Recs, 0.975)
  RecsInterval <- cbind(RecsUnderb, Recsmean, RecsUpperb)
  
  #save 
  fname = paste0("OUT", Data_Year, "_confusionMatrix_", Type, "_Modelfrom_", Model_Year ,".csv")
  write.csv2(Confusmean, fname)
  fname = paste0("OUT", Data_Year, "_accuracy_", Type, "_Modelfrom_", Model_Year ,".csv")
  write.csv2(AccsInterval, fname)
  fname = paste0("OUT", Data_Year, "_recall_", Type, "_Modelfrom_", Model_Year ,".csv")
  write.csv2(RecsInterval, fname)
}

Derive_tree_results <- function(Tree_models, Testdata , Model_Year, Data_Year, Type, OnlyConfusionMatrixResults=FALSE){
  # Function to save all kind of results from estimated trees
  if (OnlyConfusionMatrixResults==FALSE) {
    Plot_tree  (Tree_models[[1]], Year=Model_Year, Type) # plots first estimated tree
    Save_VarImportance_tree (Tree_models, Year=Model_Year, Type, UseAverage=TRUE)
  }
  Save_ConfusionResults (Tree_models, Testdata, Model_Year, Data_Year, Type) 
}

Tune_Parameters_Tree <- function(d.train, maxit=200) {
  #Function for hyperparameter tuning with a random search 
  parallelStartSocket(5)
  TTask <- makeClassifTask (data = d.train[,colnames(d.train)!="ID"], target = "Y") 
  tree <- makeLearner("classif.rpart")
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
  #this function prunes an estimated tree. It reduces tree depth for a better testperformance
  optimal_cp <- tree_model$cptable[which.min(tree_model$cptable[, "xerror"]), "CP"]
  pruned_tree <- prune(tree_model, cp = optimal_cp)
  return (pruned_tree)
} 


################################################################################
# Functions for Step 3a: Random forests - randomForest package 
################################################################################
# Functions for estimating and saving results of randomforests using the 
# randomForest package

Estimate_forests <- function(Traindata,tuned_params=NA){
  # This function estimates a random forest for each bootstrap sample in Traindata
  #  Hyperparameters can be given in 'tuned_params', default values are chosen if empty. 
  N_bootstrap <- length(Traindata)  
  Estimated_Forests <- vector(mode = "list", length = N_bootstrap)
  for (bs in 1: N_bootstrap){
    if (is.na(tuned_params[1])){
      Estimated_Forests[[bs]] <- randomForest(Y ~ ., data = Traindata[[bs]]
                                              [, colnames(Traindata[[bs]])!= "ID"], 
                                              ntree = 500,na.action = na.roughfix)
    } else {
      Estimated_Forests[[bs]] <- randomForest(Y ~ ., data = Traindata[[bs]]
                                              [, colnames(Traindata[[bs]])!= "ID"],
                                              ntree = 500,na.action = na.roughfix, 
                                              mtry= tuned_params$opt_mtry, 
                                              nodesize=as.numeric(tuned_params$opt_nodesize))
    }
  }  
  return (Estimated_Forests)
}


Save_VarImportance_forest <- function(Forest_models, Year, Type, UseAverage=TRUE){
  #This function stores variable importance
  #if UseAverage=TRUE, the average importance is computed over all bootstrapsamples
  if (UseAverage){
    Importances.BS <- ((sapply(Forest_models, function(x) {importance(x)}, simplify = FALSE)))
    Importances.BS <- do.call("rbind", Importances.BS)
    Importances.BS <- data.frame(var=rownames(Importances.BS), importance=(Importances.BS[,1]))
    Importances.BS <- aggregate(importance~var, mean, data=Importances.BS)
    Importances.BS <-  Importances.BS [order(Importances.BS$importance, decreasing = TRUE),]
  } else { Importances.BS <- importance(Forest_models[[1]]) }
  fname = paste0("OUT", Year, "_varimportance_",Type,".csv")
  write.csv2(Importances.BS, fname)
}


Derive_forest_results <- function( Forest_models, Testdata, Model_Year, Data_Year, 
                                   Type, OnlyConfusionMatrixResults=FALSE,
                                   TargetType="class", prob_bound=NA){
  # Function to save all kind of results from estimated forest 
  if (OnlyConfusionMatrixResults==FALSE) {
    Save_VarImportance_forest (Forest_models, Year=Model_Year, Type, UseAverage=TRUE)
  }
  Save_ConfusionResults (Forest_models, Testdata, Model_Year, Data_Year, Type,
                         TargetType, prob_bound=prob_bound) 
}

Tune_Parameters_Forest <- function (d.train, maxit=200){
  #Function for hyperparameter tuning with a random search 
  parallelStartSocket(5)
  TTask <- makeClassifTask(data = d.train[, colnames(d.train)!= "ID"], target = "Y")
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
  TRF<-tuneRF(x=na.roughfix(d.train[, !(colnames(d.train) %in% c( "Y", "ID"))]), y=d.train[, colnames(d.train)== "Y"],mtryStart=as.numeric(tunedTreePars$x["mtry"]),stepFactor=0.5, improve=1e-5, ntree=500, doBest=TRUE,nodesize=as.numeric(tunedTreePars$x["nodesize"]),plot=F)
  opt_mtry <- TRF$mtry
  opt_nodesize <- tunedTreePars$x$nodesize
  return(list(opt_mtry=opt_mtry,opt_nodesize=opt_nodesize))
}

################################################################################
# Functions for Step 3b: Random forests - Sirus package 
################################################################################
# Functions for estimating and saving results of randomforests using the Sirus package
# The Sirus package implements methods for retrieving decision rules from estimated forests

Estimate_forests_with_Sirus <- function (Traindata,  number_of_rules){
  # This function estimates random forest models for each bootstrap repliction 
  # with the aim of decision rule generation
  N_bootstrap <- length(Traindata)  
  Estimated_Forests <- vector(mode = "list", length = N_bootstrap)
  for (bs in 1: N_bootstrap){
    print(bs)
    Traindata[[bs]]$Y <- as.integer(as.logical(Traindata[[bs]]$Y))
    Estimated_Forests[[bs]] <-sirus.fit(data = Traindata[[bs]]
                                        [, !(colnames(Traindata[[bs]]) %in%  
                                               c("ID", "Y"))]
                                        , y=as.numeric(Traindata[[bs]]$Y),
                                        type="classif", num.rule=number_of_rules)
  }
  return (Estimated_Forests)
}

Derive_rules_from_Sirus <- function (Estimated_forests, bs_rep= 1,Year){
  #This function retrieves and stores decision rules from an estimated forest
  fname = paste0("OUT", Year, "_rules_sirus.csv")
  write.csv2( sirus.print(Estimated_forests[[bs_rep]]), fname)
}    

Save_ConfusionResults_Sirus <- function(Tree_models, Testdata, Model_Year, Data_Year, 
                                        Type, prob_bound=0.5) {
  # This function summarizes the confusion matrix and accuracy from a bootstrapprocedure
  nrep <- length(Tree_models) #number of bootstrapreplications
  #Create predictions and confusionmatrices for each bootstrapreplication
  Predictions <- vector(mode = "list", length = nrep)
  ConfusionMatrices <- vector(mode = "list", length = nrep)
  for (bs in 1:nrep){
    Predictions[[bs]] <- data.frame(sirus.predict(Tree_models[[bs]],
                                                  Testdata[[bs]][,!(colnames(Testdata[[bs]]) 
                                                                    %in%  c("ID", "Y"))]))
    imputations <- ifelse(Predictions[[bs]][,1] > prob_bound, TRUE, FALSE)
    ConfusionMatrices[[bs]]<- confusionMatrix(as.factor(imputations), as.factor(Testdata[[bs]]$Y))
  }
  #average confusionmatrix, underbound, upperbound
  Confustab  <- lapply(ConfusionMatrices, function(x) {x$table})
  Confusmean <- apply(simplify2array(Confustab), 1:2, mean)
 
  #average accuracy, underbound, upperbound  
  Accs   <-    simplify2array(lapply(ConfusionMatrices, function(x) {x$overall[1]}))
  Accsmean <-  mean(Accs)  
  AccsUnderb <- quantile(Accs, 0.025)
  AccsUpperb <- quantile(Accs, 0.975)
  AccsInterval <- cbind(AccsUnderb, Accsmean, AccsUpperb)
  
  #recall / sensitivity, averagem underbound upperbound
  Recs   <-    simplify2array(lapply(ConfusionMatrices, function(x) {x$byClass[2]}))
  Recsmean <-  mean(Recs)  
  RecsUnderb <- quantile(Recs, 0.025)
  RecsUpperb <- quantile(Recs, 0.975)
  RecsInterval <- cbind(RecsUnderb, Recsmean, RecsUpperb)
  
  #save 
  fname = paste0("OUT", Data_Year, "_confusionMatrix_", Type, "_Modelfrom_", Model_Year ,".csv")
  write.csv2(Confusmean, fname)
  fname = paste0("OUT", Data_Year, "_accuracy_", Type, "_Modelfrom_", Model_Year ,".csv")
  write.csv2(AccsInterval, fname)
  fname = paste0("OUT", Data_Year, "_recall_", Type, "_Modelfrom_", Model_Year ,".csv")
  write.csv2(RecsInterval, fname)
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
# ID= identification number
d23 <- data.frame(Y=as.factor(Y23), ID=seq(1,5000),num.1=N1, num.2=N2, num.3=N3, num.4=N4, num.5=N5, num.6=N6, 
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
d24 <- data.frame(Y=as.factor(Y24), ID=seq(1, 6000), num.1 = N1, num.2 = N2, num.3 = N3, num.4 = N4, num.5 = N5, 
                  num.6 = N6, num.7 = N7, num.8 = N8, num.9 = N9, cat.1=as.factor(C1),
                  cat.2 = as.factor(C2), cat.3 = as.factor(C3), cat.4 = as.factor(C4), 
                  cat.5 = as.factor(C5))

#create train and test data for  bootstrap samples
BS_traintest_23 <- Create_Bootstrap_traintest(d23, N_bootstrap)
BS_traintest_24 <- Create_Bootstrap_traintest(d24, N_bootstrap)
Traindata_23 <-BS_traintest_23$Traindata
Traindata_24 <-BS_traintest_24$Traindata
Testdata_23 <-BS_traintest_23$Testdata
Testdata_24 <-BS_traintest_24$Testdata

#change the directory to the outputdirectory
setwd(outputdir)

################################################################################
# Step 2: Decision Trees using rpart-package
################################################################################


# Estimate hyperparameters - this is done for the trainingsdata in the first bootstrapiteration
Params23_tree <- Tune_Parameters_Tree(Traindata_23[[1]], maxit=200)
Params24_tree <- Tune_Parameters_Tree(Traindata_24[[1]], maxit=200)

#Estimate trees
Estimated_Trees_23 <- Estimate_trees(Traindata_23, Params23_tree, usePruning=TRUE)
Estimated_Trees_24 <- Estimate_trees(Traindata_24, Params24_tree, usePruning=TRUE)

#Save results: tree plots, explanatory variables, confusion matrices and accuracy
# 2023 
Derive_tree_results(Tree_models=Estimated_Trees_23, Testdata= Testdata_23,  
                    Model_Year=2023, Data_Year=2023, Type= "tree_pruned", 
                    OnlyConfusionMatrixResults=FALSE)
# 2024
Derive_tree_results(Tree_models=Estimated_Trees_24, Testdata= Testdata_24, 
                    Model_Year=2024, Data_Year=2024, Type= "tree_pruned", 
                    OnlyConfusionMatrixResults=FALSE)
# results 2024 on estimated model 2023
Derive_tree_results(Tree_models=Estimated_Trees_23, Testdata= Testdata_24, 
                    Model_Year=2023, Data_Year=2024, Type= "tree_pruned", 
                    OnlyConfusionMatrixResults=TRUE)

################################################################################
# Step 3a: Random forests - randomForest package 
################################################################################

#Tune parameters ...# FUNCTION takes some time!
Params23_forest <- Tune_Parameters_Forest(Traindata_23[[1]], maxit=200)
Params24_forest <- Tune_Parameters_Forest(Traindata_24[[1]], maxit=200)

#Estimate random forests
Estimated_Forests_23 <- Estimate_forests(Traindata_23, Params23_forest)
Estimated_Forests_24 <- Estimate_forests(Traindata_24, Params24_forest)

#Save results:  most important explanatory variables, confusion matrices and accuracy
# 2023
Derive_forest_results(Forest_models=Estimated_Forests_23, Testdata=Testdata_23, 
                      Model_Year=2023, Data_Year=2023, Type= "forest_tuned", 
                      OnlyConfusionMatrixResults=FALSE, TargetType="class", 
                      prob_bound=NA)
# 2024
Derive_forest_results(Forest_models=Estimated_Forests_24, Testdata=Testdata_24, 
                      Model_Year=2024, Data_Year=2024, Type= "forest_tuned", 
                      OnlyConfusionMatrixResults=FALSE, TargetType="class", 
                      prob_bound=NA)

# results 2024 on estimated model 2023
Derive_forest_results(Forest_models=Estimated_Forests_23, Testdata=Testdata_24, 
                      Model_Year=2023, Data_Year=2024, Type= "forest_tuned", 
                      OnlyConfusionMatrixResults=TRUE, TargetType="class", 
                      prob_bound=NA)

# alternative approach: imputations based on estimated probabilities. 
# Below we consider a stringent variant. If the probability of correction is higher than 0.3 
# then a record is considered erroneous.
Derive_forest_results(Forest_models=Estimated_Forests_23, Testdata=Testdata_23, 
                      Model_Year=2023, Data_Year=2023, Type= "forest_prob", 
                      OnlyConfusionMatrixResults=FALSE, TargetType="prob", 
                      prob_bound=0.3)
# 2024
Derive_forest_results(Forest_models=Estimated_Forests_24, Testdata=Testdata_24, 
                      Model_Year=2024, Data_Year=2024, Type= "forest_prob", 
                      OnlyConfusionMatrixResults=FALSE, TargetType="prob", 
                      prob_bound=0.3)


################################################################################
# Step 3b: Random forests - Sinus package 
################################################################################

# estimate forest
Estimated_Sirus_23  <- Estimate_forests_with_Sirus (Traindata_23, number_of_rules=5)
Estimated_Sirus_24  <- Estimate_forests_with_Sirus (Traindata_24, number_of_rules=5)

# derive rules from estimated forests --choose one of the bootstrapreplicates
Derive_rules_from_Sirus (Estimated_Sirus_23, 1, 2023)
Derive_rules_from_Sirus (Estimated_Sirus_24, 1, 2024)

#Save results - derive confusion matrix - store matrix and accuracy  
# 2023
Save_ConfusionResults_Sirus(Tree_models = Estimated_Sirus_23, Testdata = Testdata_23, Model_Year=2023, Data_Year=2023, Type= "forest_sirus")
#2024
Save_ConfusionResults_Sirus(Tree_models = Estimated_Sirus_24, Testdata = Testdata_24, Model_Year=2024, Data_Year=2024, Type= "forest_sirus")

