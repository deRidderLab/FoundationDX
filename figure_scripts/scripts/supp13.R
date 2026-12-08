#!/usr/bin/env Rscript

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
source(file.path(dirname(script_file), "4e.R"), local = TRUE)

train_only_arm <- transform(
  figure_4b_arms[figure_4b_arms$model == "coxnet_combat", ],
  model = "coxnet_train_only", correction = "combat_train_only", setting = 4L,
  label = "Coxnet (train-only ComBat)"
)
run_lodo_panel("supp13", rbind(figure_4b_arms, train_only_arm),
               comparison_names = c("none", "combat", "train_only"), metrics = c("auc", "cindex"))
