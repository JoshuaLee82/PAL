import torch
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from transformation import data_transformation
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def create_model(model_choice: str, l1_ratio: float = 0.0, C: float = 1.0, transform: bool = False) -> torch.nn.Module:
  match model_choice:
    case "logistic-regression":
      if transform:
        return make_pipeline(
          data_transformation(),
          StandardScaler(), 
          LogisticRegression(solver = "saga", max_iter = 10000, random_state = 1)
          )
      
      else:
        return make_pipeline(
          StandardScaler(),
          LogisticRegression(solver = "saga", max_iter = 10000, random_state = 1)
        )

    case "random-forest":
          return RandomForestClassifier(random_state = 1)

    case "gradient-boost":
      return CatBoostClassifier(verbose = 0, random_seed = 1)

    case _:
      raise ValueError(f"Unknown model type: {model_choice}. Please select one of the following:\n - catboost\n - logistic-regression\n")

def train_lr(model: torch.nn.Module, X: pd.DataFrame, y: pd.DataFrame, nested: bool = False):

  # creates five folds (n_splits), four for training and one for testing
  outer_cv = StratifiedKFold(
    n_splits = 5,
    shuffle = True,
    random_state = 1
  )

  inner_cv = StratifiedKFold(
    n_splits = 5,
    shuffle = True,
    random_state = 2
  )

  if isinstance(model, CatBoostClassifier):
    param_grid = {}

  elif isinstance(model, RandomForestClassifier):
    param_grid = {}

  else:
    param_grid = {
        "logisticregression__C": [0.01, 0.1, 1.0, 10.0, 100],
        "logisticregression__l1_ratio": [0.0, 0.5, 1.0],
    }

  counter = 0
  total = 0
  scores = []

  for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start = 1):
    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    if nested:
      estimator = GridSearchCV(
          estimator = model, param_grid = param_grid, cv = inner_cv, scoring = "roc_auc"
      )
      estimator.fit(X_train, y_train)
      predictions = estimator.predict_proba(X_test)[:, 1]
      print(f"fold {fold}: AUROC score {roc_auc_score(y_test, predictions)} | best params: {estimator.best_params_}")
      scores.append(roc_auc_score(y_test, predictions)) 

    else:
      model.fit(X_train, y_train)
      predictions = model.predict_proba(X_test)[:, 1]
      print(f"fold {fold}: AUROC score {roc_auc_score(y_test, predictions)}")
      scores.append(roc_auc_score(y_test, predictions))

  # finds mean AUROC score
  for i in range(len(scores)):
    counter += 1
    total += scores[i]

  print(f"AUROC score: {total/counter}")
