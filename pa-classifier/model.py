import torch

import pandas as pd

from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import roc_auc_score

def create_model(model_choice: str, l1_ratio: float = 0.0, C: float = 1.0) -> torch.nn.Module:
  match model_choice:
    case "catboost":
      return CatBoostClassifier()

    case "logistic-regression":
      return LogisticRegression(l1_ratio=l1_ratio, C=C, solver="liblinear", fit_intercept=True, random_state=1)
      # clf = LogisticRegression(penalty=penalty, C=C, solver="liblinear", fit_intercept=False,
      #                       random_state=seed, class_weight={-1: 1, 1: 2})

    case _:
      raise ValueError(f"Unknown model type: {model_choice}. Please select one of the following:\n - catboost\n - logistic-regression\n")


def train_lr(model: torch.nn.Module, X: pd.DataFrame, y: pd.DataFrame):
  
  # X_train, X_test, y_train, y_test = train_test_split(
  #   X,
  #   y,
  #   test_size=0.20,
  #   stratify=y,
  #   random_state=1
  # )
  
  model.fit(X_train, y_train)
  predictions = model.predict(X_test)
  print(f"AUROC score: {roc_auc_score(y_test, predictions)}")
