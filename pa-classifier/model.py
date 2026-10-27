import torch

from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def create_model(model_choice: str) -> torch.nn.Module:
  match model_choice:
    case "catboost":
      return CatBoostClassifier()

    case "logistic-regression":
      return make_pipeline(StandardScaler(), LogisticRegression())

    case _:
      raise ValueError(f"Unknown model type: {model_choice}. Please select one of the following:\n - catboost\n - logistic-regression\n")