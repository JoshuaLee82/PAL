import torch

from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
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

def train_lr(df: pd.DataFrame, model_choice: str = "logistic-regression"):
  X = df.drop(columns=["Patients", "Diagnosis"])
  y = df["Diagnosis"]

  X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20
    stratify=y
    random_state=1
  )