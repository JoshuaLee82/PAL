import pandas as pd
import numpy as np


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
  df = df.replace("ND", np.nan)

  for column in df.columns:
    numeric = pd.to_numeric(df[column], errors="coerce")

    # impute missing values with mean
    if (numeric.notna().sum()):
      df[column] = numeric.fillna(numeric.mean())
      
  df = df.replace("M", 0).replace("F", 1)
  
  df = df.replace("APA", 0).replace("BHA", 1)
  
  print(df)
  
  X = df.drop(columns=["Patients", "Diagnosis"])
  y = pd.to_numeric(df["Diagnosis"], errors="raise").astype("int64")

  return X, y
