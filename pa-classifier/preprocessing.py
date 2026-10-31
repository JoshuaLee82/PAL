import pandas as pd
import numpy as np

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
  df = df.replace("ND", np.nan)

  for column in df.columns:
    numeric = pd.to_numeric(df[column], errors="coerce")

    # impute missing values with mean
    if (numeric.notna().sum()):
      df[column] = numeric.fillna(numeric.mean())

  return df.drop(columns=["Patients", "Diagnosis"]), df["Diagnosis"]
