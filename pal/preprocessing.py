import pandas as pd
import numpy as np

def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:

  # remove the disclaimer
  df = df.drop(df.index[-1])

  # remove clinical data after ACTH simulation and surgery
  df.columns = [" ".join(column.split()) for column in df.columns]
  df = df.drop(columns = [
    "Therapy",
    "LI before ACTH stimulation",
    "LI after ACTH stimulation",
    "CSI before ACTH stimulation",
    "CSI after ACTH stimulation",
    "PAC on APA side before ACTH stimulation",
    "PAC on contralateral side before ACTH stimulation",
    "PAC on APA side after ACTH stimulation",
    "PAC on contralateral side after ACTH stimulation",
    "KCNJ5",
    "ATP1A1",
    "ATP2B3",
    "CACNA1D",
    "Antihypertensive agents after treatment",
    "SBP after surgery (mmHg)",
    "DBP after surgery (mmHg)"
    ])

  # remove patients excluded from research paper analysis
  for index, patient in df["Patients"].items():
    if "*" in str(patient):
      df = df.drop([index])

  df = df.replace("ND", np.nan)

  # outlier serum potassium value of 63.0 
  df.loc[df["K (mEq/L)"] > 10, "K (mEq/L)"] = np.nan

  for column in df.columns:
    numeric = pd.to_numeric(df[column], errors="coerce")

    # impute missing values with mean
    if (numeric.notna().sum()):
      df[column] = numeric.fillna(numeric.mean())
      
  df = df.replace("M", 0).replace("F", 1)
  df = df.replace("APA", 0).replace("BHA", 1)

  df.to_csv("data/fpa-dataset.csv", sep=",", index = False, header = True)
  
  X = df.drop(columns=["Patients", "Diagnosis"])
  y = pd.to_numeric(df["Diagnosis"], errors="raise").astype("int64")

  return X, y
