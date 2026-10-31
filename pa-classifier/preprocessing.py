import pandas as pd

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
  # columns to remove
  x = [2, 9, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]

  print(df.columns)

  # feature = df.drop(columns = x)
  # print(feature.columns)

  # should we save the preprocessed data?
  # feature.to_csv("./pa-classifier/src/preprocessed_data.csv", index=False, header=False)

  # return feature

df = pd.read_csv("data/dataset.csv", sep=",", header=None)
preprocess(df)