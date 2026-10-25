import pandas as pd

# columns to remove
x = [2, 9, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]

df = pd.read_csv("./pa-classifier/data/dataset.csv", header=None)
print(df.columns)

feature = df.drop(columns = x)
print(feature.columns)

feature.to_csv("./pa-classifier/src/preprocessed_data.csv", index=False, header=False)