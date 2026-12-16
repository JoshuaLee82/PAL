import argparse
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import PowerTransformer

def check_distribution(file):
    df = pd.read_csv(file, header = 0)

    continuous = []
    for column in df.columns:
        if df[column].nunique() > 2:
            continuous.append(column)

    for column in continuous:
        skew = df[column].skew()
        min = df[column].min()
        print(f"{column} skew: {skew} | minimum value: {min}")

def data_transformation():
    log_cols = [
        "PRA (ng/ml/h)",
        "PAC (pg/ml)",
        "ARR",
        "Urinay aldosterone (μg/day)",
        "ARR after 50 mg captopril loading",
        "PRA after furosemide standing test",
        "PAC after saline load test",
        "Antihypertensive agents at diagnosis",
    ]

    yeo_cols = [
        "PAC reduction rate after saline infusion test (%)",
    ]

    transform = ColumnTransformer(
        transformers=[
            ("log1p", FunctionTransformer(np.log1p, validate=False), log_cols),
            ("yeo_johnson", PowerTransformer(method="yeo-johnson"), yeo_cols),
        ],
        remainder="passthrough",
    )

    return transform

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Explore and perform feature logarithmic transformations.")
    parser.add_argument("file", nargs = "?", default = "data/fpa-dataset.csv", help = "Path to data CSV file")
    args = parser.parse_args() 

    check_distribution(args.file)