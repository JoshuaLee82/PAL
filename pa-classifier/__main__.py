import os
import sys
import argparse
import pandas as pd
from pathlib import Path
from preprocessing import preprocess
from model import train_lr
from model import create_model

def main(argv: list[str]) -> int:
  parser = argparse.ArgumentParser(description="PA Classifier: Model for primary aldosteronism disease subtype classification into either unilateral or bilateral")
  parser.add_argument("--model", required=True, help="Model choice: catboost, logistic-regression")
  parser.add_argument("--data", default="data/ipa-dataset.csv", help="Path to data CSV file")

  args = parser.parse_args(argv)

  model_choice = args.model
  data_path = Path(args.data)

  if not os.path.isfile(data_path):
    print(f"Data file at {data_path} does not exist")
    return 1

  if data_path.suffix != ".csv":
    print(f"{data_path} must be a csv file")
    return 1

  try:
    X, y = preprocess(pd.read_csv(data_path, header = 1))
    print(X, y)

    # removed "l1"
    # small C leads to underfit; large C leads to overfit; C = 0.1 has the highest AUROC score.
    # for l1_ratio in [0.0]:
    #   for C in [0.05, 0.075, 0.1, 0.125, 0.15, 0.175]:
    #     print(f"l1_ratio: {l1_ratio}, C: {C}")
    #     model = create_model(model_choice, l1_ratio, C)

    #     train_lr(model, X, y)

    # baseline model
    model = create_model(model_choice)
    train_lr(model, X, y)

  except ValueError as error:
    print(str(error))
    return 1

  return 0

if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
