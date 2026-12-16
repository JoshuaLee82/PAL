import os
import sys
import argparse
import pandas as pd
from pathlib import Path
from preprocessing import preprocess
from model import train_lr
from model import create_model

def main(argv: list[str]) -> int:
  parser = argparse.ArgumentParser(description="PAL: Model for primary aldosteronism disease subtype classification into either unilateral or bilateral")
  parser.add_argument("--model", required=True, help="Model choice: logistic-regression, random-forest, gradient-boost")
  parser.add_argument("--log", action = "store_true", help = "Perform transformation on features with skewed distributions")
  parser.add_argument("--cv", action = "store_true", help = "Run nested cross-validation")
  parser.add_argument("--data", default="data/ipa-dataset.csv", help="Path to data CSV file")

  args = parser.parse_args(argv)

  model_choice = args.model
  transform = args.log
  nested = args.cv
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

    model = create_model(model_choice = model_choice, transform = transform)
    train_lr(model, X, y, nested)

  except ValueError as error:
    print(str(error))
    return 1

  return 0

if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
