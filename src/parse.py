import argparse
import csv

def convert_to_csv(input_file, output_file):
    with open(input_file, "r", encoding="utf-8-sig", newline="") as source:
        with open(output_file, "w", encoding="utf-8", newline="") as destination:
            reader = csv.reader(source, delimiter="\t")
            writer = csv.writer(destination)

            for row in reader:
                if row:
                    writer.writerow([value.strip() for value in row])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert tab-separated text to CSV.")
    parser.add_argument("input_file", help="Path to the raw text file")
    parser.add_argument("output_file", help="Path to the output CSV file")
    args = parser.parse_args()

    convert_to_csv(args.input_file, args.output_file)