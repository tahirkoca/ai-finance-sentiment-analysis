import os
import glob
import pandas as pd
import argparse
from pathlib import Path
from tqdm import tqdm

# Repo kökü: veriCek/py Dosyaları/csv_to_excel.py
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

def convert_to_excel(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    if not os.path.exists(input_dir):
        print(f"Error: Input directory not found: {input_dir}")
        return

    files = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    print(f"Found {len(files)} CSV files in {input_dir}")

    for file_path in tqdm(files, desc="Converting"):
        filename = os.path.basename(file_path)
        excel_filename = filename.replace('.csv', '.xlsx')
        output_path = os.path.join(output_dir, excel_filename)

        if os.path.exists(output_path):
            print(f"Skipping {excel_filename} (Already exists)")
            continue

        try:
            # Read CSV
            df = pd.read_csv(file_path, encoding='utf-8', on_bad_lines='skip', engine='python')
            
            # Write to Excel
            df.to_excel(output_path, index=False, engine='openpyxl')
        except Exception as e:
            print(f"Failed to convert {filename}: {e}")

    print("All conversions complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch convert CSV to Excel")
    parser.add_argument(
        "--input",
        default=str(REPO_ROOT / "veriCek" / "etiketli_csv"),
        help="CSV klasörü (varsayılan: repo/veriCek/etiketli_csv)",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "veriCek" / "etiketli_excel"),
        help="Çıktı Excel klasörü (varsayılan: repo/veriCek/etiketli_excel)",
    )
    
    args = parser.parse_args()
    
    convert_to_excel(args.input, args.output)
