
import os
import glob
import asyncio
from process_batch import process_single_file

INPUT_DIR = "/Users/emirkoc/Desktop/veriCek/egitim_parcalari"
OUTPUT_DIR = "/Users/emirkoc/Desktop/veriCek/etiketli"

async def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")

    # List all csv files
    files = sorted(glob.glob(os.path.join(INPUT_DIR, "parca_*.csv")))
    print(f"Found {len(files)} files to process.")

    for file_path in files:
        filename = os.path.basename(file_path)
        # Format: e_parca_XX.csv
        output_filename = f"e_{filename}"
        output_path = os.path.join(OUTPUT_DIR, output_filename)

        # We do NOT check if output exists here anymore, 
        # because process_single_file handle RESUME logic internally.
        
        print(f"\n=== Processing {filename} -> {output_filename} ===")
        # Call the processing function
        await process_single_file(file_path, output_path)

if __name__ == "__main__":
    asyncio.run(main())
