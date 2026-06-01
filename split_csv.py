import pandas as pd
import os
import math

INPUT_FILE = "cicids_processed.csv"
NUM_FILES = 10
MAX_MB = 100
CHUNK_SIZE = 50_000

# Total size in MB
total_size_mb = os.path.getsize(INPUT_FILE) / (1024 * 1024)
target_mb = min(total_size_mb / NUM_FILES, MAX_MB)

print(f"Total size: {total_size_mb:.2f} MB")
print(f"Target per file: {target_mb:.2f} MB")

file_index = 1
current_file = f"cicids_part_{file_index}.csv"
current_size = 0
header_written = False

for chunk in pd.read_csv(INPUT_FILE, chunksize=CHUNK_SIZE):
    if not header_written:
        chunk.to_csv(current_file, index=False)
        header_written = True
    else:
        chunk.to_csv(current_file, index=False, header=False, mode="a")

    current_size = os.path.getsize(current_file) / (1024 * 1024)

    if current_size >= target_mb and file_index < NUM_FILES:
        print(f"Saved {current_file} | Size: {current_size:.2f} MB")
        file_index += 1
        current_file = f"cicids_part_{file_index}.csv"
        header_written = False

print("Exact 10-file split completed successfully!")
