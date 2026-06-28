import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import h5py
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import time
import gc


def process_chunk(file_path_chunk: list):
    """
    Processes a list of file paths to compute the sum,
    sum-of-squares, and total pixel count.
    """
    chunk_sum = 0
    chunk_sum_squared = 0
    pixel_count = 0

    for file_path in file_path_chunk:
        try:
            with h5py.File(file_path, 'r') as f:
                data = f['data'][:].astype(np.float64)

            chunk_sum += np.sum(data)
            chunk_sum_squared += np.sum(data ** 2)

            if pixel_count == 0:
                pixel_count = data.shape[0] * data.shape[1]
            else:
                pixel_count += data.shape[0] * data.shape[1]

        except Exception as e:
            print(f"[Worker PID: {os.getpid()}] ERROR processing file {file_path}: {e}")
            continue

    return chunk_sum, chunk_sum_squared, pixel_count


def compute_mean_std_parallel(file_paths: list):
    """
    Calculates the channel-wise mean and std using a pool of parallel workers
    with a memory-safe and mathematically correct approach.
    """
    if not file_paths:
        print("Warning: Received an empty list of file paths. Cannot compute stats.")
        return None, None

    num_cores = 16

    file_chunks = np.array_split(file_paths, num_cores)

    print(f"Starting parallel computation with {num_cores} workers for {len(file_paths)} files.")
    start_time = time.time()

    total_sum = 0
    total_sum_squared = 0
    total_pixel_count = 0

    with ProcessPoolExecutor(max_workers=num_cores) as executor:
        future_to_chunk = {executor.submit(process_chunk, chunk): chunk for chunk in file_chunks}

        for future in tqdm(as_completed(future_to_chunk), total=len(file_chunks), desc="Processing Chunks"):
            try:
                chunk_sum, chunk_sum_squared, pixel_count = future.result()
                total_sum += chunk_sum
                total_sum_squared += chunk_sum_squared
                total_pixel_count += pixel_count
            except Exception as e:
                print(f"A chunk failed to process: {e}")

    print(f"--- All workers finished in {time.time() - start_time:.2f} seconds. Aggregating results. ---")

    if total_pixel_count == 0:
        print("Error: Total pixel count is zero. No files were processed successfully.")
        return None, None

    mean = total_sum / total_pixel_count
    variance = (total_sum_squared / total_pixel_count) - mean ** 2
    std = np.sqrt(variance + 1e-8)

    del total_sum, total_sum_squared
    gc.collect()

    return mean.astype(np.float32), std.astype(np.float32)


if __name__ == "__main__":
    SUBJECTS_CSV_PATH = Path("./data/train_val_subjects.csv")
    CSV_PATH = Path("./data/ps_raw.csv")
    OUTPUT_DIR = Path("./data")
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    print("Loading data files...")
    subjects_data = pd.read_csv(SUBJECTS_CSV_PATH)
    data_df = pd.read_csv(CSV_PATH)

    data_df['subject_folder'] = data_df['file_path'].apply(lambda p: Path(p).parent.name)

    train_subjects = subjects_data[subjects_data['split'] == 'train']['subject_folder'].tolist()
    train_df = data_df[data_df['subject_folder'].isin(train_subjects)]
    train_file_paths = train_df['file_path'].tolist()

    mean, std = compute_mean_std_parallel(train_file_paths)

    np.save(OUTPUT_DIR / f'mean_raw', mean)
    np.save(OUTPUT_DIR / f'std_raw', std)
    print(f"Mean: {np.round(mean, 4)}\nStd:  {np.round(std, 4)}")
    print("\nAll normalization statistics have been computed and saved.")