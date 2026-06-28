import os
import pandas as pd
import numpy as np
import h5py
import cv2
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc

os.environ['SSQ_GPU'] = '1'

BASE_DATA_DIR = Path('./GAMEEMO')
OUTPUT_DIR = Path('./data/GAMEEMO PS RAW')
SAMPLING_RATE = 128
EPOCH_DURATION = 1.999
EPOCH_SAMPLES = 255  # 255 samples -> 150 epochs
NUM_SUBJECTS = 28
NUM_GAMES = 4
NUM_CHANNELS = 14
CHANNELS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
IMAGE_SIZE = (256, 256)
DO_RESIZE = False
MAX_WORKERS = 16
EMBEDDING_DIMENSION = 5
TIME_DELAY = 2

def phase_space_embed(signal, m=5, tau=2):
    """Time-delay embedding of a 1D signal."""
    n_points = len(signal) - (m - 1) * tau
    embedded = np.zeros((n_points, m))
    for i in range(m):
        embedded[:, i] = signal[i * tau : i * tau + n_points]
    return embedded


def process_single_game_file(task):
    """
    Worker function that processes all epochs from a single CSV file.
    This is a self-contained unit of work designed to be memory-safe.

    Args:
        task (tuple): (subject_number, game_number)

    Returns:
        tuple: (list_of_ps_paths, list_of_labels, error_message)
    """
    sub_num, game_num = task
    subject_id_folder = f"(S{sub_num:02})"

    try:
        csv_path = BASE_DATA_DIR / subject_id_folder / "Preprocessed EEG Data" / ".csv format" / f"S{sub_num:02}G{game_num}AllChannels.csv"
        if not csv_path.is_file():
            return [], [], [], f"Warning: File not found: {csv_path}"

        eeg_data_full = pd.read_csv(csv_path)
        num_epochs = len(eeg_data_full) // EPOCH_SAMPLES

        if num_epochs == 0:
            return [], [], [], f"Warning: Not enough data in {csv_path}"

        ps_paths = []
        labels = []

        for epoch_num in range(num_epochs):
            part_id = f"P{epoch_num + 1:03}"
            file_path = OUTPUT_DIR / subject_id_folder / f"S{sub_num:02}G{game_num}{part_id}.hdf5"

            start_idx = epoch_num * EPOCH_SAMPLES
            end_idx = start_idx + EPOCH_SAMPLES
            epoch_data = eeg_data_full.iloc[start_idx:end_idx]

            embedded_channels = [
                phase_space_embed(epoch_data[ch].values, m=EMBEDDING_DIMENSION, tau=TIME_DELAY) for ch in CHANNELS
            ]
            if DO_RESIZE:
                phase_mat = cv2.resize(np.hstack(embedded_channels), dsize=IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
            else:
                phase_mat = np.hstack(embedded_channels)

            with h5py.File(file_path, "w") as f:
                f.create_dataset("data", data=phase_mat.astype(np.float32), compression="gzip", compression_opts=9)

            ps_paths.append(str(file_path))
            labels.append(game_num - 1)

        del eeg_data_full
        gc.collect()
        return ps_paths, labels, None

    except Exception as e:
        error_msg = f"CRITICAL FAILURE on S{sub_num}-G{game_num}: {e}"
        gc.collect()
        return [], [], error_msg


def create_dataset_parallel():
    """ Main function to dispatch file-level tasks to parallel workers. """
    print("Preparing directories...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for sub_num in range(1, NUM_SUBJECTS + 1):
        subject_id_folder = f"(S{sub_num:02})"
        os.makedirs(OUTPUT_DIR / subject_id_folder, exist_ok=True)

    tasks = [(sub, game) for sub in range(1, NUM_SUBJECTS + 1) for game in range(1, NUM_GAMES + 1)]

    print(f"Found {len(tasks)} files to process.")
    print(f"Starting memory-safe parallel processing with up to {MAX_WORKERS} workers.")

    all_ps_paths = []
    all_labels = []

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {executor.submit(process_single_game_file, task): task for task in tasks}

        for future in tqdm(as_completed(future_to_task), total=len(tasks), desc="Processing Files"):
            try:
                ps_paths, labels, error = future.result()
                if error:
                    print(f"ERROR: {error}")
                else:
                    all_ps_paths.extend(ps_paths)
                    all_labels.extend(labels)
            except Exception as e:
                print(f"A critical error occurred in the executor for task {future_to_task[future]}: {e}")

    print("\nProcessing complete. Saving file path CSVs...")

    if all_ps_paths:
        ps_df = pd.DataFrame({'file_path': all_ps_paths, 'label': all_labels})
        ps_df.sort_values(by='file_path', inplace=True)
        ps_df.to_csv('./data/ps_raw.csv', index=False)

        print("CSV saved successfully.")
    else:
        print("No data was processed successfully. CSV will not be created.")


if __name__ == '__main__':
    create_dataset_parallel()
