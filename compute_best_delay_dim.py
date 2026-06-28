import pandas as pd
import numpy as np
from pathlib import Path
from gtda.time_series import takens_embedding_optimal_parameters
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc

BASE_DATA_DIR = Path('./GAMEEMO')
OUTPUT_CSV_PATH = Path('./data/embedding_parameters.csv')
SAMPLING_RATE = 128
EPOCH_DURATION = 1.99
EPOCH_SAMPLES = int(SAMPLING_RATE * EPOCH_DURATION)  # Should be 255
MAX_TIME_DELAY = 15
MAX_DIMENSION = 10
MAX_WORKERS = 16
NUM_SUBJECTS = 28
NUM_CHANNELS = 14
NUM_GAMES = 4


def process_eeg_file_for_takens(task: tuple):
    """
    Parameters:
        task (tuple): A tuple containing (subject_number, game_number, path_to_csv).

    Returns:
        list: A list of dictionaries, where each dictionary holds the result for one epoch.
    """
    sub_num, game_num, csv_path, position_id = task
    results_for_file = []

    try:
        df = pd.read_csv(csv_path)
        channel_names = df.columns.tolist()[:NUM_CHANNELS]
        num_epochs = len(df) // EPOCH_SAMPLES
        progress_desc = f"[S{sub_num:02}-G{game_num:02}]"
        inner_pbar = tqdm(
            total=len(channel_names) * num_epochs,
            desc=progress_desc,
            position=position_id,
            leave=False
        )
        for channel_name in channel_names:
            for epoch_num in range(num_epochs):
                start_idx = epoch_num * EPOCH_SAMPLES
                end_idx = start_idx + EPOCH_SAMPLES

                epoch_data = df[channel_name].iloc[start_idx:end_idx].values

                try:
                    delay, dim = takens_embedding_optimal_parameters(
                        epoch_data,
                        max_time_delay=MAX_TIME_DELAY,
                        max_dimension=MAX_DIMENSION,
                        n_jobs=1
                    )
                except Exception as e:
                    print("Calculating error in worker-level function:", e)
                    delay, dim = np.nan, np.nan

                results_for_file.append({
                    'subject': sub_num,
                    'game': game_num,
                    'channel': channel_name,
                    'epoch': epoch_num + 1,
                    'time_delay': delay,
                    'embedding_dim': dim
                })

                inner_pbar.update(1)

        inner_pbar.close()
        del df
        gc.collect()
        return results_for_file

    except Exception as e:
        if 'inner_pbar' in locals() and inner_pbar:
            inner_pbar.close()
        print(f"[Worker Error] Failed to process file {csv_path}: {e}")
        return []


def main():
    OUTPUT_CSV_PATH.parent.mkdir(exist_ok=True, parents=True)

    tasks = []
    print("Scanning for data files...")
    for sub_num in range(1, NUM_SUBJECTS + 1):
        subject_id_folder = f"(S{sub_num:02})"
        for game_num in range(1, NUM_GAMES + 1):
            csv_path = BASE_DATA_DIR / subject_id_folder / "Preprocessed EEG Data" / ".csv format" / f"S{sub_num:02d}G{game_num}AllChannels.csv"
            if csv_path.is_file():
                tasks.append((sub_num, game_num, csv_path))

    if not tasks:
        print("Fatal Error: No data files found. Please check the `BASE_DATA_DIR` path and your directory structure.")
        return

    print(f"Found {len(tasks)} files to process. Starting parallel computation with {MAX_WORKERS} workers.")

    all_results = []

    with ProcessPoolExecutor(max_workers=MAX_WORKERS, maxtasksperchild=1) as executor:
            futures = {executor.submit(process_eeg_file_for_takens, task + (i % MAX_WORKERS + 1,)): task
            for i, task in enumerate(tasks)}

            for future in tqdm(as_completed(futures), total=len(tasks), desc="Processing Files", position=0):
                try:
                    results_from_worker = future.result()
                    if results_from_worker:
                        all_results.extend(results_from_worker)
                except Exception as e:
                    task_info = futures[future]
                    print(f"A critical error occurred while processing task {task_info}: {e}")

    print(f"\nProcessing complete. Aggregated {len(all_results)} results.")

    if not all_results:
        print("No results were generated.")
        return

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(OUTPUT_CSV_PATH, index=False)

    print(f"Saved results to {OUTPUT_CSV_PATH}.")


if __name__ == "__main__":
    main()