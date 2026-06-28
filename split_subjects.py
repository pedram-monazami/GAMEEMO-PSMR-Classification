import pandas as pd
import numpy as np
from pathlib import Path

NUM_SUBJECTS = 28
NUM_TRAIN_SUBJECTS = 20
NUM_VALIDATION_SUBJECTS = 4
NUM_TEST_SUBJECTS = 4
RANDOM_SEED = 42
OUTPUT_DIR = Path("./data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

all_subject_folders = np.array([f"(S{i:02})" for i in range(1, NUM_SUBJECTS + 1)])

np.random.seed(RANDOM_SEED)
np.random.shuffle(all_subject_folders)

test_subjects = all_subject_folders[:NUM_TEST_SUBJECTS]
train_subjects = all_subject_folders[NUM_TEST_SUBJECTS:NUM_TEST_SUBJECTS+NUM_TRAIN_SUBJECTS]
val_subjects = all_subject_folders[NUM_TEST_SUBJECTS+NUM_TRAIN_SUBJECTS:]

test_df = pd.DataFrame({
    'split': 'test',
    'subject_folder': test_subjects
})
test_df.to_csv(OUTPUT_DIR / 'test_subjects.csv', index=False)

train_df = pd.DataFrame({
    'split': 'train',
    'subject_folder': train_subjects
})
val_df = pd.DataFrame({
    'split': 'val',
    'subject_folder': val_subjects
})

train_val_df = pd.concat((train_df, val_df), axis=0)
train_val_df.to_csv(OUTPUT_DIR / 'train_val_subjects.csv', index=False)
