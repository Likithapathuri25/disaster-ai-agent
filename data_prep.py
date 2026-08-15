"""
Data loading / preprocessing utilities for:
  1. disaster-tweets (text, CSV)
  2. satellite-images-of-hurricane (images, folder-per-class)

Run this file directly to sanity-check that your paths are set up correctly:
    python data_prep.py
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from PIL import Image
from torch.utils.data import Dataset

import config


# ------------------------------------------------------------------
# TEXT DATA (disaster tweets)
# ------------------------------------------------------------------

def load_tweets_dataframe(csv_path: str = config.TWEETS_CSV_PATH) -> pd.DataFrame:
    """
    Loads the disaster-tweets CSV and normalizes column names.
    Handles minor column-naming differences across Kaggle CSV versions.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Could not find {csv_path}. Download 'vstepanenko/disaster-tweets' "
            f"from Kaggle, unzip it, and update TWEETS_CSV_PATH in config.py."
        )

    df = pd.read_csv(csv_path)

    # Normalize likely column name variants
    text_col_candidates = ["text", "tweet", "Tweet", "Text"]
    label_col_candidates = ["target", "label", "Target", "Label", "class"]

    text_col = next((c for c in text_col_candidates if c in df.columns), None)
    label_col = next((c for c in label_col_candidates if c in df.columns), None)

    if text_col is None or label_col is None:
        raise ValueError(
            f"Could not auto-detect text/label columns. Columns found: {list(df.columns)}. "
            f"Please rename them to 'text' and 'target' manually."
        )

    df = df.rename(columns={text_col: "text", label_col: "target"})
    df = df[["text", "target"]].dropna()
    df["target"] = df["target"].astype(int)

    return df.reset_index(drop=True)


def get_text_train_val_split(test_size: float = 0.15):
    df = load_tweets_dataframe()

    # --------------------------------------------------------------
    # BALANCE THE DATASET
    # Original dataset:
    # Class 0 = 9256
    # Class 1 = 2114
    #
    # We use 2000 samples from each class.
    # Total = 4000 balanced samples.
    # --------------------------------------------------------------

    df_class_0 = df[df["target"] == 0].sample(
        n=2000,
        random_state=config.SEED
    )

    df_class_1 = df[df["target"] == 1].sample(
        n=2000,
        random_state=config.SEED
    )

    df = pd.concat(
        [df_class_0, df_class_1],
        ignore_index=True
    )

    # Shuffle the balanced dataset
    df = df.sample(
        frac=1,
        random_state=config.SEED
    ).reset_index(drop=True)

    # Train / validation split
    train_df, val_df = train_test_split(
        df,
        test_size=test_size,
        random_state=config.SEED,
        stratify=df["target"]
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True)
    )


class TweetTextDataset(Dataset):
    """PyTorch Dataset wrapping tokenized tweet text for RoBERTa fine-tuning."""

    def __init__(self, dataframe, tokenizer, max_len=config.TEXT_MAX_LEN):
        self.texts = dataframe["text"].tolist()
        self.labels = dataframe["target"].tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )

        item = {
            k: v.squeeze(0)
            for k, v in enc.items()
        }

        item["labels"] = self.labels[idx]

        return item


# ------------------------------------------------------------------
# IMAGE DATA (satellite hurricane damage)
# ------------------------------------------------------------------

CLASS_NAMES = ["no_damage", "damage"]  # index 0 / index 1


def list_image_paths(folder: str):
    """
    Walks a folder structured as folder/<class_name>/*.jpg and returns
    (path, label_idx) pairs. Class name matching is case-insensitive
    and tolerant of the 'flooding'/'damage' naming used in this dataset.
    """

    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"Could not find image folder {folder}. Download "
            f"'kmader/satellite-images-of-hurricane' from Kaggle, unzip it, "
            f"and update IMAGES_* paths in config.py."
        )

    samples = []

    for class_dir in sorted(os.listdir(folder)):
        class_path = os.path.join(folder, class_dir)

        if not os.path.isdir(class_path):
            continue

        name_lower = class_dir.lower()

        if "no" in name_lower and "damage" in name_lower:
            label = 0

        elif "damage" in name_lower:
            label = 1

        else:
            # Unknown folder name - skip
            continue

        for fname in os.listdir(class_path):
            if fname.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                samples.append(
                    (os.path.join(class_path, fname), label)
                )

    return samples


class SatelliteImageDataset(Dataset):
    """PyTorch Dataset wrapping satellite images for ViT fine-tuning."""

    def __init__(self, samples, processor):
        self.samples = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        image = Image.open(path).convert("RGB")

        pixel_values = self.processor(
            images=image,
            return_tensors="pt"
        )["pixel_values"].squeeze(0)

        return {
            "pixel_values": pixel_values,
            "labels": label
        }


# ------------------------------------------------------------------
# SANITY CHECK
# ------------------------------------------------------------------

if __name__ == "__main__":

    print("Checking text dataset...")

    try:
        df = load_tweets_dataframe()

        print(
            f"  Loaded {len(df)} tweets. "
            f"Label distribution:\n{df['target'].value_counts()}"
        )

    except Exception as e:
        print(f"  [!] {e}")

    print("\nChecking image dataset...")

    try:
        samples = list_image_paths(config.IMAGES_TRAIN_DIR)

        print(
            f"  Found {len(samples)} training images "
            f"across classes {CLASS_NAMES}"
        )

    except Exception as e:
        print(f"  [!] {e}")