import os

# ----------------------------------------------------------------------
# 1. DATASET PATHS
# ----------------------------------------------------------------------

# Disaster tweets dataset
TWEETS_CSV_PATH = "data/tweets.csv"


# Satellite Images of Hurricane Damage dataset
IMAGES_ROOT = "data/Satellite Images of Hurricane Damage"

IMAGES_TRAIN_DIR = os.path.join(
    IMAGES_ROOT,
    "train_another"
)

IMAGES_VAL_DIR = os.path.join(
    IMAGES_ROOT,
    "validation_another"
)

IMAGES_TEST_DIR = os.path.join(
    IMAGES_ROOT,
    "test_another"
)


# ----------------------------------------------------------------------
# 2. MODEL CHECKPOINTS
# ----------------------------------------------------------------------

TEXT_MODEL_NAME = "roberta-base"

IMAGE_MODEL_NAME = "google/vit-base-patch16-224"


TEXT_MODEL_OUT_DIR = "checkpoints/roberta_disaster_text"

IMAGE_MODEL_OUT_DIR = "checkpoints/vit_disaster_image"


# ----------------------------------------------------------------------
# 3. TRAINING HYPERPARAMETERS
# ----------------------------------------------------------------------

# Text model
TEXT_MAX_LEN = 128
TEXT_BATCH_SIZE = 64
TEXT_EPOCHS = 1
TEXT_LR = 2e-5


# Image model
IMAGE_SIZE = 224
IMAGE_BATCH_SIZE = 32
IMAGE_EPOCHS = 1
IMAGE_LR = 3e-5


# Random seed
SEED = 42