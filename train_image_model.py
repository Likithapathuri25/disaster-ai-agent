import numpy as np
import torch

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from transformers import (
    ViTImageProcessor,
    ViTForImageClassification,
    Trainer,
    TrainingArguments,
)

import config

from data_prep import (
    list_image_paths,
    SatelliteImageDataset,
    CLASS_NAMES,
)


def compute_metrics(eval_pred):
    logits, labels = eval_pred

    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="binary",
        zero_division=0
    )

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def image_data_collator(features):
    pixel_values = torch.stack(
        [x["pixel_values"] for x in features]
    )

    labels = torch.tensor(
    [int(x["labels"]) for x in features],
    dtype=torch.long
    )
    

    return {
        "pixel_values": pixel_values,
        "labels": labels
    }


def main():

    print(
        "Loading image processor/model:",
        config.IMAGE_MODEL_NAME
    )

    processor = ViTImageProcessor.from_pretrained(
        config.IMAGE_MODEL_NAME
    )

    model = ViTForImageClassification.from_pretrained(
        config.IMAGE_MODEL_NAME,
        num_labels=2,
        id2label={
            0: CLASS_NAMES[0],
            1: CLASS_NAMES[1]
        },
        label2id={
            CLASS_NAMES[0]: 0,
            CLASS_NAMES[1]: 1
        },
        ignore_mismatched_sizes=True,
    )

    print("Listing training/validation images...")

    train_samples = list_image_paths(
        config.IMAGES_TRAIN_DIR
    )

    val_samples = list_image_paths(
        config.IMAGES_VAL_DIR
    )

    # ---------------------------------------------------------
    # QUICK RUN
    # 1000 images from each class = 2000 training images
    # 250 images from each class = 500 validation images
    # ---------------------------------------------------------

    train_damage = [
        x for x in train_samples
        if x[1] == 1
    ]

    train_no_damage = [
        x for x in train_samples
        if x[1] == 0
    ]

    val_damage = [
        x for x in val_samples
        if x[1] == 1
    ]

    val_no_damage = [
        x for x in val_samples
        if x[1] == 0
    ]

    rng = np.random.default_rng(config.SEED)

    train_damage = list(
        rng.choice(
            train_damage,
            size=min(1000, len(train_damage)),
            replace=False
        )
    )

    train_no_damage = list(
        rng.choice(
            train_no_damage,
            size=min(1000, len(train_no_damage)),
            replace=False
        )
    )

    val_damage = list(
        rng.choice(
            val_damage,
            size=min(250, len(val_damage)),
            replace=False
        )
    )

    val_no_damage = list(
        rng.choice(
            val_no_damage,
            size=min(250, len(val_no_damage)),
            replace=False
        )
    )

    train_samples = train_damage + train_no_damage
    val_samples = val_damage + val_no_damage

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)

    print(
        f"Quick run - Train images: {len(train_samples)}, "
        f"Val images: {len(val_samples)}"
    )

    train_ds = SatelliteImageDataset(
        train_samples,
        processor
    )

    val_ds = SatelliteImageDataset(
        val_samples,
        processor
    )

    training_args = TrainingArguments(
        output_dir=config.IMAGE_MODEL_OUT_DIR,

        num_train_epochs=config.IMAGE_EPOCHS,

        per_device_train_batch_size=config.IMAGE_BATCH_SIZE,
        per_device_eval_batch_size=config.IMAGE_BATCH_SIZE,

        learning_rate=config.IMAGE_LR,

        eval_strategy="epoch",
        save_strategy="epoch",

        load_best_model_at_end=True,
        metric_for_best_model="f1",

        logging_steps=25,

        report_to=[],

        seed=config.SEED,

        remove_unused_columns=False,

        label_names=["labels"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        data_collator=image_data_collator,
    )

    print("Starting training...")

    trainer.train()

    print("Final evaluation:")

    metrics = trainer.evaluate()

    print(metrics)

    print(
        f"Saving best model to "
        f"{config.IMAGE_MODEL_OUT_DIR}"
    )

    trainer.save_model(
        config.IMAGE_MODEL_OUT_DIR
    )

    processor.save_pretrained(
        config.IMAGE_MODEL_OUT_DIR
    )


if __name__ == "__main__":
    main()