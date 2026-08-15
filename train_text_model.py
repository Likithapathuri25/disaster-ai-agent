import numpy as np
import torch
from torch import nn

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from transformers import (
    RobertaTokenizerFast,
    RobertaForSequenceClassification,
    Trainer,
    TrainingArguments,
)

import config
from data_prep import get_text_train_val_split, TweetTextDataset


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="binary",
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


class WeightedTrainer(Trainer):
    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        labels = inputs.get("labels")

        outputs = model(**inputs)

        # Give more importance to disaster class (1)
        weights = torch.tensor(
            [1.0, 4.38],
            dtype=torch.float32,
            device=labels.device,
        )

        loss_function = nn.CrossEntropyLoss(weight=weights)

        loss = loss_function(outputs.logits, labels)

        return (loss, outputs) if return_outputs else loss


def main():
    print("Loading data...")

    train_df, val_df = get_text_train_val_split()

    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")

    print(f"Loading tokenizer/model: {config.TEXT_MODEL_NAME}")

    tokenizer = RobertaTokenizerFast.from_pretrained(
        config.TEXT_MODEL_NAME
    )

    model = RobertaForSequenceClassification.from_pretrained(
        config.TEXT_MODEL_NAME,
        num_labels=2,
    )

    train_ds = TweetTextDataset(train_df, tokenizer)
    val_ds = TweetTextDataset(val_df, tokenizer)

    training_args = TrainingArguments(
        output_dir=config.TEXT_MODEL_OUT_DIR,
        num_train_epochs=config.TEXT_EPOCHS,
        per_device_train_batch_size=config.TEXT_BATCH_SIZE,
        per_device_eval_batch_size=config.TEXT_BATCH_SIZE,
        learning_rate=config.TEXT_LR,

        eval_strategy="epoch",

        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,

        load_best_model_at_end=False,

        logging_steps=50,
        report_to=[],
        seed=config.SEED,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    print("Starting training...")

    trainer.train()

    print("Final evaluation:")

    metrics = trainer.evaluate()

    print(metrics)

    print(f"Saving model to {config.TEXT_MODEL_OUT_DIR}")

    trainer.save_model(config.TEXT_MODEL_OUT_DIR)

    tokenizer.save_pretrained(config.TEXT_MODEL_OUT_DIR)


if __name__ == "__main__":
    main()