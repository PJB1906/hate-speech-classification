import json
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import matplotlib.pyplot as plt
import seaborn as sns

from preprocess import load_dataset

LABEL_ORDER = ["hate_speech", "offensive_language", "neither"]
LABEL2ID = {l: i for i, l in enumerate(LABEL_ORDER)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
MODEL_NAME = "distilbert-base-uncased"


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    report = classification_report(
        labels, preds, labels=list(range(len(LABEL_ORDER))),
        target_names=LABEL_ORDER, output_dict=True, zero_division=0,
    )
    return {
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "hate_speech_f1": report["hate_speech"]["f1-score"],
    }


def main():
    df = load_dataset()
    df["label_id"] = df["label"].map(LABEL2ID)

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["clean_tweet"], truncation=True, padding="max_length", max_length=64)

    train_ds = Dataset.from_pandas(train_df[["clean_tweet", "label_id"]].rename(columns={"label_id": "labels"}))
    test_ds = Dataset.from_pandas(test_df[["clean_tweet", "label_id"]].rename(columns={"label_id": "labels"}))
    train_ds = train_ds.map(tokenize, batched=True)
    test_ds = test_ds.map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABEL_ORDER), id2label=ID2LABEL, label2id=LABEL2ID
    )

    args = TrainingArguments(
        output_dir="results/bert_checkpoints",
        eval_strategy="epoch",
        save_strategy="no",
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        num_train_epochs=3,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=100,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    eval_results = trainer.evaluate()
    print(eval_results)

    preds_output = trainer.predict(test_ds)
    preds = np.argmax(preds_output.predictions, axis=1)
    labels = preds_output.label_ids

    report = classification_report(labels, preds, target_names=LABEL_ORDER, output_dict=True)
    print(classification_report(labels, preds, target_names=LABEL_ORDER))

    with open("results/metrics_bert.json", "w") as f:
        json.dump(report, f, indent=2)

    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABEL_ORDER, yticklabels=LABEL_ORDER)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - DistilBERT")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix_distilbert.png", dpi=150)
    plt.close()

    print("Saved results/metrics_bert.json and confusion_matrix_distilbert.png")

    save_dir = "results/distilbert_model"
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Saved trained model to {save_dir}")


if __name__ == "__main__":
    main()
