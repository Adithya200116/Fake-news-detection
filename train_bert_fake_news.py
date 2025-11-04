import os, numpy as np, pandas as pd, evaluate, torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from sklearn.utils import resample

# ---------------- Config ----------------
MODEL_NAME = os.getenv("MODEL_NAME", "bert-base-uncased")  # try "distilbert-base-uncased" for speed
DATA_PATH  = os.getenv("DATA_PATH", "news.csv")
TEXT_COL   = os.getenv("TEXT_COL", "text")
LABEL_COL  = os.getenv("LABEL_COL", "label")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./fake-news-bert")
assert os.path.exists(DATA_PATH), f"File not found: {DATA_PATH}"

# ---------------- Load & checks ----------------
df = pd.read_csv(DATA_PATH)
df = df[[TEXT_COL, LABEL_COL]].dropna()
df[TEXT_COL] = df[TEXT_COL].astype(str)
df[LABEL_COL] = df[LABEL_COL].astype(int)

print("Class counts (full):", df[LABEL_COL].value_counts().to_dict())
if set(df[LABEL_COL].unique()) - {0, 1}:
    raise ValueError("Labels must be 0 or 1 only.")
if df[LABEL_COL].value_counts().min() == 0:
    raise ValueError("Both classes 0 and 1 must be present.")

def safe_stratify(y, min_per_class=2):
    vc = y.value_counts()
    return y if (vc.min() >= min_per_class) else None

# 80/10/10 split with safe stratify
train_df, temp_df = train_test_split(
    df, test_size=0.2, stratify=safe_stratify(df[LABEL_COL], 2), random_state=42
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=safe_stratify(temp_df[LABEL_COL], 2), random_state=42
)

# ---- Upsample minority in TRAIN only (helps when everything comes out REAL)
train_counts = train_df[LABEL_COL].value_counts()
if train_counts.min() > 0 and train_counts.min() < train_counts.max():
    minority_label = train_counts.idxmin()
    majority_label = train_counts.idxmax()
    train_major = train_df[train_df[LABEL_COL] == majority_label]
    train_minor = train_df[train_df[LABEL_COL] == minority_label]
    train_minor_up = resample(train_minor, replace=True, n_samples=len(train_major), random_state=42)
    train_df = pd.concat([train_major, train_minor_up]).sample(frac=1, random_state=42).reset_index(drop=True)
    print("After upsample (train):", train_df[LABEL_COL].value_counts().to_dict())

print("Val counts:", val_df[LABEL_COL].value_counts().to_dict())
print("Test counts:", test_df[LABEL_COL].value_counts().to_dict())

# ---------------- HF Datasets ----------------
ds = DatasetDict({
    "train": Dataset.from_pandas(train_df.reset_index(drop=True)),
    "validation": Dataset.from_pandas(val_df.reset_index(drop=True)),
    "test": Dataset.from_pandas(test_df.reset_index(drop=True)),
})

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
def tokenize_fn(batch):
    return tokenizer(batch[TEXT_COL], truncation=True, max_length=512)
ds_tokenized = ds.map(tokenize_fn, batched=True, remove_columns=[TEXT_COL])

# ---------------- Class weights ----------------
num_fake = int((train_df[LABEL_COL] == 1).sum())
num_real = int((train_df[LABEL_COL] == 0).sum())
if num_fake > 0 and num_real > 0:
    w_real = len(train_df) / (2 * num_real)
    w_fake = len(train_df) / (2 * num_fake)
    class_weights = torch.tensor([w_real, w_fake], dtype=torch.float)
else:
    class_weights = None

# ---------------- Model ----------------
id2label = {0: "REAL", 1: "FAKE"}
label2id = {"REAL": 0, "FAKE": 1}
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2, id2label=id2label, label2id=label2id
)

# Accept extra kwargs (e.g., num_items_in_batch on legacy Trainer)
def custom_compute_loss(model, inputs, return_outputs=False, **kwargs):
    labels = inputs.get("labels")
    outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
    logits = outputs.get("logits")
    loss_fct = torch.nn.CrossEntropyLoss(
        weight=class_weights.to(logits.device) if class_weights is not None else None
    )
    loss = loss_fct(logits, labels)
    return (loss, outputs) if return_outputs else loss

# ---------------- Metrics ----------------
metric_acc = evaluate.load("accuracy")
metric_f1  = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    probs_pos = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
    out = {
        "accuracy": metric_acc.compute(predictions=preds, references=labels)["accuracy"],
        "f1":       metric_f1.compute(predictions=preds, references=labels, average="binary")["f1"],
    }
    try:
        out["roc_auc"] = roc_auc_score(labels, probs_pos)
    except Exception:
        out["roc_auc"] = float("nan")
    return out

# ---------------- TrainingArguments (compat wrapper) ----------------
def make_training_args():
    try:
        return TrainingArguments(
            output_dir=OUTPUT_DIR,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            learning_rate=2e-5,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=16,
            num_train_epochs=5,
            warmup_ratio=0.06,
            weight_decay=0.01,
            logging_steps=50,
            fp16=torch.cuda.is_available(),
            report_to="none",
            seed=42,
        )
    except TypeError:
        print("[Compat] Using legacy TrainingArguments (no evaluation/save strategy params).")
        return TrainingArguments(
            output_dir=OUTPUT_DIR,
            learning_rate=2e-5,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=16,
            num_train_epochs=5,
            weight_decay=0.01,
            logging_steps=50,
            seed=42,
        )

args = make_training_args()
collator = DataCollatorWithPadding(tokenizer=tokenizer)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds_tokenized["train"],
    eval_dataset=ds_tokenized.get("validation"),
    tokenizer=tokenizer,  # deprecation warning on newer versions is fine
    data_collator=collator,
    compute_metrics=compute_metrics,
)
trainer.compute_loss = custom_compute_loss

def can_early_stop(training_args: TrainingArguments) -> bool:
    return all([
        hasattr(training_args, "evaluation_strategy"),
        getattr(training_args, "evaluation_strategy", None) not in (None, "no"),
        hasattr(training_args, "metric_for_best_model"),
        getattr(training_args, "metric_for_best_model", None) is not None,
        hasattr(training_args, "load_best_model_at_end"),
        bool(getattr(training_args, "load_best_model_at_end", False)),
    ])

if can_early_stop(args):
    try:
        from transformers import EarlyStoppingCallback
        trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=2))
    except Exception:
        print("[Compat] EarlyStoppingCallback available but failed to attach; continuing without it.")
else:
    print("[Compat] Skipping EarlyStopping (legacy or missing best-model settings).")

# ---------------- Train ----------------
trainer.train()

# ---------------- Evaluate ----------------
print("Evaluating on test set...")
test_metrics = trainer.evaluate(ds_tokenized["test"])
print(test_metrics)

preds = trainer.predict(ds_tokenized["test"])
y_true = preds.label_ids
y_hat  = preds.predictions.argmax(axis=1)
print("\nClassification report:\n", classification_report(y_true, y_hat, digits=4))
print("\nConfusion matrix:\n", confusion_matrix(y_true, y_hat))

# ---------------- Save ----------------
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# ---------------- ONNX (optional) ----------------
try:
    from transformers.onnx import export, FeaturesManager
    onnx_path = os.path.join(OUTPUT_DIR, "model.onnx")
    feature = "sequence-classification"
    _ = FeaturesManager.get_supported_features_for_model_type(model.config.model_type)[feature]
    export(tokenizer, model, feature=feature, opset=13, output=onnx_path)
    print(f"ONNX model saved to: {onnx_path}")
except Exception as e:
    print("ONNX export skipped:", e)

print("\nDone. Best model in:", OUTPUT_DIR)
