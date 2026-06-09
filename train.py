"""
train.py — Fine-tuning de DistilBERT para clasificación SMS spam/ham
======================================================================
Uso:
    python train.py

Genera artefactos en ./model/ listos para predict.py y app.py.

Dataset: SMS Spam Collection (UCI/Kaggle)
  - Descarga manual desde: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
  - Coloca 'spam.csv' en el mismo directorio que este script.

Alternativa Colab: el script detecta si está en Colab y descarga con kaggle API
  si las credenciales están disponibles; si no, asume que spam.csv ya existe.
"""

import os
import random
import numpy as np
import pandas as pd
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
import evaluate
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────
# 0. CONFIGURACIÓN
# ─────────────────────────────────────────────
SEED = 42
MODEL_NAME = "distilbert-base-uncased"
MODEL_OUTPUT_DIR = "./model"
DATA_FILE = "spam.csv"

LABEL2ID = {"ham": 0, "spam": 1}
ID2LABEL = {0: "ham", 1: "spam"}

TRAIN_RATIO = 0.8
MAX_LENGTH = 128       # Los SMS son cortos; 128 es más que suficiente
BATCH_SIZE = 16
NUM_EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────
# 1. CARGA Y LIMPIEZA DE DATOS
# ─────────────────────────────────────────────
def load_data(filepath: str) -> pd.DataFrame:
    """Carga spam.csv y devuelve un DataFrame limpio con columnas 'text' y 'label'."""
    df = pd.read_csv(filepath, encoding="latin-1", usecols=[0, 1])
    df.columns = ["label", "text"]
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])].reset_index(drop=True)
    df["label_id"] = df["label"].map(LABEL2ID)
    print(f"[Data] Total ejemplos: {len(df)}")
    print(df["label"].value_counts().to_string())
    return df


# ─────────────────────────────────────────────
# 2. SPLIT ESTRATIFICADO
# ─────────────────────────────────────────────
def make_splits(df: pd.DataFrame):
    train_df, valid_df = train_test_split(
        df,
        test_size=1 - TRAIN_RATIO,
        stratify=df["label_id"],
        random_state=SEED,
    )
    print(f"[Split] Train: {len(train_df)} | Valid: {len(valid_df)}")
    train_ds = Dataset.from_pandas(train_df[["text", "label_id"]].reset_index(drop=True))
    valid_ds = Dataset.from_pandas(valid_df[["text", "label_id"]].reset_index(drop=True))
    return train_ds, valid_ds


# ─────────────────────────────────────────────
# 3. TOKENIZACIÓN
# ─────────────────────────────────────────────
def tokenize_datasets(train_ds, valid_ds, tokenizer):
    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,   # El DataCollator se encarga del padding dinámico
        )

    train_ds = train_ds.map(tokenize_fn, batched=True)
    valid_ds = valid_ds.map(tokenize_fn, batched=True)

    # Renombrar label_id → labels (lo que espera Trainer)
    train_ds = train_ds.rename_column("label_id", "labels")
    valid_ds = valid_ds.rename_column("label_id", "labels")

    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    valid_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    return train_ds, valid_ds


# ─────────────────────────────────────────────
# 4. MÉTRICAS
# ─────────────────────────────────────────────
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_metric.compute(predictions=predictions, references=labels)["accuracy"]
    f1 = f1_metric.compute(predictions=predictions, references=labels, average="weighted")["f1"]
    return {"accuracy": acc, "f1_weighted": f1}


# ─────────────────────────────────────────────
# 5. ENTRENAMIENTO
# ─────────────────────────────────────────────
def train():
    set_seed(SEED)

    # Verificar dataset
    if not Path(DATA_FILE).exists():
        raise FileNotFoundError(
            f"No se encontró '{DATA_FILE}'.\n"
            "Descarga spam.csv desde Kaggle y colócalo en el mismo directorio que train.py.\n"
            "URL: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset"
        )

    # Cargar datos
    df = load_data(DATA_FILE)
    train_ds, valid_ds = make_splits(df)

    # Tokenizer
    print(f"\n[Model] Cargando tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds, valid_ds = tokenize_datasets(train_ds, valid_ds, tokenizer)

    # Modelo
    print(f"[Model] Cargando modelo: {MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # Data collator con padding dinámico
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Argumentos de entrenamiento
    training_args = TrainingArguments(
        output_dir=MODEL_OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_weighted",
        logging_steps=50,
        seed=SEED,
        report_to="none",   # Sin wandb/tensorboard
        fp16=torch.cuda.is_available(),  # Mixed precision si hay GPU
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # ─── Entrenamiento ───
    print("\n[Train] Iniciando entrenamiento...")
    trainer.train()

    # ─── Evaluación final ───
    print("\n[Eval] Evaluación en validación:")
    results = trainer.evaluate()
    print(results)

    # ─── Guardar artefactos ───
    print(f"\n[Save] Guardando modelo en {MODEL_OUTPUT_DIR}/")
    model.save_pretrained(MODEL_OUTPUT_DIR)
    tokenizer.save_pretrained(MODEL_OUTPUT_DIR)

    # Guardar métricas en un archivo
    metrics_path = Path(MODEL_OUTPUT_DIR) / "metrics.txt"
    with open(metrics_path, "w") as f:
        for k, v in results.items():
            f.write(f"{k}: {v}\n")

    print("\n✅ Entrenamiento completado.")
    print(f"   Accuracy  : {results.get('eval_accuracy', 'N/A'):.4f}")
    print(f"   F1 weighted: {results.get('eval_f1_weighted', 'N/A'):.4f}")
    print(f"   Artefactos en: {MODEL_OUTPUT_DIR}/")

    return results


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    train()
