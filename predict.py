"""
predict.py — Inferencia SMS spam/ham
=====================================
Uso por consola:
    python predict.py --text "You won a FREE prize! Call now!"
    python predict.py --input_json example.json

Uso como módulo (para app.py):
    from predict import predict
    result = predict({"inputs": "Hello, how are you?"})

Contrato de predicción (Plantilla A — Clasificación):
------------------------------------------------------
Entrada:
    {"inputs": "texto del SMS", "options": {"return_all_scores": false}}

Salida OK:
    {"ok": true, "outputs": {"label": "spam", "score": 0.97},
     "meta": {"task": "text-classification", "model": "./model"}}

Salida error:
    {"ok": false, "error": {"type": "validation_error", "message": "..."}}
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ─────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────
MODEL_DIR = "./model"
TASK = "text-classification"
MAX_LENGTH = 128

# Cache en memoria (el modelo se carga solo una vez por proceso)
_tokenizer = None
_model = None


# ─────────────────────────────────────────────
# CARGA DEL MODELO (lazy, una sola vez)
# ─────────────────────────────────────────────
def _load_model():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        model_path = Path(MODEL_DIR)
        if not model_path.exists():
            raise FileNotFoundError(
                f"No se encontró la carpeta del modelo: '{MODEL_DIR}'\n"
                "Ejecuta train.py primero para generar los artefactos."
            )
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        _model.eval()
    return _tokenizer, _model


# ─────────────────────────────────────────────
# FUNCIÓN DE PREDICCIÓN (contrato oficial)
# ─────────────────────────────────────────────
def predict(payload: dict) -> dict:
    """
    Ejecuta una predicción siguiendo el contrato definido.

    Args:
        payload (dict): {"inputs": str, "options": dict (opcional)}

    Returns:
        dict: {"ok": bool, "outputs": {...}, "meta": {...}}
              o {"ok": false, "error": {...}}
    """
    # ── Validación de entrada ──
    if not isinstance(payload, dict):
        return {
            "ok": False,
            "error": {
                "type": "validation_error",
                "message": "El payload debe ser un objeto JSON.",
            },
        }

    text = payload.get("inputs")

    if text is None:
        return {
            "ok": False,
            "error": {
                "type": "validation_error",
                "message": "Falta el campo obligatorio 'inputs'.",
            },
        }

    if not isinstance(text, str):
        return {
            "ok": False,
            "error": {
                "type": "validation_error",
                "message": "El campo 'inputs' debe ser una cadena de texto.",
            },
        }

    text = text.strip()
    if len(text) == 0:
        return {
            "ok": False,
            "error": {
                "type": "validation_error",
                "message": "El campo 'inputs' no puede estar vacío.",
            },
        }

    options = payload.get("options", {})
    return_all_scores = options.get("return_all_scores", False)

    # ── Carga del modelo ──
    try:
        tokenizer, model = _load_model()
    except FileNotFoundError as e:
        return {
            "ok": False,
            "error": {"type": "model_not_found", "message": str(e)},
        }

    # ── Inferencia ──
    try:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
        )

        with torch.no_grad():
            logits = model(**inputs).logits

        probs = torch.softmax(logits, dim=-1).squeeze().tolist()

        # Construir outputs
        id2label = model.config.id2label  # {0: "ham", 1: "spam"}

        if return_all_scores:
            all_scores = [
                {"label": id2label[i], "score": round(float(p), 4)}
                for i, p in enumerate(probs)
            ]
            outputs = {"scores": all_scores}
        else:
            best_idx = int(torch.argmax(torch.tensor(probs)).item())
            outputs = {
                "label": id2label[best_idx],
                "score": round(float(probs[best_idx]), 4),
            }

    except Exception as e:
        return {
            "ok": False,
            "error": {"type": "inference_error", "message": str(e)},
        }

    # ── Respuesta OK ──
    return {
        "ok": True,
        "outputs": outputs,
        "meta": {
            "task": TASK,
            "model": MODEL_DIR,
            "input_length": len(text),
        },
    }


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="SMS Spam Classifier — Predicción")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="Texto del SMS a clasificar")
    group.add_argument("--input_json", type=str, help="Ruta a un fichero JSON con el payload")
    parser.add_argument(
        "--all_scores",
        action="store_true",
        help="Devuelve probabilidades para todas las clases",
    )
    args = parser.parse_args()

    if args.text:
        payload = {"inputs": args.text}
    else:
        with open(args.input_json, "r", encoding="utf-8") as f:
            payload = json.load(f)

    if args.all_scores:
        payload.setdefault("options", {})["return_all_scores"] = True

    result = predict(payload)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
