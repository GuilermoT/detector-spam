# 📧 SMS Spam Classifier

Clasificador de mensajes SMS (spam / ham) usando fine-tuning de `distilbert-base-uncased` sobre el dataset **SMS Spam Collection** de UCI/Kaggle.

---

## Problema

> "Queremos que el modelo clasifique un mensaje SMS como **spam** o **ham** (legítimo) para proteger a los usuarios de mensajes no deseados."

---

## Modelo y Dataset

| Campo           | Detalle |
|-----------------|---------|
| Modelo base     | `distilbert-base-uncased` |
| Dataset         | SMS Spam Collection (UCI/Kaggle) |
| Tamaño          | ~5.572 ejemplos |
| Split           | 80% train / 20% validación (estratificado) |
| Métrica         | Accuracy + F1 weighted |

---

## Métricas de Validación

| Métrica      | Valor  |
|--------------|--------|
| Accuracy     | 99.28% |
| F1 weighted  | 99.28% |

---

## Instalación

```bash
pip install -r requirements.txt
```

---

## Ejecución

### Predicción por consola
```bash
python predict.py --text "Congratulations! You've won a FREE iPhone. Click now!"
```

### Demo web
```bash
python app.py
```
Abre el navegador en `http://localhost:7860`

---

## Casos de Prueba

### Caso 1 — SPAM
```bash
python predict.py --text "Congratulations! You've won a FREE iPhone 15. Click here to claim: bit.ly/claim"
```
```json
{
  "ok": true,
  "outputs": {
    "label": "spam",
    "score": 0.9976
  },
  "meta": {
    "task": "text-classification",
    "model": "./model",
    "input_length": 79
  }
}
```

### Caso 2 — HAM
```bash
python predict.py --text "Hey, are we still on for dinner at 7pm tonight?"
```
```json
{
  "ok": true,
  "outputs": {
    "label": "ham",
    "score": 0.9989
  },
  "meta": {
    "task": "text-classification",
    "model": "./model",
    "input_length": 47
  }
}
```

### Caso 3 — SPAM
```bash
python predict.py --text "URGENT: Your account has been compromised. Verify now at securbank.fake.com"
```
```json
{
  "ok": true,
  "outputs": {
    "label": "spam",
    "score": 0.7223
  },
  "meta": {
    "task": "text-classification",
    "model": "./model",
    "input_length": 75
  }
}
```

### Caso 4 — HAM
```bash
python predict.py --text "Can you pick up some milk on your way home?"
```
```json
{
  "ok": true,
  "outputs": {
    "label": "ham",
    "score": 0.9989
  },
  "meta": {
    "task": "text-classification",
    "model": "./model",
    "input_length": 43
  }
}
```

### Caso 5 — SPAM
```bash
python predict.py --text "FREE ENTRY! Text WIN to 80888 to claim £1000 cash prize. Ts&Cs apply."
```
```json
{
  "ok": true,
  "outputs": {
    "label": "spam",
    "score": 0.9985
  },
  "meta": {
    "task": "text-classification",
    "model": "./model",
    "input_length": 69
  }
}
```

---

## Casos Límite

### L1 — Texto vacío (error de validación)
```bash
python predict.py --text " "
```
```json
{
  "ok": false,
  "error": {
    "type": "validation_error",
    "message": "El campo 'inputs' no puede estar vacío."
  }
}
```

### L2 — Código SQL (el modelo no reconoce SQL, clasifica por descarte)
```bash
python predict.py --text "SELECT * FROM users WHERE 1=1"
```
```json
{
  "ok": true,
  "outputs": {
    "label": "ham",
    "score": 0.9761
  },
  "meta": {
    "task": "text-classification",
    "model": "./model",
    "input_length": 29
  }
}
```

### L3 — HTML con palabras clave spam (el modelo ignora el HTML y detecta las palabras)
```bash
python predict.py --text "<a href='http://hola.com'>Click here to win a FREE prize!</a>"
```
```json
{
  "ok": true,
  "outputs": {
    "label": "spam",
    "score": 0.9942
  },
  "meta": {
    "task": "text-classification",
    "model": "./model",
    "input_length": 62
  }
}
```

---

## Estructura del Proyecto

```
spam-classifier/
├── README.md
├── requirements.txt
├── train.py
├── predict.py
├── app.py
└── model/
    ├── config.json
    ├── model.safetensors
    ├── tokenizer.json
    └── tokenizer_config.json
```