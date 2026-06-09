"""
app.py — Demo web con Gradio para el clasificador SMS spam/ham
===============================================================
Uso:
    python app.py

Abre el navegador en http://localhost:7860
"""

import gradio as gr
from predict import predict


def classify_sms(text: str, show_all_scores: bool) -> tuple[str, float]:
    payload = {
        "inputs": text,
        "options": {"return_all_scores": show_all_scores},
    }
    result = predict(payload)

    if not result["ok"]:
        error_msg = result["error"]["message"]
        return f"❌ Error: {error_msg}", 0.0

    outputs = result["outputs"]

    if show_all_scores:
        best = max(outputs["scores"], key=lambda x: x["score"])
        label = best["label"].upper()
        score = best["score"]
    else:
        label = outputs["label"].upper()
        score = outputs["score"]

    emoji = "🚨 SPAM" if label == "SPAM" else "✅ HAM (legítimo)"
    return emoji, score


with gr.Blocks(title="SMS Spam Classifier", theme=gr.themes.Soft()) as demo:

    gr.Markdown(
        """
        # 📧 SMS Spam Classifier
        Clasifica mensajes SMS como **spam** o **ham** (legítimo) usando DistilBERT fine-tuned.

        **Modelo**: `distilbert-base-uncased` ajustado sobre SMS Spam Collection (UCI/Kaggle)
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            text_input = gr.Textbox(
                label="✏️ Texto del SMS",
                placeholder="Escribe o pega aquí el mensaje SMS...",
                lines=4,
            )
            all_scores_cb = gr.Checkbox(
                label="Mostrar puntuaciones de todas las clases",
                value=False,
            )
            predict_btn = gr.Button("🔍 Clasificar", variant="primary")

        with gr.Column(scale=1):
            label_out = gr.Textbox(label="📊 Clasificación", interactive=False)
            score_out = gr.Slider(
                label="Confianza",
                minimum=0.0,
                maximum=1.0,
                interactive=False,
            )

    predict_btn.click(
        fn=classify_sms,
        inputs=[text_input, all_scores_cb],
        outputs=[label_out, score_out],
    )

    text_input.submit(
        fn=classify_sms,
        inputs=[text_input, all_scores_cb],
        outputs=[label_out, score_out],
    )

if __name__ == "__main__":
    demo.launch()