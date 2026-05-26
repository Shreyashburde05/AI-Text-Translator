import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

models = {
    "Hindi": "Helsinki-NLP/opus-mt-en-hi",
    "French": "Helsinki-NLP/opus-mt-en-fr",
    "German": "Helsinki-NLP/opus-mt-en-de",
    "Spanish": "Helsinki-NLP/opus-mt-en-es"
}

loaded_models = {}

def load_model(language):
    model_name = models[language]

    if language not in loaded_models:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        loaded_models[language] = {
            "tokenizer": tokenizer,
            "model": model
        }

    return loaded_models[language]

def translate_text(text, target_language):
    if not text or not text.strip():
        return "Please enter some text to translate."

    try:
        model_data = load_model(target_language)
        tokenizer = model_data["tokenizer"]
        model = model_data["model"]

        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            translated_tokens = model.generate(
                **inputs,
                max_length=512,
                num_beams=4,
                early_stopping=True
            )

        translated_text = tokenizer.decode(
            translated_tokens[0],
            skip_special_tokens=True
        )

        return translated_text

    except Exception as e:
        return "Error: " + str(e)


with gr.Blocks() as app:
    gr.Markdown("# AI Text Translator")
    gr.Markdown(
        "Translate English text into Hindi, French, German, or Spanish using HuggingFace Transformers."
    )

    input_text = gr.Textbox(
        label="Enter English Text",
        placeholder="Type your English sentence here...",
        lines=6
    )

    target_language = gr.Dropdown(
        choices=["Hindi", "French", "German", "Spanish"],
        value="Hindi",
        label="Select Target Language"
    )

    translate_button = gr.Button("Translate")

    output_text = gr.Textbox(
        label="Translated Text",
        lines=6
    )

    translate_button.click(
        fn=translate_text,
        inputs=[input_text, target_language],
        outputs=output_text
    )
app.launch()