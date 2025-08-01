import gradio as gr
import torch
import open_clip
import pandas as pd
from tqdm import tqdm
from Proposed_model.PM import VQAModel  # Custom model class

# For PyTorch >=2.6 safety
torch.serialization.add_safe_globals([VQAModel])

# Load CLIP model + tokenizer
clip_model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
tokenizer = open_clip.get_tokenizer('ViT-B-32')
device = "cuda" if torch.cuda.is_available() else "cpu"

# Emoji mapping
sentiment_map = {0: "Mixed_Feelings🫨🫨", 1: "Negative❌", 2: "Positive😁",3:"not-Tamil✖️",4:"unknown_state🫡🫡"}

# Model paths
models = {
    "Tamil": "Saved_model/tamil_model.pt",
    "Kannada": "Saved_model/kannada_model.pt",
    "Malayalam": "Saved_model/malayalam_model.pt"
}

# Cache and current model holder
loaded_models = {}
current_model = None


def load_model(language):
    global current_model
    if language not in models:
        return f"❌ Language '{language}' model not found."

    if language in loaded_models:
        current_model = loaded_models[language]
        return f"{language} model loaded from cache ✅"

    try:
        model_path = models[language]
        model = torch.load(model_path, map_location=device, weights_only=False)
        model.to(device)
        model.eval()
        loaded_models[language] = model
        current_model = model
        return f"{language} model loaded successfully ✅"
    except Exception as e:
        return f"❌ Error loading model: {str(e)}"


def predict_sentiment(file):
    if current_model is None:
        return "⚠️ Please load a language model first."

    try:
        df = pd.read_csv(file.name, header=None)
        texts = df[0].astype(str).tolist()
    except Exception as e:
        return f"❌ Error reading file: {str(e)}"

    embedded_texts = []

    with torch.no_grad():
        for sentence in tqdm(texts, desc="Embedding Text"):
            tokens = tokenizer([sentence]).to(device)
            features = clip_model.encode_text(tokens).squeeze(0)
            embedded_texts.append(features)

    embedded_tensor = torch.stack(embedded_texts).to(device)

    with torch.no_grad():
        predictions = current_model(embedded_tensor)
        predicted_classes = torch.argmax(predictions, dim=1).cpu().tolist()

    results = [f"{txt} → {sentiment_map.get(pred, '🤔')}" for txt, pred in zip(texts, predicted_classes)]
    return "\n".join(results)


# Gradio UI
with gr.Blocks(css="""
    .gr-button {
        background: linear-gradient(to right, #4e54c8, #8f94fb);
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 10px 20px;
    }
    .gr-textbox textarea {
        background-color: #111827;
        color: #fff;
        border: 1px solid #4e54c8;
        border-radius: 10px;
        padding: 10px;
        font-family: 'Courier New';
    }
""") as gui:

    gr.Markdown("""
        <div style="background: linear-gradient(135deg, #4e54c8, #8f94fb); padding: 20px; border-radius: 12px; text-align: center; color: white;">
            <h1> ⚡ Mixed Code Sentiment Analyser.....</h1>
            <p>Upload the csvfile to predict the mood of the data</p>
        </div>
    """)

    with gr.Row():
        tamil_btn = gr.Button("🇮🇳 Load Tamil Model")
        kannada_btn = gr.Button("🇮🇳 Load Kannada Model")
        malayalam_btn = gr.Button("🇮🇳 Load Malayalam Model")

    msg = gr.Textbox(label="🔄 Model Status", interactive=False, lines=1)
    file_input = gr.File(label="📄 Upload CSV (Raw Text Only)", type="filepath")
    output = gr.Textbox(label="📊 Predictions with Sentiment", lines=15)

    tamil_btn.click(fn=lambda: load_model("Tamil"), inputs=[], outputs=msg)
    kannada_btn.click(fn=lambda: load_model("Kannada"), inputs=[], outputs=msg)
    malayalam_btn.click(fn=lambda: load_model("Malayalam"), inputs=[], outputs=msg)
    file_input.change(fn=predict_sentiment, inputs=[file_input], outputs=output)

    gr.Markdown("""
        <div style="text-align:center; color: #555; padding-top: 20px;">
            <p>Developed By Namitha Shambu</p>
        </div>
    """)

gui.launch(debug=True)