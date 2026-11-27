"""Standalone Gradio web app for Speech Emotion Recognition using fine-tuned Wav2Vec2."""

import os
import librosa
import numpy as np
import torch
import torch.nn.functional as F
import gradio as gr
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor

DEFAULT_MODEL_DIR = os.path.join("final 10 ep 84 estop", "model")
DEFAULT_PROCESSOR_DIR = os.path.join("final 10 ep 84 estop", "processor")

MODEL_DIR = os.environ.get("SER_MODEL_DIR", DEFAULT_MODEL_DIR)
PROCESSOR_DIR = os.environ.get("SER_PROCESSOR_DIR", DEFAULT_PROCESSOR_DIR)

UNIFIED_EMOTIONS = {
    0: "neutral",
    1: "calm",
    2: "happy",
    3: "sad",
    4: "angry",
    5: "fear",
    6: "disgust",
    7: "surprise",
}

TARGET_SAMPLE_RATE = 16000
MAX_LENGTH = 32000  # 2 seconds at 16 kHz

_processor = None
_model = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model_and_processor():
    """Load the fine-tuned Wav2Vec2 model and processor into memory once."""
    global _processor, _model
    if _model is not None and _processor is not None:
        return _processor, _model

    weights_file = os.path.join(MODEL_DIR, "model.safetensors")
    if not os.path.exists(weights_file):
        raise FileNotFoundError(
            f"Model weights not found at '{weights_file}'. "
            "Place model.safetensors inside 'final 10 ep 84 estop/model/' "
            "or set SER_MODEL_DIR to your trained model folder."
        )

    _processor = Wav2Vec2Processor.from_pretrained(PROCESSOR_DIR)
    _model = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL_DIR)
    _model.eval()
    _model.to(_device)
    return _processor, _model


def preprocess_audio(audio_path: str) -> torch.Tensor:
    """Load audio at 16 kHz, pad/truncate to 2 seconds, and tokenize for Wav2Vec2."""
    processor, _ = load_model_and_processor()
    speech, _ = librosa.load(audio_path, sr=TARGET_SAMPLE_RATE, mono=True)

    if len(speech) > MAX_LENGTH:
        speech = speech[:MAX_LENGTH]
    else:
        speech = np.pad(speech, (0, MAX_LENGTH - len(speech)), mode="constant")

    inputs = processor(
        speech,
        sampling_rate=TARGET_SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
    )
    return inputs.input_values.to(_device)


def predict_emotion(audio_path: str):
    """Predict the emotion label and class probabilities for an audio file."""
    if not audio_path:
        return "No audio provided", {}
    if not os.path.exists(audio_path):
        return "Audio file not found", {}

    _, model = load_model_and_processor()
    input_values = preprocess_audio(audio_path)

    with torch.no_grad():
        logits = model(input_values).logits.squeeze(0)
        probs = F.softmax(logits, dim=-1).cpu().numpy()

    predictions = {UNIFIED_EMOTIONS[i]: float(probs[i]) for i in range(len(probs))}
    predicted_emotion = max(predictions, key=predictions.get)
    return predicted_emotion, predictions


def build_interface() -> gr.Interface:
    """Create the Gradio interface for uploading or recording speech."""
    return gr.Interface(
        fn=predict_emotion,
        inputs=gr.Audio(
            sources=["upload", "microphone"],
            type="filepath",
            label="Upload or Record Audio (WAV/MP3)",
        ),
        outputs=[
            gr.Textbox(label="Predicted Emotion"),
            gr.Label(num_top_classes=8, label="Emotion Confidence"),
        ],
        title="Speech Emotion Recognition (Wav2Vec2)",
        description=(
            "Upload or record a short speech clip (2-4 seconds) to classify emotion "
            "into 8 unified categories using a fine-tuned Wav2Vec2 model."
        ),
    )


if __name__ == "__main__":
    load_model_and_processor()
    demo = build_interface()
    demo.launch()
