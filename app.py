import torch
import gradio as gr
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer
import soundfile as sf

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Loading model on {device}...")

model = ParlerTTSForConditionalGeneration.from_pretrained("ai4bharat/indic-parler-tts").to(device)
tokenizer = AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts")
desc_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
print("Model loaded. Starting UI...")

def generate_speech(text, description):
    desc_inputs = desc_tokenizer(description, return_tensors="pt").to(device)
    prompt_inputs = tokenizer(text, return_tensors="pt").to(device)

    gen = model.generate(
        input_ids=desc_inputs.input_ids,
        attention_mask=desc_inputs.attention_mask,
        prompt_input_ids=prompt_inputs.input_ids,
        prompt_attention_mask=prompt_inputs.attention_mask,
    )
    audio = gen.cpu().numpy().squeeze()
    outfile = "output.wav"
    sf.write(outfile, audio, model.config.sampling_rate)
    return outfile

demo = gr.Interface(
    fn=generate_speech,
    inputs=[
        gr.Textbox(label="Text (any supported Indian language script)", lines=3, placeholder="नमस्ते, यह एक परीक्षण है।"),
        gr.Textbox(label="Voice description", lines=2, value="A clear female voice, moderate pace, close recording."),
    ],
    outputs=gr.Audio(label="Generated speech"),
    title="Indic Parler-TTS",
    description="Multilingual Indian-language text-to-speech. Supports Hindi, Tamil, Telugu, Bengali, Marathi, Kannada, Malayalam, Gujarati, Punjabi, Odia, Urdu, Assamese, English."
)

demo.launch()
