import re
import torch
import numpy as np
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer
import soundfile as sf

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Loading model on {device}... (one-time, please wait)")

model = ParlerTTSForConditionalGeneration.from_pretrained("ai4bharat/indic-parler-tts").to(device)
tokenizer = AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts")
desc_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
print("Model loaded.\n")

DEFAULT_DESC = "A clear female voice, moderate pace, close recording."
DEFAULT_MAXW = 12

def chunk_text(text, max_words=12):
    sentences = re.split(r'(?<=[।.!?])\s+', text.strip())
    chunks = []
    for sent in sentences:
        words = sent.split()
        for i in range(0, len(words), max_words):
            chunk = " ".join(words[i:i+max_words])
            if chunk.strip():
                chunks.append(chunk.strip())
    return chunks

def generate_chunk(text, description):
    desc_inputs = desc_tokenizer(description, return_tensors="pt").to(device)
    prompt_inputs = tokenizer(text, return_tensors="pt").to(device)
    gen = model.generate(
        input_ids=desc_inputs.input_ids,
        attention_mask=desc_inputs.attention_mask,
        prompt_input_ids=prompt_inputs.input_ids,
        prompt_attention_mask=prompt_inputs.attention_mask,
    )
    return gen.cpu().numpy().squeeze()

def speak(text, description, outfile, max_words, pause_sec=0.3):
    chunks = chunk_text(text, max_words)
    print(f"Split into {len(chunks)} chunk(s).")
    sr = model.config.sampling_rate
    silence = np.zeros(int(pause_sec * sr), dtype=np.float32)
    audio_parts = []
    for i, chunk in enumerate(chunks, 1):
        print(f"  Generating {i}/{len(chunks)}: {chunk[:50]}...")
        audio = generate_chunk(chunk, description)
        audio_parts.append(audio)
        if i < len(chunks):
            audio_parts.append(silence)
    final_audio = np.concatenate(audio_parts)
    sf.write(outfile, final_audio, sr)
    print(f"Saved: {outfile}\n")

def print_help():
    print("""
Commands:
  Just type text          -> generates speech with current settings
  /desc <description>     -> set voice description
  /out <filename.wav>     -> set output filename (default: output.wav)
  /chunk <number>         -> set max words per chunk (default: 12)
  /settings               -> show current settings
  /help                   -> show this help
  /exit                   -> quit
""")

def main():
    description = DEFAULT_DESC
    outfile = "output.wav"
    max_words = DEFAULT_MAXW

    print("=== Indic Parler-TTS CLI ===")
    print_help()

    while True:
        try:
            line = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not line:
            continue

        if line == "/exit":
            print("Bye.")
            break
        elif line == "/help":
            print_help()
        elif line == "/settings":
            print(f"description: {description}\noutfile: {outfile}\nmax_words: {max_words}\n")
        elif line.startswith("/desc "):
            description = line[6:].strip()
            print(f"Description set to: {description}\n")
        elif line.startswith("/out "):
            outfile = line[5:].strip()
            if not outfile.endswith(".wav"):
                outfile += ".wav"
            print(f"Output file set to: {outfile}\n")
        elif line.startswith("/chunk "):
            try:
                max_words = int(line[7:].strip())
                print(f"Max words per chunk set to: {max_words}\n")
            except ValueError:
                print("Invalid number.\n")
        else:
            speak(line, description, outfile, max_words)

if __name__ == "__main__":
    main()
