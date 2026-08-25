import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer
import soundfile as sf

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model = ParlerTTSForConditionalGeneration.from_pretrained("ai4bharat/indic-parler-tts").to(device)
tokenizer = AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts")
desc_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)

prompt = "शिक्षा मंत्री धर्मेंद्र प्रधान के इस्तीफे और CJP प्रोटेस्ट के दौरान हुए लाठीचार्ज को लेकर मंगलवार को विपक्ष का विरोध प्रदर्शन तेज हो गया. लोकसभा में नेता प्रतिपक्ष राहुल गांधी के नेतृत्व में कांग्रेस सांसद प्रधानमंत्री आवास, 7 लोक कल्याण मार्ग के पास धरने पर बैठ गए. प्रदर्शन में समाजवादी पार्टी के राष्ट्रीय अध्यक्ष अखिलेश यादव भी शामिल हुएधरने के दौरान केंद्रीय मंत्री जितेंद्र सिंह प्रदर्शन स्थल पर पहुंचे और राहुल गांधी समेत कांग्रेस नेताओं से मुलाकात की. करीब 20 मिनट तक चली बातचीत के बाद जितेंद्र सिंह ने सोशल मीडिया मंच 'एक्स' पर पोस्ट कर दावा किया कि राहुल गांधी अपनी कही हुई बात से पीछे हट गए. इस बीच प्रदर्शन स्थल पर बड़ी संख्या में पुलिस बल तैनात रहा. शाम करीब साढ़े छह बजे पुलिस ने प्रदर्शनकारियों को हटाने की कार्रवाई शुरू की. करीब आधे घंटे तक पुलिस और कांग्रेस कार्यकर्ताओं के बीच धक्का-मुक्की होती रही. राहुल गांधी जमीन पर लेटे हुए विरोध करते दिखे, जबकि सुरक्षाकर्मी उन्हें उठाने की कोशिश कर रहे थे. कांग्रेस के कार्यकर्ता राहुल गांधी को घेरे हुए थे. राहुल को चोटें भी आईं हैं. जमीन पर लेटे राहुल गांधी ने कहा Democracy in India is happening right now. लेकिन जब पुलिस और RAF की बड़ी टीम वहां पहुंची तो उन्होंने राहुल गांधी को जबरन उठाकर बस में बिठाया"
description =" A female speaker with clear, natural voice, moderate pace, close recording."

input_ids = desc_tokenizer(description, return_tensors="pt").input_ids.to(device)
prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

gen = model.generate(input_ids=input_ids, prompt_input_ids=prompt_ids)
audio = gen.cpu().numpy().squeeze()
sf.write("out.wav", audio, model.config.sampling_rate)
print("Saved out.wav")
