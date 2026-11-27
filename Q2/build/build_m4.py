from mk import nb, md, code

cells = [
md("""
# Module 4 · Text-to-Speech — the notebook

Companion to the **Module 4 explainer page**. Week 8 has two halves: the *ideas* (USS → HTS → neural → end-to-end; Tacotron2, FastSpeech, vocoders) which live in the slides and the explainer, and the *code* (fine-tuning SpeechT5) which we rebuild here with shapes printed. We do not run the multi-hour fine-tune; we run every step up to `trainer.train()` and inspect what each produces.

**GPU optional.** SpeechT5 inference is fast on CPU.

Sections: 4.1 SpeechT5 inference: text + speaker embedding → mel → HiFi-GAN → audio → 4.2 swap voices, make your own x-vector → 4.3 fine-tuning data prep (vocab check, processor output) → 4.4 the TTS collator step by step (−100, reduction factor) → 4.5 training arguments → 4.6 toy length regulator (FastSpeech) → 4.7 WaveNet receptive field → 4.8 quiz checks
"""),
code("""
%pip install -q datasets transformers torchaudio torchcodec speechbrain sentencepiece
"""),
code("""
import torch, numpy as np, matplotlib.pyplot as plt
from datasets import load_dataset, Audio
from IPython.display import Audio as Play, display
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(DEVICE)
"""),
md("""
## 4.1 SpeechT5 inference: the three objects

1. **`SpeechT5Processor`**: tokenizer (characters → ids) + feature extractor (audio → log-mel, used only for *targets* when training).
2. **`SpeechT5ForTextToSpeech`**: encoder–decoder Transformer. Input: token ids **and a 512-d speaker embedding**. Output: log-mel spectrogram, 80 bins per frame.
3. **`SpeechT5HifiGan`**: the **vocoder**, a separate network that turns the mel spectrogram into a waveform. It is *not* part of SpeechT5 (2025T3 Q210).

The speaker embedding is an **x-vector** (same family as Module 2, but 512-d). It defines *whose voice* comes out (2026T1 Q5). Without it the model has no idea what timbre to use.
"""),
code("""
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts").to(DEVICE).eval()
vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(DEVICE).eval()

print("mel bins:", model.config.num_mel_bins, "| reduction_factor:", model.config.reduction_factor, "| speaker_embedding_dim:", model.config.speaker_embedding_dim)
print("TTS model params: %.1fM | vocoder params: %.1fM" % (sum(p.numel() for p in model.parameters())/1e6, sum(p.numel() for p in vocoder.parameters())/1e6))
print("tokenizer vocab size:", len(processor.tokenizer), "(character-level)")
"""),
code("""
# Pre-computed x-vectors for CMU ARCTIC speakers (512-d each)
xv = load_dataset("Matthijs/cmu-arctic-xvectors", split="validation")
print(xv)
spk = torch.tensor(xv[7306]["xvector"]).unsqueeze(0)      # a female US voice; shape (1, 512)
print("speaker embedding:", tuple(spk.shape))

text = "Speech synthesis turns written text into a spoken waveform."
inputs = processor(text=text, return_tensors="pt")
print("input_ids:", tuple(inputs["input_ids"].shape), "->", processor.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])[:12], "...")

with torch.no_grad():
    mel = model.generate_speech(inputs["input_ids"].to(DEVICE), spk.to(DEVICE))                  # no vocoder -> spectrogram
    speech = model.generate_speech(inputs["input_ids"].to(DEVICE), spk.to(DEVICE), vocoder=vocoder)  # with vocoder -> waveform
print("mel spectrogram:", tuple(mel.shape), "= (frames, 80)   | waveform:", tuple(speech.shape), "samples =", round(speech.shape[0]/16000, 2), "s")
print("frames x 256 hop =", mel.shape[0]*256, "~ waveform length (HiFi-GAN upsamples 256x)")
plt.figure(figsize=(12, 3)); plt.imshow(mel.cpu().T, origin="lower", aspect="auto"); plt.title("predicted log-mel (80 x frames)"); plt.show()
display(Play(speech.cpu().numpy(), rate=16000))
"""),
md("""
## 4.2 Swap voices; make your own x-vector

Same text, different speaker embedding → different voice. Then extract an x-vector from a LibriSpeech clip with the Week 8 recipe (`speechbrain/spkrec-xvect-voxceleb`, L2-normalised) and synthesise in that voice. Expect the quality to drop: SpeechT5 was trained with CMU-ARCTIC x-vectors and generalises imperfectly to new ones (the lecture notes say exactly this for Dutch).
"""),
code("""
for idx, name in [(7306, "slt (female)"), (0, "awb (male, Scottish)"), (3000, "bdl (male)")]:
    e = torch.tensor(xv[idx]["xvector"]).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        s = model.generate_speech(inputs["input_ids"].to(DEVICE), e, vocoder=vocoder)
    print(name, "->", round(s.shape[0]/16000, 2), "s"); display(Play(s.cpu().numpy(), rate=16000))
"""),
code("""
try:
    from speechbrain.inference.speaker import EncoderClassifier
except ImportError:
    from speechbrain.pretrained import EncoderClassifier
xvec_model = EncoderClassifier.from_hparams(source="speechbrain/spkrec-xvect-voxceleb", savedir="/tmp/xvect", run_opts={"device": DEVICE})

def create_speaker_embedding(waveform):                      # Week 8 lecture function
    with torch.no_grad():
        e = xvec_model.encode_batch(torch.tensor(waveform).unsqueeze(0).to(DEVICE))   # (1, 1, 512)
        e = torch.nn.functional.normalize(e, dim=2)             # L2-normalise, as the training x-vectors were
    return e.squeeze().cpu().numpy()                            # (512,)

ls = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
my_xv = create_speaker_embedding(np.asarray(ls[0]["audio"]["array"], dtype=np.float32))
print("my x-vector:", my_xv.shape, "| L2 norm:", np.linalg.norm(my_xv).round(3))
with torch.no_grad():
    s = model.generate_speech(inputs["input_ids"].to(DEVICE), torch.tensor(my_xv).unsqueeze(0).to(DEVICE), vocoder=vocoder)
print("reference voice:"); display(Play(np.asarray(ls[0]["audio"]["array"]), rate=16000))
print("SpeechT5 imitating it:"); display(Play(s.cpu().numpy(), rate=16000))
"""),
md("""
## 4.3 Fine-tuning data prep (the lecture recipe, on LibriSpeech instead of VoxPopuli-nl)

Steps from the Week 8 notebook:
1. `cast_column("audio", Audio(sampling_rate=16000))`.
2. **Vocabulary check**: characters in the dataset that the tokenizer does not know → map them (the lecture replaces à→a, ç→c …). Unknown characters would become `<unk>` and be unpronounceable.
3. Speaker statistics; keep speakers with 100–400 examples (balance).
4. `processor(text=..., audio_target=..., sampling_rate=16000)` → `input_ids` and `labels` = log-mel **(frames, 80)**; plus `speaker_embeddings` (512,).
5. Filter `len(input_ids) < 200`.
"""),
code("""
ds = ls.cast_column("audio", Audio(sampling_rate=16_000))
def extract_all_chars(batch):
    all_text = " ".join(batch["text"]).lower()
    return {"vocab": [list(set(all_text))], "all_text": [all_text]}
vocabs = ds.map(extract_all_chars, batched=True, batch_size=-1, keep_in_memory=True, remove_columns=ds.column_names)
dataset_vocab = set(vocabs["vocab"][0]); tokenizer_vocab = set(processor.tokenizer.get_vocab().keys())
print("chars in data but not in tokenizer:", dataset_vocab - tokenizer_vocab, " (lecture: {'à','ç','è',...} for Dutch)")

from collections import Counter
print("examples per speaker:", Counter(ds["speaker_id"]))
"""),
code("""
def prepare_dataset(example):
    audio = example["audio"]
    out = processor(text=example["text"].lower(), audio_target=audio["array"], sampling_rate=audio["sampling_rate"], return_attention_mask=False)
    out["labels"] = out["labels"][0]                          # strip batch dim -> (frames, 80)
    out["speaker_embeddings"] = create_speaker_embedding(audio["array"])
    return out

p = prepare_dataset(ds[0])
print("keys:", list(p.keys()))
print("input_ids:", len(p["input_ids"]), "tokens | labels:", np.asarray(p["labels"]).shape, "= (frames, 80 mel bins) | speaker_embeddings:", p["speaker_embeddings"].shape)
print("audio seconds:", round(len(ds[0]["audio"]["array"])/16000, 2), "-> frames/sec ≈", round(np.asarray(p["labels"]).shape[0] / (len(ds[0]["audio"]["array"])/16000)))
plt.figure(figsize=(12, 3)); plt.imshow(np.asarray(p["labels"]).T, origin="lower", aspect="auto"); plt.title("target log-mel for training (what the decoder must predict)"); plt.show()
"""),
code("""
small = ds.select(range(6)).map(prepare_dataset, remove_columns=ds.column_names)
small = small.filter(lambda ids: len(ids) < 200, input_columns=["input_ids"])     # lecture: is_not_too_long
print(small)
"""),
md("""
## 4.4 The TTS collator, step by step

Compared with the ASR collators: inputs are **text ids** (padded with the pad id), targets are **spectrograms** (padded, then masked with −100), and there is a third tensor, **speaker_embeddings**. Two details the quiz asks about (2026T2 Q5, 2025T2 Q341):
- padded target frames become **−100** so the spectrogram loss ignores them;
- target length is **rounded down to a multiple of `reduction_factor`** (2). SpeechT5's decoder consumes every 2nd frame and predicts 2 frames per step, so an odd length cannot be split evenly. *Note the code truncates (rounds down); it does not pad up.*
"""),
code("""
from dataclasses import dataclass
from typing import Any, Dict, List, Union

@dataclass
class TTSDataCollatorWithPadding:
    processor: Any
    verbose: bool = False
    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_ids = [{"input_ids": f["input_ids"]} for f in features]
        label_features = [{"input_values": f["labels"]} for f in features]
        speaker_features = [f["speaker_embeddings"] for f in features]
        batch = self.processor.pad(input_ids=input_ids, labels=label_features, return_tensors="pt")
        if self.verbose: print("after pad      : input_ids", tuple(batch["input_ids"].shape), "| labels", tuple(batch["labels"].shape))
        batch["labels"] = batch["labels"].masked_fill(batch.decoder_attention_mask.unsqueeze(-1).ne(1), -100)   # ignore padded frames
        del batch["decoder_attention_mask"]
        if model.config.reduction_factor > 1:
            target_lengths = torch.tensor([len(f["input_values"]) for f in label_features])
            target_lengths = target_lengths.new([L - L % model.config.reduction_factor for L in target_lengths])  # round DOWN to multiple of 2
            max_length = max(target_lengths)
            batch["labels"] = batch["labels"][:, :max_length]
            if self.verbose: print("orig lengths   :", [len(f["input_values"]) for f in label_features], "-> rounded:", target_lengths.tolist(), "-> batch cut to", int(max_length))
        batch["speaker_embeddings"] = torch.tensor(np.stack(speaker_features))
        return batch

collator = TTSDataCollatorWithPadding(processor=processor, verbose=True)
b = collator([small[i] for i in range(min(3, len(small)))])
print("final batch    : input_ids", tuple(b["input_ids"].shape), "| labels", tuple(b["labels"].shape), "| speaker_embeddings", tuple(b["speaker_embeddings"].shape))
print("fraction of label entries == -100 (padding):", (b["labels"] == -100).float().mean().item().__round__(3))
"""),
md("""
## 4.5 Training arguments (as in the lecture; not executed)

Points to be able to explain: `Seq2SeqTrainingArguments` because it is an encoder–decoder; `gradient_checkpointing=True` requires `model.config.use_cache = False` during training (cache re-enabled for `generate`); `label_names=["labels"]` because the loss is on spectrograms; `greater_is_better=False` because the tracked metric is the loss; `per_device_train_batch_size=8` × `gradient_accumulation_steps=4` = effective batch 32.
"""),
code("""
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer
from functools import partial
model.config.use_cache = False                       # incompatible with gradient checkpointing
model.generate = partial(model.generate, use_cache=True)   # but keep the cache for inference

training_args = Seq2SeqTrainingArguments(
    output_dir="speecht5_demo", per_device_train_batch_size=8, gradient_accumulation_steps=4,
    learning_rate=1e-4, warmup_steps=200, max_steps=1000, gradient_checkpointing=True, fp16=(DEVICE == "cuda"),
    eval_strategy="steps", per_device_eval_batch_size=4, save_steps=500, eval_steps=500, logging_steps=50,
    load_best_model_at_end=True, greater_is_better=False, label_names=["labels"], push_to_hub=False, report_to="none",
)
print("effective batch size:", training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps)
print("examples seen in 1000 steps:", 1000 * 32)
# trainer = Seq2SeqTrainer(args=training_args, model=model, train_dataset=..., eval_dataset=..., data_collator=collator, processing_class=processor)
# trainer.train()   # hours on a T4 for ~10 h of audio
"""),
md("""
## 4.6 Toy length regulator (FastSpeech)

FastSpeech removes Tacotron2's autoregressive attention. Instead a **duration predictor** says how many mel frames each phoneme lasts, and the **length regulator** simply **repeats each phoneme's hidden state that many times** so the sequence becomes as long as the spectrogram. A speed factor α scales durations: α = 0.5 → half the frames → faster speech (slides example: D = [2, 2, 3, 1], α = 0.5 → [1, 1, 1.5, 0.5] → rounded [1, 1, 2, 1]).
"""),
code("""
def length_regulator(H, D, alpha=1.0):
    \"\"\"H: (n_phonemes, d) hidden states; D: (n_phonemes,) durations in frames. Returns (sum(D*alpha), d).\"\"\"
    D_scaled = torch.round(torch.tensor(D, dtype=torch.float) * alpha).clamp(min=1).long()   # keep every phoneme at least 1 frame
    return H.repeat_interleave(D_scaled, dim=0), D_scaled

H = torch.arange(4).float().unsqueeze(1).repeat(1, 3)      # 4 "phonemes", d=3, values 0,1,2,3 so you can see the repeats
D = [2, 2, 3, 1]
for a in [1.0, 0.5, 2.0]:
    Hmel, Ds = length_regulator(H, D, a)
    print(f"alpha={a}: durations {Ds.tolist()} -> {tuple(Hmel.shape)} frames; sequence of phoneme ids: {Hmel[:,0].long().tolist()}")
"""),
md("""
## 4.7 WaveNet: causal dilated convolutions and receptive field

WaveNet predicts one audio **sample** at a time from previous samples (autoregressive, p(x_t | x_<t)). To see far back cheaply it stacks **dilated causal convolutions**: kernel 2 with dilation 1, 2, 4, …, 512. Receptive field = 1 + Σ dilations × (k − 1). Training is parallel (all targets known); synthesis is sequential (slow), which is why GAN vocoders (HiFi-GAN) replaced it.
"""),
code("""
k = 2
for n_layers in [4, 10, 30]:
    dil = [2 ** (i % 10) for i in range(n_layers)]           # WaveNet repeats 1..512 blocks
    rf = 1 + sum(d * (k - 1) for d in dil)
    print(f"{n_layers:2d} layers, dilations {dil[:10]}{'...' if n_layers>10 else ''} -> receptive field {rf} samples = {rf/16000*1000:.1f} ms at 16 kHz")
print("\\nTTS 'decompressing' (slides): 20 phones -> 200 frames x 160 samples (10 ms hop) =", 200*160, "samples")
"""),
md("""
## 4.8 Quiz checks
1. Role of HiFi-GAN / WaveNet in a Tacotron2/FastSpeech pipeline? 2. Primary input format for fine-tuning SpeechT5? 3. What does the reduction factor do to the target? 4. FastSpeech's key innovation over Tacotron2? 5. Which TTS evaluation is subjective?
"""),
code("""
print("1. vocoder: converts the intermediate mel-spectrogram into a raw waveform")
print("2. text (token ids) + a speaker embedding (512-d x-vector); target = log-mel spectrogram")
print("3. decoder works on every 2nd frame, so target length is made a multiple of 2 (code rounds down)")
print("4. parallel duration predictor + length regulator replace autoregressive attention -> fast, robust, controllable speed")
print("5. MOS / DMOS / pairwise comparison are subjective; mel-cepstral distortion (MCD) is objective")
"""),
]
nb("../notebooks/M4_text_to_speech.ipynb", cells)
