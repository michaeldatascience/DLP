from mk import nb, md, code

cells = [
md("""
# Module 0 · Audio foundations — the notebook

Companion to the **Module 0 explainer page**. Read a section there, then run the matching section here.
Everything prints its **shape**; the quiz numericals are all about shapes.

**Runs on CPU.** No GPU needed. ~5 minutes end to end.

Sections: 0.1 load a real clip → 0.2 sampling-rate arithmetic → 0.3 mono/stereo → 0.4 resampling → 0.5 framing and STFT → 0.6 mel and log-mel → 0.7 MFCC → 0.8 the Wav2Vec2 / Whisper input formats → 0.9 self-test
"""),
code("""
%pip install -q datasets torchaudio torchcodec librosa soundfile
"""),
code("""
import torch, torchaudio, numpy as np, matplotlib.pyplot as plt
from datasets import load_dataset, Audio
print(torch.__version__, torchaudio.__version__)
"""),
md("""
## 0.1 Load a real clip

We use a tiny public LibriSpeech sample set (73 clips, English audiobooks, 16 kHz). It downloads in seconds.
`datasets` decodes audio for you: each row's `"audio"` field becomes a dict with `array` (float32 samples) and `sampling_rate`.
"""),
code("""
ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
print(ds)
ex = ds[0]
wav = np.asarray(ex["audio"]["array"], dtype=np.float32)
sr  = ex["audio"]["sampling_rate"]
print("text        :", ex["text"])
print("sampling rate:", sr, "Hz")
print("array shape :", wav.shape, "dtype", wav.dtype)
print("duration    :", wav.shape[0] / sr, "seconds   <-- samples / sampling_rate")
print("min/max     :", wav.min(), wav.max(), "  (floats in [-1, 1])")
"""),
code("""
from IPython.display import Audio, display
display(Audio(wav, rate=sr))
plt.figure(figsize=(12, 2.5)); plt.plot(np.arange(len(wav)) / sr, wav, lw=0.5)
plt.xlabel("time (s)"); plt.ylabel("amplitude"); plt.title("waveform = amplitude vs time"); plt.show()
"""),
md("""
## 0.2 Sampling-rate arithmetic (quiz template #1)

**samples = sampling_rate × seconds.** That is the whole formula. Check it three ways below.
"""),
code("""
# Past-paper style checks
print("16 kHz for 8 s  ->", 16_000 * 8, "samples")            # 2026T2 Q6: 128000
print("13,440,000 samples at 48 kHz ->", 13_440_000 / 48_000, "s")  # 2026T1 Q6: 280
print("5 s at 44.1 kHz ->", int(44_100 * 5), "samples; at 22.05 kHz ->", int(22_050 * 5), "(halved)")  # 2025T3 Q205
"""),
md("""
## 0.3 Mono vs stereo — the tensor shape tells you

`torchaudio.load` returns **(channels, samples)**. Mono = `(1, N)`, stereo = `(2, N)`.
Most speech models want mono. The standard fix is **average the channels**: `wav.mean(dim=0, keepdim=True)`.

Quiz trap (2026T2 Q16): if you feed a `(2, N)` tensor to a speaker-embedding model, it treats dim 0 as a **batch** and returns **two embeddings**, one per channel. No error, just wrong.
"""),
code("""
import soundfile as sf
sf.write("clip.wav", wav, sr)                      # save mono
stereo = np.stack([wav, 0.5 * wav], axis=1)          # fake a stereo file: right channel quieter
sf.write("clip_stereo.wav", stereo, sr)

def load_audio(path):
    \"\"\"torchaudio.load returns (channels, samples). Newer torchaudio needs torchcodec; fall back to soundfile if missing.\"\"\"
    try:
        return torchaudio.load(path)
    except ImportError:
        data, rate = sf.read(path, dtype="float32", always_2d=True)   # (samples, channels)
        return torch.tensor(data.T), rate

m, sr_m = load_audio("clip.wav")
s, sr_s = load_audio("clip_stereo.wav")
print("mono   tensor:", tuple(m.shape), "  (channels, samples)")
print("stereo tensor:", tuple(s.shape))
mono_from_stereo = s.mean(dim=0, keepdim=True)
print("after .mean(dim=0, keepdim=True):", tuple(mono_from_stereo.shape))
"""),
md("""
## 0.4 Resampling

Resampling changes the sampling rate **and therefore the number of samples**; the duration stays the same.
Two ways you will see in course code:
1. `torchaudio.functional.resample(wav, orig_freq, new_freq)` on a tensor.
2. `dataset.cast_column("audio", Audio(sampling_rate=16000))` — lazily resamples every row when it is read. This is the idiom in the Whisper and SpeechT5 notebooks (2026T1 Q11 asks for `cast_column`).
"""),
code("""
import torchaudio.functional as AF
wav48 = AF.resample(m, orig_freq=16_000, new_freq=48_000)   # upsample 3x
wav8  = AF.resample(m, orig_freq=16_000, new_freq=8_000)    # downsample 2x
for name, t, r in [("16k", m, 16000), ("48k", wav48, 48000), ("8k", wav8, 8000)]:
    print(f"{name}: shape {tuple(t.shape)}, duration {t.shape[1]/r:.3f} s")
"""),
code("""
# The datasets idiom: declare the rate you want; decoding does the resampling.
ds8 = ds.cast_column("audio", Audio(sampling_rate=8_000))
print("original :", ds[0]["audio"]["array"].shape, ds[0]["audio"]["sampling_rate"])
print("cast 8kHz:", ds8[0]["audio"]["array"].shape, ds8[0]["audio"]["sampling_rate"])
"""),
md("""
## 0.5 Framing and the STFT: from one long signal to a sequence of frames

A waveform is one long vector. Models want a **sequence of short vectors**. So we cut the signal into overlapping **frames**:

- **window length** `n_fft` (or `win_length`): samples per frame. Speech standard: 25 ms = 400 samples at 16 kHz.
- **hop length**: how far we slide between frames. Standard: 10 ms = 160 samples.
- **number of frames** ≈ `samples / hop` (exact: `(N − win)/hop + 1`, +1 more if `center=True` padding is used, which torchaudio does by default, giving `N//hop + 1`).

Inside each frame we take an FFT → how much energy at each frequency. Stacking frames gives the **spectrogram**: shape `(freq_bins, frames)` with `freq_bins = n_fft/2 + 1`.
"""),
code("""
n_fft, hop = 400, 160              # 25 ms window, 10 ms hop at 16 kHz
spec = torchaudio.transforms.Spectrogram(n_fft=n_fft, hop_length=hop)(m)  # power spectrogram
print("waveform (1, N)      :", tuple(m.shape))
print("spectrogram          :", tuple(spec.shape), "= (channels, n_fft//2 + 1, frames)")
print("expected freq bins   :", n_fft // 2 + 1)
print("expected frames      :", m.shape[1] // hop + 1, "(torchaudio pads with center=True)")
print("frames per second    :", 16_000 / hop)
plt.figure(figsize=(12, 3)); plt.imshow(10*np.log10(spec[0]+1e-10), origin="lower", aspect="auto"); plt.title("linear spectrogram (dB)"); plt.xlabel("frame"); plt.ylabel("freq bin"); plt.show()
"""),
md("""
## 0.6 Mel and log-mel: make it look like hearing

Humans hear **pitch on a log scale** (100→200 Hz sounds like the same step as 1000→2000 Hz). The **mel scale** warps frequency so equal steps sound equal.
A **mel filterbank** squashes the 201 linear bins into `n_mels` (80 for Whisper, 64–128 commonly) overlapping triangular bands.
Then we take **log** of the energies, because loudness is also perceived logarithmically and it compresses the huge dynamic range. Result: the **log-mel spectrogram**, shape `(n_mels, frames)`.

This is Whisper's input. 30 s × 100 frames/s = **3000 frames × 80 mels** (Whisper uses a 25 ms window, 10 ms hop).
"""),
code("""
melspec = torchaudio.transforms.MelSpectrogram(sample_rate=16_000, n_fft=400, hop_length=160, n_mels=80)(m)
logmel  = torch.log(melspec + 1e-6)
print("mel spectrogram :", tuple(melspec.shape), "= (channels, n_mels, frames)")
print("same frames as linear spectrogram:", melspec.shape[-1] == spec.shape[-1])
fig, ax = plt.subplots(1, 2, figsize=(13, 3))
ax[0].imshow(melspec[0], origin="lower", aspect="auto"); ax[0].set_title("mel (linear amplitude) - mostly dark")
ax[1].imshow(logmel[0],  origin="lower", aspect="auto"); ax[1].set_title("log-mel - this is what models see"); plt.show()
"""),
md("""
## 0.7 MFCC: compress each log-mel frame to ~13 numbers

**MFCC** = Mel-Frequency Cepstral Coefficients. Take each log-mel frame (80 numbers) and apply a **DCT** (discrete cosine transform — a cousin of the FFT that returns real numbers). Keep the first 13–40 coefficients.
Why: neighbouring mel bands are highly correlated; DCT **decorrelates** them and packs the smooth "shape" of the spectrum (the vocal-tract shape) into a few numbers. Classic features for GMM/HMM systems and small classifiers. Modern end-to-end models (Wav2Vec2) skip MFCCs and learn from the raw waveform.
"""),
code("""
mfcc = torchaudio.transforms.MFCC(sample_rate=16_000, n_mfcc=13,
                                  melkwargs=dict(n_fft=400, hop_length=160, n_mels=80))(m)
print("MFCC:", tuple(mfcc.shape), "= (channels, n_mfcc, frames)")
plt.figure(figsize=(12, 2.5)); plt.imshow(mfcc[0], origin="lower", aspect="auto"); plt.title("13 MFCCs per frame"); plt.show()
"""),
md("""
## 0.8 What the three course models actually eat

| Model | Input | Who makes it | Shape for a 1-second clip |
|---|---|---|---|
| Wav2Vec2 | raw waveform, zero-mean unit-variance | `Wav2Vec2FeatureExtractor` (normalize + pad only) | `input_values` **(1, 16000)** |
| Whisper | log-mel, 80 mels, padded/cut to 30 s | `WhisperFeatureExtractor` | `input_features` **(1, 80, 3000)** |
| SpeechT5 (TTS) | text ids in; log-mel **target** out (80 mels) | `SpeechT5Processor` | labels **(frames, 80)** |

Past paper 2025T1 Q181 passes `torch.randn(12000)` with `sampling_rate=16000` and asks for `input_values.shape` → **(1, 12000)**: the processor keeps the length it is given (the 16000 in the call is the *rate*, not the length). It does **no** downsampling; the 320× happens inside the model's CNN. Verify below with the real feature extractors (small downloads, no model weights).
"""),
code("""
from transformers import Wav2Vec2FeatureExtractor, WhisperFeatureExtractor
one_sec = wav[:16_000]

w2v_fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16_000, padding_value=0.0, do_normalize=True, return_attention_mask=False)
out = w2v_fe(one_sec, sampling_rate=16_000, return_tensors="pt")
print("Wav2Vec2 input_values  :", tuple(out.input_values.shape), " mean %.3f std %.3f (normalized)" % (out.input_values.mean(), out.input_values.std()))

wh_fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-tiny")
out = wh_fe(one_sec, sampling_rate=16_000, return_tensors="pt")
print("Whisper input_features :", tuple(out.input_features.shape), " <- always 30 s = 3000 frames, padded with silence")
"""),
md("""
## 0.9 Self-test (answers in the explainer page, section "Numericals")

1. A 3.5 s clip at 16 kHz goes through a CNN that downsamples by 320. How many time steps come out?
2. A 2-minute stereo recording at 44.1 kHz: how many float32 bytes is the raw tensor?
3. Whisper gets a 7 s clip. How many frames does the encoder see? How many are real speech?
4. Why does `MelSpectrogram` have the same number of frames as `Spectrogram`?
5. You pass a `(2, 80000)` tensor into a model expecting `(batch, samples)`. What do you get back?
"""),
code("""
# Work them out here
print("Q1:", 3.5 * 16_000 / 320)
print("Q2 bytes:", 2 * 44_100 * 120 * 4, "=> MB:", 2 * 44_100 * 120 * 4 / 1024**2)
print("Q3 frames seen:", 3000, " real:", 7 * 100)
"""),
]
nb("../notebooks/M0_audio_foundations.ipynb", cells)
