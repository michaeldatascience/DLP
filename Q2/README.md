# Q2 — Speech module study kit (weeks 5–8)

Study material for Quiz 2 of IIT Madras **Deep Learning Practice (DA5013)**: audio foundations, spoken language identification, speaker diarization, ASR (CTC and Whisper), text-to-speech. Built 27 Nov 2026 as a one-round study pass before NPPE-2.

**→ [Open the Q2 index](https://michaeldatascience.github.io/DLP/Q2/)**

Each module is a pair: an **explainer page** (terms defined first → one-idea analogy → mechanics → confusable pairs → worked numericals → edge cases → past-paper questions with answers) and a **Colab notebook** that rebuilds the week's lecture code on real public data with every tensor shape printed and the past-paper numericals recomputed in code.

## Recommended order

| # | Module | Week | Page | Notebook | Runs on |
|---|---|---|---|---|---|
| 1 | Audio foundations | pre-req | [M0](https://michaeldatascience.github.io/DLP/Q2/pages/M0_audio_foundations.html) | [`M0_audio_foundations.ipynb`](notebooks/M0_audio_foundations.ipynb) · [Colab](https://colab.research.google.com/github/michaeldatascience/DLP/blob/main/Q2/notebooks/M0_audio_foundations.ipynb) | CPU, 5 min |
| 2 | Spoken language ID with Wav2Vec2 | 5 | [M1](https://michaeldatascience.github.io/DLP/Q2/pages/M1_language_id.html) | [`M1_language_id_wav2vec2.ipynb`](notebooks/M1_language_id_wav2vec2.ipynb) · [Colab](https://colab.research.google.com/github/michaeldatascience/DLP/blob/main/Q2/notebooks/M1_language_id_wav2vec2.ipynb) | GPU rec., 15 min |
| 2b | Week 5 pipeline in miniature (every number printed) | 5 | [M1b stepper](https://michaeldatascience.github.io/DLP/Q2/pages/M1b_week5_convolutions_stepped.html) | [`M1b_week5_pipeline_miniature.ipynb`](notebooks/M1b_week5_pipeline_miniature.ipynb) · [Colab](https://colab.research.google.com/github/michaeldatascience/DLP/blob/main/Q2/notebooks/M1b_week5_pipeline_miniature.ipynb) | CPU, seconds, no downloads; saved with outputs |
| 3 | ASR: CTC (Wav2Vec2), seq2seq (Whisper), WER | 7 | [M3](https://michaeldatascience.github.io/DLP/Q2/pages/M3_asr.html) | [`M3_asr_ctc_whisper_wer.ipynb`](notebooks/M3_asr_ctc_whisper_wer.ipynb) · [Colab](https://colab.research.google.com/github/michaeldatascience/DLP/blob/main/Q2/notebooks/M3_asr_ctc_whisper_wer.ipynb) | GPU rec. |
| 4 | Speaker diarization | 6 | [M2](https://michaeldatascience.github.io/DLP/Q2/pages/M2_diarization.html) | [`M2_speaker_diarization.ipynb`](notebooks/M2_speaker_diarization.ipynb) · [Colab](https://colab.research.google.com/github/michaeldatascience/DLP/blob/main/Q2/notebooks/M2_speaker_diarization.ipynb) | CPU ok |
| 5 | Text-to-speech | 8 | [M4](https://michaeldatascience.github.io/DLP/Q2/pages/M4_tts.html) | [`M4_text_to_speech.ipynb`](notebooks/M4_text_to_speech.ipynb) · [Colab](https://colab.research.google.com/github/michaeldatascience/DLP/blob/main/Q2/notebooks/M4_text_to_speech.ipynb) | CPU ok |

**Warm-up from Quiz 1:** the weeks 1–4 toolkit notebook ([`notebooks/02_dlp_toolkit_weeks1-4.ipynb`](../notebooks/02_dlp_toolkit_weeks1-4.ipynb)) has a bridge into this module: §5.6 sequence-to-sequence in 🤗 (what Whisper is), §7.1 audio samples and frames, §7.2 padding and masking variable-length audio, §7.3 the 🤗 audio models as shapes. Its §2.5 (`-100` labels), §3.6 (training loop) and §6.3–6.4 (gradient accumulation, checkpointing) are reused by every speech notebook here.

ASR (week 7) is taken before diarization and TTS because NPPE-2 (disfluency restoration on Hindi audio, scored by WER) depends on it.

## Data used in the notebooks

All public, no tokens: `hf-internal-testing/librispeech_asr_dummy` (73 English clips), `facebook/voxpopuli` (streamed, en/es/ro), `google/fleurs` hi_in (one streamed Hindi clip), `Matthijs/cmu-arctic-xvectors`. Models: `facebook/wav2vec2-base(-960h)`, `openai/whisper-tiny`, `speechbrain/spkrec-ecapa-voxceleb`, `speechbrain/spkrec-xvect-voxceleb`, `microsoft/speecht5_tts` + `speecht5_hifigan`.

## Numericals that recur in past papers

- samples = sampling rate × seconds; resampling scales samples, not duration
- Wav2Vec2 time steps T = ⌊(N − 400)/320⌋ + 1 (1 s → 49); if the question says "factor 320", use N/320 (3.5 s → 175)
- WER = (S + D + I) / reference words, counted on the aligned pair; can exceed 1
- lecture Conv1d head: fc1 in_features = 256 × 768/4 = 49 152
- embedding memory = count × dim × 4 bytes / 1024²  (200 × 15 × 512-d → 1 536 000 values ≈ 6 MB)
- Whisper input (1, 80, 3000) for any clip ≤ 30 s
- TTS: 200 frames × 160 samples (10 ms hop at 16 kHz) = 32 000 samples; SpeechT5 reduction factor 2 rounds target length down

## Environment notes

- `torchcodec` is in every install line: torchaudio ≥ 2.9 needs it for `torchaudio.load` (M0 has a soundfile fallback).
- speechbrain import path is `speechbrain.inference.speaker` (fallback `speechbrain.pretrained`).
- Whisper's `BasicTextNormalizer` strips Devanagari vowel signs; never use it for Hindi WER (shown in M3 §3.6).
- Transformers v5 API: `eval_strategy`, `processing_class=`, `generate(language=, task=)`.

## Build

Pages and notebooks are generated by the scripts in [`build/`](build/): `python build_m3.py` writes the notebook, `python build_m3_page.py` writes the page. Each page is one self-contained HTML file.

Course material belongs to IIT Madras. Everything here is independent study work.
