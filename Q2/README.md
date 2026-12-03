# Q2 — Speech module study kit (weeks 5–8)

Study material for Quiz 2 of IIT Madras **Deep Learning Practice (DA5013)**: audio foundations, spoken language identification, speaker diarization, ASR (CTC and Whisper), text-to-speech. Built 27 Nov 2026 as a one-round study pass before NPPE-2.

**→ [Open the Q2 index](https://michaeldatascience.github.io/DLP/Q2/)** · **[Past-paper practice & timed mock](https://michaeldatascience.github.io/DLP/Q2/mock.html)** (81 questions, 2025T1–2026T2, official keys) · **[Cheatsheet](https://michaeldatascience.github.io/DLP/Q2/cheatsheet.html)**

Each module is a pair: an **explainer page** (terms defined first → one-idea analogy → mechanics → confusable pairs → worked numericals → edge cases → past-paper questions with answers) and a **Colab notebook** that rebuilds the week's lecture code on real public data with every tensor shape printed and the past-paper numericals recomputed in code.

## Recommended order

| # | Module | Week | Page | Notebook | Runs on |
|---|---|---|---|---|---|
| 0 | DL building blocks → transformer → speech (start here) | pre-req | [F0](https://michaeldatascience.github.io/DLP/Q2/pages/F0_dl_building_blocks.html) | — | read only |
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

- samples = sampling rate × seconds; resampling scales samples, not duration; `librosa.load` without `sr` resamples to 22 050 Hz
- Wav2Vec2 time steps T = ⌊(N − 400)/320⌋ + 1 (1 s → 49); if the question says "factor 320", use N/320 (3.5 s → 175); "16 000 samples → 49 frames, factor?" → 327
- WER = (S + D + I) / reference words, counted on the aligned pair; can exceed 1; jiwer on lists = corpus WER
- lecture Conv1d head: fc1 in_features = 256 × 768/4 = 49 152
- embedding count = speakers × segments × dim (150 × 20 × 512 = 1 536 000 values); memory = count × 4 bytes / 1024² (200 × 15 × 512 → 5.86 ≈ 6 MB)
- Whisper input (1, 80, 3000) for any clip ≤ 30 s
- TTS: 200 frames × 160 samples (10 ms hop at 16 kHz) = 32 000 samples; SpeechT5 reduction factor 2 rounds target length down

## Folder layout

| Path | What |
|---|---|
| `index.html`, `mock.html`, `cheatsheet.html` | the GitHub Pages entry points |
| `pages/` | explainer pages (F0 foundations, M0–M4, M1b) |
| `notebooks/` | module notebooks (M0–M4, M1b) |
| `notebooks/lecture/` | the course's week 5–8 Colab notebooks, unchanged, with package versions; `archive/` has older versions |
| `notebooks/live_sessions/` | live-session notebooks, with errata cells where the session slipped |
| `read/` | every notebook rendered as an HTML page, so it can be read on the site without GitHub or Colab |
| `notes/` | lecture-by-lecture notes (markdown source of `pages/lecture_notes.html`) |
| `build/` | the Python scripts that generate every page and notebook |

## Corrections log (3 Dec 2026)

Checked every past-paper citation against the official answer keys (green ticks in the IITM PDFs) and fixed nine that were wrong: 2025T1 Q181 is (1, 12000) from `randn(12000)`; 2025T1 Q185's key is "processor only works with speech data"; 2025T1 Q195 has padding 2 → (1, 128, 100) / (1, 128, 50); 2025T2 Q339's key is "pitch/tone change → different x-vectors"; 2026T1 Q12–13 blanks are `WhisperTokenizer` and `feature_extractor`; 2026T1 Q15's 12 counts unique characters before special tokens; 2026T2 Q12's key is "tokens predicted up to the previous time step"; 2026T2 Q9 is `mean` only; 2025T2 Q344 is 150 × 20. Also added: librosa's 22 050 default, DBSCAN/k-means, HuBERT/XLS-R timeline, the audio task map, the WER per-gap rule, and an analogy fix in M4 (the speaker embedding conditions SpeechT5, not the vocoder).

## Environment notes

- `torchcodec` is in every install line: torchaudio ≥ 2.9 needs it for `torchaudio.load` (M0 has a soundfile fallback).
- speechbrain import path is `speechbrain.inference.speaker` (fallback `speechbrain.pretrained`).
- Whisper's `BasicTextNormalizer` strips Devanagari vowel signs; never use it for Hindi WER (shown in M3 §3.6).
- Transformers v5 API: `eval_strategy`, `processing_class=`, `generate(language=, task=)`.

## Build

Pages and notebooks are generated by the scripts in [`build/`](build/), run from inside `build/`: `python build_m3.py` writes the notebook, `python build_m3_page.py` writes the page, `python build_f0_page.py` writes the foundations page, `python build_mock.py` writes `mock.html` from the question bank in `mock_bank.py`, `python build_cheatsheet.py` writes `cheatsheet.html`, `python build_readable.py` renders all notebooks into `read/` and builds the lecture-notes page (needs `pip install nbconvert markdown`). Each page is one self-contained HTML file.

Course material belongs to IIT Madras. Everything here is independent study work.
