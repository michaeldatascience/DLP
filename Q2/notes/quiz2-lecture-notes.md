# Quiz 2 lecture notes — weeks 5–8 (speech), lecture by lecture

Source: 18 transcripts of the DLP speech lectures (files 1–18, course order), extracted 3 Dec 2026. Each lecture gets its own section. Spoken numbers are checked against the four lecture Colab notebooks in `Q2/notebooks/lecture/`.

How each section is laid out:

- **Key points**: what was taught, in the lecture's order.
- **Specifics**: numbers, examples, names, code settings.
- **Lecture vs code / slips**: where the speaker misspoke or the notebook says something different. Trust the notebook and the official keys.
- **In our notes?**: whether the current GitHub Q2 pages (F0, M0–M4, cheatsheet, mock) already cover it. `missing` means a candidate for the update pass.

| # | File | Week | Topic |
|---|---|---|---|
| 1 | c338c70b-1 | 5 | Introduction: speech vs text |
| 2 | f43d2bf0-2 | 5 | Language ID as pattern classification |
| 3 | 97c38ff1-3 | 5 | Language ID Colab walkthrough |
| 4 | bacc54a6-4 | 6 | Diarization: motivation and the Whisper + SpeechBrain plan |
| 5 | 74bf713e-5 | 6 | Speaker embeddings, Euclidean vs cosine, segment pipeline |
| 6 | 3e4f8a6a-6 | 6 | Agglomerative clustering, step by step |
| 7 | a34e30c1-7 | 6 | Diarization Colab demo |
| 8 | d2f6a1cf-8 | 7 | ASR introduction: handwriting analogy, phonemes, lexicon, LM |
| 9 | dddb4b2e-9 (L28) | 7 | ASR workflow: pre-training, Wav2Vec2, CTC fine-tuning, WER |
| 10 | 4a3e67ee-10 | 7 | ASR Colab walkthrough |
| 11 | 1c21cdd8-11 (L30) | 8 | Recap of tasks 1–3, TTS motivation |
| 12 | 19abbbc7-12 (L31) | 8 | What TTS must do: requirements and use cases |
| 13 | 61756b2a-13 (L32) | 8 | History of TTS: 1930s → concatenative → HMM → neural |
| 14 | 652f26ae-14 (L33) | 8 | ASR ↔ TTS analogy, phonemes, ethics |
| 15 | ca6b8385-15 (L34) | 8 | Lexicon, ASR pipeline recap, TTS pipeline, vocoder, speaker embedding |
| 16 | 5a66f650-16 (L35) | 8 | IITM TTS demo (asr.iitm.ac.in) |
| 17 | 40e0d44e-17 (L36) | 8 | TTS Colab walkthrough (SpeechT5, VoxPopuli Dutch) |
| 18 | 0bde4d4a-18 (L37) | 8 | NLTM demo: multilingual TTS and speech-to-speech; course close |

---

## 1. Introduction: speech vs text (week 5)

**Key points**

- The speech module is four weeks, one experiment per week. Each experiment shows one way the speech signal is used for a task.
- Speech is a pressure wave (compressions and rarefactions in air). A microphone records it as a **continuous-time signal**. It is hard to "see" what a waveform says, whereas text is visual.
- The purpose of speech is **communication**. One message ("do you want to join for lunch?") can be said in many forms:
    - a full sentence;
    - a single word, where **pitch rise** turns "lunch" into a question;
    - code-mixed speech ("lunch chalein?", or a Tamil variant).
- Speech came first in human evolution. Text came later, so messages could travel long distances (a king's message carried on cloth by a messenger). We speak and listen effortlessly.
- **Speech vs music.** Speech has a structure that simple mathematical models capture well. Music is rich in harmonics and hard to model sparsely, and that richness is part of why it is pleasing. The course deals with speech only.
- **Handwriting analogy** (reused in weeks 7 and 8):
    - In writing, spaces delimit words. Words are made of alphabets (A–Z for English; Devanagari for Hindi; Tamil has its own script).
    - Speech has **phonemes**, the "spoken alphabet". Example: "good" = g + oo + d.
    - Languages have about **45–60 phonemes** each. Phonemes are largely **shared across languages**: the sound "a" is similar in English, Hindi and Tamil. This is like Latin-script languages sharing A–Z while German adds umlauts.
    - Phonemes → words → sentences. Word order differs by language; that is the grammar, or **language model**.
- **What speech carries beyond text.** Example: "I am going to Bangalore" spoken vs written. Only the audio tells you:
    - gender;
    - age group (child, adult, over 50);
    - emotion: insistence or rebellion, as when a child says it against a parent's wishes; text could only add an exclamation mark;
    - language;
    - health, e.g. a blocked nose or respiratory issues (voice-based COVID screening was used as a first-level check);
    - **speaker identity**, i.e. voice as a biometric. You recognise a friend on the phone, or the bank clerk you met once.

**Specifics**: phoneme count 45–60 per language; the lunch, Bangalore and handwriting examples.

**In our notes?** Partly. M0 has the audio task map. Missing: the "what speech carries beyond text" list, phonemes as the spoken alphabet (45–60, shared across languages), the speech-vs-music point, and the handwriting analogy (it is central to weeks 7–8).

---

## 2. Language identification as pattern classification (week 5)

**Key points**

- **Task**: given an audio clip, identify its language. This is spoken language identification (LID).
- **Motivation**: IVR menus. "Press 1 for Hindi, 2 for English" cannot scale to India's **22 official languages**; the caller would give up. Asking the caller to "say your language" fails for people who know neither Hindi nor English. With LID, the caller just speaks and is routed to an agent who speaks that language.
- LID is plain **pattern classification**. The analog speech signal goes through analog-to-digital conversion into a sequence of numbers, then a classifier outputs a language label.
- **Heights-and-weights analogy** (reused in weeks 6 and 8):
    - Three classes: children, women, men. Points lie along a diagonal because height and weight are correlated.
    - Colour-coded points = **labelled data**.
    - **Template** for each class = the **average (mean vector)** of that class's points.
    - Test point (5 ft 6 in, 72 kg): measure its distance to each template and assign the nearest class (man). This is a nearest-centroid classifier.
    - Errors are inevitable. A good system reduces them.
- **Features** must discriminate between the classes. Height and weight do; skin colour or the language a person speaks do not separate man/woman/child.
- **Training vs inference** steps:
    - Train on labelled data, minimise error, use backprop if the model is a neural network.
    - **Validation (held-out) data** checks generalisation during training.
    - **Test/inference** data is unseen.
- **Features for speech**: neural representations, analogous to BERT for words. Wav2Vec 2.0 is a big pretrained speech network from Facebook/Meta.
    - It outputs a **sequence of vectors** over time; take the **average over time** to get one vector per clip.
    - That vector plus its label is one training example. A second neural network (a CNN classifier) does the classification.
- Experiment plan: 50 clips each of English, Spanish and Romanian from Hugging Face (VoxPopuli), giving 150 labelled clips. Indian languages are suggested as an exercise.

**Specifics**: 22 official languages; the 5'6"/72 kg test point; mean-vector templates; train / valid / test.

**In our notes?** M1 covers LID and mean-pooling. Missing: the heights-and-weights nearest-centroid analogy. It is the lecture's mental model for LID, diarization (distance between embeddings) and templates, so it is worth one box.

---

## 3. Language ID Colab walkthrough (week 5)

(The transcript file contains this lecture twice; the content is identical.)

**Key points, in Colab order**

1. Install `transformers`, `datasets`, `torch`. Aside: transformer encoders (BERT) are for representation learning; decoders (GPT) are autoregressive generators.
2. **Dataset**: VoxPopuli on Hugging Face.
    - European Parliament speech, dominated by Western languages. English has about **543 hours**; also German, French, Spanish, Polish, Lithuanian and others.
    - `load_dataset("facebook/voxpopuli", "en", split="train", streaming=True)`, then `.take(50)`. The lecturer first said 200, then used 50.
    - `streaming=True` means the full dataset is not downloaded. More data gives better accuracy but takes longer.
    - The same call is repeated for `"es"` and `"ro"`: 50 + 50 + 50 = 150 rows.
3. **Row fields**:
    - `audio_id`;
    - `language` (an integer code);
    - `audio`: array of samples plus sampling rate **16 kHz**, described as "the standard for speech";
    - `raw_text` (the transcript);
    - `normalized_text` (no punctuation, no case);
    - `gender`, `speaker_id`;
    - `is_gold_transcript` (human-verified);
    - `accent` (e.g. neutral American English).
    - The transcripts make the same dataset usable for ASR later.
4. **VoxPopuli language codes**: 0 en, 1 de, 2 fr, **3 es**, 4 pl, 5 it, **6 ro**. Row 0 shows 0, row 51 shows 3, row 101 shows 6.
5. **Shuffle**. If all English came first, then all Spanish, the model would not learn properly.
6. **Feature extraction** with a Wav2Vec2 processor and model.
    - Takes about 5–7 minutes for 150 clips; even 50 per language is slow.
    - Notebook: `facebook/wav2vec2-base-960h`, `last_hidden_state.squeeze().mean(dim=0)`, giving one **768-d** vector per clip.
7. **Splits**: `test_size=0.2` (20% test), then `test_size=0.1` of the remaining train set for validation.
8. **Classifier (CNN)**:
    - `Conv1d(in, 128, k=3, p=1)` → ReLU → `max_pool1d(2)`;
    - `Conv1d(128, 256, k=3, p=1)` → ReLU → `max_pool1d(2)`;
    - `Linear(256 · L/4, 128)` → `Linear(128, 3)` → softmax.
    - "In this case it's not an image; it's 1-D, so we use Conv1d."
9. **Relabel**: `label_mapping = {6: 0, 0: 1, 3: 2}`, so ro → 0, en → 1, es → 2.
10. **Training**: cross-entropy loss ("y log p"), Adam, `lr=0.001`, **20 epochs**, validation loss checked each epoch.
11. **Evaluation**: **chance is 33%** for 3 classes. The run gave **60.83%**, then **63.3%** on test; "not very good but reasonable."
12. **Exercises he suggests**:
    - more data (200 per language) and more epochs, without overtraining (watch saturation);
    - more languages (5 or 10);
    - other feature extractors: **HuBERT, WavLM**;
    - take features from a **middle layer** instead of the last hidden state;
    - Indian languages (50 short Hindi/Tamil/Telugu clips), then test on family members' voices.

**Lecture vs code / slips**

- He says the classifier's "input will be 256". In the notebook, the 768-d mean vector is fed as a **1-channel sequence of length 768**: `CNNModel(input_dim=1)` and `features.unsqueeze(1)`. Conv1 is therefore 1 → 128 channels.
- After two `max_pool1d(2)` the length is 768/4 = 192, so fc1 in_features = **256 × 768/4 = 49 152**. This is the past-paper number, and it shows the conv slides over the 768 feature dimensions, **not over time**.

**In our notes?** M1 and the cheatsheet have 49 152 and the pipeline. Missing:

- the VoxPopuli code table (0 en … 6 ro) and the remap `{6:0, 0:1, 3:2}`;
- chance = 33%, results 60.8 / 63.3%;
- the 0.2 then 0.1 splits;
- the exercise list (HuBERT/WavLM, middle layers);
- the row field list;
- the fact that the conv runs over feature dimensions with 1 input channel. This last one is worth a trap box: "the input dimension is 1, not 768".

---

## 4. Speaker diarization: motivation and plan (week 6)

**Key points**

- Analogy: face recognition in vision (photograph the class, take attendance automatically). Speech equivalent: recognise a speaker by voice, i.e. **voice biometrics**.
- **Uses of speaker recognition**:
    - Telephone banking: an *additional* check alongside the PIN, in case someone stole it. Voice is less intrusive than fingerprints.
    - Defence: scan large volumes of border-intercept audio for a known suspect's voice and flag it.
    - Find every clip where the Prime Minister spoke on a topic; combine with **keyword spotting**.
    - Find what the CFO said across 10–20 meetings, for stock analysis.
- **Diarization = "who spoke when"**. Example: a meeting with three professors and students.
    - ASR alone gives one unreadable run-on transcript.
    - ASR + diarization gives a readable script: "Umesh: Welcome to the class. Student 1: Thank you. Mitesh: We expect you to know deep learning…"
- Contrast: **ASR = what was said** (it ignores who and when); **diarization = who spoke when**.
- **Hard case**: very short turns such as "haha", "mhm" or a 5-second interjection ("no, wait"). These **disfluencies** are hard to diarize but should still be captured.
- **Why ASR matters in India**:
    - Many people cannot read or write, but everyone can speak.
    - Speech → text unlocks NLP and LLMs.
    - Translation: in Kolkata, speak Kannada, have it turned into Bengali for the auto driver ("I want to go to Howrah Bridge").
    - Booking an IRCTC ticket by voice.
- **ASR is one level below understanding.** "I want to go to the bank" means a river bank or a financial bank depending on context. Speech-to-text gets the words; understanding needs context.
- **Plan: a roundabout pipeline**:
    1. **Whisper** (OpenAI) for speech-to-text with **timestamps**;
    2. a **speaker embedding extractor** (SpeechBrain's **ECAPA-TDNN**) on each segment;
    3. clustering gives the diarization.
- **Whisper facts as stated**:
    - trained on **680 000 hours**;
    - "about 540 000 hours" English, mostly American English;
    - the remaining ~120 000 hours mostly Chinese, Japanese, Spanish, German and other Western European languages;
    - very little Hindi, Tamil or Telugu; Kannada "not even 10 hours";
    - so: excellent English, weak Indian languages, because **training data determines performance**.
- Whisper output looks like `2:03–2:08 "this is a test"`, `2:08–2:17 "therefore the success depends on your input"`. It does **not** say whether the speaker changed.
- **Open-source speech toolkits** from academia:
    - "CDI" (Kaldi), attributed to Cambridge and Johns Hopkins;
    - ESPnet (Johns Hopkins, then CMU);
    - **SpeechBrain** (Mila, Yoshua Bengio's lab).
    - Aside on deep learning pioneers: Hinton, Bengio, LeCun, and Schmidhuber.
- Link back to week 5: there, Wav2Vec2 gave one vector per clip plus a CNN classifier. Here, a speaker embedding gives one vector per segment, and a simple distance-based method is enough.

**Lecture vs code / slips**

- The Whisper paper's split is about 438k h English ASR, about 117k h multilingual ASR and about 125k h X→English translation. "540 000 hours English" is the lecturer's approximation. For "how many hours in total", use 680 000.
- Kaldi came out of Johns Hopkins (Povey). HTK is the Cambridge toolkit. The transcript's "CDI" is Kaldi.

**In our notes?** M2 covers the pipeline, ECAPA and the 680k hours. Missing:

- the biometric use cases (banking second factor, border audio, PM/CFO search, keyword spotting);
- the "ASR = what, diarization = who/when" contrast stated this plainly;
- short-turn disfluencies as the hard case;
- the Whisper language skew (English dominant, Kannada under 10 h) and "data determines performance";
- the toolkits (Kaldi, ESPnet, SpeechBrain/Mila).

---

## 5. Speaker embeddings, Euclidean vs cosine, the segment pipeline (week 6)

**Key points**

- Speech from one speaker → **ECAPA-TDNN** (SpeechBrain) → **one vector** that identifies that person. It is like face recognition, but with voice. This mirrors last week's Wav2Vec2 feature step.
- Back to heights and weights: each person is a 2-D vector (h, w). Classify by **closeness to reference vectors**.
- **Euclidean distance**: for x = (x₁₁, x₂₁) and y = (y₁₁, y₂₁), d = √((x₁₁ − y₁₁)² + (x₂₁ − y₂₁)²). It is the length of the difference vector.
- **Angle-based similarity**:
    - Two vectors are similar if the angle between them is small.
    - Euclidean distance is **influenced by vector length**: a long and a short vector in the same direction are far apart in Euclidean terms but have zero angle.
    - "For speaker identification the angle is often the better measure."
    - cos θ = xᵀy / (‖x‖‖y‖), from 12th-standard maths. θ ≈ 0 gives cos ≈ 1.
- **Comparing speakers**: with S1, S2, S3, compute the three pairwise cosine values. The most similar pair is most likely the same speaker.
- **Diarization pipeline**:
    1. Whisper segments the recording, e.g. 2:00–2:07 "this is a test", 2:07–2:15 …, 2:25–2:27 "how are you".
    2. Each segment → speaker embedding E₁, E₂, …
    3. **Assumption**: each segment has only one speaker.
    4. Segments can differ in duration. The embedding captures **average** speaker characteristics, so it works **irrespective of duration**.
    5. Decide same or different speaker by cosine similarity, using either a **threshold** or a **known number of speakers**. Estimating the number of speakers is an extra complication; this course assumes it is known.
- Running example: a one-hour recording. Whisper gives 7 segments → E₁ … E₇ → **agglomerative clustering**.
- Whisper's text output is **not used** for diarization. Only its segment boundaries are used.

**Lecture vs code / slips**

- He calls cos θ the "cosine distance" and says "cos 0 is closer to one, so the cosine becomes a very big number". That number is **cosine similarity**: high means close. Cosine **distance** = 1 − cos θ: low means close.
- He also says "if S1·S2 is smaller than S1·S3 then S1 is closer to S2". That is only true for the *distance*. For similarity it is the reverse. Keep the two straight: the past papers ask about this.

**In our notes?** M2 has cosine similarity and probably Euclidean. Missing:

- the **length-invariance** reason for preferring cosine, with the long-vs-short vector example;
- the explicit similarity vs distance (1 − cos) trap;
- the one-speaker-per-segment assumption;
- "the embedding averages over the segment, so duration doesn't matter";
- "Whisper text is unused; only its timestamps feed diarization".

---

## 6. Agglomerative clustering, step by step (week 6)

**Key points**

- **Agglomerative clustering**: start with every item as its own cluster and **keep merging until the desired number of clusters** is reached. Bottom-up.
- Worked example: 7 segments, so at most 7 speakers. Prior knowledge says the recording is an **interview with 2 speakers** (interviewer and interviewee). The task is to find which segments belong to which.
- **Steps**:
    1. Start with 7 clusters E₁ … E₇ (assume 7 speakers).
    2. Compute all pairwise distances: E₁–E₂ … E₁–E₇ (6), E₂–E₃ … E₂–E₇, …, E₆–E₇. Distances are **symmetric** (E₁–E₂ = E₂–E₁) and self-pairs are skipped, so there are 7·6/2 = **21 pairs**.
    3. The closest pair (say E₄ and E₇) is declared the same speaker and **merged** into E₄′. The merged embedding is **recomputed**. Now there are 6 speakers.
    4. Repeat. Say E₂ and E₃ merge into E₂′: 5 speakers. Merging consecutive segments means the same person kept talking.
    5. Stop at **2 clusters**.
- Output: a timeline such as S1 here, S2 here, S2, S1… Map S1/S2 to real names if known. Combined with the ASR text, this gives **minutes of the meeting** with speaker labels.

**Specifics**: 7 segments, 2 speakers, merges E₄+E₇ then E₂+E₃; stop when the cluster count equals the known speaker count.

**Lecture vs code**: in the lecture notebook, `AgglomerativeClustering(n_clusters=num_speakers)` with `num_speakers = 2`. scikit-learn's default is **ward linkage on Euclidean distance**, not cosine. The dendrogram cell also uses `linkage(..., method='ward')`. So the code clusters by Euclidean/ward even though the lecture explains cosine. He hints at this in lecture 7: "is cosine distance in the agglomerative clustering class?"

**In our notes?** M2 has agglomerative clustering and DBSCAN/k-means. Missing:

- the merge-until-k walk-through with a numbered example (7 → 2);
- the pair count n(n−1)/2 (7 → 21);
- "recompute the embedding after merging";
- the ward/Euclidean vs cosine mismatch.

---

## 7. Diarization Colab demo (week 6)

**Key points, in Colab order**

1. Upload any **English** audio or video; Whisper is "reasonably OK for Hindi" too. Exercise: record a Google Meet or Zoom call with friends and diarize it.
2. Install SpeechBrain, Whisper, **pyannote.audio** ("does a VAD kind of thing; don't worry about it"), librosa, torch.
3. **Format conversion**: models expect WAV, so MP3 → WAV with **ffmpeg**. Notebook: `ffmpeg -i in.mp3 -ar 16000 -ac 1 -c:a pcm_s16le out.wav`, i.e. 16 kHz, mono, 16-bit PCM.
4. Load with librosa at **sr = 16 000**. Whisper `transcribe()` gives segments with `start`, `end`, `text`. Notebook: `whisper.load_model("base")`.
5. Each segment → ECAPA-TDNN embedding (`speechbrain.inference.speaker.EncoderClassifier`) → distances → merge until 2 clusters.
6. **The number of speakers is forced** (`num_speakers = 2`). For 3 or 4 speakers, change it; a wrong count causes mistakes.
7. **Output example**:
    - Whisper segments: 0–2.08 s "Let's talk about music", 2.08–3.92 s "How often do you listen to music", …
    - Diarized output: **0–4 s Speaker 2**, **4–27 s Speaker 1**, **27–31 s Speaker 2**, **31–54 s Speaker 1**, … up to about 1:58. 3.92 s is displayed rounded to 4.
    - Speaker 2 is the **male interviewer**; Speaker 1 is the **female interviewee** (music, India, school, concerts, magazines). Label numbering is arbitrary.
8. Whisper segments are essentially **subtitles** (Netflix/Prime). Translating them gives foreign-language subtitles. The demo replaces the subtitle text with "Speaker 1/2" overlaid on the video.
9. "Very good system because Whisper and ECAPA-TDNN are both strong models."
10. **Exercises**:
    - other videos, models and languages (IITM has Hindi, Tamil and Telugu ASR and embedding models at asr.iitm.ac.in);
    - **other clustering methods** besides agglomerative;
    - **cosine vs Euclidean**: how much worse or better?
11. Demo of the asr.iitm.ac.in site: speech-to-speech, Kannada "railway station" → Hindi; "built by students like you"; all data and models open source.

**In our notes?** M2 has pyannote and the pipeline; ffmpeg appears in 2 files. Missing:

- the ffmpeg flags (16 kHz, mono, PCM);
- `whisper.load_model("base")`;
- forced `num_speakers` and what goes wrong with a wrong count;
- the concrete output timeline (0–4 / 4–27 / 27–31 / 31–54) and the 3.92 → 4 rounding;
- the subtitles framing;
- the exercise list.

---

## 8. ASR introduction: handwriting analogy, phonemes, lexicon, LM (week 7)

**Key points**

- Recap: LID (call-centre routing), diarization (who spoke when). Now **ASR = speech-to-text = transcription**: what was said.
- **Black box**:
    - microphone → electrical signal → **ADC by sampling and quantization** → sequence of numbers → model → editable text.
    - The model can be **statistical (HMM-GMM)** or a **neural network**; this course uses neural networks.
- Uses: call centre. Keywords like "balance" or "account" route the call or fully automate it; complaints get flagged.
- **One model per language**: an English model outputs English text; Hindi needs a separate model that outputs Devanagari.
- **Why ASR is hard**: **variability**. Different speakers sound different, and *even the same speaker* never produces exactly the same signal twice. The model must be invariant to this.
- **Handwriting recognition analogy**:
    - Different people's handwriting of "I am going to Bangalore" looks different, and the same person never writes it identically twice.
    - The system finds strokes → classifies each into one of **26 characters** → errors happen (a "g" read as "q", giving "coing").
    - A **language model** gives word and sequence probabilities and corrects "coing" → "going" (P(word) and P(word sequence)).
- **Speech version**:
    - The units are **phonemes**, the spoken counterpart of written characters.
    - "and" → phonemes (/a/ /n/ /d/) → **lexicon** maps the phoneme sequence to the written word.
    - Example: "I am going" as phonemes. A /g/ misrecognised as /k/ gives "coing", which the **LM** fixes.
- **Classical pipeline**: speech → phonemes → lexicon → words → LM correction.

**In our notes?** M3 has "phoneme" in places and HMM mentions. Missing:

- the handwriting ↔ speech recognition analogy;
- **variability** across and within speakers as *the* reason ASR is hard;
- ADC = sampling + quantization;
- the classical phoneme → lexicon → LM pipeline with the coing/going example;
- one ASR model per language.

---

## 9. ASR workflow: pre-training, Wav2Vec2, CTC fine-tuning, WER (L28, week 7)

**Key points**

- The modern recipe has three parts: **deep learning**, **pre-training / foundation models**, and **fine-tuning** for ASR.
- **BERT recap (masked language model)**:
    - "The cat walked on the mat": mask "cat" and "mat", predict them from context.
    - This is **self-supervised**: the target comes from the input itself, because you know what you masked.
    - It gives very good word embeddings for downstream tasks (GLUE, SQuAD, question answering).
- **Wav2Vec 2.0 = BERT for speech**:
    - Words are discrete; speech is a continuous waveform.
    - **CNN layers** extract a vector (latent representation) every **20 ms** ("or 40 ms").
    - Feed the sequence to a **transformer** (like BERT).
    - **Mask** some vectors and predict them from the neighbouring context.
    - Extra machinery: **quantization** and a **contrastive loss**.
    - "Predict" here means a similarity / classification among candidates, using a **similarity metric**: cosine or dot product, "dot product works very well". It is not exact regression of the vector.
    - Self-supervised representation learning for speech.
- **Fine-tuning for ASR**:
    - speech waveform → Wav2Vec2 (pretrained) → features → classification head that predicts **characters** directly through **CTC**, skipping phonemes.
    - Train on a **small amount of labelled data** = audio + a human-typed transcription (a supervised pair).
    - As with BERT, pre-training makes the downstream task work with very little labelled data.
- Demo: asr.iitm.ac.in streaming Hindi ASR; Kannada, Sanskrit ("tvam kim karosi"), Tamil; Kannada → Hindi translation ("book a taxi"). Built from scratch by IITM students.
- **WER**:
    - **Substitution**: "going" → "coing"; "chorus" → "course" (similar-sounding words).
    - **Deletion**: "I am going to Bangalore" → "I am going Bangalore" (the word "to" dropped).
    - **Insertion**: "I am going to to Bangalore" (an extra "to").
    - **WER = (S + D + I) / N**, as a percentage. It is an error rate, so lower is better.

**In our notes?** M3 covers CTC, WER, self-supervision, contrastive and quantization. Missing:

- the explicit **BERT MLM ↔ Wav2Vec2** analogy with the cat/mat example;
- "self-supervised = target derived from input";
- **20 ms per vector** stated as the CNN's job;
- "predict = similarity, not regression";
- "pre-training lets fine-tuning work with little labelled data";
- the lecture's own S/D/I examples (going/coing, chorus/course, dropped "to", doubled "to").

---

## 10. ASR Colab walkthrough (week 7)

**Key points, in Colab order**

1. Install `datasets`, `transformers`, and **jiwer** (WER); notebook uses `evaluate.load("wer")`. Import `Wav2Vec2ForCTC`, `Wav2Vec2FeatureExtractor`, `Wav2Vec2CTCTokenizer`, `Wav2Vec2Processor`.
2. **Dataset**: `SPRINGLab/asr-task-data` on Hugging Face, from IITM's SPRING lab.
    - A small **Indian English** set cut from technical lectures (e.g. a blockchain lecture).
    - Human-typed transcriptions, i.e. supervised pairs.
    - The full lab data is much bigger: Indian English releases of about **110 h** and **190 h**.
3. **End-to-end ASR**: output characters directly, with no phonemes or lexicon. So:
    - extract every unique character in the training transcripts into a vocab list;
    - `set()` removes duplicates;
    - make a dict;
    - add **`[UNK]`** for characters never seen, so the system "doesn't break down";
    - notebook also adds `[PAD]` and maps space → `|` as the word delimiter.
4. Pass training audio through the feature extractor; labels = character ids. **Pad** each batch at the end, because clips differ in length.
5. **Metric**: WER from S + D + I.
6. **Split**: `test_size=0.1` with a fixed seed.
7. **Model**: `facebook/wav2vec2-base` (English, mostly American) + CTC loss (`ctc_loss_reduction="mean"`).
8. **Freeze the feature encoder** (`model.freeze_feature_encoder()`): Wav2Vec2 is used as a feature extractor.
    - Reason: with very little data, updating it could move it "in the wrong direction".
    - Every fine-tune involves some forgetting; freezing avoids **catastrophic forgetting**.
    - Unfreezing helps only when you have enough data.
9. **TrainingArguments** (notebook): `per_device_train_batch_size=8`, `num_train_epochs=7` (cut to 2 live), `learning_rate=1e-4`, `warmup_steps=1000`, `eval_steps=500`, `save_steps=1000`, `fp16=True`, keep the best model.
10. **Epochs and patience**: each epoch = forward pass, loss, backprop, small weight update. Stop when nothing improves for 4–5 checks (**early stopping / patience**) or after a fixed epoch count. Don't overtrain.
11. Prep processed about **8 000** examples and was slow. With only 2 epochs, WER stays high ("otherwise 100% WER").
12. **Better pretrained models to try**:
    - **XLS-R** (multilingual, accents);
    - **MMS** (Massively Multilingual Speech, Meta);
    - **HuBERT**, **data2vec**;
    - IITM SPRING lab's own Indian-language Wav2Vec2 (**30 000 hours**), the lab's two pre-training approaches, "best for Indian languages right now".
13. Exercise: test the trained model on a single recorded clip of your own.
14. **Motivation close**: speech needs no literacy or keyboard skills (elderly users). A voice IRCTC booking dialogue ("Where do you want to go? Mumbai. From? Chennai…") with the ticket sent by SMS/WhatsApp. Next week: TTS.

**Lecture vs code**: he says "about 25 000 steps of warmup". The notebook has `warmup_steps=1000`. Use the notebook.

**In our notes?** M3 has freeze_feature_encoder, catastrophic forgetting, warmup, SPRING, MMS, XLS-R. Missing:

- the full vocab-building steps (`set` → dict → `[UNK]` → `[PAD]` → `|`) as a checklist;
- `ctc_loss_reduction="mean"`;
- the exact TrainingArguments values (8, 7, 1e-4, 1000, 500, 1000, fp16);
- early stopping and patience;
- IITM 110 h / 190 h Indian English and the 30 000 h Indian Wav2Vec2;
- data2vec.

---

## 11. Recap of the speech tasks and TTS motivation (L30, week 8)

**Key points**

- Speech is easier than typing, especially in Indian languages. Most of the internet is in English.
- **Multimodal LLMs** = speak to ChatGPT instead of typing. Speech is one mode alongside video, text and images.
- **Recap**:
    1. **LID**: route to the right agent.
    2. **Diarization**: the interviewer/interviewee demo.
    3. **Voice biometrics**, an extension of diarization: identify a person by voice.
        - Scan 10 000 hours of scraped or border audio for a suspect, which humans cannot listen to without tiring and making mistakes.
        - In banking it is a **second factor**, "not as reliable as fingerprint".
    4. **ASR** is "the first half": speech → text → LLM.
- **TTS is the second half**: LLM text → speech. Example: "What are fun things to do in Mumbai?" → spoken answer (Victoria Terminus, Gateway of India). More intuitive, especially on mobile.
- Approach as before: limited Colab compute, so use **pretrained models + fine-tune on limited data**. IITM data and code are open at asr.iitm.ac.in.

**In our notes?** Missing: voice biometrics as a separate task (10 000 h search; second factor, less reliable than fingerprint); "ASR first half, TTS second half" around an LLM; the multimodal-LLM framing.

---

## 12. What TTS must do: requirements and use cases (L31, week 8)

**Key points**

- **TTS**: input text → output speech signal.
- **Requirements**:
    1. **Intelligibility**.
    2. **Gender choice** (you can tell gender with your eyes closed).
    3. **Style**:
        - **neutral / natural**: news broadcaster reading from a teleprompter, no disfluencies;
        - **conversational / expressive**: carries emotion. "I went to Bombay, saw the Gateway of India, had chaat…" said with positive emotion, not flatly.
    4. **Speech-to-speech translation with voice conversion**:
        - Speak Hindi/Tamil/English and the Kolkata auto driver hears Bengali ("how do I go to Howrah Bridge"), ideally **in your own voice**, preserving the source speaker's voice.
        - Uses: politicians addressing many languages in their own voice; **dubbing** (Amitabh Bachchan in a Tamil film speaking Tamil in his own voice; Rajinikanth in Hindi).
    5. **Accessibility**: screen readers for visually challenged users (reading the screen or browser).
- **History (overview)**: unit/concatenative synthesis (1980s–90s) → HMM → neural parts (vocoder) → end-to-end. Early systems produced only one person's voice; sounding natural rather than synthetic was very hard.

**In our notes?** M4 mentions voice conversion and "expressive" once. Missing: the requirements list (intelligibility, gender, neutral vs expressive, S2ST with voice conversion, accessibility) and the dubbing example.

---

## 13. History of TTS (L32, week 8)

**Key points**

- **1930s electrical synthesizer** (played in class). One control is breath, another is vocal-cord vibration; "no phonograph records, only electrical circuits as in telephone practice". It could add **expression**: "She saw me" stressed differently to answer "who saw you?" / "whom did she see?" / "did she see you or hear you?".
- Progress was slow. In the 1990s, voices were still robotic, like science-fiction robots.
- **Late 1990s, AT&T: concatenative / unit-selection synthesis**:
    - one female news reader recorded about **2–3 hours** of sentences;
    - cut waveforms per word ("she", "saw", "me") and store them separately;
    - synthesize by **concatenating** units;
    - boundaries cause **discontinuities** ("jerks"), smoothed with engineering tricks;
    - very natural, because it is real human voice. Used for **navigation directions** in the 1990s and 2000s.
    - Problems: you **cannot anticipate every word**; with **sub-word units** it is hard to cut at the right point.
- **HMM-based (statistical parametric) synthesis**, popular about **2006/07 → 2012/13**, still used until about **2020**:
    - HMM **states** (like weather states sunny/rainy/cloudy) = **phonemes**;
    - each state's sounds modelled by **Gaussian mixtures (GMM)**;
    - text → phonemes → generate approximate **mean acoustic vectors** → smooth → speech;
    - toolkit: **HTS** (HMM-based speech synthesis).
- **Neural**: first neural networks replaced *parts* (e.g. the **vocoder**); today, **end-to-end** systems.
- All of them have a **training phase** (supervised, **paired text + audio**, the network learns the text → audio mapping) and an **inference phase** (new text → new voice).

**Lecture vs sources**: the classic Bell Labs "Voder" demo (Homer Dudley) dates from 1939. "Concatenative" and "unit selection" are the lecture's two names for the same family.

**In our notes?** Missing almost entirely: one hit for "unit selection"; nothing on 1930s synthesis, concatenative, HMM/GMM parametric with dates, HTS, or neural vocoder → end-to-end as a timeline. Good candidates for a short history table and timeline questions.

---

## 14. ASR ↔ TTS analogy, phonemes, ethics (L33, week 8)

**Key points**

- **Text**: "how are you" handwritten is made of **characters** (A–Z).
- **Speech**: the same words as a waveform are made of **phonemes**, the basic units of spoken language. All spoken languages concatenate phonemes.
- **Devanagari is close to phonemic**: the way you write it is the way you say it (a, aa, i, ee…).
- **Computer phoneme notation** (ARPAbet-style), with a separator between phonemes:
    - **iy** = "ee" as in **beat**;
    - **ih** = "i" as in **bit**.
- **ASR** = like converting handwriting to editable text (image processing → characters); for speech, audio → editable text.
- **TTS = the reverse**: editable text → **phonemes** (the building blocks) → speech.
- **Voice choice**: male or female, or a specific person's voice (Amitabh Bachchan, Rajinikanth, the lecturer)?
- **Ethics**:
    - cloning a voice enables **deepfakes**;
    - don't generate a celebrity's or anyone's voice **without written permission**;
    - common practice is to generate an **average voice that is nobody's voice**.

**In our notes?** Missing: ARPAbet-style notation (iy/ih, beat/bit); "Devanagari is phonemic"; TTS as text → phonemes → speech; the ethics points (deepfakes, written permission, average voice).

---

## 15. Lexicon, ASR recap, TTS pipeline, vocoder, speaker embedding (L34, week 8)

**Key points**

- **Lexicon / dictionary**:
    - a lookup table, **built per language**, from word → phoneme sequence;
    - e.g. "arm" → its phonemes (he also shows a Hindi entry);
    - TTS uses it to turn text into phonemes, which is grapheme-to-phoneme (G2P) by lookup.
- **ASR pipeline recap**:
    - audio → small pieces (frames) → **mel filter-bank features**, using signal-processing knowledge that sounds have frequency content;
    - → big neural network → phonemes (ph1, ph2…) → text.
    - Or **skip phonemes** and go straight to text with **CTC**.
- **Parallel with text processing**: computers need numbers, so text is tokenized (characters, **BPE**) into **embeddings**. Audio likewise becomes a sequence of vectors (mel filter-bank).
- **TTS = the ASR picture run backwards**:
    1. "how are you" → **lexicon** → phonemes;
    2. phoneme **embeddings** (like word embeddings);
    3. big neural network;
    4. **mel spectrogram** (mel filter-bank vectors);
    5. **vocoder** (another neural network) → speech samples.
- **Vocoder**:
    - the mel spectrogram holds all the information; the vocoder turns it into **sample-by-sample** waveform;
    - vocoders are **easy to train** and **robust**, not very dependent on speaker or even (to some extent) language.
- **Speaker embedding** as an extra input to the TTS network, alongside the text:
    - one representative vector per speaker, the same idea as the diarization embeddings;
    - **change the speaker embedding → different voice** for the same text;
    - some systems have only one voice (Alexa in India, a female voice; more voices coming).
- **Summary**: text → phonemes → neural network → spectral features → vocoder → speech, plus a speaker embedding for a particular voice.

**In our notes?** M4 has the SpeechT5 → HiFi-GAN pipeline and speaker embeddings (fixed 3 Dec: it conditions SpeechT5, not the vocoder). Missing:

- the lexicon / G2P step;
- the ASR-backwards framing;
- **why vocoders generalise** (robust, speaker- and language-independent, easy to train);
- "swap the speaker embedding → new voice";
- the Alexa single-voice example.

---

## 16. IITM TTS demo (L35, week 8)

**Key points**

- asr.iitm.ac.in → text-to-speech. Choose a language (Hindi) and **male or female** voice, type text, synthesize.
- The demo system is trained on **two speakers only: one male, one female**. The lab server was slow.
- "Properly synthesized and built by students like you."

**In our notes?** Not needed beyond one line (multi-speaker = choose from trained speakers).

---

## 17. TTS Colab walkthrough: SpeechT5 on VoxPopuli Dutch (L36, week 8)

**Key points, in Colab order**

1. Uses a **pretrained model** because Colab GPUs are weak. With a reasonably powerful GPU, a good Hindi TTS from scratch takes "a few hours" using IITM's open data and code.
2. Install `transformers`, `datasets`, **SpeechBrain**. **Disable wandb** (the transcript's "one D B"); notebook: `report_to`.
3. **Data: VoxPopuli Dutch (`nl`)**, "about 11 hours" (he hedged: "few hours I think").
    - VoxPopuli is an **ASR** dataset of ordinary speakers in ordinary conditions. Real TTS data is **studio-quality** (news broadcaster, radio or video jockey).
    - So the output will be "decent, not great".
    - Took **1/8 of the data** to save time.
    - Splits: train and dev ("dev = tune hyperparameters").
4. **Character cleanup**:
    - TTS starts from **characters**. The pretrained model's vocabulary saw plain a, c, e…
    - Dutch has accented and umlaut characters; an unseen character makes it "go berserk".
    - So they are **mapped to plain a–z** (they sound similar). Notebook `replacements`: à→a, ç→c, è→e, ë→e, í→i, ï→i, ö→o, ü→u.
    - Steps: extract the set of characters in the text, compare with the tokenizer's vocab, replace the odd ones.
    - "Text → phonemes is sometimes skipped; you won't see it, it's internal." SpeechT5 is **character-level**.
5. **Audio at 16 kHz.**
6. **Model**: Microsoft **SpeechT5** (`microsoft/speecht5_tts`; the transcript says "T5"), pretrained by Microsoft. Contrast: IITM's demo systems are trained from scratch on audio + text.
7. **Speakers**: count sentences per speaker and keep those who spoke enough, so per-speaker voices work. Notebook: keep speakers with **100–400** examples, plotted as a histogram. Spoken: "this will be like 569 or something".
8. **Speaker embeddings** via SpeechBrain (notebook: `speechbrain/spkrec-xvect-voxceleb`, x-vectors, L2-normalised). This is "the same idea as the diarization step".
9. Plotted a **spectrogram**: a time-frequency plot of how speech evolves. You can see **pitch harmonics** and **formants** ("see the speech course").
10. Split `test_size=0.1`.
11. **Training config**:
    - notebook: `per_device_train_batch_size=8`, `gradient_accumulation_steps=4`, `learning_rate=1e-4`, `warmup_steps=200`, `max_steps=1000`, `save_steps=500`, `eval_steps=500`;
    - live: max_steps 600 (then 400), save every 200, eval 200;
    - about 10–16 minutes; the live run hit an error and was restarted.
12. **Inference**: type text (e.g. "hello …") → speech.
    - Choose the voice by **speaker index** in the test set (notebook `dataset["test"][200]`; try 10, 11, 12, 15…). **Each index gives a different voice.**
    - English text also works, roughly, because Dutch and English are close, with a Dutch accent.
13. The HiFi-GAN vocoder (`microsoft/speecht5_hifigan`) turns the mel output into a waveform.

**In our notes?** M4 has SpeechT5, VoxPopuli Dutch, x-vectors and the reduction factor. Missing:

- the **character replacement list** and why (unseen characters vs pretrained vocab);
- "ASR data ≠ studio TTS data, so quality is decent, not great";
- the **100–400 utterances per speaker** filter;
- the exact TrainingArguments (8, grad-accum 4, 1e-4, warmup 200, max_steps 1000, 500/500);
- "speaker index → voice";
- the spectrogram showing harmonics and formants;
- the wandb disable.

---

## 18. NLTM demo and course close (L37, week 8)

**Key points**

- Demo of the NLTM (National Language Translation Mission) multilingual system:
    - TTS on a **Kannada** newspaper sentence, male voice;
    - "any voice, any gender".
- **Speech-to-speech pipeline**: say "Mera Bharat Mahan" in Hindi → **Hindi ASR** → Hindi text → **MT** Hindi → **Gujarati** text → **Gujarati TTS** → Gujarati speech. "The TTS part is what we're talking about."
- The Colab exercise: change the text or the **dataset example index** (11, 12, 15…) to hear different voices.
- Close: asr.iitm.ac.in has lots of material; the lab plans to put data and models on Hugging Face.

**In our notes?** Missing: the S2ST cascade **ASR → MT → TTS** as a named pipeline with this example. Useful for "which components" questions.

---

## Cross-lecture threads worth one box each in the notes

1. **Heights and weights** → mean templates → nearest distance. This one idea runs through LID (lecture 2), diarization (lectures 5–6) and voice biometrics (lecture 11).
2. **Handwriting ↔ speech**: characters ↔ phonemes, and the language model fixes "coing" in both (lectures 1, 8, 14).
3. **Pre-train, then fine-tune on a little labelled data**: BERT ↔ Wav2Vec2 for ASR (lecture 9), SpeechT5 for TTS (lecture 17).
4. **One vector per clip / segment / speaker**: Wav2Vec2 mean-pool for LID, ECAPA for diarization, x-vector for TTS.
5. **ASR is TTS backwards**: lexicon, embeddings, mel, vocoder (lecture 15). The speech-to-speech cascade is ASR → MT → TTS (lecture 18).
6. **Data determines performance**:
    - Whisper's English skew;
    - VoxPopuli ASR data vs studio TTS data;
    - IITM's 30 000 h Indian pre-training;
    - "more data, more epochs, don't overtrain".

## Slips to put in the errata list

| Lecture | Said | Correct |
|---|---|---|
| 3 | Classifier "input will be 256" | `input_dim=1`: the 768-d mean vector is a 1-channel length-768 sequence, hence fc1 = 256 × 768/4 |
| 4 | Whisper ≈ 540k h English | Paper: ~438k h English ASR of 680k total; 680k is the safe number |
| 4 | "CDI" from Cambridge + JHU | Kaldi (JHU); HTK is Cambridge |
| 5 | cos θ called "cosine distance"; "smaller means closer" | cos θ is the **similarity** (high = close); distance = 1 − cos θ |
| 6–7 | Clustering by cosine | Notebook `AgglomerativeClustering(n_clusters=2)` defaults to ward + Euclidean |
| 10 | "25 000 warmup steps" | Notebook `warmup_steps=1000` |
| 17 | "T5 from Microsoft" | `microsoft/speecht5_tts` (SpeechT5) |
