"""Build Q2/cheatsheet.html: the whole speech module on one printable page.
Run from Q2/build:  python build_cheatsheet.py
Every number and trap here is checked against the official keys in mock_bank.py.
"""
from page import render

toc = [("nums", "Numbers to know"), ("formulas", "Formulas"), ("shapes", "Shapes, model by model"), ("pipes", "The four pipelines"),
       ("api", "Fill-in-the-blank API"), ("train", "Training arguments"), ("pairs", "Confusable pairs"), ("traps", "Keyed traps from past papers"),
       ("method", "How to attack a question")]

body = r"""
<p class="lead">Read this the night before and in the last 30 minutes. Each block links to the module page where the idea is built from scratch. Past-paper references are given as paper + question number; every one of them is also in the <a href="mock.html">practice page</a>.</p>

<h2 id="nums">1. Numbers to know</h2>
<table><tr><th>Number</th><th>What it is</th><th>Where</th></tr>
<tr><td><b>16 000</b></td><td>sampling rate every course model was trained on (Hz). Resample to it; the processor does <em>not</em> resample.</td><td><a href="pages/M0_audio_foundations.html#sampling">M0</a></td></tr>
<tr><td><b>22 050</b></td><td><code>librosa.load</code> default sr when you pass no <code>sr</code>. <code>sr=None</code> keeps the file's rate.</td><td>M0</td></tr>
<tr><td><b>320 · 400</b></td><td>Wav2Vec2 CNN: total stride 320 samples (20 ms), receptive field 400 samples (25 ms)</td><td><a href="pages/M1_language_id.html#w2v">M1</a></td></tr>
<tr><td><b>49 / s</b></td><td>Wav2Vec2 frames for 1 s (⌊(16 000 − 400)/320⌋ + 1). Rule of thumb 50/s.</td><td>M1</td></tr>
<tr><td><b>768 · 1024 · 512</b></td><td>hidden size of wav2vec2-base · of large · CNN output channels before projection</td><td>M1</td></tr>
<tr><td><b>32</b></td><td>vocab size of <code>wav2vec2-base-960h</code> (characters + specials; [PAD] = CTC blank)</td><td><a href="pages/M3_asr.html#ctc">M3</a></td></tr>
<tr><td><b>80 × 3000</b></td><td>Whisper input: 80 mel bands × 3000 frames = 30 s at 100 frames/s, for <em>any</em> clip ≤ 30 s</td><td><a href="pages/M3_asr.html#whisper">M3</a></td></tr>
<tr><td><b>1500</b></td><td>Whisper encoder output length (3000 halved by a stride-2 conv)</td><td>M3</td></tr>
<tr><td><b>25 ms · 10 ms</b></td><td>spectrogram window (400 samples) · hop (160 samples) at 16 kHz → 100 frames/s; n_fft 400 → 201 bins</td><td><a href="pages/M0_audio_foundations.html#frames">M0</a></td></tr>
<tr><td><b>192</b></td><td>ECAPA-TDNN speaker embedding (<code>spkrec-ecapa-voxceleb</code>), week 6 diarization</td><td><a href="pages/M2_diarization.html#emb">M2</a></td></tr>
<tr><td><b>512</b></td><td>x-vector speaker embedding (<code>spkrec-xvect-voxceleb</code>), week 8 SpeechT5</td><td><a href="pages/M4_tts.html#speecht5">M4</a></td></tr>
<tr><td><b>r = 2</b></td><td>SpeechT5 reduction factor: decoder predicts 2 mel frames per step; target length made a multiple of 2</td><td>M4</td></tr>
<tr><td><b>256</b></td><td>SpeechT5 / HiFi-GAN hop (16 ms at 16 kHz): samples per mel frame. Slides' TTS example uses 160 (10 ms).</td><td>M4</td></tr>
<tr><td><b>−100</b></td><td>label value the loss ignores (padded token ids, padded spectrogram frames)</td><td><a href="pages/M3_asr.html#tf">M3</a></td></tr>
<tr><td><b>49 152</b></td><td>lecture LID head: fc1 in_features = 256 channels × 768/4</td><td><a href="pages/M1_language_id.html#head">M1</a></td></tr></table>

<h2 id="formulas">2. Formulas</h2>
<table><tr><th>Quantity</th><th>Formula</th><th>Past-paper instance</th></tr>
<tr><td>samples</td><td>sr × seconds</td><td>16 k × 8 s = 128 000 (2026T2 Q6); 13 440 000 / 48 k = 280 s (2026T1 Q6); 320 000 / 16 k = 20 s (2025T1 Q193)</td></tr>
<tr><td>resample</td><td>N scales with sr, duration fixed</td><td>44.1 → 22.05 kHz: samples halved (2025T3 Q205)</td></tr>
<tr><td>Conv1d / pool length</td><td>L' = ⌊(L + 2p − k)/s⌋ + 1</td><td>k5 p2 s1 on 100 → 100, pool 2 → 50 (2025T1 Q195)</td></tr>
<tr><td>shorter conv output</td><td>↑k, ↑s, ↓p, ↑pool. Channels never change length.</td><td>2025T1 Q196, 2025T3 Q208</td></tr>
<tr><td>Wav2Vec2 frames</td><td>T = ⌊(N − 400)/320⌋ + 1; if the paper says "factor 320", use N / 320</td><td>1 s → 49 (2025T3 Q202); 3.5 s → 175 (2025T3 Q213); 16 000/49 → 327 (2025T2 Q346)</td></tr>
<tr><td>lecture head fc1</td><td>out_channels₂ × L / 4 (two pools of 2)</td><td>256 × 192 = 49 152 (2026T2 Q15)</td></tr>
<tr><td>WER</td><td>(S + D + I) / N<sub>ref</sub> after alignment. Per gap between matched words: errors = max(ref words, hyp words).</td><td>0.33 (2025T3 Q212, 2026T1 Q7) · 0.57 (2025T2 Q343) · 0.40 (2026T2 Q8) · jiwer on lists = corpus 0.50 (2025T1 Q183)</td></tr>
<tr><td>embedding count</td><td>speakers × segments × dim</td><td>100 × 512 = 51 200 (2025T1 Q194); 150 × 20 × 512 = 1 536 000 (2025T2 Q344); 400 × 25 × 768 = 7 680 000 (2026T2 Q21); 64 × 1024 = 65 536 (2026T2 Q7)</td></tr>
<tr><td>memory in MB</td><td>count × 4 bytes / 1024²</td><td>200 × 15 × 512 × 4 / 1 048 576 = 5.86 → 6 (2025T3 Q214)</td></tr>
<tr><td>effective batch</td><td>per_device_batch × gradient_accumulation_steps (× GPUs)</td><td>8 × 8 = 64 (2025T3 Q211); 8 × 2 = 16 (2025T1 Q199)</td></tr>
<tr><td>char vocab</td><td>unique characters incl. space; then + [UNK] + [PAD]</td><td>"this is first sentence" + "this is second sentence" → 12 (2026T1 Q15)</td></tr>
<tr><td>TTS samples</td><td>frames × hop</td><td>200 × 160 = 32 000 (slides)</td></tr></table>

<h2 id="shapes">3. Shapes, model by model</h2>
<table><tr><th>Object</th><th>In</th><th>Out</th></tr>
<tr><td><code>Wav2Vec2Processor</code> / FeatureExtractor</td><td>array (N,), 16 kHz</td><td><code>input_values</code> (1, N): normalised, padded, same length</td></tr>
<tr><td><code>Wav2Vec2Model</code></td><td>(B, N)</td><td><code>last_hidden_state</code> (B, T, 768)</td></tr>
<tr><td><code>.mean(dim=1)</code></td><td>(B, T, 768)</td><td>(B, 768), same for every clip length</td></tr>
<tr><td><code>Wav2Vec2ForCTC</code></td><td>(B, N), must be batched</td><td><code>logits</code> (B, T, V): raw scores incl. blank</td></tr>
<tr><td><code>WhisperFeatureExtractor</code></td><td>array, 16 kHz</td><td><code>input_features</code> (1, 80, 3000)</td></tr>
<tr><td><code>WhisperForConditionalGeneration</code></td><td>features + decoder tokens</td><td>logits (B, L<sub>text</sub>, ~51 k)</td></tr>
<tr><td>ECAPA <code>encode_batch</code></td><td>(B, N) mono 16 kHz, any length</td><td>(B, 1, 192). A stereo (2, N) gives two embeddings.</td></tr>
<tr><td><code>SpeechT5ForTextToSpeech</code></td><td><code>input_ids</code> + speaker embedding (1, 512)</td><td>mel (frames, 80)</td></tr>
<tr><td><code>SpeechT5HifiGan</code> (vocoder)</td><td>mel (frames, 80)</td><td>waveform (frames × 256,)</td></tr></table>

<h2 id="pipes">4. The four pipelines, one line each</h2>
<div class="flow" style="justify-content:flex-start"><b>W5 LID</b>&nbsp;<span>wave</span><i>→</i><span>processor (normalise)</span><i>→</i><span>frozen Wav2Vec2 (T, 768)</span><i>→</i><span>mean → 768</span><i>→</i><span>small classifier</span><i>→</i><span>language</span></div><br>
<div class="flow" style="justify-content:flex-start"><b>W6 diarization</b>&nbsp;<span>16 kHz mono</span><i>→</i><span>VAD / Whisper segments</span><i>→</i><span>ECAPA per segment</span><i>→</i><span>distance + AHC (K given)</span><i>→</i><span>label, merge, align text</span></div><br>
<div class="flow" style="justify-content:flex-start"><b>W7 ASR</b>&nbsp;<span>vocab.json</span><i>→</i><span>tokenizer + feature extractor = processor</span><i>→</i><span>prepare_dataset</span><i>→</i><span>collator (pad, −100)</span><i>→</i><span>CTC model / Whisper</span><i>→</i><span>WER</span></div><br>
<div class="flow" style="justify-content:flex-start"><b>W8 TTS</b>&nbsp;<span>text → char ids</span><i>+</i><span>x-vector 512</span><i>→</i><span>SpeechT5 (acoustic model)</span><i>→</i><span>mel</span><i>→</i><span>HiFi-GAN (vocoder)</span><i>→</i><span>waveform</span></div>
<p>Essential diarization parts (asked four times): <b>VAD/segmentation, embedding extraction, distance, clustering, alignment/merging</b>. Never: TTS, LID, POS, NER. ASR is needed only for "speaker-attributed <em>transcription</em>" (2026T2 Q3).</p>

<h2 id="api">5. Fill-in-the-blank API</h2>
<pre><code>dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))       # resample lazily (2026T1 Q11)
ds = load_dataset("facebook/voxpopuli", "en", split="train", streaming=True)  # 500 GB? stream (2025T3 Q206)
inputs = processor(array, sampling_rate=16000, return_tensors="pt")     # arrays, never file paths (2025T1 Q182)
with torch.no_grad():                                                    # no gradients (2026T1 Q3)
    h = model(**inputs).last_hidden_state.mean(dim=1)                   # mean, not max (2026T2 Q9)
model = AutoModelForCTC.from_pretrained("facebook/wav2vec2-base", ctc_loss_reduction="mean",
        pad_token_id=tokenizer.pad_token_id, vocab_size=len(tokenizer)) # (2026T2 Q11)
model.freeze_feature_encoder()                                           # avoid catastrophic forgetting (2026T2 Q17)
tokenizer = WhisperTokenizer.from_pretrained(model_id, language="Assamese", task="transcribe")  # (2026T1 Q12)
batch["input_features"] = feature_extractor(audio["array"], sampling_rate=16000).input_features[0]  # (2026T1 Q13)
WhisperModel("large-v2", compute_type="int8").transcribe(f, beam_size=3)  # faster-whisper; int8 = quantised weights
ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
labels = AgglomerativeClustering(n_clusters=2).fit_predict(E)           # default ward + euclidean
speech = model.generate_speech(input_ids, speaker_embeddings, vocoder=vocoder)  # embedding → SpeechT5, not vocoder</code></pre>
<p><b>Processor = feature extractor + tokenizer</b>, for both Wav2Vec2 and Whisper. No weights, no resampling, no loss.</p>

<h2 id="train">6. Training arguments (2025T1 Q199, 2025T2 Q348–349, 2025T3 Q211)</h2>
<table><tr><th>Argument</th><th>Means</th><th>Does <em>not</em> mean</th></tr>
<tr><td><code>group_by_length=True</code></td><td>batches of similar length → less padding</td><td>identical lengths; sorting the whole set</td></tr>
<tr><td><code>gradient_accumulation_steps=k</code></td><td>k small batches per update: effective batch × k, memory of one</td><td>more memory</td></tr>
<tr><td><code>gradient_checkpointing=True</code></td><td>recompute activations in backward: less memory, slower</td><td>saving checkpoints to disk</td></tr>
<tr><td><code>fp16=True</code></td><td>mixed precision: less memory, faster on Tensor-Core GPUs</td><td>works on CPU</td></tr>
<tr><td><code>warmup_steps=1000, learning_rate=1e-4</code></td><td>LR rises linearly 0 → 1e-4 over 1000 steps, then decays (linear by default)</td><td>constant LR</td></tr>
<tr><td><code>eval_steps=500</code> / <code>save_steps=1000</code></td><td>evaluate every 500 steps / checkpoint every 1000</td><td></td></tr>
<tr><td><code>save_total_limit=2</code> + <code>load_best_model_at_end</code></td><td>at most 2 checkpoints kept (+ best reloaded at the end)</td><td></td></tr>
<tr><td><code>save_strategy="epoch"</code></td><td>a checkpoint in output_dir at each epoch end</td><td></td></tr>
<tr><td>total steps</td><td>⌈N / batch⌉ × epochs (÷ accumulation)</td><td>"exactly N/8 × 7" (ceil breaks it)</td></tr></table>

<h2 id="pairs">7. Confusable pairs</h2>
<table><tr><th>This</th><th>vs that</th></tr>
<tr><td>Feature <b>extractor</b> (preprocessing, no weights)</td><td>Feature <b>encoder</b> (Wav2Vec2's CNN, has weights, what <code>freeze_feature_encoder</code> freezes)</td></tr>
<tr><td><code>torch.no_grad()</code>: stops autograd</td><td><code>model.eval()</code>: dropout off, batch-norm frozen; gradients still possible</td></tr>
<tr><td>Wav2Vec2 / HuBERT / XLS-R: encoder-only, masked self-supervised, + CTC</td><td>Whisper: encoder–decoder, supervised seq2seq, generates text itself</td></tr>
<tr><td>CTC blank: alignment device ("no new token")</td><td>−100: loss mask for padding</td></tr>
<tr><td>ECAPA 192-d, diarization (W6)</td><td>x-vector 512-d, SpeechT5 voice (W8)</td></tr>
<tr><td>Acoustic model: text → mel, gets the speaker embedding</td><td>Vocoder: mel → waveform, language- and speaker-agnostic</td></tr>
<tr><td>Tacotron2: autoregressive + attention + stop token</td><td>FastSpeech: parallel, duration predictor + length regulator</td></tr>
<tr><td>Diarization: anonymous SPEAKER k, clustering</td><td>Speaker identification: named, enrolled voices</td></tr>
<tr><td>Corpus WER (jiwer on lists)</td><td>Mean per-row WER (NPPE-2's Kaggle metric)</td></tr>
<tr><td>Character tokenizer: small vocab, any script, <b>longer</b> sequences</td><td>BPE: bigger vocab, shorter sequences</td></tr></table>

<h2 id="traps">8. Keyed traps from past papers</h2>
<table><tr><th>Question says…</th><th>Keyed answer</th><th>Paper</th></tr>
<tr><td>processor on <code>randn(12000)</code> with sampling_rate=16000</td><td>(1, 12000); 16000 is the rate, not the length</td><td>2025T1 Q181</td></tr>
<tr><td>why <code>Wav2Vec2CTCTokenizer</code> and not the processor</td><td>"processor only works with speech data, not text labels"</td><td>2025T1 Q185</td></tr>
<tr><td>but: what does the processor do (MSQ)?</td><td>"handles both feature extraction and tokenization"</td><td>2025T3 Q209</td></tr>
<tr><td>Wav2Vec2 like BERT or GPT?</td><td>BERT-like masked, bidirectional; processor (not model) makes input_values</td><td>2025T1 Q188</td></tr>
<tr><td>one speaker split into SPEAKER 1/3/5, transcript perfect</td><td>voice changed pitch/tone → very different x-vectors</td><td>2025T2 Q339</td></tr>
<tr><td>labels change mid-sentence (MSQ)</td><td>segments too short; Whisper timestamps not aligned with diarization</td><td>2025T1 Q189</td></tr>
<tr><td>decoder input during seq2seq training</td><td>"tokens predicted up to the previous time step" (only decoder-side option)</td><td>2026T2 Q12</td></tr>
<tr><td>Whisper objective</td><td>sequence-to-sequence</td><td>2025T1 Q184</td></tr>
<tr><td>CTC logits</td><td>raw unnormalised scores per vocab token (incl. blank) per time step</td><td>2025T1 Q186, 2025T3 Q203</td></tr>
<tr><td>CTC blank's job</td><td>aligning variable-length sequences (not silence, not end-of-sentence)</td><td>2026T2 Q13</td></tr>
<tr><td>model(torch.randn(16000))</td><td>needs a batch axis: (batch, seq_len)</td><td>2025T2 Q340</td></tr>
<tr><td>collators (MSQ)</td><td>dynamic pad to batch max; padded labels → −100; TTS target length multiple of r. Collators never resample or compute log-mels.</td><td>2025T2 Q341, 2026T2 Q5</td></tr>
<tr><td>SpeechT5 on a new language (MSQ)</td><td>English x-vector model is fine; phonemes if alphabet missing; embedding required; HiFi-GAN language-agnostic; predicts mel, not waveform</td><td>2025T2 Q342</td></tr>
<tr><td>SpeechT5 (MSQ)</td><td>encoder–decoder, needs speaker embedding, decoder compressed by 2; HiFi-GAN separate; not text-only pre-training; not English-only</td><td>2025T1 Q192, 2025T3 Q210</td></tr>
<tr><td>mean pooling over the sequence</td><td>variable-length → one fixed-length vector</td><td>2026T1 Q2, 2026T2 Q9</td></tr>
<tr><td>linkages</td><td>ward, single (also complete, average). "Hierarchical" is not a linkage.</td><td>2026T2 Q20</td></tr>
<tr><td>stereo into ECAPA</td><td>dim 0 read as batch → two embeddings, no error</td><td>2026T2 Q16</td></tr>
<tr><td>LID hurt by</td><td>noise, very short clips, code-switching (not "large balanced data")</td><td>2026T2 Q2</td></tr></table>

<h2 id="method">9. How to attack a question</h2>
<ol><li><b>Place it on the map</b>: which task (LID / diarization / ASR / TTS), which stage (data → processor → model → head/vocoder → metric)?</li>
<li><b>Shapes</b>: write the input shape, then apply each layer; most numericals fall out.</li>
<li><b>Fill-in-the-blank</b>: read what the blank is assigned to and what is done with it two lines later (a variable called <code>tokenizer</code> that is applied to text is a tokenizer).</li>
<li><b>MSQ</b>: judge every option alone, true or false. Full marks only for the exact set.</li>
<li><b>Numerical</b>: use the numbers the question gives, even if the "real" model differs (175 vs 174, 327 vs 320). Check the unit (values vs bytes, MB = 1024²).</li>
<li><b>"Most likely cause"</b>: match the direction of the symptom (one person → many labels means embeddings too spread out).</li></ol>
"""

open("../cheatsheet.html", "w").write(render("Quiz 2 cheatsheet · speech, weeks 5–8", "DLP (DA5013) · everything on one page · links to the module pages", body, toc,
     home="index.html", footer="DLP · Quiz 2 cheatsheet · checked against the official keys of 2025T1–2026T2 · updated 3 Dec 2026"))
print("ok")
