from page import render

toc = [("terms","Terms, defined first"),("problem","The TTS problem: decompressing"),("history","Four generations of TTS"),("modules","Modules of a TTS system"),
       ("wavenet","WaveNet"),("taco","Tacotron2"),("fast","FastSpeech and FastSpeech 2"),("voc","Vocoders"),("speecht5","SpeechT5 and the fine-tuning recipe"),
       ("eval","Evaluating TTS"),("pairs","Confusable pairs"),("num","Numericals (worked)"),("edge","Edge cases"),("quiz","Past-paper questions")]

body = r"""
<p class="lead">TTS is ASR run backwards, and harder: 20 phonemes must become 32 000 audio samples, so the model has to <em>invent</em> timing, pitch and voice that the text never specified. Week 8 walks through 50 years of answers to that problem and then fine-tunes SpeechT5. The quiz mixes slide concepts (vocoder, FastSpeech, Tacotron2) with code details (speaker embeddings, reduction factor, collator).</p>

<h2 id="terms">1. Terms, defined first</h2>
<dl class="terms">
<dt>TTS</dt><dd>Text-to-speech synthesis: text in, waveform out. Goals: intelligible and natural.</dd>
<dt>phoneme / phone</dt><dd>The smallest sound unit of a language (English has ~40). "cat" = /k/ /æ/ /t/.</dd>
<dt>grapheme</dt><dd>A written character. G2P = grapheme-to-phoneme conversion ("AGRICULTURE → AE G R IH K AH L CH ER").</dd>
<dt>lexicon / LTS</dt><dd>Pronunciation dictionary / letter-to-sound rules: the classic G2P module.</dd>
<dt>frame</dt><dd>One step of the acoustic representation. The slides use 10 ms (160 samples at 16 kHz). SpeechT5 and its HiFi-GAN use a 16 ms hop (256 samples at 16 kHz). Same idea, different hop: always use the hop the question gives.</dd>
<dt>acoustic model (TTS sense)</dt><dd>The network that maps text/phonemes to acoustic features (usually a mel spectrogram).</dd>
<dt>mel spectrogram</dt><dd>80 log-mel energies per frame. The intermediate representation of almost all neural TTS. See Module 0.</dd>
<dt>vocoder</dt><dd>The component that turns acoustic features (mel spectrogram) into a waveform. Classic: Griffin-Lim, WORLD. Neural: WaveNet, WaveGlow, HiFi-GAN, MelGAN.</dd>
<dt>duration</dt><dd>How many frames a phoneme lasts.</dd>
<dt>prosody</dt><dd>Rhythm, stress, intonation: duration + pitch (f0) + energy.</dd>
<dt>autoregressive</dt><dd>Generate one step conditioned on previous outputs (Tacotron2 frames, WaveNet samples).</dd>
<dt>non-autoregressive / parallel</dt><dd>Generate all steps at once (FastSpeech).</dd>
<dt>attention alignment</dt><dd>In Tacotron2, the soft mapping between decoder steps and encoder (text) positions.</dd>
<dt>stop token</dt><dd>A sigmoid output that tells an autoregressive decoder when to stop producing frames.</dd>
<dt>speaker embedding (x-vector)</dt><dd>512-d vector describing a voice; conditions SpeechT5 on <em>who</em> speaks.</dd>
<dt>reduction factor r</dt><dd>Decoder predicts r frames per step (SpeechT5: r = 2).</dd>
<dt>HMM / GMM</dt><dd>Hidden Markov Model / Gaussian Mixture Model: the statistical workhorses of pre-neural speech.</dd>
<dt>MOS</dt><dd>Mean Opinion Score: listeners rate naturalness 1–5. Subjective.</dd>
<dt>MCD</dt><dd>Mel-cepstral distortion: objective distance between synthesised and reference features.</dd>
</dl>

<h2 id="problem">2. The TTS problem: decompressing</h2>
<p>The slides' example: 20 phones → 200 frames (10 ms each) → at 16 kHz, 200 × 160 = <b>32 000 samples</b>. The text contains none of the information about how long each sound lasts, how the pitch moves, or what the voice sounds like. A TTS system must supply all of it. That is why every architecture has (a) something that decides <em>durations</em>, (b) something that produces <em>acoustic features</em>, and (c) something that produces the <em>waveform</em>.</p>
<div class="box analogy"><b class="tag">Analogy</b>Text is a script. The <b>acoustic model</b> is a voice actor who decides timing, pitch and voice colour, and writes it all down as a detailed recording plan (the mel spectrogram). The <b>speaker embedding</b> is the casting note handed to that actor: "sound like this person". The <b>vocoder</b> is the loudspeaker that turns any plan into air pressure; it never sees the casting note. So the voice identity is decided <em>before</em> the vocoder, inside the acoustic model (SpeechT5). That is why <code>speecht5_hifigan</code> works for any speaker and any language (2025T2 Q342).</div>

<h2 id="history">3. Four generations of TTS (slides)</h2>
<table><tr><th>Generation</th><th>How it works</th><th>Pros</th><th>Cons</th></tr>
<tr><td><b>1. Unit selection (USS)</b></td><td>Store a huge database of real speech cut into units (phones, diphones, aksharas, syllables, words). At synthesis, pick units minimising <em>target cost</em> (fits the context) + <em>concatenation cost</em> (joins smoothly) and glue them. Fallback: words → syllables → diphones → phones.</td><td>Very natural (it <em>is</em> real speech)</td><td>Needs a very large database; audible discontinuities at joins</td></tr>
<tr><td><b>2. HMM-based (HTS)</b></td><td>Statistical parametric: model each phone with a 3-state HMM whose states hold GMMs over acoustic features (MFCC for the filter, log f0 for the source). Context-dependent <em>pentaphone</em> models (50 phones → 50⁵ combos) shared via decision-tree clustering. Duration model + acoustic model → vocoder.</td><td>Little data, tiny footprint (MBs), fast, flexible (tweak parameters for style/emotion)</td><td>Muffled quality from state tying and vocoding</td></tr>
<tr><td><b>3. Conventional neural</b></td><td>Replace GMM/decision trees with DNN / LSTM / BLSTM mapping linguistic features → acoustic features, still with separate duration model and vocoder.</td><td>Better than HTS</td><td>Needs more data; still a pipeline of hand-built modules</td></tr>
<tr><td><b>4. End-to-end</b></td><td>Characters/phonemes → mel directly (Tacotron2, FastSpeech), plus a neural vocoder; or straight to waveform (FastSpeech2s, VITS, JETS).</td><td>Highest quality, easy to train, rich conditioning (speaker, language, style tokens)</td><td>Huge data and compute</td></tr></table>
<div class="box trick"><b class="tag">Memory trick</b><b>U-H-N-E</b>: "<b>U</b>nits, <b>H</b>MMs, <b>N</b>ets, <b>E</b>nd-to-end" — each generation keeps the previous one's <em>idea</em> (durations + acoustics + vocoder) and replaces the <em>implementation</em>.</div>

<h2 id="modules">4. Modules of a classic TTS system</h2>
<div class="diagram"><div class="flow"><span>text normalisation ("Dr." → "doctor")</span><i>→</i><span>G2P / lexicon</span><i>→</i><span>duration model</span><i>→</i><span>acoustic model</span><i>→</i><span>vocoder</span><i>→</i><span>waveform</span></div></div>
<p>End-to-end systems fold the middle three into one network but the vocoder usually stays separate (2026T2 Q19, 2026T1 Q16, 2025T3 Q201: "which component converts mel-spectrograms to waveforms?" → the vocoder).</p>

<h2 id="wavenet">5. WaveNet (2016)</h2>
<p>Models the raw waveform directly, one sample at a time: p(x) = Π p(x<sub>t</sub> | x<sub>1</sub>…x<sub>t−1</sub>). <b>Causal</b> convolutions (no peeking ahead) with exponentially growing <b>dilation</b> (1, 2, 4, …, 512) give a receptive field of thousands of samples with few layers. Training is parallel (all targets known); synthesis is sequential and slow. Unconditioned it "babbles"; conditioned on linguistic features h it becomes TTS; conditioned on a speaker id it becomes multi-speaker. Today WaveNet mostly survives as a <em>vocoder</em> (mel → waveform).</p>

<h2 id="taco">6. Tacotron2 (2018)</h2>
<p>Encoder–attention–decoder from characters to mel, then a vocoder (originally WaveNet).</p>
<ul><li><b>Encoder</b>: character embeddings → 3 conv layers (local context) → BLSTM (sequence context).</li>
<li><b>Attention</b>: at every decoder step computes a context vector over encoder outputs (which characters matter now).</li>
<li><b>Decoder</b>: autoregressive RNN. Previous mel frame → pre-net (2 FC layers) → concatenate with context → 2 LSTM layers → linear to 80 mel bins. A <b>post-net</b> (convs) refines the whole spectrogram.</li>
<li><b>Stop token</b>: LSTM output + context → linear → sigmoid = probability generation is finished; stop when it passes a threshold.</li></ul>
<p>Problems (motivating FastSpeech): <b>not robust</b> (word skipping/repetition when attention alignment wanders), <b>slow inference</b> (frame by frame), <b>no control</b> over speed/prosody.</p>

<h2 id="fast">7. FastSpeech (2019) and FastSpeech 2 (2021)</h2>
<p><b>FastSpeech</b> fixes all three by removing autoregression and attention alignment:</p>
<ul><li>Backbone: <b>Feed-Forward Transformer (FFT)</b> blocks (self-attention + 1-D convs instead of dense layers, since neighbouring phonemes/frames are related). N blocks on the phoneme side, N on the mel side.</li>
<li><b>Duration predictor</b>: 2 conv layers + layer norm + linear → frames per phoneme. Used at synthesis only.</li>
<li><b>Length regulator</b>: H<sub>mel</sub> = LR(H<sub>pho</sub>, D, α): repeat each phoneme's hidden state d<sub>i</sub> times; α scales durations for speed control (α = 0.5 → faster). Slides: D = [2, 2, 3, 1], α = 0.5 → [1, 1, 1.5, 0.5] ≈ [1, 1, 2, 1].</li>
<li>Training durations come from a <b>teacher</b> (Tacotron2/Transformer TTS) attention alignments: <b>knowledge distillation</b>, including training on the teacher's generated mels.</li></ul>
<p><b>FastSpeech 2</b> drops the teacher: durations from an external forced aligner, trained on <em>ground-truth</em> mels, and adds <b>pitch and energy predictors</b> (variance adaptor) for more natural variation. FastSpeech 2s / VITS / JETS go text → waveform directly, skipping the mel.</p>
<p>Past paper 2025T3 Q204: FastSpeech's innovation = replacing autoregressive attention with a parallel <b>duration predictor + length regulator</b>. Not "a better vocoder", not "raw audio prediction", not "a bigger encoder".</p>

<h2 id="voc">8. Vocoders</h2>
<p>Neural vocoders: WaveNet (autoregressive), WaveGlow (flow), GAN-based: Parallel WaveGAN, MelGAN, Multi-band MelGAN, <b>HiFi-GAN</b>, StyleMelGAN. HiFi-GAN is the one in the course code (<code>microsoft/speecht5_hifigan</code>): a generator upsamples the mel (hop 256 → 256 samples per frame) with transposed convs; discriminators judge realism at several periods and scales. Fast, high quality, non-autoregressive.</p>

<h2 id="speecht5">9. SpeechT5 and the fine-tuning recipe (lecture notebook)</h2>
<p><b>SpeechT5</b> (Microsoft): one encoder–decoder Transformer pre-trained on <em>both</em> speech and text (not text-only like BERT; 2025T3 Q210), with modality-specific pre/post-nets so the same core does TTS, ASR, voice conversion. For TTS: text ids + <b>512-d x-vector speaker embedding</b> → log-mel (80 bins), <b>reduction factor 2</b> (decoder predicts 2 frames per step), then HiFi-GAN (separate model) → waveform.</p>
<div class="box trap"><b class="tag">Errata from the 2 Dec live session</b>Two slips to not carry into the quiz. (1) The speaker embedding goes into <code>SpeechT5ForTextToSpeech</code> (the acoustic model), <b>not</b> into the vocoder: <code>generate_speech(input_ids, speaker_embeddings, vocoder=vocoder)</code> hands the embedding to SpeechT5, which then passes only the mel to HiFi-GAN. (2) The lecture recipe has no phoneme step: <code>SpeechT5Tokenizer</code> is <b>character-level</b> (SentencePiece over characters). Phonemes come up only as an <em>option</em> for languages whose alphabet the tokenizer lacks (2025T1 Q198, 2025T2 Q342).</div>
<table><tr><th>Step</th><th>Code</th><th>Why</th></tr>
<tr><td>Data</td><td><code>load_dataset("facebook/voxpopuli", "nl")</code>; <code>cast_column("audio", Audio(sampling_rate=16000))</code></td><td>ASR corpus reused for TTS; model needs 16 kHz.</td></tr>
<tr><td>Vocab check</td><td>dataset chars − tokenizer vocab → replacement map (à→a …)</td><td>Unknown chars become <code>&lt;unk&gt;</code> and cannot be spoken.</td></tr>
<tr><td>Speaker balance</td><td>count examples per <code>speaker_id</code>; keep 100–400</td><td>Avoid a few dominant voices; enough per voice for a stable embedding.</td></tr>
<tr><td>Speaker embeddings</td><td><code>EncoderClassifier.from_hparams("speechbrain/spkrec-xvect-voxceleb")</code>; <code>encode_batch</code> → <code>normalize(dim=2)</code> → (512,)</td><td>Trained on English VoxCeleb; works "reasonably" for Dutch; quality of embedding strongly affects output.</td></tr>
<tr><td>prepare_dataset</td><td><code>processor(text=..., audio_target=array, sampling_rate=16000)</code> → <code>input_ids</code>, <code>labels</code> (frames, 80); add <code>speaker_embeddings</code></td><td>Targets are spectrograms, not token ids (2025T1 Q197: "a combination of text and speaker embeddings").</td></tr>
<tr><td>Filter</td><td><code>len(input_ids) &lt; 200</code></td><td>Memory; very long inputs destabilise training.</td></tr>
<tr><td>Collator</td><td>pad ids and spectrograms; <code>labels.masked_fill(mask.ne(1), -100)</code>; round target length <em>down</em> to a multiple of <code>reduction_factor</code>; stack speaker embeddings</td><td>−100 ignores padded frames; r = 2 means the decoder sees every 2nd frame, so odd lengths are cut (2025T2 Q341, 2026T2 Q5). The code rounds <em>down</em>; the quiz options say "padded/adjusted to a multiple of r". Both are marked true.</td></tr>
<tr><td>Model</td><td><code>SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts")</code>; <code>config.use_cache=False</code>; <code>generate = partial(generate, use_cache=True)</code></td><td>Cache conflicts with gradient checkpointing in training; wanted at inference.</td></tr>
<tr><td>Train</td><td><code>Seq2SeqTrainingArguments(batch 8 × accumulation 4, lr 1e-4, warmup 200, max_steps 1000, gradient_checkpointing, fp16, label_names=["labels"], greater_is_better=False)</code>; <code>Seq2SeqTrainer</code></td><td>Loss only (no WER-like metric); hours on a T4.</td></tr>
<tr><td>Inference</td><td><code>model.generate_speech(input_ids, speaker_embeddings, vocoder=vocoder)</code></td><td>Without <code>vocoder=</code> you get the mel (frames, 80).</td></tr></table>
<p>Low-resource language tips (2025T1 Q198): phoneme-based input instead of raw characters helps; speaker embeddings covering multiple dialects help. Upper-casing text or enlarging hidden size does not.</p>

<h2 id="eval">10. Evaluating TTS</h2>
<p><b>Objective</b>: mel-cepstral distortion (MCD) between synthesised and reference. <b>Subjective</b>: Mean Opinion Score (MOS, 1–5 naturalness), Degradation MOS (DMOS), pairwise comparison (PC) tests. Subjective tests remain the gold standard because naturalness is perceptual. Research directions from the slides: multilingual/code-mixed TTS, expressive prosody and emotion, voice conversion, conversational speech. Resources: Festival/Festvox, HTK/HTS, Merlin, ESPnet, IIT Madras Indic TTS.</p>

<h2 id="pairs">11. Confusable pairs</h2>
<div class="pair"><div><h4>Acoustic model</h4>Text → mel spectrogram (Tacotron2, FastSpeech, SpeechT5).</div><div><h4>Vocoder</h4>Mel spectrogram → waveform (WaveNet, HiFi-GAN). Separate network.</div></div>
<div class="pair"><div><h4>Tacotron2</h4>Autoregressive, attention alignment, stop token. Natural but slow and fragile.</div><div><h4>FastSpeech</h4>Parallel, explicit durations via length regulator. Fast, robust, controllable.</div></div>
<div class="pair"><div><h4>FastSpeech (1)</h4>Durations distilled from a teacher model; trains on teacher mels.</div><div><h4>FastSpeech 2</h4>External aligner, ground-truth mels, plus pitch and energy predictors.</div></div>
<div class="pair"><div><h4>x-vector for SpeechT5</h4><code>spkrec-xvect-voxceleb</code>, 512-d, L2-normalised.</div><div><h4>ECAPA for diarization</h4><code>spkrec-ecapa-voxceleb</code>, 192-d.</div></div>
<div class="pair"><div><h4>SpeechT5 pre-training</h4>Joint speech + text, encoder–decoder.</div><div><h4>BERT pre-training</h4>Text only, encoder only.</div></div>
<div class="pair"><div><h4>ASR collator labels</h4>Token ids padded with −100.</div><div><h4>TTS collator labels</h4>Spectrogram frames padded with −100 <em>and</em> length rounded to a multiple of r.</div></div>

<h2 id="num">12. Numericals (worked)</h2>
<table><tr><th>Question</th><th>Working</th><th>Answer</th></tr>
<tr><td>Samples for 200 frames at 10 ms hop, 16 kHz (slides)</td><td>200 × 160</td><td><b>32 000</b></td></tr>
<tr><td>Pentaphone contexts for 50 phones</td><td>50⁵</td><td>312 500 000 (hence decision-tree clustering)</td></tr>
<tr><td>Length regulator: D = [2,2,3,1], α = 0.5</td><td>×0.5 → [1,1,1.5,0.5] → round, min 1</td><td>[1,1,2,1] → 5 frames</td></tr>
<tr><td>Target length 331 frames, r = 2</td><td>331 − 331 mod 2</td><td>330 (rounded down)</td></tr>
<tr><td>Effective batch: 8 per device × 4 accumulation</td><td>8 × 4</td><td>32</td></tr>
<tr><td>HiFi-GAN output for 300 mel frames (hop 256)</td><td>300 × 256</td><td>76 800 samples ≈ 4.8 s</td></tr>
<tr><td>WaveNet receptive field, 10 layers, dilations 1…512, k = 2</td><td>1 + Σ d</td><td>1024 samples = 64 ms</td></tr>
<tr><td>150 speakers × 20 segments × 512-d x-vectors (2025T2 Q344)</td><td>3 000 × 512</td><td><b>1 536 000</b> values. 2025T3 Q214 has 200 × 15 (also 3 000 segments) and asks for MB: × 4 B / 1024² = 5.86 → <b>6</b>. Read whether the question wants values or bytes.</td></tr></table>

<h2 id="edge">13. Edge cases</h2>
<ul><li>A poor speaker embedding (wrong language, noisy clip, not normalised) is the most common cause of bad SpeechT5 output; try another embedding before retraining.</li>
<li>Characters outside the tokenizer vocab silently become <code>&lt;unk&gt;</code>; always run the vocab diff.</li>
<li>Autoregressive decoders can fail to stop (stop token never fires) → very long output; cap <code>maxlenratio</code>.</li>
<li>Reduction factor 1 doubles decoder steps but can improve quality (lecture suggests trying it).</li>
<li>Spectrogram plots look upside-down in matplotlib unless <code>origin="lower"</code>.</li></ul>

<h2 id="quiz">14. Past-paper questions on this module</h2>
<div class="q"><span class="src">2025T3 Q201 / 2026T1 Q16 / 2026T2 Q19</span><p>Role of HiFi-GAN/WaveNet (the vocoder) in a TTS pipeline?</p><details><summary>Answer</summary>Convert the intermediate mel-spectrogram into a raw waveform.</details></div>
<div class="q"><span class="src">2025T3 Q204 · 3 marks</span><p>FastSpeech's primary innovation over Tacotron2?</p><details><summary>Answer</summary>Replaces autoregressive attention with a parallel duration predictor and length regulator.</details></div>
<div class="q"><span class="src">2025T3 Q210 · 4 marks (MSQ)</span><p>True about SpeechT5 for TTS?</p><details><summary>Answer</summary>Encoder–decoder Transformer; needs a speaker embedding for a specific voice. False: HiFi-GAN is integrated/mandatory; pre-trained only on text.</details></div>
<div class="q"><span class="src">2025T1 Q192 · 3 marks (MSQ)</span><p>Statements about SpeechT5?</p><details><summary>Answer</summary>True: requires text and speaker embeddings; decoder input compressed by a factor of 2 (reduction factor). False: transcribes like Whisper (that is the ASR variant, not TTS); English only (it can be fine-tuned to other languages).</details></div>
<div class="q"><span class="src">2025T1 Q197 · 2 marks</span><p>Primary input format for fine-tuning SpeechT5?</p><details><summary>Answer</summary>A combination of text and speaker embeddings (targets are log-mel spectrograms).</details></div>
<div class="q"><span class="src">2025T1 Q198 · 2 marks (MSQ)</span><p>Extra preprocessing for low-resource languages?</p><details><summary>Answer</summary>Phoneme-based tokenisation; speaker embeddings covering multiple dialects. Not upper-casing, not enlarging hidden size.</details></div>
<div class="q"><span class="src">2026T1 Q5 · 4 marks</span><p>Role of <code>speaker_embeddings</code> in SpeechT5?</p><details><summary>Answer</summary>Define the vocal characteristics (voice identity) of the output.</details></div>
<div class="q"><span class="src">2025T2 Q341 · 5 marks (MSQ)</span><p>Roles and differences of <code>DataCollatorCTCWithPadding</code> (ASR) and <code>TTSDataCollatorWithPadding</code>?</p><details><summary>Answer</summary>True: the CTC collator replaces padded label ids with <b>−100</b>; the TTS collator adjusts target spectrogram length to a <b>multiple of the reduction factor</b>; both <b>dynamically pad</b> inputs to the longest in the batch. False: "TTS does not need −100" (it masks padded spectrogram frames with −100 too); "the CTC collator generates speaker embeddings" (those are made in <code>prepare_dataset</code>, and ASR has none).</details></div>
<div class="q"><span class="src">2025T2 Q342 · 5 marks (MSQ)</span><p>Fine-tuning SpeechT5 TTS on a new non-English dataset: which are true?</p><details><summary>Answer</summary>True: you do <em>not</em> need an x-vector model trained on the target language (the English one works, as in the Dutch lecture); converting text to phonemes is valid when the tokenizer lacks the alphabet; a speaker embedding is required at inference; <code>speecht5_hifigan</code> is language-agnostic. False: "the model predicts a raw waveform directly" (it predicts a mel; HiFi-GAN makes the waveform).</details></div>
<div class="box nb">Now run <b>M4_text_to_speech.ipynb</b>. Listen to the voice swaps (4.2), then read the collator cell (4.4) with the lengths printed; that cell is the most-asked TTS code question.</div>
"""
open("../pages/M4_tts.html","w").write(render("Module 4 · Text-to-Speech","DLP Quiz 2 prep · Week 8 · pairs with M4_text_to_speech.ipynb", body, toc))
print("ok")
