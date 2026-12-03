from page import render

toc = [("terms","Terms, defined first"),("idea","The one idea"),("tasks","The map: audio tasks and their I/O"),("sampling","Sampling and resampling"),("channels","Channels"),
       ("frames","Frames → spectrogram"),("mel","Mel, log-mel, MFCC"),("inputs","What each course model eats"),
       ("pairs","Confusable pairs"),("num","Numericals (worked)"),("edge","Edge cases"),("quiz","Past-paper questions")]

body = r"""
<div class="box nb"><b class="tag">New to sound?</b>The <a href="../concepts.html">Concepts page</a> builds the same ideas from first principles with live widgets (see the samples, hear tones, watch aliasing, compute a spectrogram, record your voice). Read it first if this page feels abstract.</div>
<p class="lead">Every speech model in weeks 5–8 starts from the same raw material: a list of numbers sampled from a microphone. This module makes that list, and the few transforms applied to it, completely concrete. Nothing here is a model. It is all plumbing, and the quiz loves plumbing numericals.</p>

<h2 id="terms">1. Terms, defined first</h2>
<dl class="terms">
<dt>sample</dt><dd>One number: the air pressure (amplitude) measured at one instant. Stored as a float in [−1, 1] or a 16-bit integer.</dd>
<dt>sampling rate (sr)</dt><dd>How many samples per second. Unit Hz. Speech models: 16 000 Hz ("16 kHz"). CDs: 44 100 Hz. Phones: 8 kHz.</dd>
<dt>waveform</dt><dd>The whole list of samples. Shape <code>(N,)</code>, or <code>(channels, N)</code> in torchaudio.</dd>
<dt>duration</dt><dd>N / sr seconds.</dd>
<dt>channel</dt><dd>One microphone's stream. Mono = 1 channel, stereo = 2.</dd>
<dt>resampling</dt><dd>Recomputing the waveform at a different sampling rate. Duration unchanged, N changes.</dd>
<dt>frame</dt><dd>A short slice of the waveform (typically 25 ms = 400 samples at 16 kHz).</dd>
<dt>hop (stride)</dt><dd>How far the frame slides each step (typically 10 ms = 160 samples). Frames overlap.</dd>
<dt>FFT</dt><dd>Fast Fourier Transform: turns one frame into "how much energy at each frequency".</dd>
<dt>STFT</dt><dd>Short-Time Fourier Transform: FFT applied to every frame. Output is a 2-D grid.</dd>
<dt>spectrogram</dt><dd>That grid: rows = frequency bins, columns = frames. Values = energy.</dd>
<dt>mel scale</dt><dd>A warped frequency axis that matches human pitch perception (roughly logarithmic above 1 kHz).</dd>
<dt>mel filterbank</dt><dd>A set of n_mels triangular filters that squash the FFT bins into n_mels bands.</dd>
<dt>log-mel spectrogram</dt><dd>log of the mel energies. Shape <code>(n_mels, frames)</code>. Whisper's input.</dd>
<dt>MFCC</dt><dd>Mel-Frequency Cepstral Coefficients: a DCT of each log-mel frame, keep the first 13–40. Compact classic features.</dd>
<dt>DCT</dt><dd>Discrete Cosine Transform. Like an FFT but outputs real numbers; used to decorrelate.</dd>
<dt>feature extractor</dt><dd>In Hugging Face: the object that converts waveform → model input (normalise/pad for Wav2Vec2, log-mel for Whisper). Not a neural network.</dd>
<dt>tensor shape</dt><dd>The sizes of each axis. <code>(B, C, T)</code> = batch, channels, time. Shapes are the language of every numerical question.</dd>
</dl>

<h2 id="idea">2. The one idea</h2>
<div class="box analogy"><b class="tag">Analogy</b>Sound is a movie of air pressure. The sampling rate is the frame rate of that movie: 16 000 photos per second. A waveform is the photo album. A spectrogram re-edits the album into a comic strip: each panel (a frame, 25 ms) shows which pitches were present, and panels are placed every 10 ms. Mel and log just redraw the panels the way a human ear would see them.</div>
<div class="diagram"><div class="flow">
<span>microphone</span><i>→</i><span>waveform (N samples)</span><i>→</i><span>frames (25 ms, hop 10 ms)</span><i>→</i><span>FFT per frame</span><i>→</i><span>spectrogram (201 × T; 201 = 400/2 + 1, see §6)</span><i>→</i><span>mel filterbank</span><i>→</i><span>log-mel (80 × T)</span><i>→</i><span>DCT, keep 13</span><i>→</i><span>MFCC (13 × T)</span>
</div><p style="font-family:system-ui,sans-serif;font-size:13px;color:#5b6470;margin:8px 0 0">Wav2Vec2 stops at the first box (raw waveform). Whisper stops at log-mel. Old GMM/HMM systems went all the way to MFCC.</p></div>

<h2 id="tasks">3. The map: audio tasks and their I/O</h2>
<p>Before any detail, here is every task in weeks 5–8 written as "what goes in → what comes out". When a question feels confusing, first place it on this map.</p>
<table><tr><th>Task</th><th>Input → output</th><th>Problem type</th><th>Course model (week)</th></tr>
<tr><td>Language identification (LID)</td><td>clip → one label (en / es / ro)</td><td>classification, one label per clip</td><td>Wav2Vec2 features + small classifier (W5)</td></tr>
<tr><td>Speaker diarization</td><td>recording → list of (start, end, SPEAKER k)</td><td>clustering, no labels</td><td>Whisper segments + ECAPA embeddings + AHC (W6)</td></tr>
<tr><td>ASR (speech recognition)</td><td>clip → text</td><td>sequence → shorter sequence</td><td>Wav2Vec2 + CTC, Whisper seq2seq (W7)</td></tr>
<tr><td>TTS (speech synthesis)</td><td>text (+ voice) → waveform</td><td>short sequence → much longer sequence</td><td>SpeechT5 + HiFi-GAN (W8)</td></tr>
<tr><td>Speaker verification</td><td>two clips → same person? yes/no</td><td>compare two embeddings</td><td>x-vector / ECAPA (mentioned W6)</td></tr></table>
<p><b>Two ways a model can look at audio.</b> Some models eat the <b>raw waveform</b> and learn their own front end (Wav2Vec2, ECAPA as used through SpeechBrain). Others eat a <b>log-mel spectrogram</b> that we compute with a fixed recipe (Whisper; TTS models <em>produce</em> one). The rest of this page builds both inputs from scratch, so the table in §8 makes sense.</p>

<h2 id="sampling">4. Sampling and resampling</h2>
<p><b>samples = sr × seconds.</b> That single line answers a whole family of quiz questions.</p>
<p>Why 16 kHz for speech: a sampled signal can only represent frequencies below sr/2 (the Nyquist limit). Speech intelligibility lives below ~8 kHz, so 16 kHz is enough and keeps tensors small. Music needs 44.1 kHz because we want up to 20 kHz.</p>
<p><b>Resampling</b> keeps the duration and changes N. Halve the rate, halve the samples. All course models were <em>trained</em> at 16 kHz, so you must resample to 16 kHz before feeding them. Not because Python cannot handle other rates, and not because 16 kHz is "highest quality" (past paper 2026T1 Q17 lists exactly those wrong options). The model simply learned patterns at that time scale.</p>
<pre><code># tensor route
wav16 = torchaudio.functional.resample(wav, orig_freq=44_100, new_freq=16_000)
# datasets route (lazy, applied when a row is read) — used in Whisper & SpeechT5 notebooks
dataset = dataset.cast_column("audio", Audio(sampling_rate=16_000))
# ffmpeg route (week 6 notebook): -ar 16000 = rate, -ac 1 = mono, pcm_s16le = 16-bit PCM
!ffmpeg -i in.mp3 -ar 16000 -ac 1 -c:a pcm_s16le out.wav
# librosa route: load AND resample in one call
y, sr = librosa.load("in.wav", sr=16_000)   # y is a 1-D numpy array, sr == 16000</code></pre>
<div class="box trap"><b class="tag">Trap: librosa's default rate</b><code>librosa.load(path)</code> with no <code>sr</code> argument resamples to <b>22 050 Hz</b>, whatever the file's real rate. <code>sr=None</code> keeps the file's native rate; <code>sr=16000</code> resamples to 16 kHz. The 2 Dec live session loaded <code>librosa.ex("trumpet")</code> and got 117 601 samples at 22 050 Hz = 5.33 s. Then it plotted with <code>librosa.display.waveshow(y, sr=16000)</code>: the wrong rate stretches the time axis to 117 601 / 16 000 = 7.35 s. The rule: always pass the <em>same</em> sr you loaded with. Past paper 2025T1 Q193: <code>librosa.load(file, sr=16000)</code> gives shape (320 000,) → 320 000 / 16 000 = <b>20 s</b>.</div>

<h2 id="channels">5. Channels</h2>
<p><code>torchaudio.load()</code> returns <code>(channels, N)</code>. Speech models expect mono, so stereo is averaged (librosa does this for you: <code>librosa.load</code> returns mono by default): <code>wav.mean(dim=0, keepdim=True)</code>.</p>
<div class="box trap"><b class="tag">Trap</b>Feed a stereo <code>(2, N)</code> tensor into a model that expects <code>(batch, N)</code> and nothing crashes: the model treats the two channels as a batch of two clips and returns two outputs (two speaker embeddings, in 2026T2 Q16). Silent bugs come from shapes that happen to fit.</div>

<h2 id="frames">6. Frames → spectrogram</h2>
<p>A model cannot look at 160 000 numbers at once and see "pitch". So we chop the waveform into overlapping frames and describe each frame by its frequency content.</p>
<p><b>Number of frames</b> ≈ N / hop. Exactly: ⌊(N − window)/hop⌋ + 1 without padding; torchaudio pads by default ("center=True") and gives ⌊N/hop⌋ + 1. With hop = 160 at 16 kHz you get <b>100 frames per second</b>. Remember that number: it is why Whisper's 30 s becomes 3000 frames.</p>
<p><b>Frequency bins</b> = n_fft/2 + 1. With n_fft = 400 → 201 bins, from 0 Hz to 8 kHz.</p>
<div class="box analogy"><b class="tag">Analogy</b>Frames are like a flip-book made from a long scroll painting: you cut the scroll into overlapping cards. The hop is how far apart your cuts are, the window is how wide each card is. Overlap keeps you from losing what happens at a cut.</div>

<h2 id="mel">7. Mel, log-mel, MFCC</h2>
<h3>Mel</h3><p>Ears judge pitch ratios, not differences: 100→200 Hz feels like 1000→2000 Hz. The mel scale stretches low frequencies and squeezes high ones so equal steps feel equal. A mel filterbank is n_mels triangles laid over the 201 bins; each triangle sums the energy under it. 201 bins → 80 mel bands.</p>
<h3>Log</h3><p>Loudness is also perceived on a log scale, and raw energies span many orders of magnitude (the linear mel plot in the notebook is almost black). Taking the log flattens that range into something a network can learn from.</p>
<h3>MFCC</h3><p>Neighbouring mel bands move together, so 80 numbers are redundant. Apply a DCT along the 80 bands and keep the first 13: these capture the smooth envelope of the spectrum (the shape of the vocal tract, i.e. which vowel/consonant), discarding fine detail like exact pitch. MFCCs powered speech recognition for about 30 years and are still a common input for small classifiers. End-to-end models (Wav2Vec2, Whisper) do not need them.</p>
<div class="box trick"><b class="tag">Memory trick</b>"<b>W</b>ave <b>F</b>rames <b>S</b>pectro <b>M</b>el <b>L</b>og <b>C</b>oefficients" → <i>Wise Frogs Sing Melodies Loudly, Carefully</i>. The order of the pipeline is the order of the sentence.</div>

<h2 id="inputs">8. What each course model eats</h2>
<table><tr><th>Model (week)</th><th>Input tensor</th><th>Made by</th><th>1-second clip</th><th>Notes</th></tr>
<tr><td>Wav2Vec2 (W5, W7)</td><td>raw waveform, normalised to mean 0 / var 1, padded</td><td><code>Wav2Vec2FeatureExtractor</code> (inside <code>Wav2Vec2Processor</code>)</td><td><code>input_values</code> (1, 16000)</td><td>No downsampling here. The model's own CNN does 320×.</td></tr>
<tr><td>Whisper (W6 demo, W7)</td><td>log-mel, 80 mels, padded or cut to exactly 30 s</td><td><code>WhisperFeatureExtractor</code> (inside <code>WhisperProcessor</code>)</td><td><code>input_features</code> (1, 80, 3000)</td><td>Always 3000 frames, even for 1 s of speech.</td></tr>
<tr><td>ECAPA / x-vector (W6, W8)</td><td>raw 16 kHz mono waveform, any length</td><td>SpeechBrain computes filterbanks internally</td><td>(1, 16000) → one embedding</td><td>Variable length in, fixed size out.</td></tr>
<tr><td>SpeechT5 TTS (W8)</td><td>text ids in; <em>target</em> is log-mel (frames, 80)</td><td><code>SpeechT5Processor</code></td><td>labels (≈100, 80)</td><td>Target, not input: TTS predicts the spectrogram.</td></tr></table>

<h2 id="pairs">9. Confusable pairs</h2>
<div class="pair"><div><h4>Sampling rate</h4>Samples per second of the <em>waveform</em>. 16 000.</div><div><h4>Frame rate</h4>Frames per second of the <em>spectrogram</em>. 100 (hop 10 ms) for Whisper features; 50 for Wav2Vec2 hidden states (20 ms per step).</div></div>
<div class="pair"><div><h4>Spectrogram</h4>Linear frequency axis, 201 bins, energies. Physics view.</div><div><h4>Log-mel spectrogram</h4>Mel axis, 80 bands, log energies. Perception view. What Whisper and TTS use.</div></div>
<div class="pair"><div><h4>Feature extractor</h4>Deterministic preprocessing: normalise, pad, compute log-mel. No learned weights.</div><div><h4>Feature encoder</h4>The CNN <em>inside</em> Wav2Vec2 that learns to turn waveform into 20 ms vectors. Has weights (and is what <code>freeze_feature_encoder()</code> freezes).</div></div>
<div class="pair"><div><h4>Resample</h4>Change sr; N changes; content preserved.</div><div><h4>Downsample (in a CNN)</h4>Reduce sequence length by strided convolution/pooling; content is summarised, not preserved.</div></div>

<h2 id="num">10. Numericals (worked)</h2>
<table><tr><th>Question</th><th>Working</th><th>Answer</th></tr>
<tr><td>librosa.load(sr=16000) gives (320 000,): duration? (2025T1 Q193)</td><td>320 000 / 16 000</td><td><b>20 s</b></td></tr>
<tr><td>Processor on <code>torch.randn(12000)</code>, sampling_rate=16000 (2025T1 Q181)</td><td>length unchanged, batch axis added</td><td><b>(1, 12000)</b></td></tr>
<tr><td>Samples in 8 s at 16 kHz (2026T2 Q6)</td><td>16 000 × 8</td><td><b>128 000</b></td></tr>
<tr><td>Duration of 13 440 000 samples at 48 kHz (2026T1 Q6)</td><td>13 440 000 / 48 000</td><td><b>280 s</b></td></tr>
<tr><td>5 s at 44.1 kHz resampled to 22.05 kHz (2025T3 Q205)</td><td>N ∝ sr</td><td><b>halved</b> (220 500 → 110 250)</td></tr>
<tr><td>Whisper frames for a 7 s clip</td><td>padded to 30 s × 100/s</td><td><b>3000</b> (700 carry speech)</td></tr>
<tr><td>Bytes of a 2-min stereo 44.1 kHz float32 tensor</td><td>2 × 44 100 × 120 × 4</td><td>42 336 000 B ≈ <b>40.4 MB</b></td></tr>
<tr><td>Frames at hop 160 for 76 624 samples (torchaudio default padding)</td><td>⌊76 624/160⌋ + 1</td><td><b>479</b></td></tr>
<tr><td>TTS: 200 frames at 10 ms hop, 16 kHz → samples (W8 slides)</td><td>200 × 160</td><td><b>32 000</b></td></tr></table>

<h2 id="edge">11. Edge cases</h2>
<ul>
<li>A 1-second clip is still padded to <b>3000</b> Whisper frames. Whisper has no "short mode" in standard HF usage.</li>
<li>Exact frame counts differ by ±1 between libraries depending on padding ("center"). Quiz answer keys usually use the simple N/hop; if they give you a formula, use theirs.</li>
<li>Resampling up (8 → 16 kHz) does not add information above 4 kHz; it only makes the shape acceptable.</li>
<li>Int16 WAV files decode to integers in [−32768, 32767]; <code>datasets</code> and <code>torchaudio</code> give floats in [−1, 1]. Mixing the two without scaling breaks normalisation.</li>
<li>Silence is not zeros: there is always noise, so VAD (week 6) uses an energy threshold, not equality to zero.</li>
</ul>

<h2 id="quiz">12. Past-paper questions on this module</h2>
<div class="q"><span class="src">2025T1 Q181 · 3 marks</span><p><code>processor(torch.randn(12000), sampling_rate=16000, return_tensors="pt", padding=True)["input_values"].shape</code>?</p><details><summary>Answer</summary><b>(1, 12000)</b>. The processor normalises and pads only, so the length you give is the length you get, plus a batch axis. The distractor (1, 16000) confuses the sampling <em>rate</em> with the length; "(1, X) depending on the model" would describe the <em>model's</em> output, not the processor's.</details></div>
<div class="q"><span class="src">2025T1 Q193 · 3 marks</span><p><code>librosa.load("audio.wav", sr=16000)</code> returns an array of shape (320000,). Duration in seconds?</p><details><summary>Answer</summary>320 000 / 16 000 = <b>20</b>.</details></div>
<div class="q"><span class="src">2025T1 Q182 · 3 marks</span><p>Code passes a file path string to the processor and errors. Fix?</p><details><summary>Answer</summary>The processor cannot process raw audio <em>file paths</em>, only arrays of samples. Load the file first (torchaudio / librosa / datasets).</details></div>
<div class="q"><span class="src">2026T1 Q17 · 2 marks</span><p>Why resample reference audio to 16 kHz before extracting speaker embeddings for SpeechT5?</p><details><summary>Answer</summary>Because the model was <b>trained on 16 kHz</b> data. Not a Python limit, not a hearing limit, not file size.</details></div>
<div class="q"><span class="src">2026T2 Q16 · 3 marks</span><p>Stereo tensor (2, N) passed straight to the ECAPA encoder. Result?</p><details><summary>Answer</summary>It treats dim 0 as batch and returns <b>two embeddings, one per channel</b>. No error, no automatic mean-pooling.</details></div>
<div class="q"><span class="src">2026T1 Q11 · 2 marks</span><p>Fill the blank: <code>dataset = dataset.____("audio", Audio(sampling_rate=16000))</code></p><details><summary>Answer</summary><b>cast_column</b>.</details></div>
<div class="box nb">Now run <b>M0_audio_foundations.ipynb</b>. Watch the shape printed after every transform and say out loud what each axis means. That is the whole exercise.</div>
"""
open("../pages/M0_audio_foundations.html","w").write(render("Module 0 · Audio foundations","DLP Quiz 2 prep · prerequisite for weeks 5–8 · pairs with M0_audio_foundations.ipynb", body, toc))
print("ok")
