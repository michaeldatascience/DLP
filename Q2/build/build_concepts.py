"""Build Q2/concepts.html: how sound becomes vectors, from air pressure to the transformer, with live widgets.
Run from Q2/build:  python build_concepts.py
Every widget runs in the browser on one example clip (1 s of synthetic speech "a-s-i" at 16 kHz) or on the
reader's own voice (optional microphone button). No libraries: the DFT, mel filterbank, log and DCT are
computed in plain JavaScript with the same settings as Whisper (n_fft 400, hop 160, 80 mel bands).
"""
from page import render

toc = [("answer", "The answer first"), ("pressure", "A sample is one number"), ("freq", "Frequency, pitch, formants"),
       ("nyquist", "Sampling rate and Nyquist"), ("frame", "Sample vs frame"), ("bins", "Inside one frame: bins"),
       ("spec", "The spectrogram"), ("mel", "Mel"), ("log", "Log"), ("mfcc", "MFCC"), ("conv", "Where convolution happens"),
       ("embed", "The embedding of sound"), ("e2e", "End to end, shape by shape"), ("pairs", "Confusable pairs"), ("check", "Check yourself")]

CSS = """<style>
.wg{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:16px 0}
.wg .ttl{font-family:system-ui,sans-serif;font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--acc);font-weight:700;margin-bottom:6px}
.wg canvas{width:100%;display:block;background:#fcfcfa;border:1px solid var(--line);border-radius:6px;margin:6px 0}
.wg .ctl{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;font-family:system-ui,sans-serif;font-size:14px}
.wg input[type=range]{width:260px;max-width:100%}
.wg button{font:inherit;font-size:13px;padding:4px 10px;border:1px solid var(--acc);background:#fff;color:var(--acc);border-radius:6px;cursor:pointer}
.wg button.on{background:var(--acc);color:#fff}
.wg .out{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px;background:var(--code);border-radius:6px;padding:8px 10px;margin-top:6px;white-space:pre-wrap}
.wg .hint{font-family:system-ui,sans-serif;font-size:13px;color:var(--muted);margin-top:4px}
.big{font-size:18px}
.flow2{display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-family:system-ui,sans-serif;font-size:13.5px;margin:10px 0}
.flow2 span{background:var(--def);border:1px solid var(--line);border-radius:6px;padding:5px 8px}
.flow2 span.new{background:#fff6e5;border-color:#b4532a}
.flow2 i{font-style:normal;color:var(--muted)}
</style>"""

body = r"""
<p class="lead">You know how text becomes vectors: token id → a row of the V × d embedding table → transformer. This page builds the same end-to-end picture for sound, from the air to the transformer, skipping nothing. Every widget runs on one example: <b>1 second of synthetic speech saying "a … s … i" at 16 kHz</b>. Section 6 has a button to swap in <b>your own voice</b>, and every widget then redraws with it.</p>

<h2 id="answer">0. The answer first</h2>
<p>Every model in this course turns sound into the same thing a text transformer eats: <b>a sequence of vectors, one per short slice of time</b>. Only one step is new compared with text, and it is the middle one:</p>
<div class="flow2"><span>air pressure</span><i>→</i><span>microphone: 16 000 numbers per second</span><i>→</i><span class="new">cut into 25 ms windows, turn each window into a vector</span><i>→</i><span>~50 vectors per second, each of size d</span><i>→</i><span>transformer (exactly as for text)</span></div>
<p><b>Why that step is different from text.</b> Text has a finite vocabulary and every "cat" is the same token, so you can <em>look up</em> its vector in a table. Sound has no vocabulary: no two 25 ms windows are ever exactly the same 400 numbers. So the vector cannot be looked up; it must be <b>computed</b> by a function of the window. There are two ways to compute it, and they are the "two formats" that confuse everyone:</p>
<table><tr><th></th><th>Text</th><th>Image (ViT)</th><th>Sound, raw route (Wav2Vec2)</th><th>Sound, spectrogram route (Whisper)</th></tr>
<tr><td>Raw unit</td><td>character</td><td>pixel (0–255)</td><td>sample (−1 … +1)</td><td>sample (−1 … +1)</td></tr>
<tr><td>Meaningful unit ("token")</td><td>sub-word token</td><td>16 × 16 patch</td><td>25 ms window, every 20 ms</td><td>25 ms frame every 10 ms, paired up to 20 ms</td></tr>
<tr><td>Unit → vector</td><td><b>look up</b> a row of E (V × d)</td><td><b>compute</b>: linear map of the flattened patch</td><td><b>compute</b>: 7 learned conv layers</td><td><b>compute</b>: fixed recipe (Fourier → mel → log), then 2 learned conv layers</td></tr>
<tr><td>Vectors per second</td><td>(~3 words/s if spoken)</td><td>n/a</td><td>49–50</td><td>50</td></tr>
<tr><td>Then</td><td>transformer</td><td>transformer</td><td>transformer</td><td>transformer</td></tr></table>
<p>The rest of the page builds each arrow, in order. Sections 1–4: what the numbers are. Sections 5–9: the fixed recipe (spectrogram, mel, log, MFCC). Section 10: where convolution comes in, and why the two routes are really the same idea. Sections 11–12: the embedding, and the full end-to-end walk with shapes.</p>

<h2 id="pressure">1. Sound is air pressure; a sample is one number</h2>
<dl class="terms"><dt>air pressure</dt><dd>How tightly air molecules are packed. Normal room air has a steady pressure.</dd>
<dt>sound</dt><dd>Small, fast wobbles of air pressure above and below that normal level, travelling outward from the source (vocal folds, a speaker cone).</dd>
<dt>microphone</dt><dd>A thin membrane that is pushed in when pressure rises and pulled out when it falls. Its position becomes a voltage.</dd>
<dt>sample</dt><dd>One reading of that position at one instant, stored as a number.</dd>
<dt>amplitude</dt><dd>How far the value swings from 0. Bigger swings = louder.</dd></dl>
<p><b>What the number means.</b> A sample is <b>where the microphone membrane is at that instant</b>, relative to rest. 0 = at rest (normal pressure). Positive = pushed in (air squeezed, a <em>compression</em>). Negative = pulled out (air thinned, a <em>rarefaction</em>). The scale is set so that the furthest the recorder can measure is ±1. In a 16-bit file the same readings are integers from −32 768 to +32 767; divide by 32 768 to get the float.</p>
<table><tr><th></th><th>Pixel (grayscale image)</th><th>Sample (mono audio)</th></tr>
<tr><td>Measures</td><td>how much light hit one sensor</td><td>where the one membrane is (pressure deviation)</td></tr>
<tr><td>Indexed by</td><td>position in <b>space</b> (row, column)</td><td>position in <b>time</b> (sample index)</td></tr>
<tr><td>Sensors</td><td>a grid of millions → one instant is a 2-D array</td><td><b>one</b> membrane → one instant is <b>one number</b>, shape ()</td></tr>
<tr><td>Range</td><td>0 … 255, never negative (light can't be negative)</td><td>−1 … +1, <b>signed</b> (pressure goes both above and below normal)</td></tr>
<tr><td>0 means</td><td>black</td><td>rest / silence (not "quiet sound": a loud sound also passes through 0 thousands of times a second)</td></tr>
<tr><td>A whole clip</td><td>(H, W); video (T, H, W)</td><td>(N,) = 16 000 per second; stereo (2, N)</td></tr></table>
<div class="box analogy"><b class="tag">Analogy</b>Put your hand on a drum skin while someone talks near it. Write down the skin's position 16 000 times a second: that list <em>is</em> the audio file. Audio is a "video" in which every frame is a single 1 × 1 pixel, and the pixel's brightness is the skin's position.</div>
<div class="wg" id="w1"><div class="ttl">Widget 1 · Zoom into the clip until you see the samples</div>
<canvas id="w1a" data-h="110"></canvas>
<div class="ctl"><label>zoom window start <input type="range" id="w1pos" min="0" max="15680" step="20" value="2400"></label><button id="w1play">▶ play the clip</button></div>
<canvas id="w1b" data-h="190"></canvas>
<div class="out" id="w1out"></div>
<div class="hint">Top: the whole second (16 000 samples). The shaded strip is the zoom window: 20 ms = 320 samples, each drawn as a dot below. These dots are the entire data. There is nothing else in the file.</div></div>
<p><b>Why one sample means nothing on its own.</b> A single pixel can't tell you "cat", and a single sample can't tell you "a". It's worse for sound: shift the same vowel by half a millisecond and almost every sample value changes, yet it sounds identical. The meaning is in the <b>pattern over a few hundred samples</b>: how fast and in what mixture the values swing. The next section names that pattern.</p>

<h2 id="freq">2. Frequency, pitch and formants</h2>
<dl class="terms"><dt>cycle</dt><dd>One full swing: up, down, back to where it started.</dd>
<dt>frequency (Hz)</dt><dd>Cycles per second. 440 Hz = 440 swings each second.</dd>
<dt>pure tone</dt><dd>A sine wave: one single frequency.</dd>
<dt>harmonics</dt><dd>When something buzzes at frequency f₀, it also vibrates at 2f₀, 3f₀, 4f₀ … all at once.</dd>
<dt>pitch (f₀)</dt><dd>The lowest, basic buzz rate of the vocal folds: about 100–150 Hz for typical male voices, 170–250 Hz for female voices. It's what you hear as "high" or "low" voice and as intonation.</dd>
<dt>formants</dt><dd>Frequency regions that the shape of the mouth and throat makes louder. Where they sit decides <b>which vowel</b> you hear.</dd></dl>
<p><b>Fourier's fact</b>: any sound, however messy, is a sum of sine waves of different frequencies and strengths. Voice = vocal folds buzzing at f₀ (so energy at f₀, 2f₀, 3f₀ …) passed through the mouth, which boosts some of those harmonics (the formants) and damps the rest.</p>
<div class="box analogy"><b class="tag">Analogy</b>A guitar. The string sets the note (f₀) and its harmonics. The wooden body decides which harmonics ring loud: that is the instrument's "colour". In speech, the vocal folds are the string, and the mouth is a body that changes shape every few tens of milliseconds. <b>Pitch says who and with what tone; formants say which sound.</b> ASR mostly needs formants; speaker embeddings need both.</div>
<div class="wg" id="w2"><div class="ttl">Widget 2 · Build a tone and listen</div>
<div class="ctl"><label>frequency <input type="range" id="w2f" min="50" max="4000" step="10" value="200"> <b id="w2fv"></b></label>
<label>amplitude <input type="range" id="w2a" min="0" max="100" value="60"> <b id="w2av"></b></label>
<label><input type="checkbox" id="w2h"> add harmonics 2f, 3f, 4f (a buzz, like a voice)</label><button id="w2play">▶ play 1 s</button></div>
<canvas id="w2c" data-h="170"></canvas><div class="out" id="w2out"></div>
<div class="hint">10 ms shown. Dots are the samples a 16 kHz recording would store. Raise the frequency: the dots per cycle drop. Raise the amplitude: the swings grow, but the frequency doesn't change. Loudness and pitch are separate things.</div></div>

<h2 id="nyquist">3. Sampling rate and the Nyquist limit</h2>
<dl class="terms"><dt>sampling rate (sr)</dt><dd>Samples stored per second. The course uses 16 000 (one every 62.5 µs).</dd>
<dt>Nyquist limit</dt><dd>sr / 2. The highest frequency the samples can represent. 16 kHz → 8 kHz.</dd>
<dt>aliasing</dt><dd>A frequency above the limit doesn't vanish. It shows up disguised as a lower, fake frequency.</dd></dl>
<p><b>Why sr / 2.</b> To capture a swing you need at least one sample on the way up and one on the way down: more than 2 samples per cycle. At 16 kHz, 2 samples per cycle means 8 000 cycles per second. Anything faster is sampled too sparsely, and the dots trace out a slower wave that wasn't there.</p>
<div class="box analogy"><b class="tag">Analogy</b>Wagon wheels in old films seem to spin slowly backwards. The camera takes too few frames per second for the spokes' real speed, so you see a slower, fake motion. That is aliasing.</div>
<div class="wg" id="w3"><div class="ttl">Widget 3 · Push a tone past the limit</div>
<div class="ctl"><label>tone <input type="range" id="w3f" min="100" max="15000" step="50" value="1000"> <b id="w3fv"></b></label>
<label>sampling rate <select id="w3sr"><option value="8000">8 000</option><option value="16000" selected>16 000</option></select></label></div>
<canvas id="w3c" data-h="180"></canvas><div class="out" id="w3out"></div>
<div class="hint">2 ms shown. Grey: the real tone in the air. Dots: what gets stored. Dashed red: the slowest wave that passes through the dots, which is what any later step will "see".</div></div>
<p><b>Why 16 kHz is enough for speech.</b> The sounds that distinguish words live mostly below 8 kHz. (Old phone lines sampled at 8 kHz, so 4 kHz content, and stay intelligible, but "s" and "f" blur together.) Music is recorded at 44.1 kHz because it carries content up to about 20 kHz. Resampling 44.1 → 16 kHz first removes everything above 8 kHz (librosa does this for you), so that content can't come back as aliases.</p>

<h2 id="frame">4. Sample vs frame</h2>
<dl class="terms"><dt>sample</dt><dd>One number at one instant. 16 000 per second, 62.5 µs apart.</dd>
<dt>frame (window)</dt><dd>A short stretch of consecutive samples treated as one unit. Speech standard: <b>400 samples = 25 ms</b>.</dd>
<dt>hop</dt><dd>How far the next frame starts after the previous one: <b>160 samples = 10 ms</b>. Frames therefore overlap by 240 samples.</dd></dl>
<p><b>Why group samples into frames at all.</b> Frequency is a property of a <em>stretch</em> of time: you can't tell how fast something swings from one instant. A 25 ms frame holds 2.5 cycles even of a low 100 Hz voice, enough to measure it. <b>Why so short.</b> A speech sound (a phoneme) lasts roughly 50–150 ms and keeps changing. Within 25 ms it's roughly steady, so one frame ≈ one steady sound. <b>Why overlap.</b> So that nothing important falls on a boundary between two frames.</p>
<p><b>How many frames.</b> T = 1 + ⌊(N − 400) / 160⌋. For 1 s (N = 16 000): 1 + ⌊15 600 / 160⌋ = <b>98</b>. Whisper pads half a frame at each edge, so it gets 100 per second, and 30 s → <b>3000</b>.</p>
<div class="box trap"><b class="tag">Trap: "frame" means different things</b>In video, a frame is <b>one instant</b> (one image). In audio, a frame is a <b>25 ms window</b> of 400 samples. The audio thing that matches a video frame is the <em>sample</em>; the audio frame is more like a 25 ms film clip.</div>
<div class="wg" id="w4"><div class="ttl">Widget 4 · Slide the frames over the start of the vowel</div>
<div class="ctl"><label>frame <input type="range" id="w4k" min="10" max="18" value="12"> <b id="w4kv"></b></label></div>
<canvas id="w4c" data-h="200"></canvas><div class="out" id="w4out"></div>
<div class="hint">100 ms of the clip (1 600 samples, from 0.10 s). Blue box: the chosen frame (400 samples). Thin boxes: its neighbours, each starting 160 samples later. The shaded overlap is shared between frames.</div></div>

<h2 id="bins">5. Inside one frame: frequency bins</h2>
<dl class="terms"><dt>window function (Hann)</dt><dd>Multiply the 400 samples by a smooth bump that is 0 at both ends. Cutting a wave abruptly would add fake frequencies; the fade avoids that.</dd>
<dt>Fourier transform (DFT)</dt><dd>For each test frequency, compare the frame with a cosine and a sine wave of that frequency (two dot products). Squared and added, they give the frame's <b>power</b> at that frequency.</dd>
<dt>n_fft</dt><dd>How many samples go into one transform. Here 400, same as the frame.</dd>
<dt>frequency bin</dt><dd>One test frequency and its power value. There are n_fft / 2 + 1 = <b>201</b> bins, at 0, 40, 80, … 8000 Hz. Spacing = sr / n_fft = 16 000 / 400 = <b>40 Hz</b>. Bin k ↔ k × 40 Hz.</dd></dl>
<p><b>The intuition you already have.</b> A dot product measures "how much does this frame look like this test wave", the same move as an attention score or a conv filter's response. The DFT asks that question 201 times, once per frequency, and returns 201 numbers. The top bin is 8000 Hz because that's the Nyquist limit: nothing above it exists in 16 kHz samples.</p>
<div class="box analogy"><b class="tag">Analogy</b>A prism splits white light into its colours and shows how bright each colour is. The DFT splits a 25 ms frame into its frequencies and shows how strong each one is. The bars on a music player's equalizer are the same idea.</div>
<div class="wg" id="w5"><div class="ttl">Widget 5 · Pick a frame, see its 201 bins</div>
<div class="ctl"><label>frame <input type="range" id="w5k" min="0" max="97" value="25"> <b id="w5kv"></b></label></div>
<canvas id="w5c" data-h="300"></canvas><div class="out" id="w5out"></div>
<div class="hint">Top: the frame's 400 samples after the Hann fade. Bottom: power in each of the 201 bins, in decibels. In a vowel, look for evenly spaced spikes (harmonics, f₀ apart) grouped into humps (formants). In "s": energy smeared across high frequencies, no spikes (hiss has no pitch). In silence: almost nothing.</div></div>

<h2 id="spec">6. The spectrogram: frames side by side</h2>
<p>Do section 5 for every frame and stand the 98 columns of 201 numbers side by side. You get a matrix of shape <b>(201, 98)</b>: rows = frequency, columns = time. Draw it with brightness = power and it is an <b>image</b>: x = time, y = frequency. This image is the "spectrogram" format: the second way to represent the <em>same</em> sound.</p>
<div class="wg" id="w6"><div class="ttl">Widget 6 · The spectrogram of the clip (click it to choose the frame in widget 5)</div>
<div class="ctl"><span>view:</span><button data-v="lin">power (linear)</button><button data-v="log" class="on">log power</button><button data-v="mel">log-mel (80)</button><button data-v="mfcc">MFCC (13)</button>
<span style="margin-left:auto"></span><button id="mic">● record 1 s of your voice</button><button id="synthb">↺ back to the example</button></div>
<canvas id="w6c" data-h="260"></canvas><div class="out" id="w6out"></div>
<div class="hint">Recording needs microphone permission. Audio stays in your browser: nothing is uploaded. Say one short word, for example "see" or "ah-sa".</div></div>
<p><b>How to read it.</b> Bright horizontal stripes = harmonics of a voiced sound (stripes move up and down as pitch changes). The broad bright bands those stripes pass through = formants: in "a" they sit low and close together (≈ 700 and 1100 Hz), in "i" they are far apart (≈ 300 and 2300 Hz). That gap is how a model tells "a" from "i". The fuzzy block high up = "s". Dark columns = silence.</p>

<h2 id="mel">7. Mel: re-spacing the bins the way the ear hears</h2>
<p><b>The problem.</b> The 201 bins are evenly spaced, every 40 Hz. Your ear isn't: it judges pitch by <b>ratios</b>. 100 → 200 Hz sounds like the same size step as 1 000 → 2 000 Hz (both are an octave, a doubling). So at low frequencies 40 Hz is a big, meaningful step, while at 6 000 Hz a 40 Hz difference is inaudible. Evenly spaced bins spend most of their resolution where it matters least.</p>
<dl class="terms"><dt>mel scale</dt><dd>A warped frequency axis on which equal steps <em>sound</em> equal. A common formula: mel = 2595 · log₁₀(1 + f / 700). Whisper and librosa use a close variant: linear below 1 kHz, logarithmic above.</dd>
<dt>mel filterbank</dt><dd>80 overlapping triangles, evenly spaced on the mel axis, so narrow at low Hz and wide at high Hz. Each triangle gives one number: the weighted sum of the bins under it.</dd></dl>
<p><b>As a matrix:</b> mel = M · power, with M of shape (80, 201) and fixed (nobody trains it). Per frame: 201 numbers → 80. For the clip: (201, 98) → <b>(80, 98)</b>. It's simply a fixed linear layer with no bias.</p>
<div class="wg" id="w7"><div class="ttl">Widget 7 · The 80 mel triangles over the 201 bins</div>
<div class="ctl"><label>mel band <input type="range" id="w7m" min="0" max="79" value="10"> <b id="w7mv"></b></label></div>
<canvas id="w7c" data-h="200"></canvas><div class="out" id="w7out"></div>
<div class="hint">Every triangle drawn at the same height to show its shape (in the real filterbank, wide triangles are scaled down so each band has equal total weight). Compare band 5 with band 75.</div></div>

<h2 id="log">8. Log: loudness the way the ear hears</h2>
<p>Power values span an enormous range: silence might be 0.00000001 and a vowel peak 100, ten orders of magnitude. Drawn on a linear scale (widget 6, "power (linear)") only the loudest spikes show; everything else looks black. Ears also hear loudness by ratios: ten times the power sounds like one step louder (that's what decibels count). Taking log₁₀ turns ×10 into +1, so quiet detail becomes visible.</p>
<p>For a neural network this is also plain input normalisation: values of roughly −8 … +2 instead of 10⁻⁸ … 10². And a louder recording (power × g) becomes just a constant added everywhere (+ log g), which is much easier to learn to ignore. Whisper's exact recipe: <code>log10(max(mel, 1e-10))</code>, then clip anything below (max − 8), then <code>(x + 4) / 4</code>. The result is roughly in −1 … +1, the scale a network likes.</p>
<div class="box trick"><b class="tag">Memory trick</b><b>Mel fixes the frequency axis, log fixes the loudness axis.</b> Both make the numbers match the ear. "Log-mel spectrogram" = both fixes applied: shape (80, T).</div>

<h2 id="mfcc">9. MFCC: a short summary of the shape</h2>
<p>MFCC (mel-frequency cepstral coefficients) = take each frame's 80 log-mel numbers, apply a DCT (another fixed linear map: compare with 80 slow-to-fast cosine patterns), and keep only the first <b>13</b>. The first few coefficients describe the <b>broad outline</b> of the spectrum (where the formant humps are, which tells you the vowel). The later ones describe fine ripples (the individual harmonics, i.e. pitch), and those are thrown away.</p>
<div class="box analogy"><b class="tag">Analogy</b>Describing a mountain range. Log-mel is the full skyline, every peak. MFCC is "high on the left, dip in the middle, rising on the right": a few numbers for the overall shape.</div>
<p>MFCCs were the standard input for older systems (GMM-HMM ASR, small classifiers), because 13 numbers are compact and the coefficients are nearly uncorrelated. Big neural models (Whisper) prefer the full log-mel: they can learn their own summary. Chain so far: <b>waveform → frames → |DFT|² (201) → mel (80) → log → [DCT → keep 13 = MFCC]</b>.</p>

<h2 id="conv">10. Where convolution happens, and why the two formats are one idea</h2>
<p><b>The key observation.</b> Look again at section 5. Each bin is a dot product between a 400-sample window and a fixed test wave, repeated every 160 samples. A kernel of size 400, slid with stride 160, dotted with the input: <b>that is exactly a Conv1d</b>. The spectrogram is a Conv1d(in = 1, out = 402 [a cos and a sin kernel for each of 201 bins], kernel = 400, stride = 160) whose weights were written by hand (sine waves), followed by squaring, then a fixed linear layer (mel), then a fixed nonlinearity (log).</p>
<div class="pair"><div><h4>Spectrogram route (Whisper)</h4>Hand-designed "conv": window 400, stride 160, kernels = sine waves → square → mel (fixed linear) → log. Then <b>2 learned Conv1d</b> layers: the 80 mel bands are the <b>input channels</b> (like RGB, but 80 of them), kernel 3, sliding over <b>time only</b>. The second has stride 2: 3000 → 1500.</div>
<div><h4>Raw route (Wav2Vec2)</h4><b>Learned</b> conv stack straight on the samples: 7 Conv1d layers, 512 channels. Together each output sees <b>400 samples (25 ms)</b> and they step <b>320 samples (20 ms)</b>. The same window size as a spectrogram frame, but the network learns its own kernels instead of being handed sine waves.</div></div>
<p>(New to C_in, C_out, kernel, stride and padding? The <a href="cnn.html">CNN page</a> builds them one by one, with a network builder that shows which values you choose and which are forced.)</p>
<p>So "raw vs spectrogram" is <b>not</b> two different kinds of data. It's the same waveform with the first conv layer either <b>designed</b> (spectrogram: built on 200 years of signal processing, cheap, robust) or <b>learned</b> (Wav2Vec2: needs lots of data, can discover things the designers didn't put in). Either way, out comes about one vector per 20 ms.</p>
<table><tr><th>Where</th><th>Input</th><th>in_channels</th><th>Slides over</th><th>Kernel / stride</th><th>Weights</th></tr>
<tr><td>Spectrogram (STFT)</td><td>waveform (N,)</td><td>1</td><td>time (samples)</td><td>400 / 160</td><td>fixed sine waves</td></tr>
<tr><td>Wav2Vec2 feature encoder</td><td>waveform (N,)</td><td>1 → 512</td><td>time (samples)</td><td>7 layers: 10/5, then 3/2 ×4, then 2/2 ×2 → total 400 / 320</td><td>learned</td></tr>
<tr><td>Whisper encoder stem</td><td>log-mel (80, 3000)</td><td>80 (mel bands)</td><td>time (frames)</td><td>3/1, then 3/2</td><td>learned</td></tr>
<tr><td>Week 5 lecture classifier</td><td>one pooled vector (768,)</td><td>1</td><td><b>the 768 features</b>, not time</td><td>3/1, pool 2, ×2</td><td>learned</td></tr></table>
<div class="wg" id="w8"><div class="ttl">Widget 8 · Wav2Vec2's 7 conv layers: which samples feed one output vector</div>
<div class="ctl"><label>output vector t <input type="range" id="w8t" min="0" max="48" value="12"> <b id="w8tv"></b></label></div>
<canvas id="w8c" data-h="330"></canvas><div class="out" id="w8out"></div>
<div class="hint">125 ms of the clip around the chosen output. Each row is one conv layer's output along time (each box is one position, with 512 channels behind it). Orange = the positions that feed output t. Follow it down: one final vector sees exactly 400 input samples, and its neighbour starts 320 samples later.</div></div>

<h2 id="embed">11. The embedding of sound</h2>
<p><b>Text:</b> token id i → row i of E (V × d). This works because the vocabulary is finite (≈ 50 000) and every occurrence of a token is identical. <b>Sound:</b> the "vocabulary" of 400-number windows is infinite and nothing repeats exactly, so there's no table to look up in. The embedding is a <b>function</b>: f(window) → d-vector. The conv feature encoder (Wav2Vec2) or spectrogram + conv stem (Whisper) <em>is</em> that function. A ViT does the same for images: a patch isn't looked up, it's linearly projected.</p>
<table><tr><th>Level</th><th>Text analogue</th><th>Sound object</th><th>Shape (1 s of audio)</th></tr>
<tr><td>Raw input</td><td>characters</td><td>samples</td><td>(16 000,)</td></tr>
<tr><td>Token embeddings</td><td>rows of E</td><td>CNN output after projection: one vector per 20 ms</td><td>Wav2Vec2 (49, 768)</td></tr>
<tr><td>Contextual embeddings</td><td>BERT's last hidden state</td><td>transformer output: each frame now "knows" its neighbours</td><td>(49, 768), the <code>last_hidden_state</code></td></tr>
<tr><td>Sentence embedding</td><td>mean of BERT outputs</td><td>mean over time: one vector per clip (week 5 language ID)</td><td>(768,)</td></tr>
<tr><td>Special-purpose sentence embedding</td><td>a sentence encoder trained for similarity</td><td><b>speaker embedding</b>: trained so the same voice → nearby vectors, whatever is said (week 6, week 8)</td><td>ECAPA (192,), x-vector (512,)</td></tr></table>
<div class="box nb"><b class="tag">Two places where sound does get a vocabulary</b>1. <b>Wav2Vec2 pre-training</b> snaps each CNN vector to the nearest entries of a learned codebook (2 groups × 320 entries) to make discrete "speech units". Those units are the targets of the masked prediction, the closest thing to "tokens of speech". They exist only for pre-training; fine-tuned models use the continuous vectors.<br>2. <b>Whisper's decoder</b> is ordinary text: tokens and a V × d table (V ≈ 51 865). It reads the 1 500 audio vectors through cross-attention, the same way a translation decoder reads the source sentence.</div>
<p><b>Positions.</b> As with text, the transformer needs to know order. Whisper adds fixed sinusoidal position vectors to the 1 500 frames. Wav2Vec2 instead adds the output of one wide convolution (kernel 128) over the sequence: a learned, relative sense of "where am I".</p>

<h2 id="e2e">12. End to end, shape by shape</h2>
<p>Text first, for comparison, then both sound routes. The numbers in the grey box are computed live from the clip on this page.</p>
<pre><code>TEXT (BERT-style)
"the cat sat"            → token ids (3,)  → E[ids] (3, 768) → + positions → transformer (3, 768)

SOUND · raw route · Wav2Vec2 (weeks 5, 7)
air → mic → samples       x            (16000,)       1 s at 16 kHz, values in −1…+1
processor                 normalise    (1, 16000)     zero mean, unit variance; add batch axis; NO resampling
7 conv layers (learned)   CNN          (1, 49, 512)   one vector per 20 ms, each sees 25 ms
feature projection        Linear       (1, 49, 768)   = the "token embeddings"
+ conv positional, 12-layer transformer  (1, 49, 768)   = last_hidden_state
  ├─ language ID:   mean over time → (1, 768) → classifier → 3 languages
  └─ ASR (CTC):     Linear 768→32 per frame → logits (1, 49, 32) → argmax, collapse repeats, drop blanks → text

SOUND · spectrogram route · Whisper (weeks 6, 7)
samples                   x            (16000,)       pad with zeros to 30 s → (480000,)
STFT (fixed conv 400/160) |X|²         (201, 3000)    201 bins × 100 frames per second
mel filterbank (fixed)    M · |X|²     (80, 3000)
log10, clip, (x+4)/4                   (80, 3000)     = input_features, shape (1, 80, 3000)
conv 3/1 + conv 3/2 (learned)          (1500, d)      d = 384 tiny · 512 base · 768 small
+ sinusoidal positions, encoder        (1500, d)      one vector per 20 ms
decoder: text tokens (V × d table) + cross-attention to the 1500 audio vectors → next-token logits (V ≈ 51 865)</code></pre>
<div class="out" id="e2eout"></div>

<h2 id="pairs">13. Confusable pairs</h2>
<table><tr><th>This</th><th>vs that</th></tr>
<tr><td><b>Sample</b>: one number, one instant (62.5 µs apart)</td><td><b>Frame</b>: 400 samples = 25 ms, every 10 ms</td></tr>
<tr><td><b>Sampling rate</b>: 16 000 samples per second</td><td><b>Frame rate</b>: 100 frames per second (spectrogram); <b>model rate</b>: 50 vectors per second (both models)</td></tr>
<tr><td><b>Amplitude</b>: how big the swing is → loudness</td><td><b>Frequency</b>: how fast it swings → pitch / which sound</td></tr>
<tr><td><b>Pitch f₀</b>: buzz rate of the vocal folds → speaker, intonation</td><td><b>Formants</b>: humps the mouth shape creates → which vowel</td></tr>
<tr><td><b>Frequency bin</b>: one of 201, evenly 40 Hz apart</td><td><b>Mel band</b>: one of 80, triangles narrow at low Hz, wide at high Hz</td></tr>
<tr><td><b>n_fft = 400</b>: samples per transform → 201 bins</td><td><b>n_mels = 80</b>: number of triangles → 80 rows</td></tr>
<tr><td><b>Channel</b> in a file: stereo = 2 mics → (2, N)</td><td><b>Channel</b> in a conv: a feature map (Wav2Vec2's 512) or a mel band (Whisper's 80 inputs)</td></tr>
<tr><td><b>Raw waveform</b> (N,): first layer learned (Wav2Vec2, ECAPA's input)</td><td><b>Log-mel</b> (80, T): first layer designed (Whisper)</td></tr>
<tr><td><b>Log-mel</b>: 80 numbers per frame, full outline</td><td><b>MFCC</b>: first 13 DCT coefficients, smooth outline only</td></tr>
<tr><td><b>Token embedding</b> (text): looked up in V × d</td><td><b>Frame embedding</b> (sound): computed by conv layers</td></tr></table>

<h2 id="check">14. Check yourself</h2>
<div class="q"><p>1. What is the shape of one sample of mono audio, and of 2 s of stereo audio at 16 kHz?</p><details><summary>Answer</summary>One sample: a scalar, shape (). Two seconds of stereo: (2, 32 000).</details></div>
<div class="q"><p>2. A sample value is −0.4. What is happening physically?</p><details><summary>Answer</summary>At that instant the air pressure is below normal (a rarefaction) and the membrane is pulled outward, 40 % of the way to the most the recorder can measure. It says nothing about pitch or loudness on its own.</details></div>
<div class="q"><p>3. Audio is sampled at 22 050 Hz. Highest frequency it can hold? And with n_fft = 400, how many bins, how far apart?</p><details><summary>Answer</summary>Nyquist = 11 025 Hz. 400/2 + 1 = 201 bins, spaced 22 050 / 400 = 55.1 Hz (the bin count depends only on n_fft; the spacing depends on sr).</details></div>
<div class="q"><p>4. How many spectrogram frames does a 2 s clip give with window 400, hop 160, no padding?</p><details><summary>Answer</summary>1 + ⌊(32 000 − 400)/160⌋ = 1 + 197 = 198.</details></div>
<div class="q"><p>5. Why can't sound use a V × d embedding table like text?</p><details><summary>Answer</summary>No finite vocabulary: no two 25 ms windows are identical, so there's nothing to index. The vector must be computed from the window by a function (conv layers), as a ViT does for image patches.</details></div>
<div class="q"><p>6. In Whisper's first conv layer, what are the input channels and what does the kernel slide over?</p><details><summary>Answer</summary>80 input channels, one per mel band; the kernel (size 3) slides over time frames.</details></div>
<div class="q"><p>7. "The spectrogram is a convolution." Explain in one sentence.</p><details><summary>Answer</summary>Each bin is a dot product of a 400-sample window with a fixed sine/cosine kernel, slid every 160 samples, i.e. a Conv1d with hand-written weights, followed by squaring.</details></div>
<div class="q"><p>8. Why does a speaker embedding not change when the same person says a different sentence, while the mean-pooled Wav2Vec2 vector does?</p><details><summary>Answer</summary>The speaker model was trained so that one voice maps close together whatever is said (it keeps pitch/timbre, discards content). Wav2Vec2 was trained to predict speech content, so its average depends on what was said (and was good enough to tell languages apart).</details></div>
"""

SCRIPT = r"""<script>
(() => {
const SR = 16000, NFFT = 400, HOP = 160, NB = 201, NMEL = 80;
const $ = id => document.getElementById(id);

// ---------- canvas helper: crisp on any screen, height from data-h
function setup(cv){ const dpr = window.devicePixelRatio || 1, w = cv.clientWidth || 860, h = +cv.dataset.h;
  cv.style.height = h + "px"; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  const c = cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h);
  c.font = "11px system-ui,sans-serif"; return [c, w, h]; }
function rng(s){ return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }

// ---------- the example clip: 1 s of synthetic "a - s - i"
let SEGS = [[0, .10, "silence"], [.10, .45, 'vowel "a"'], [.45, .62, '"s" (hiss)'], [.62, .95, 'vowel "i"'], [.95, 1.0, "silence"]];
function synth(){
  const N = SR, x = new Float32Array(N), r = rng(11);
  const ramp = (n, n0, n1) => Math.min(1, (n - n0) / 320, (n1 - n) / 320);
  function vowel(t0, t1, f0a, f0b, F, B, peak){
    const n0 = Math.round(t0 * SR), n1 = Math.round(t1 * SR), y = new Float32Array(n1 - n0), ph = new Float64Array(80);
    for (let n = n0; n < n1; n++){
      const f0 = f0a + (f0b - f0a) * (n - n0) / (n1 - n0); let s = 0;
      for (let k = 1; k < 80; k++){ const f = k * f0; if (f > 7600) break; ph[k] += 2 * Math.PI * f / SR;
        let A = 0; for (let j = 0; j < 3; j++){ const z = (f - F[j]) / B[j]; A += [1, .55, .3][j] / (1 + z * z); }
        s += A * Math.sin(ph[k]); }
      y[n - n0] = s * ramp(n, n0, n1); }
    let m = 0; y.forEach(v => m = Math.max(m, Math.abs(v))); for (let i = 0; i < y.length; i++) x[n0 + i] += peak * y[i] / m; }
  vowel(.10, .45, 150, 118, [730, 1090, 2440], [90, 110, 170], .7);
  vowel(.62, .95, 128, 165, [270, 2290, 3010], [60, 120, 180], .6);
  { const n0 = Math.round(.45 * SR), n1 = Math.round(.62 * SR); let a = 0, b = 0; const y = [];
    for (let n = n0; n < n1; n++){ const w = r() * 2 - 1; y.push(w - 2 * a + b); b = a; a = w; }
    let m = 0; y.forEach(v => m = Math.max(m, Math.abs(v))); y.forEach((v, i) => x[n0 + i] += .28 * v / m * ramp(n0 + i, n0, n1)); }
  for (let n = 0; n < N; n++) x[n] += (r() - .5) * .003;
  return x; }

// ---------- analysis: Hann, DFT (201 bins), mel (80, Slaney like librosa/Whisper), log, MFCC
const HANN = Float64Array.from({length: NFFT}, (_, n) => .5 - .5 * Math.cos(2 * Math.PI * n / NFFT));
const COS = new Float64Array(NB * NFFT), SIN = new Float64Array(NB * NFFT);
for (let k = 0; k < NB; k++) for (let n = 0; n < NFFT; n++){ COS[k * NFFT + n] = Math.cos(2 * Math.PI * k * n / NFFT); SIN[k * NFFT + n] = Math.sin(2 * Math.PI * k * n / NFFT); }
const hz2mel = f => f < 1000 ? f / (200 / 3) : 15 + Math.log(f / 1000) / (Math.log(6.4) / 27);
const mel2hz = m => m < 15 ? m * (200 / 3) : 1000 * Math.exp((m - 15) * Math.log(6.4) / 27);
const MELPTS = Array.from({length: NMEL + 2}, (_, i) => mel2hz(hz2mel(8000) * i / (NMEL + 1)));
const FB = [];   // [80][201] with Slaney area normalisation
for (let m = 0; m < NMEL; m++){ const lo = MELPTS[m], c = MELPTS[m + 1], hi = MELPTS[m + 2], row = new Float64Array(NB);
  for (let k = 0; k < NB; k++){ const f = k * SR / NFFT; row[k] = Math.max(0, Math.min((f - lo) / (c - lo), (hi - f) / (hi - c))) * 2 / (hi - lo); }
  FB.push(row); }
let X, A;   // X = current signal, A = analysis
function analyse(x){
  const T = 1 + Math.floor((x.length - NFFT) / HOP), P = [], M = [], L = [], C = [];
  for (let t = 0; t < T; t++){ const fr = new Float64Array(NFFT); for (let n = 0; n < NFFT; n++) fr[n] = x[t * HOP + n] * HANN[n];
    const p = new Float64Array(NB);
    for (let k = 0; k < NB; k++){ let re = 0, im = 0; const o = k * NFFT; for (let n = 0; n < NFFT; n++){ re += fr[n] * COS[o + n]; im -= fr[n] * SIN[o + n]; } p[k] = re * re + im * im; }
    P.push(p);
    const me = new Float64Array(NMEL); for (let m = 0; m < NMEL; m++){ let s = 0; const r = FB[m]; for (let k = 0; k < NB; k++) s += r[k] * p[k]; me[m] = s; } M.push(me); }
  // Whisper log-mel: log10, clip to max-8, (x+4)/4
  let mx = -1e9; M.forEach(me => me.forEach(v => mx = Math.max(mx, Math.log10(Math.max(v, 1e-10)))));
  M.forEach(me => L.push(Float64Array.from(me, v => (Math.max(Math.log10(Math.max(v, 1e-10)), mx - 8) + 4) / 4)));
  L.forEach(l => { const c = new Float64Array(13); for (let i = 0; i < 13; i++){ let s = 0; for (let m = 0; m < NMEL; m++) s += l[m] * Math.cos(Math.PI * i * (m + .5) / NMEL); c[i] = s; } C.push(c); });
  return {T, P, M, L, C}; }
function segAt(sec){ for (const s of SEGS) if (sec >= s[0] && sec < s[1]) return s[2]; return "silence"; }

// ---------- colour map (viridis-like) and audio playback
const STOPS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
function cmap(v){ v = Math.max(0, Math.min(1, v)) * 4; const i = Math.min(3, Math.floor(v)), f = v - i, a = STOPS[i], b = STOPS[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]; }
let actx = null;
function play(arr, sr){ try { actx = actx || new (window.AudioContext || window.webkitAudioContext)(); actx.resume();
  const b = actx.createBuffer(1, arr.length, sr); b.getChannelData(0).set(arr); const s = actx.createBufferSource(); s.buffer = b; s.connect(actx.destination); s.start(); } catch (e) { alert("Audio playback is not available here: " + e.message); } }
function axes(c, x0, y0, w, h){ c.strokeStyle = "#ccc"; c.beginPath(); c.moveTo(x0, y0 + h / 2); c.lineTo(x0 + w, y0 + h / 2); c.stroke(); }
const fmt = v => (v >= 0 ? " " : "") + v.toFixed(3);

// ---------- W1: whole clip + zoom to samples
function w1(){
  const pos = +$("w1pos").value;
  let [c, w, h] = setup($("w1a")); axes(c, 0, 0, w, h);
  c.fillStyle = "rgba(31,95,139,.15)"; c.fillRect(pos / SR * w, 0, Math.max(2, 320 / SR * w), h);
  c.strokeStyle = "#1f5f8b"; c.beginPath();
  for (let px = 0; px < w; px++){ let lo = 1, hi = -1; const a = Math.floor(px / w * SR), b = Math.floor((px + 1) / w * SR);
    for (let n = a; n < b; n++){ lo = Math.min(lo, X[n]); hi = Math.max(hi, X[n]); } c.moveTo(px, h / 2 - hi * h / 2.2); c.lineTo(px, h / 2 - lo * h / 2.2); }
  c.stroke(); c.fillStyle = "#555"; SEGS.forEach(s => c.fillText(s[2], s[0] * w + 3, 12));
  [c, w, h] = setup($("w1b")); axes(c, 0, 0, w, h);
  c.fillStyle = "#888"; c.fillText("+1", 2, 10); c.fillText("−1", 2, h - 3);
  c.strokeStyle = "#bbb"; c.beginPath(); for (let i = 0; i < 320; i++){ const xx = i / 319 * (w - 20) + 10, yy = h / 2 - X[pos + i] * h / 2.2; i ? c.lineTo(xx, yy) : c.moveTo(xx, yy); } c.stroke();
  c.fillStyle = "#1f5f8b"; for (let i = 0; i < 320; i++){ c.beginPath(); c.arc(i / 319 * (w - 20) + 10, h / 2 - X[pos + i] * h / 2.2, 1.8, 0, 7); c.fill(); }
  const vals = Array.from(X.slice(pos, pos + 8), fmt).join(", ");
  $("w1out").textContent = `x.shape = (16000,)      one sample = one number, shape ()\nwindow: x[${pos}:${pos + 320}] = 20 ms = 320 samples, time ${(pos / SR * 1000).toFixed(1)}–${((pos + 320) / SR * 1000).toFixed(1)} ms, inside: ${segAt(pos / SR)}\nfirst 8 values: [${vals}, …]\nas 16-bit integers: [${Array.from(X.slice(pos, pos + 4), v => Math.round(v * 32768)).join(", ")}, …]`; }

// ---------- W2: tone builder
function tone(f, a, harm, n){ let s = Math.sin(2 * Math.PI * f * n / SR); if (harm) s = (s + .6 * Math.sin(4 * Math.PI * f * n / SR) + .4 * Math.sin(6 * Math.PI * f * n / SR) + .25 * Math.sin(8 * Math.PI * f * n / SR)) / 2.25; return a * s; }
function w2(){
  const f = +$("w2f").value, a = +$("w2a").value / 100, harm = $("w2h").checked; $("w2fv").textContent = f + " Hz"; $("w2av").textContent = a.toFixed(2);
  const [c, w, h] = setup($("w2c")); axes(c, 0, 0, w, h); const view = 160;
  c.strokeStyle = "#bbb"; c.beginPath(); for (let px = 0; px <= w; px++){ const n = px / w * view, yy = h / 2 - tone(f, a, harm, n) * h / 2.2; px ? c.lineTo(px, yy) : c.moveTo(px, yy); } c.stroke();
  c.fillStyle = "#1f5f8b"; for (let n = 0; n < view; n++){ c.beginPath(); c.arc(n / view * w, h / 2 - tone(f, a, harm, n) * h / 2.2, 2, 0, 7); c.fill(); }
  $("w2out").textContent = `cycles in these 10 ms = ${f} × 0.010 = ${(f * .01).toFixed(1)}      samples per cycle = 16000 / ${f} = ${(SR / f).toFixed(1)}\nlargest |value| = ${a.toFixed(2)} (amplitude → loudness)      ${harm ? "harmonics at " + [2, 3, 4].map(k => k * f + " Hz").join(", ") + " (same pitch, different colour)" : "pure tone: a single frequency"}`; }

// ---------- W3: Nyquist and aliasing
function w3(){
  const f = +$("w3f").value, sr = +$("w3sr").value; $("w3fv").textContent = f + " Hz";
  const [c, w, h] = setup($("w3c")); axes(c, 0, 0, w, h); const dur = .002, fa = f - sr * Math.round(f / sr);
  c.strokeStyle = "#bbb"; c.beginPath(); for (let px = 0; px <= w; px++){ const t = px / w * dur, yy = h / 2 - Math.sin(2 * Math.PI * f * t) * h / 2.3; px ? c.lineTo(px, yy) : c.moveTo(px, yy); } c.stroke();
  c.strokeStyle = "#c0392b"; c.setLineDash([5, 4]); c.beginPath(); for (let px = 0; px <= w; px++){ const t = px / w * dur, yy = h / 2 - Math.sin(2 * Math.PI * fa * t) * h / 2.3; px ? c.lineTo(px, yy) : c.moveTo(px, yy); } c.stroke(); c.setLineDash([]);
  c.fillStyle = "#1f5f8b"; for (let n = 0; n <= dur * sr; n++){ const t = n / sr; c.beginPath(); c.arc(t / dur * w, h / 2 - Math.sin(2 * Math.PI * f * t) * h / 2.3, 3.2, 0, 7); c.fill(); }
  const ny = sr / 2, ok = f < ny;
  $("w3out").textContent = `sampling rate ${sr} → Nyquist limit ${ny} Hz      samples per cycle = ${(sr / f).toFixed(2)}\n` + (ok ? `${f} Hz < ${ny} Hz: the dots follow the real tone (dashed line = grey line).` : `${f} Hz > ${ny} Hz: too few samples per cycle. The dots trace a FAKE ${Math.abs(fa)} Hz wave (aliasing). After sampling, nothing can tell it apart from a real ${Math.abs(fa)} Hz tone.`); }

// ---------- W4: frames over the vowel onset
function w4(){
  const k = +$("w4k").value, s0 = 1600, view = 1600; $("w4kv").textContent = "t = " + k;
  const [c, w, h] = setup($("w4c")); const px = n => (n - s0) / view * w, top = 70;
  axes(c, 0, top, w, h - top); c.strokeStyle = "#1f5f8b"; c.beginPath();
  for (let i = 0; i < view; i++){ const xx = i / view * w, yy = top + (h - top) / 2 - X[s0 + i] * (h - top) / 2.2; i ? c.lineTo(xx, yy) : c.moveTo(xx, yy); } c.stroke();
  for (let j = k - 2; j <= k + 2; j++){ if (j < 10) continue; const a = j * HOP, row = j - k + 2;
    c.strokeStyle = j == k ? "#1f5f8b" : "#999"; c.lineWidth = j == k ? 2.5 : 1; c.strokeRect(px(a), 4 + row * 12, px(a + NFFT) - px(a), 9); c.lineWidth = 1;
    c.fillStyle = "#333"; c.fillText("t=" + j, Math.max(0, px(a) - 30), 12 + row * 12); }
  const a = k * HOP; c.fillStyle = "rgba(31,95,139,.13)"; c.fillRect(px(a), top, px(a + NFFT) - px(a), h - top);
  c.fillStyle = "rgba(180,83,42,.18)"; c.fillRect(px(a + HOP), top, px(a + NFFT) - px(a + HOP), h - top);
  $("w4out").textContent = `frame t=${k}: samples ${a} … ${a + 399} (400 samples) = ${(a / 16).toFixed(1)} … ${((a + 400) / 16).toFixed(1)} ms\nnext frame starts ${HOP} samples (10 ms) later → overlap with frame ${k + 1} = 240 samples (orange)\nframes in 1 s = 1 + ⌊(16000 − 400) / 160⌋ = ${A.T}`; }

// ---------- W5: one frame and its 201 bins
let gmaxdb = 0;
function w5(){
  const t = +$("w5k").value; $("w5kv").textContent = `t = ${t} (${(t * 10).toFixed(0)}–${(t * 10 + 25).toFixed(0)} ms)`;
  const [c, w, h] = setup($("w5c")); const h1 = 90, y2 = h1 + 18, h2 = h - y2 - 18;
  axes(c, 0, 0, w, h1); c.strokeStyle = "#1f5f8b"; c.beginPath();
  for (let n = 0; n < NFFT; n++){ const xx = n / NFFT * w, yy = h1 / 2 - X[t * HOP + n] * HANN[n] * h1 / 1.6; n ? c.lineTo(xx, yy) : c.moveTo(xx, yy); } c.stroke();
  c.fillStyle = "#555"; c.fillText("400 samples × Hann window", 4, 12);
  const db = Array.from(A.P[t], p => 10 * Math.log10(p + 1e-10)), lo = gmaxdb - 80;
  c.fillStyle = "#1f5f8b"; const bw = w / NB;
  db.forEach((d, k) => { const v = Math.max(0, (d - lo) / 80); c.fillRect(k * bw, y2 + h2 - v * h2, Math.max(1, bw - .4), v * h2); });
  c.strokeStyle = "#ccc"; c.strokeRect(0, y2, w, h2); c.fillStyle = "#555";
  for (let f = 0; f <= 8000; f += 1000){ const xx = f / 8000 * (w - 1); c.fillText(f / 1000 + "k", Math.min(xx, w - 14), y2 + h2 + 13); }
  c.fillText("power per bin (dB), 201 bins × 40 Hz", 4, y2 + 11);
  const peaks = []; for (let k = 2; k < NB - 1; k++) if (db[k] > db[k - 1] && db[k] >= db[k + 1] && db[k] > gmaxdb - 45) peaks.push([db[k], k]);
  peaks.sort((a, b) => b[0] - a[0]); const top = peaks.slice(0, 5).sort((a, b) => a[1] - b[1]);
  $("w5out").textContent = `frame ${t}: ${segAt((t * HOP + 200) / SR)}      A.P[${t}].shape = (201,)   bin k ↔ k × 40 Hz\n` +
    (top.length ? `strongest peaks: ${top.map(p => `bin ${p[1]} = ${p[1] * 40} Hz`).join(", ")}` : "no strong peaks (silence)"); }

// ---------- W6: spectrogram views
let view = "log";
function w6(){
  const [c, w, h] = setup($("w6c")); const T = A.T; let rows, data, label;
  if (view === "lin"){ rows = NB; data = A.P.map(p => Array.from(p)); label = "power |X|², linear scale"; }
  else if (view === "log"){ rows = NB; data = A.P.map(p => Array.from(p, v => 10 * Math.log10(v + 1e-10))); label = "power in dB (log), 201 bins"; }
  else if (view === "mel"){ rows = NMEL; data = A.L.map(l => Array.from(l)); label = "Whisper log-mel, 80 bands"; }
  else { rows = 13; data = A.C.map(l => Array.from(l)); label = "MFCC, first 13 DCT coefficients"; }
  let mn = 1e9, mx = -1e9; data.forEach(col => col.forEach(v => { mn = Math.min(mn, v); mx = Math.max(mx, v); }));
  if (view === "log") mn = Math.max(mn, mx - 80);
  const off = document.createElement("canvas"); off.width = T; off.height = rows; const oc = off.getContext("2d"), img = oc.createImageData(T, rows);
  for (let t = 0; t < T; t++) for (let r = 0; r < rows; r++){ const [R, G, B] = cmap((data[t][r] - mn) / (mx - mn || 1)), i = ((rows - 1 - r) * T + t) * 4; img.data[i] = R; img.data[i + 1] = G; img.data[i + 2] = B; img.data[i + 3] = 255; }
  oc.putImageData(img, 0, 0); c.imageSmoothingEnabled = false; const L = 40, H = h - 22; c.drawImage(off, L, 0, w - L, H);
  c.fillStyle = "#555"; c.fillText(view === "mfcc" ? "c0" : view === "mel" ? "band 0" : "0 Hz", 2, H - 2);
  c.fillText(view === "mfcc" ? "c12" : view === "mel" ? "band 79" : "8 kHz", 2, 10);
  for (let s = 0; s <= 10; s += 2){ const xx = L + s / 10 * (w - L - 1); c.fillText((s / 10).toFixed(1) + "s", Math.min(xx, w - 24), h - 6); }
  const t5 = +$("w5k").value; c.strokeStyle = "#fff"; c.setLineDash([3, 3]); const xx = L + (t5 + .5) / T * (w - L); c.beginPath(); c.moveTo(xx, 0); c.lineTo(xx, H); c.stroke(); c.setLineDash([]);
  $("w6out").textContent = `view: ${label}      shape = (${rows}, ${T})  = (rows, frames)\nwhite dashed line = the frame chosen in widget 5 (t = ${t5}). Click the image to move it.`; }

// ---------- W7: mel triangles
function w7(){
  const m = +$("w7m").value; $("w7mv").textContent = m;
  const [c, w, h] = setup($("w7c")); const H = h - 20, fx = f => f / 8000 * (w - 1);
  for (let k = 0; k < NB; k += 5){ c.strokeStyle = "#eee"; c.beginPath(); c.moveTo(fx(k * 40), 0); c.lineTo(fx(k * 40), H); c.stroke(); }
  for (let j = 0; j < NMEL; j++){ const lo = MELPTS[j], ce = MELPTS[j + 1], hi = MELPTS[j + 2];
    c.strokeStyle = j === m ? "#b4532a" : (j % 2 ? "#9db6cc" : "#c9d6e2"); c.lineWidth = j === m ? 2.5 : 1;
    c.beginPath(); c.moveTo(fx(lo), H); c.lineTo(fx(ce), 12); c.lineTo(fx(hi), H); c.stroke(); }
  c.lineWidth = 1; c.fillStyle = "#555"; for (let f = 0; f <= 8000; f += 1000) c.fillText(f / 1000 + "k", Math.min(fx(f), w - 14), h - 4);
  const lo = MELPTS[m], hi = MELPTS[m + 2], nb = FB[m].filter(v => v > 0).length;
  $("w7out").textContent = `mel band ${m}: covers ${lo.toFixed(0)}–${hi.toFixed(0)} Hz (width ${(hi - lo).toFixed(0)} Hz), centre ${MELPTS[m + 1].toFixed(0)} Hz, sums ${nb} of the 201 bins\nfilterbank matrix shape (80, 201):  mel(80, T) = FB(80, 201) @ power(201, T)`; }

// ---------- W8: Wav2Vec2 conv stack receptive field
const K = [10, 3, 3, 3, 3, 2, 2], S = [5, 2, 2, 2, 2, 2, 2];
function w8(){
  const t = +$("w8t").value; $("w8tv").textContent = t;
  const lens = [SR], cs = [1], rf = [1]; for (let i = 0; i < 7; i++){ lens.push(Math.floor((lens[i] - K[i]) / S[i]) + 1); cs.push(cs[i] * S[i]); rf.push(rf[i] + (K[i] - 1) * cs[i]); }
  const ranges = [[t, t]]; for (let i = 6; i >= 0; i--){ const [a, b] = ranges[0]; ranges.unshift([a * S[i], b * S[i] + K[i] - 1]); }
  const v0 = t * 320 - 800, vw = 2000, [c, w, h] = setup($("w8c")); const L = 150, W = w - L, px = n => L + (n - v0) / vw * W, rowH = (h - 10) / 8;
  for (let i = 0; i <= 7; i++){ const y = 4 + (7 - i) * rowH, hh = rowH - 8;
    c.fillStyle = "#333"; c.fillText(i === 0 ? "input samples (16000)" : `conv${i} k${K[i - 1]} s${S[i - 1]} → ${lens[i]}`, 4, y + hh / 2 + 4);
    if (i === 0){ c.strokeStyle = "#1f5f8b"; c.beginPath(); for (let n = Math.max(0, v0); n < Math.min(SR, v0 + vw); n++){ const xx = px(n), yy = y + hh / 2 - X[n] * hh / 1.6; n === Math.max(0, v0) ? c.moveTo(xx, yy) : c.lineTo(xx, yy); } c.stroke();
      c.fillStyle = "rgba(230,126,34,.25)"; c.fillRect(px(ranges[0][0]), y, px(ranges[0][1] + 1) - px(ranges[0][0]), hh); continue; }
    for (let j = Math.max(0, Math.floor(v0 / cs[i]) - 1); j < Math.min(lens[i], (v0 + vw) / cs[i] + 1); j++){
      const x0 = px(j * cs[i]), x1 = px((j + 1) * cs[i]); if (x1 < L) continue; const on = j >= ranges[i][0] && j <= ranges[i][1];
      c.fillStyle = on ? "#e67e22" : "#dfe6ee"; c.fillRect(Math.max(L, x0), y, Math.max(1, x1 - Math.max(L, x0) - (cs[i] >= 20 ? 1 : 0)), hh); } }
  $("w8out").textContent = `output vector t=${t} (of ${lens[7]}) ← input samples ${ranges[0][0]} … ${ranges[0][1]}  = ${ranges[0][1] - ranges[0][0] + 1} samples = ${(t * 20).toFixed(0)}–${(t * 20 + 25).toFixed(0)} ms\nreceptive field after each layer: ${rf.slice(1).join(" → ")} samples      total stride: ${cs.slice(1).join(" → ")}\nlengths for 1 s: ${lens.join(" → ")}      each position carries 512 channels → (49, 512) → Linear → (49, 768)`; }

function e2e(){ $("e2eout").textContent = `computed on this page's clip:\nx               (${X.length},)\nframes          (${A.T}, 400)        T = 1 + ⌊(N − 400)/160⌋ (Whisper pads edges → 100 per second)\npower |X|²      (201, ${A.T})\nmel             (80, ${A.T})\nlog-mel         (80, ${A.T})        values ${Math.min(...A.L.flatMap(l => Array.from(l))).toFixed(2)} … ${Math.max(...A.L.flatMap(l => Array.from(l))).toFixed(2)} after Whisper's scaling\nMFCC            (13, ${A.T})\nWav2Vec2 CNN    (49, 512) → (49, 768)`; }

function all(){ [w1, w2, w3, w4, w5, w6, w7, w8, e2e].forEach(f => { try { f(); } catch (e) { console.error(e); } }); }
function load(x, segs){ X = x; if (segs) SEGS = segs; A = analyse(X);
  gmaxdb = -1e9; A.P.forEach(p => p.forEach(v => gmaxdb = Math.max(gmaxdb, 10 * Math.log10(v + 1e-10)))); all(); }

// ---------- wiring
["w1pos"].forEach(id => $(id).oninput = w1); $("w1play").onclick = () => play(X, SR);
["w2f", "w2a", "w2h"].forEach(id => $(id).oninput = w2);
$("w2play").onclick = () => { const f = +$("w2f").value, a = +$("w2a").value / 100, h = $("w2h").checked; play(Float32Array.from({length: SR}, (_, n) => tone(f, a, h, n) * Math.min(1, n / 400, (SR - n) / 400)), SR); };
["w3f", "w3sr"].forEach(id => $(id).oninput = w3); $("w4k").oninput = w4;
$("w5k").oninput = () => { w5(); w6(); }; $("w7m").oninput = w7; $("w8t").oninput = w8;
document.querySelectorAll("#w6 button[data-v]").forEach(b => b.onclick = () => { view = b.dataset.v; document.querySelectorAll("#w6 button[data-v]").forEach(x => x.classList.toggle("on", x === b)); w6(); });
$("w6c").onclick = e => { const r = $("w6c").getBoundingClientRect(), L = 40, t = Math.floor((e.clientX - r.left - L) / (r.width - L) * A.T); if (t >= 0 && t < A.T){ $("w5k").value = t; w5(); w6(); } };
$("synthb").onclick = () => load(synth(), [[0, .10, "silence"], [.10, .45, 'vowel "a"'], [.45, .62, '"s" (hiss)'], [.62, .95, 'vowel "i"'], [.95, 1.0, "silence"]]);
$("mic").onclick = async () => {
  const out = $("w6out");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({audio: true}); const rec = new MediaRecorder(stream), chunks = [];
    rec.ondataavailable = e => chunks.push(e.data); rec.start(); $("mic").textContent = "● recording… speak now"; $("mic").classList.add("on");
    await new Promise(r => setTimeout(r, 1400)); rec.stop(); await new Promise(r => rec.onstop = r); stream.getTracks().forEach(t => t.stop());
    $("mic").textContent = "● record 1 s of your voice"; $("mic").classList.remove("on");
    const buf = await new (window.AudioContext || window.webkitAudioContext)().decodeAudioData(await new Blob(chunks).arrayBuffer());
    const off = new OfflineAudioContext(1, Math.ceil(buf.duration * SR), SR), src = off.createBufferSource(); src.buffer = buf; src.connect(off.destination); src.start();
    const y = (await off.startRendering()).getChannelData(0);
    // keep the loudest 1 s, scale the peak to 0.8 (as a recorder's level control would)
    let best = 0, bestE = -1; for (let s = 0; s + SR <= y.length; s += 800){ let e = 0; for (let n = s; n < s + SR; n += 4) e += y[n] * y[n]; if (e > bestE){ bestE = e; best = s; } }
    const x = new Float32Array(SR); x.set(y.subarray(best, best + SR)); let m = 1e-9; x.forEach(v => m = Math.max(m, Math.abs(v))); for (let i = 0; i < SR; i++) x[i] = x[i] / m * .8;
    load(x, [[0, 1.01, "your voice"]]); out.textContent = "Your recording is now the clip in every widget on this page. " + out.textContent;
  } catch (e) { out.textContent = "Could not record: " + e.message + ". The example clip is still loaded."; $("mic").textContent = "● record 1 s of your voice"; $("mic").classList.remove("on"); }
};
let rt; window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(all, 200); });
load(synth());
})();
</script>"""

open("../concepts.html", "w").write(render("Concepts: how sound becomes vectors", "From air pressure to the transformer · samples, frequency, Nyquist, frames, bins, spectrogram, mel, log, MFCC, convolution, embeddings · live widgets", CSS + body + SCRIPT, toc,
     home="index.html", footer="DLP · Quiz 2 · Concepts · all widgets compute in your browser; nothing is uploaded"))
print("ok")
