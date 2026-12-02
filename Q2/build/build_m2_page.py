from page import render

toc = [("terms","Terms, defined first"),("task","The task and the pipeline"),("seg","Step 1–2: VAD and segmentation"),("emb","Step 3: speaker embeddings"),
       ("clu","Step 4: clustering"),("merge","Step 5: label, merge, score"),("fail","Failure modes (the quiz's favourite)"),("lecture","The lecture notebook, line by line"),
       ("pairs","Confusable pairs"),("num","Numericals (worked)"),("edge","Edge cases"),("quiz","Past-paper questions")]

body = r"""
<p class="lead">Diarization answers "who spoke when?" without knowing who the speakers are. (In general you may not know how many there are either; in this course the number of speakers is <b>given</b>, e.g. <code>n_clusters=2</code>.) It is an <em>unsupervised</em> problem solved with a <em>supervised</em> ingredient: a speaker-embedding network that was trained to tell voices apart. The rest is distances and clustering, which is why old-fashioned machine learning (cosine similarity, agglomerative clustering, dendrograms) shows up in the quiz.</p>

<h2 id="terms">1. Terms, defined first</h2>
<dl class="terms">
<dt>diarization</dt><dd>Splitting an audio recording into segments and labelling each with an anonymous speaker id (SPEAKER 1, SPEAKER 2…).</dd>
<dt>speaker identification</dt><dd>Different task: given a known set of enrolled voices, decide <em>which named person</em> is speaking.</dd>
<dt>speaker verification</dt><dd>Is this the person they claim to be? One-to-one comparison of embeddings.</dd>
<dt>VAD</dt><dd>Voice Activity Detection: for each short frame, speech or not-speech. Removes silence/music before clustering.</dd>
<dt>segment</dt><dd>A time range (start, end) of the recording assumed to contain one speaker.</dd>
<dt>speaker embedding</dt><dd>Fixed-length vector encoding voice identity, produced from a segment of any length.</dd>
<dt>x-vector</dt><dd>A speaker embedding from a TDNN trained for speaker classification (2018). SpeechBrain's <code>spkrec-xvect-voxceleb</code>: 512-d.</dd>
<dt>ECAPA-TDNN</dt><dd>An improved x-vector architecture (channel attention, multi-scale). <code>spkrec-ecapa-voxceleb</code>: 192-d.</dd>
<dt>TDNN</dt><dd>Time-Delay Neural Network: 1-D convolutions over time, the backbone of x-vector systems.</dd>
<dt>VoxCeleb</dt><dd>Large celebrity-interview dataset used to train speaker embedding models.</dd>
<dt>cosine similarity</dt><dd>cos θ between two vectors: 1 = same direction. Cosine <em>distance</em> = 1 − similarity.</dd>
<dt>clustering</dt><dd>Grouping vectors by similarity without labels.</dd>
<dt>agglomerative (hierarchical) clustering</dt><dd>Start with one cluster per item, repeatedly merge the closest pair of clusters.</dd>
<dt>linkage</dt><dd>The rule for "distance between two clusters": single, complete, average, ward.</dd>
<dt>dendrogram</dt><dd>The merge tree drawn with merge distance on the vertical axis. Cut it horizontally to get clusters.</dd>
<dt>spectral clustering</dt><dd>Clustering via eigenvectors of the similarity graph; common in modern diarization. Mentioned as an alternative.</dd>
<dt>DER</dt><dd>Diarization Error Rate = (missed speech + false alarm + speaker confusion) / total speech time.</dd>
<dt>alignment / merging</dt><dd>Mapping speaker labels onto transcript segments and joining consecutive same-speaker segments.</dd>
</dl>

<h2 id="task">2. The task and the pipeline</h2>
<div class="diagram"><div class="flow">
<span>audio</span><i>→</i><span>① VAD: drop non-speech</span><i>→</i><span>② segment (Whisper timestamps or fixed windows)</span><i>→</i><span>③ embed each segment (ECAPA → 192-d)</span><i>→</i><span>④ cluster embeddings (AHC, K speakers)</span><i>→</i><span>⑤ label segments, merge, align with text</span>
</div></div>
<div class="box analogy"><b class="tag">Analogy</b>You are handed a box of unlabeled voice-mail snippets from a meeting and asked to sort them into piles, one pile per person, without knowing the people. You can't read names, but you have a good ear: you hold two snippets up and judge "same voice / different voice". Sorting by repeatedly merging the most similar piles is agglomerative clustering. Your ear is the embedding model. Throwing out snippets that are just hold music is VAD.</div>
<p>Essential components (asked in 2025T1 Q191, 2025T3 Q207, 2026T1 Q8, 2026T2 Q3): <b>VAD/segmentation, embedding extraction, a distance measure, clustering, and alignment/merging</b>. <b>Not</b> essential: speech-to-text (nice to have for a transcript; the lecture uses it only to get segment boundaries), language identification, TTS, POS tagging, NER.</p>

<h2 id="seg">3. Steps 1–2: VAD and segmentation</h2>
<p><b>VAD</b> classifies ~30 ms frames as speech/non-speech. Simplest: energy threshold (the notebook does this). Real: small neural nets (silero-vad, pyannote). Why it matters: a "silence" segment has a meaningless embedding that lands anywhere in the cluster space and pollutes the merge order.</p>
<p><b>Segmentation</b> turns the speech regions into chunks to embed. The lecture reuses <b>Whisper's segment timestamps</b> (it breaks at pauses and you get the text for free). Alternatives: fixed windows (1–2 s, 50 % overlap) or a learned change-point detector. Trade-off: longer segments give more reliable embeddings but may straddle a speaker change; shorter segments give clean boundaries but noisy embeddings.</p>
<div class="box trap"><b class="tag">Trap</b>Whisper does <b>not</b> perform diarization and does not assign speaker labels (2025T1 Q189–190, 2026T1 Q9). It provides transcription and word/segment timestamps that the pipeline later aligns with cluster labels. If labels change mid-sentence, the cause is in segmentation/embeddings/clustering, not in Whisper's words.</div>

<h2 id="emb">4. Step 3: speaker embeddings</h2>
<p>The embedding network was trained as a <em>classifier</em> over thousands of VoxCeleb speakers. After training, the classification head is thrown away; the layer before it is the embedding. Because it had to separate thousands of voices, that layer encodes voice identity and suppresses content (what was said) and channel.</p>
<pre><code>from speechbrain.inference.speaker import EncoderClassifier     # (older: speechbrain.pretrained)
ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": device})
wave, sr = torchaudio.load("meeting.wav")            # (channels, N) — must be 16 kHz mono
seg = wave[:, int(s*sr):int(e*sr)].to(device)        # (1, n)
with torch.no_grad():
    emb = ecapa.encode_batch(seg)                    # (1, 1, 192)
emb = emb.squeeze().cpu().numpy()                    # (192,)</code></pre>
<p>Input facts (2026T2 Q4): trained on <b>single-channel 16 kHz</b>; accepts <b>variable-length</b> input and returns a fixed-size vector; you do <b>not</b> extract MFCCs yourself (the model computes filterbanks internally). Input shape (batch, samples); a stereo (2, N) tensor is read as a batch of two and yields two embeddings (2026T2 Q16).</p>
<p>Good practice (2026T1 Q10): move model and tensors with <code>.to(device)</code>, normalise waveforms, batch segments when you can, use <code>torch.no_grad()</code>. Never pass text tokens to a speaker encoder.</p>

<h2 id="clu">5. Step 4: clustering</h2>
<p>We have one 192-d vector per segment and no labels. <b>Agglomerative hierarchical clustering (AHC)</b>: each segment starts as its own cluster; at every step merge the two closest clusters; stop when K clusters remain (K known) or when the closest pair is farther than a threshold (K unknown). The merge history is the dendrogram.</p>
<table><tr><th>Linkage</th><th>Cluster distance =</th><th>Behaviour</th></tr>
<tr><td>single</td><td>min over pairs</td><td>chaining; one noisy segment can bridge two speakers</td></tr>
<tr><td>complete</td><td>max over pairs</td><td>tight, equal-size clusters; sensitive to outliers</td></tr>
<tr><td>average</td><td>mean over pairs</td><td>balanced; the usual partner of cosine distance</td></tr>
<tr><td>ward</td><td>increase in total within-cluster variance</td><td>sklearn's <b>default</b>; requires euclidean</td></tr></table>
<p>"Web linkage" and "hierarchical linkage" are not things (2026T2 Q20): <em>hierarchical</em> is the name of the whole method, not a linkage.</p>
<h3>Cosine (the quiz's words) vs ward/euclidean (the lecture's code)</h3>
<p>2025T3 Q200 keys "compare the <b>cosine distance</b> between embeddings and merge the closest", yet the lecture calls <code>AgglomerativeClustering(n_clusters=2)</code>, which is ward + <b>euclidean</b>. They agree once the embeddings are L2-normalised (length 1): then ‖a − b‖² = 2 − 2·cos(a, b), so "closest in euclidean" and "closest in cosine" pick the same pairs. Voice identity lives in the <em>direction</em> of the vector, not its length, which is why cosine is the natural measure.</p>
<h3>Other clustering algorithms (live session)</h3>
<table><tr><th>Algorithm</th><th>Needs K?</th><th>Idea</th><th>When</th></tr>
<tr><td>Agglomerative (AHC)</td><td>K <em>or</em> a distance threshold</td><td>bottom-up merging; dendrogram</td><td>the lecture's choice</td></tr>
<tr><td>k-means</td><td>yes</td><td>K centroids; assign each point to the nearest, move centroids, repeat</td><td>K known, roughly round clusters</td></tr>
<tr><td>DBSCAN</td><td>no (needs <code>eps</code>, <code>min_samples</code>)</td><td>a cluster = a dense region; points in sparse areas get label <b>−1</b> (noise)</td><td>K unknown; also flags odd segments (noise, overlap)</td></tr>
<tr><td>Spectral</td><td>yes (usually)</td><td>cluster the eigenvectors of the similarity graph</td><td>common in research diarization systems</td></tr></table>
<pre><code>from sklearn.cluster import AgglomerativeClustering
labels = AgglomerativeClustering(n_clusters=2).fit_predict(E)                         # lecture: ward + euclidean
labels = AgglomerativeClustering(n_clusters=2, metric="cosine", linkage="average").fit_predict(E)   # cosine version
labels = AgglomerativeClustering(n_clusters=None, distance_threshold=0.7, metric="cosine", linkage="average").fit_predict(E)  # K unknown</code></pre>
<div class="box trick"><b class="tag">Memory trick</b>Linkages: <b>S</b>ingle, <b>C</b>omplete, <b>A</b>verage, <b>W</b>ard → "<b>SCAW</b>": the four ways to measure how far apart two <i>flocks</i> are.</div>

<h2 id="merge">6. Step 5: label, merge, score</h2>
<p>Each segment gets <code>SPEAKER {label+1}</code>. Consecutive segments with the same label are merged into one row with start, end, concatenated text (the lecture's <code>objects</code> loop). For video, the lecture overlays the label with moviepy; that part is presentation, not diarization.</p>
<p>Scoring: <b>DER</b> adds three kinds of time: speech the system missed, non-speech it called speech, and speech given the wrong speaker (after the best mapping of anonymous labels to true speakers). The notebook computes the last term only, on a synthetic file where the truth is known.</p>

<h2 id="fail">7. Failure modes (the quiz's favourite)</h2>
<table><tr><th>Symptom</th><th>Most likely cause</th><th>Fix</th></tr>
<tr><td>One speaker's turn is split into SPEAKER 1 / 3 / 5 while the words are right</td><td>That speaker's embeddings landed far apart. Two keyed causes: <b>segments too short</b> → noisy embeddings (2025T1 Q189); <b>voice changed pitch/tone a lot</b> → very different x-vectors (2025T2 Q339). Also possible: K set too high.</td><td>Longer segments / merge adjacent short ones; set K correctly or use a threshold; smooth labels over time.</td></tr>
<tr><td>Labels flip mid-sentence at odd times</td><td>Whisper timestamps and diarization segments do not line up</td><td>Align on overlap; use word-level timestamps.</td></tr>
<tr><td>Two speakers merged into one</td><td>Similar voices, K too low, poor-quality or very short audio</td><td>Better embedding model; threshold tuning; longer context.</td></tr>
<tr><td>A "speaker" that is just silence/music</td><td>No VAD</td><td>Add VAD before embedding.</td></tr>
<tr><td>Wrong words but right speakers</td><td>ASR problem, not diarization</td><td>Bigger Whisper, language set correctly.</td></tr></table>
<p>Not a cause: "the transcription model misrecognised words" (text errors do not affect embeddings), "Whisper assigns labels randomly" (it assigns none), "low sampling rate confused Whisper" (the text is fine, so Whisper is fine), "too <em>few</em> clusters" (that merges people; it cannot split one person).</p>
<div class="box trick"><b class="tag">Memory trick</b>Symptom direction tells you the cause direction. <b>One person → many labels</b>: embeddings too spread out (short segments, changing voice) or K too high. <b>Many people → one label</b>: embeddings too close (similar voices) or K too low.</div>

<h2 id="lecture">8. The lecture notebook, line by line</h2>
<table><tr><th>Cell</th><th>What it does</th></tr>
<tr><td><code>ffmpeg -i in.mp3 -ar 16000 -ac 1 -c:a pcm_s16le out.wav</code></td><td>Convert to 16 kHz, mono, 16-bit PCM: what both Whisper and ECAPA expect.</td></tr>
<tr><td><code>audio_data, sr = torchaudio.load(...)</code>; <code>if shape[0] &gt; 1: mean(dim=0, keepdim=True)</code></td><td>(channels, N); force mono.</td></tr>
<tr><td><code>whisper.load_model("base").transcribe(file, task="transcribe", language="en", beam_size=5, best_of=5)</code></td><td>OpenAI whisper package. Returns <code>segments</code> with start/end/text. <code>beam_size</code> improves decoding, never guarantees accuracy.</td></tr>
<tr><td><code>EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb")</code></td><td>Load ECAPA; 192-d.</td></tr>
<tr><td>loop: slice waveform by segment → <code>encode_batch</code> → <code>embeddings[i]</code></td><td>One embedding per Whisper segment; matrix (n_segments, 192).</td></tr>
<tr><td><code>shc.dendrogram(shc.linkage(embeddings, method="ward"))</code></td><td>Visualise the merge tree.</td></tr>
<tr><td><code>AgglomerativeClustering(n_clusters=2).fit(embeddings)</code>; <code>.labels_</code></td><td>Ward/euclidean; K fixed to 2.</td></tr>
<tr><td>merge loop → <code>pd.DataFrame</code></td><td>Consecutive same-speaker segments joined.</td></tr></table>

<h2 id="pairs">9. Confusable pairs</h2>
<div class="pair"><div><h4>Diarization</h4>Who spoke when; anonymous labels; unsupervised clustering.</div><div><h4>Speaker identification</h4>Which enrolled person; supervised classification against known embeddings.</div></div>
<div class="pair"><div><h4>ECAPA (<code>spkrec-ecapa-voxceleb</code>)</h4>192-d. Week 6 diarization.</div><div><h4>x-vector (<code>spkrec-xvect-voxceleb</code>)</h4>512-d. Week 8 SpeechT5 speaker conditioning.</div></div>
<div class="pair"><div><h4>Cosine similarity</h4>High = same speaker. Range −1…1.</div><div><h4>Cosine distance</h4>1 − similarity. Low = same speaker. What <code>metric="cosine"</code> uses.</div></div>
<div class="pair"><div><h4>Segmentation</h4>Where to cut (time boundaries).</div><div><h4>Clustering</h4>Which cuts belong to the same voice.</div></div>
<div class="pair"><div><h4>Whisper's role</h4>Text + timestamps. Optional.</div><div><h4>Embedding model's role</h4>Voice identity vectors. Required.</div></div>

<h2 id="num">10. Numericals (worked)</h2>
<table><tr><th>Question</th><th>Working</th><th>Answer</th></tr>
<tr><td>Memory for 200 speakers × 15 segments × 512-d float32 (2025T3 Q214)</td><td>3000 × 512 × 4 B = 6 144 000 B / 1 048 576</td><td>5.86 → <b>6 MB</b></td></tr>
<tr><td>x-vector (512-d), one per speaker, 100 speakers (2025T1 Q194)</td><td>100 × 512</td><td><b>51 200</b> values</td></tr>
<tr><td>150 speakers × 20 segments, one 512-d x-vector per segment (2025T2 Q344)</td><td>3 000 × 512</td><td><b>1 536 000</b> values (asked in values, not bytes)</td></tr>
<tr><td>Embedding matrix for 37 Whisper segments with ECAPA</td><td>rows × dim</td><td>(37, 192)</td></tr>
<tr><td>Number of merges AHC performs to go from n segments to K clusters</td><td>n − K</td><td>e.g. 37 − 2 = 35</td></tr>
<tr><td>Pairwise distances computed for n segments</td><td>n(n−1)/2</td><td>37 → 666</td></tr>
<tr><td>Embedding memory in Q214 if ECAPA (192-d) were used instead</td><td>3000 × 192 × 4 / 1 048 576</td><td>2.2 MB</td></tr></table>

<h2 id="edge">11. Edge cases</h2>
<ul><li>Overlapping speech (two people at once): single-label AHC cannot represent it; modern end-to-end diarization (EEND) can.</li>
<li>K = 1 (monologue): with <code>n_clusters=2</code> AHC will still split it; use a threshold.</li>
<li>Segments shorter than ~0.5 s: embeddings unreliable; most systems drop or merge them.</li>
<li>Different microphones/channels per speaker make clustering <em>easier</em> (channel leaks into embeddings), but the same speaker on two channels may split.</li>
<li>Embeddings should be L2-normalised before euclidean/ward clustering; otherwise cosine and euclidean orderings differ.</li></ul>

<h2 id="quiz">12. Past-paper questions on this module</h2>
<div class="q"><span class="src">2025T3 Q200 · 3 marks</span><p>Primary role of agglomerative clustering in an embedding-based pipeline?</p><details><summary>Answer</summary>Compare the (cosine) distance between segment embeddings and iteratively merge the closest until the target number of speakers is reached.</details></div>
<div class="q"><span class="src">2025T2 Q339 · 3 marks</span><p>One speaker's segments broken into many with different labels (SPEAKER 1, 3, 5); transcript perfect. Most likely cause? Options: too few clusters; inaccurate Whisper timestamps; low sampling rate; voice changed pitch/tone a lot.</p><details><summary>Answer</summary>Keyed: <b>the speaker's voice changed pitch and tone significantly, so the embedding model produced very different x-vectors for the same person.</b> Too few clusters would merge people (opposite symptom); the perfect transcript rules out timestamp and sampling-rate problems. ("Segments too short" is the same mechanism but was not an option here; it is the answer in 2025T1 Q189.)</details></div>
<div class="q"><span class="src">2025T1 Q189 · 3 marks (MSQ)</span><p>Definite causes of speaker labels changing mid-sentence?</p><details><summary>Answer</summary>Segments too short → clustering misclassifies; timestamps from Whisper not aligned with the diarization output. Not: "Whisper assigns random labels", not: misrecognised words.</details></div>
<div class="q"><span class="src">2025T1 Q191 / 2025T3 Q207 / 2026T1 Q8 / 2026T2 Q3 · MSQ</span><p>Essential components?</p><details><summary>Answer</summary>VAD/segmentation, speaker-embedding extraction (x-vector/ECAPA), similarity/distance computation, clustering (AHC/spectral), alignment and merging. Not: STT (optional), LID, TTS, POS, NER.</details></div>
<div class="q"><span class="src">2025T1 Q194 · 2025T2 Q344 · 2025T3 Q214</span><p>Embedding counts: 100 speakers × 512; 150 × 20 segments × 512; 200 × 15 × 512 × 4 bytes in MB.</p><details><summary>Answer</summary><b>51 200</b> values; <b>1 536 000</b> values; 6 144 000 B / 1 048 576 = 5.86 → <b>6 MB</b>. Read the unit: values or bytes, MB = 1024².</details></div>
<div class="q"><span class="src">2026T1 Q9 · 4 marks (MSQ)</span><p>How can Whisper be used inside a diarization pipeline?</p><details><summary>Answer</summary>As the ASR backend for transcription, and to provide timestamps for aligning speaker segments. Not as the clustering algorithm, not as the embedding extractor.</details></div>
<div class="q"><span class="src">2026T2 Q4 · 3 marks (MSQ)</span><p>Expected input of <code>speechbrain/spkrec-ecapa-voxceleb</code>?</p><details><summary>Answer</summary>Mono, 16 kHz, variable-length input → fixed-size embedding. You do <em>not</em> hand-extract MFCCs.</details></div>
<div class="q"><span class="src">2026T2 Q20 · 2 marks (MSQ)</span><p>Possible linkages in agglomerative clustering?</p><details><summary>Answer</summary>Ward, single (also complete, average). Not "web", not "hierarchical".</details></div>
<div class="q"><span class="src">2026T1 Q10 · 4 marks (MSQ)</span><p>Recommended practices with SpeechBrain + PyTorch?</p><details><summary>Answer</summary><code>.to(device)</code>, normalise waveforms, batch the segments, <code>torch.no_grad()</code>. Never pass text tokens to the speaker encoder.</details></div>
<div class="box nb">Now run <b>M2_speaker_diarization.ipynb</b>. The two cells to stare at: the cosine-similarity checkerboard (2.5) and the short-segment failure table (2.8). Those are the quiz, made visible.</div>
"""
open("../pages/M2_diarization.html","w").write(render("Module 2 · Speaker diarization","DLP Quiz 2 prep · Week 6 · pairs with M2_speaker_diarization.ipynb", body, toc))
print("ok")
