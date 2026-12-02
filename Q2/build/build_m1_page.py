from page import render

toc = [("terms","Terms, defined first"),("task","The task and the recipe"),("w2v","Wav2Vec2: what is inside"),("pretrain","How Wav2Vec2 was pre-trained"),
       ("procmodel","Processor vs Model"),("pool","Pooling: variable T → fixed vector"),("head","The lecture's CNN head, shape by shape"),
       ("train","The training loop (viva drill)"),("factors","What hurts language ID"),("pairs","Confusable pairs"),("num","Numericals (worked)"),("edge","Edge cases"),("quiz","Past-paper questions")]

body = r"""
<p class="lead">Week 5 teaches one pattern that the rest of the course reuses: take a big pre-trained speech encoder, freeze it, turn its output into one vector per clip, and put a small classifier on top. The example task is "which language is being spoken?". Everything in this module is that pattern plus the shapes.</p>

<h2 id="terms">1. Terms, defined first</h2>
<dl class="terms">
<dt>language identification (LID)</dt><dd>Classify an audio clip into one of K languages. One label per clip.</dd>
<dt>self-supervised learning</dt><dd>Training without human labels: the data supplies its own target (here: hide part of the audio, predict what was hidden).</dd>
<dt>quantised representation</dt><dd>Each CNN output vector snapped to the nearest entry of a small learned codebook, giving a discrete "speech unit". Used as the target in Wav2Vec2 pre-training.</dd>
<dt>contrastive loss</dt><dd>"Pick the right one from a line-up": the model must score the true target higher than several distractors.</dd>
<dt>pre-trained model</dt><dd>A network already trained on a huge dataset for a generic objective. We reuse its weights.</dd>
<dt>feature extraction (transfer learning sense)</dt><dd>Run the frozen pre-trained model, keep its outputs as features, train only a small model on them.</dd>
<dt>frozen</dt><dd>Weights are not updated. Achieved with <code>torch.no_grad()</code> at extraction time or <code>requires_grad=False</code>.</dd>
<dt>Wav2Vec2</dt><dd>Facebook's self-supervised speech encoder (2020). Raw waveform in, one 768-d vector every 20 ms out.</dd>
<dt>feature encoder</dt><dd>The CNN at the front of Wav2Vec2: 7 conv layers, total stride 320, turns 16 000 samples/s into 50 vectors/s.</dd>
<dt>Transformer encoder</dt><dd>The 12 self-attention layers after the CNN that mix information across time ("context").</dd>
<dt>hidden state</dt><dd>The output vector of a layer. <code>last_hidden_state</code> has shape (batch, T, 768).</dd>
<dt>T (time steps / frames)</dt><dd>Number of output vectors ≈ samples / 320. 1 s → 49.</dd>
<dt>pooling</dt><dd>Collapsing the T axis into one vector: mean, max, etc.</dd>
<dt>embedding</dt><dd>Any fixed-size vector that represents an object (a clip, a speaker, a word).</dd>
<dt>logits</dt><dd>The raw scores a classifier outputs, one per class, before softmax.</dd>
<dt>softmax</dt><dd>Turns logits into probabilities that sum to 1.</dd>
<dt>cross-entropy loss</dt><dd>−log(probability of the true class). PyTorch's <code>CrossEntropyLoss</code> takes logits directly.</dd>
<dt>Conv1d</dt><dd>A convolution that slides along one axis. Shape (batch, channels, length).</dd>
<dt>max_pool1d(2)</dt><dd>Halves the length axis by keeping the max of each pair.</dd>
<dt>Dataset / DataLoader</dt><dd>PyTorch's way to index examples and batch them with shuffling.</dd>
<dt>code-switching</dt><dd>A speaker mixing two languages inside one utterance.</dd>
</dl>

<h2 id="task">2. The task and the recipe</h2>
<div class="diagram"><div class="flow">
<span>waveform (N,)</span><i>→</i><span>Processor: normalise, pad → (1, N)</span><i>→</i><span>Wav2Vec2Model → (1, T, 768)</span><i>→</i><span>mean over T → (768,)</span><i>→</i><span>small classifier → (K,) logits</span><i>→</i><span>argmax = language</span>
</div></div>
<div class="box analogy"><b class="tag">Analogy</b>Wav2Vec2 is a seasoned interpreter who listens to any clip and writes one dense page of notes every 20 ms. You do not retrain the interpreter. You average their notes into a one-page summary (pooling) and hire a junior clerk (the classifier) to read summaries and stamp a language on each. The junior learns fast because the notes are already excellent.</div>
<p>Why this works: Wav2Vec2 was trained on 960 h+ of speech to predict masked audio, which forces it to encode phonetics, speaker traits, and language-specific sound patterns. Those patterns are linearly separable enough that even logistic regression on the pooled vector gets high LID accuracy (the notebook shows this before any CNN).</p>

<h2 id="w2v">3. Wav2Vec2: what is inside</h2>
<table><tr><th>Stage</th><th>What it does</th><th>Shape (1 s clip)</th><th>Numbers to remember</th></tr>
<tr><td>Feature encoder (CNN)</td><td>7 temporal conv layers; kernels (10,3,3,3,3,2,2), strides (5,2,2,2,2,2,2). Product of strides = 320. Receptive field = 400 samples = 25 ms. Learned, so it has weights.</td><td>(1, 16000) → (1, 49, 512)</td><td>stride 320 → 20 ms per frame → 50 frames/s</td></tr>
<tr><td>Feature projection</td><td>Linear 512 → 768 + layer norm + dropout.</td><td>(1, 49, 768)</td><td>768 = hidden size of "base"; "large" uses 1024</td></tr>
<tr><td>Transformer encoder</td><td>12 layers (base) of bidirectional self-attention. Each output frame sees the whole clip.</td><td>(1, 49, 768)</td><td>12 layers, 12 heads; ≈95 M params</td></tr></table>
<p>Exact T: apply ⌊(L − k)/s⌋ + 1 layer by layer, which simplifies to <b>T = ⌊(N − 400)/320⌋ + 1</b>. For N = 16 000: 48.75 → 48 + 1 = <b>49</b>. The quiz sometimes just says "downsample factor 320" and expects N/320 (3.5 s → 175). Use whatever the question gives you.</p>
<div class="box trick"><b class="tag">Memory trick</b><b>"3-2-0, 7-6-8, 4-9"</b>: stride 320, hidden 768, 49 frames a second. Say it as a phone number.</div>
<div class="box trap"><b class="tag">Trap: which "downsampling" number does the question want?</b>Four numbers describe the same CNN, and past papers have asked for each one. Answer with the one the question's own numbers produce.
<table><tr><th>Question gives you…</th><th>It wants</th><th>Paper</th></tr>
<tr><td>a 1 s clip, asks for the shape</td><td>exact formula → T = <b>49</b></td><td>2025T3 Q202</td></tr>
<tr><td>"downsampling factor 320", asks T for 3.5 s</td><td>N / 320 = 56 000 / 320 = <b>175</b></td><td>2025T3 Q213</td></tr>
<tr><td>16 000 samples → 49 frames, asks the "factor"</td><td>16 000 / 49 = 326.5 → <b>327</b></td><td>2025T2 Q346</td></tr>
<tr><td>nothing, asks the CNN's stride</td><td>product of strides = <b>320</b></td><td>(concept)</td></tr></table>
Why 49 and not 50: the first output needs a full 400-sample window before it exists, so 16 000 samples hold ⌊(16 000 − 400)/320⌋ + 1 = 49 windows. The 327 is just 16 000 / 49; it is not a real stride.</div>

<h2 id="pretrain">4. How Wav2Vec2 was pre-trained (and why the quiz cares)</h2>
<p>Self-supervised, no transcripts. Random spans of the CNN output are <b>masked</b>; the Transformer must pick the true quantised vector for each masked position out of a set of distractors (a <b>contrastive</b> loss). Two consequences the quiz tests (2025T1 Q188):</p>
<ul><li>It is <b>like BERT</b>: masked prediction over the whole sequence, <b>bidirectional</b>.</li>
<li>It is <b>not like GPT</b>: no left-to-right causal language modelling.</li></ul>
<p>Fine-tuning for ASR (week 7) adds a linear layer and a CTC loss on top; that is a different stage from pre-training.</p>

<h2 id="procmodel">5. Processor vs Model</h2>
<div class="pair"><div><h4>Wav2Vec2Processor</h4>= FeatureExtractor + CTCTokenizer bundled.<br>FeatureExtractor: zero-mean/unit-variance normalise, pad a batch, return <code>input_values</code> of shape (B, N). <b>No neural network, no parameters, no downsampling.</b><br>Tokenizer: text ↔ character ids (only used for ASR labels).</div>
<div><h4>Wav2Vec2Model</h4>CNN + Transformer. <b>Deep network, ~95 M parameters.</b> Input (B, N) → <code>last_hidden_state</code> (B, T, 768). Downsamples by 320. Wrapped by <code>Wav2Vec2ForCTC</code> when a vocabulary head is added for ASR.</div></div>
<pre><code>processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model     = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").eval()

inputs = processor(wav_array, sampling_rate=16000, return_tensors="pt", padding=True)  # arrays, not file paths!
with torch.no_grad():                               # no gradients: less memory, faster
    h = model(inputs.input_values).last_hidden_state  # (1, T, 768)
vec = h.mean(dim=1)                                 # (1, 768)</code></pre>
<div class="box trap"><b class="tag">Trap: two papers, two answers about the Processor</b>2025T1 Q185 keys <em>"Wav2Vec2Processor only works with speech data, not text labels"</em> (as the reason to use <code>Wav2Vec2CTCTokenizer</code>). 2025T3 Q209 keys <em>"the Processor handles both feature extraction and tokenization"</em>. The second is what the code actually does (the processor wraps a tokenizer and accepts <code>text=</code>). Answer each by its options: if "handles both" is offered, pick it; if the only role-split option is "processor = speech, tokenizer = text", pick that.</div>
<p><code>torch.no_grad()</code> (2026T1 Q3): a context manager that stops autograd from recording operations. It is the standard way to run inference. <code>model.eval()</code> is a different switch: it changes dropout/batch-norm behaviour but does not stop gradients. Use both at inference.</p>

<h2 id="pool">6. Pooling: variable T → fixed vector</h2>
<p>A 2 s clip gives T = 99, a 7 s clip gives T = 349. A classifier's first linear layer needs a fixed input size. <b>Mean pooling over the time axis</b> (<code>h.mean(dim=1)</code>) gives (768,) for any T, and averages out local noise. Max pooling also works. <code>flatten</code> does not (its size depends on T). <code>sum</code> technically works but grows with duration, so loud long clips dominate.</p>
<p>In the lecture: <code>outputs.last_hidden_state.squeeze().mean(dim=0)</code>. The <code>squeeze()</code> removes the batch axis first, so the time axis becomes dim 0. Same operation.</p>

<h2 id="head">7. The lecture's CNN head, shape by shape</h2>
<p>The lecture reshapes the pooled (B, 768) vector to <b>(B, 1, 768)</b>: one "channel", length 768, and runs a 1-D CNN over it. Note what that means: the convolution slides across the <em>768 feature dimensions</em>, treating them as if they were a sequence. Time is already gone. It still trains fine, but a plain MLP would do the same job; this head mainly exists to teach Conv1d shape arithmetic.</p>
<table><tr><th>Layer</th><th>Formula</th><th>Output shape</th></tr>
<tr><td>input</td><td></td><td>(B, 1, 768)</td></tr>
<tr><td><code>Conv1d(1→128, k=3, padding=1)</code></td><td>L' = (L + 2p − k)/s + 1 = (768 + 2 − 3)/1 + 1 = 768</td><td>(B, 128, 768)</td></tr>
<tr><td><code>max_pool1d(2)</code></td><td>L/2</td><td>(B, 128, 384)</td></tr>
<tr><td><code>Conv1d(128→256, k=3, padding=1)</code></td><td>length kept</td><td>(B, 256, 384)</td></tr>
<tr><td><code>max_pool1d(2)</code></td><td>L/2</td><td>(B, 256, 192)</td></tr>
<tr><td>flatten</td><td>256 × 192</td><td>(B, <b>49152</b>)</td></tr>
<tr><td><code>Linear(49152→128)</code> → ReLU → <code>Linear(128→3)</code></td><td></td><td>(B, 3) logits</td></tr></table>
<p>That is why the code says <code>nn.Linear(256 * (input_length // 4), 128)</code>: two halvings. If the input embedding were 1024-d, fc1 would need 256 × 256 = 65 536.</p>
<div class="box trap"><b class="tag">Trap</b>Conv1d with padding 1 and kernel 3 <em>keeps</em> length. Only the pools shrink it. If a quiz variant uses padding 0, each conv loses 2: 768 → 766 → 383 → 381 → 190, and fc1 = 256 × 190 = 48 640. Always redo the arithmetic from the layer definitions on the paper.</div>

<h2 id="train">8. The training loop (viva drill)</h2>
<pre><code>train_dl = DataLoader(TensorDataset(X_train, y_train), batch_size=16, shuffle=True)
model, opt, loss_fn = CNNHead(), torch.optim.Adam(model.parameters(), lr=1e-3), nn.CrossEntropyLoss()
for epoch in range(E):
    model.train()
    for xb, yb in train_dl:
        opt.zero_grad()                 # 1 clear
        loss = loss_fn(model(xb), yb)   # 2 forward (logits) + loss
        loss.backward()                 # 3 backward
        opt.step()                      # 4 update
    model.eval()
    with torch.no_grad(): ...           # validation</code></pre>
<p>The lecture trains on the whole training set as a single batch (<code>model(train_features...)</code> once per epoch). That works for 600 vectors but is not the general pattern; the DataLoader version above is. The lecture also remaps labels with <code>labels.apply_(lambda x: mapping[x])</code> because VoxPopuli language ids are 0/3/6 and <code>CrossEntropyLoss</code> needs 0..K−1.</p>

<h2 id="factors">9. What hurts language ID (2026T2 Q2)</h2>
<ul><li><b>Background noise</b>: masks the phonetic cues.</li>
<li><b>Very short utterances</b>: a 0.3 s clip may contain one syllable shared by many languages; the mean-pooled vector is noisy.</li>
<li><b>Code-switching</b>: the clip truly has two labels; a single-label classifier must be wrong somewhere.</li>
<li>Related languages / shared speakers / channel mismatch also hurt. <b>Large balanced training data</b> helps; it is the distractor option.</li></ul>

<h2 id="pairs">10. Confusable pairs</h2>
<div class="pair"><div><h4>Feature extractor (HF)</h4>Preprocessing object. Normalise + pad. No weights.</div><div><h4>Feature encoder (model)</h4>The CNN front of Wav2Vec2. Has weights. <code>freeze_feature_encoder()</code> targets this.</div></div>
<div class="pair"><div><h4><code>torch.no_grad()</code></h4>Stops autograd bookkeeping. Memory and speed. Does not change layer behaviour.</div><div><h4><code>model.eval()</code></h4>Switches dropout off and batch-norm to running stats. Does not stop gradients.</div></div>
<div class="pair"><div><h4>Wav2Vec2 pre-training</h4>Masked + contrastive, bidirectional (BERT-like). No text.</div><div><h4>GPT pre-training</h4>Causal left-to-right next-token prediction. Not what Wav2Vec2 does.</div></div>
<div class="pair"><div><h4>Mean pooling</h4>Fixed size, duration-invariant. Default.</div><div><h4>Flatten</h4>Size = T × 768, changes per clip. Cannot feed a Linear layer.</div></div>
<div class="pair"><div><h4>Streaming dataset</h4><code>IterableDataset</code>: iterate, no len, no indexing, nothing downloaded up front.</div><div><h4>Regular dataset</h4><code>Dataset</code>: downloaded to disk, supports <code>len</code>, <code>[i]</code>, <code>.map</code>, <code>.train_test_split</code>.</div></div>

<h2 id="num">11. Numericals (worked)</h2>
<table><tr><th>Question</th><th>Working</th><th>Answer</th></tr>
<tr><td>Hidden state for 1 s, 16 kHz (2025T3 Q202)</td><td>T = ⌊(16000−400)/320⌋+1</td><td><b>(1, 49, 768)</b>: 49 = time steps, 768 = hidden dim</td></tr>
<tr><td>3.5 s clip, "downsample factor 320" (2025T3 Q213)</td><td>56 000 / 320</td><td><b>175</b> (exact conv arithmetic gives 174; follow the question)</td></tr>
<tr><td>Batch 64, embedding 1024 → values in (B, D) (2026T2 Q7)</td><td>64 × 1024</td><td><b>65 536</b> (40 languages, 1000 clips are distractors)</td></tr>
<tr><td>fc1 in_features for 768-d input, lecture head (2026T2 Q15)</td><td>256 × 768/4</td><td><b>49 152</b></td></tr>
<tr><td><code>Conv1d(64→128, k=5, s=1, p=2)</code> on (1, 64, 100), then <code>MaxPool1d(2, 2)</code> (2025T1 Q195)</td><td>(100 + 4 − 5)/1 + 1 = 100; 100/2</td><td>conv <b>(1, 128, 100)</b>, pool <b>(1, 128, 50)</b>. Padding p = (k−1)/2 keeps length.</td></tr>
<tr><td>What shortens a Conv1d output? (2025T1 Q196, 2025T3 Q208)</td><td>L' = (L+2p−k)/s+1</td><td>↑kernel, ↑stride, ↓padding, ↑pool size. ↑padding <em>lengthens</em>; in_channels changes nothing.</td></tr>
<tr><td>16 000 samples → 49 frames: "downsampling factor"? (2025T2 Q346)</td><td>16 000 / 49</td><td><b>327</b> (see the trap box in §3)</td></tr>
<tr><td>Memory for 400 × 25 × 768 float32 (2026T2 Q21)</td><td>count values</td><td><b>7 680 000</b> values (×4 B ≈ 29.3 MB)</td></tr></table>

<h2 id="edge">12. Edge cases</h2>
<ul><li>Padding a batch of different-length clips changes T for the short ones (padded frames are included in the mean unless you use an attention mask). The lecture avoids this by processing one clip at a time.</li>
<li><code>wav2vec2-base-960h</code> was fine-tuned on English ASR; its features still work for LID on other languages, but a multilingual checkpoint (XLS-R: Wav2Vec2 pre-trained on 128 languages) would be stronger.</li>
<li>Stereo input (2, N) becomes a batch of two: two pooled vectors, one per channel.</li>
<li>Very long clips: T grows, attention cost grows as T²; chunk to ~20–30 s.</li>
<li>Class ids must be 0..K−1 for <code>CrossEntropyLoss</code>; label 6 with K = 3 raises an index error.</li></ul>

<h2 id="quiz">13. Past-paper questions on this module</h2>
<div class="q"><span class="src">2026T1 Q2 · 4 marks</span><p>Purpose of mean pooling across the sequence dimension when using Wav2Vec2 for LID?</p><details><summary>Answer</summary>Convert a variable-length sequence of hidden vectors into a single fixed-length representation summarising the utterance.</details></div>
<div class="q"><span class="src">2026T1 Q3 · 4 marks</span><p>Most efficient way to stop gradient calculation during feature extraction?</p><details><summary>Answer</summary>Wrap the block in <code>with torch.no_grad():</code>. (Not <code>.eval()</code>, not setting requires_grad per layer in a loop, not <code>.squeeze()</code>.)</details></div>
<div class="q"><span class="src">2026T2 Q9 · 2 marks</span><p>Fill the blank to get one fixed-length embedding: <code>hidden.____(dim=1)</code></p><details><summary>Answer</summary><b>mean</b>.</details></div>
<div class="q"><span class="src">2025T1 Q188 · 3 marks (MSQ)</span><p>True statements about Wav2Vec2Model / Processor?</p><details><summary>Answer</summary>True: the <b>Processor</b> converts raw audio to normalised, padded input_values; like BERT, Wav2Vec2 applies <b>masked</b> learning. False: the Model does that conversion; both involve deep nets (processor has none); left-to-right like GPT.</details></div>
<div class="q"><span class="src">2025T3 Q202 · 3 marks</span><p>Hidden state (1, 49, 768) for a 1 s clip: what are 49 and 768?</p><details><summary>Answer</summary>49 = downsampled sequence length (time steps), 768 = hidden feature dimension.</details></div>
<div class="q"><span class="src">2026T2 Q2 · 3 marks (MSQ)</span><p>Factors that adversely affect LID accuracy?</p><details><summary>Answer</summary>Background noise, very short utterances, code-switching. Not "large balanced training data".</details></div>
<div class="q"><span class="src">2025T2 Q345 · 4 marks</span><p>Primary function of <code>Wav2Vec2Processor</code> when preparing a 1 s clip for <code>Wav2Vec2Model</code>?</p><details><summary>Answer</summary>Normalise the raw waveform and prepare it in the correct tensor format. Not: contextual hidden states (that is the model), not resampling (you must already be at 16 kHz), not discrete tokens.</details></div>
<div class="q"><span class="src">2025T2 Q347 · 5 marks (MSQ)</span><p>About <code>features</code> of shape (1, 49, 768): which are correct?</p><details><summary>Answer</summary>768 = hidden size (feature dim per time step); last_hidden_state = CNN features passed through the Transformer encoder; mean over dim=1 gives one fixed vector. False: "49 is fixed for any input length" (T grows with duration); "probability distribution over a vocabulary" (no vocab head here).</details></div>
<div class="q"><span class="src">2025T1 Q195–196 · 3 + 4 marks</span><p><code>Conv1d(64, 128, kernel_size=5, stride=1, padding=2)</code> then <code>MaxPool1d(2, 2)</code> on (1, 64, 100). Shapes? Which changes shorten the output?</p><details><summary>Answer</summary>conv (1, 128, 100), pool (1, 128, 50). Shorter: bigger kernel, bigger stride, bigger pool. Not bigger padding.</details></div>
<div class="q"><span class="src">2026T2 Q14–15 · comprehension</span><p>Lecture CNN with input (B, 1, 768): fill the missing layer and give fc1's in_features.</p><details><summary>Answer</summary>Missing layer is the second <code>Conv1d(128, 256, kernel_size=3, padding=1)</code>; in_features = 256 × 192 = <b>49152</b>.</details></div>
<div class="box nb">Now run <b>M1_language_id_wav2vec2.ipynb</b>. Pay most attention to section 1.3 (the three shapes) and 1.6 (the head's shape table printed live). Then try to write the DataLoader training loop from memory in a blank cell.</div>
"""
open("../pages/M1_language_id.html","w").write(render("Module 1 · Spoken Language Identification with Wav2Vec2","DLP Quiz 2 prep · Week 5 · pairs with M1_language_id_wav2vec2.ipynb", body, toc))
print("ok")
