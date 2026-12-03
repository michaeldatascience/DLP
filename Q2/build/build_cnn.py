"""Build Q2/cnn.html: convolution parameter by parameter (C_in, C_out, kernel, stride, padding, dilation),
which ones you choose and which are forced, for text, images and audio. Live widgets, no libraries.
Run from Q2/build:  python build_cnn.py
"""
from page import render

toc = [("answer", "The answer first"), ("orders", "Three fixed orders"), ("slide", "One kernel sliding"), ("knobs", "Stride, padding, dilation"),
       ("depth", "C_in: kernel depth is forced"), ("cout", "C_out: how many detectors"), ("chain", "Chaining: forced vs chosen"),
       ("modal", "Text, image, audio: what is a channel?"), ("conv2d", "Conv2d"), ("pool", "Pooling, flatten, fc"),
       ("why", "Why conv and not a dense layer"), ("k1", "Kernel size 1 = Linear per position"), ("rf", "Receptive field"),
       ("pyq", "Past-paper numericals"), ("pairs", "Confusable pairs"), ("check", "Check yourself")]

CSS = """<style>
.wg{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:16px 0}
.wg .ttl{font-family:system-ui,sans-serif;font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--acc);font-weight:700;margin-bottom:6px}
.wg canvas{width:100%;display:block;background:#fcfcfa;border:1px solid var(--line);border-radius:6px;margin:6px 0}
.wg .ctl{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;font-family:system-ui,sans-serif;font-size:14px}
.wg input[type=range]{width:150px}
.wg select,.wg input[type=number]{font:inherit;font-size:13px;padding:3px 5px;border:1px solid var(--line);border-radius:5px}
.wg input[type=number]{width:70px}
.wg button{font:inherit;font-size:13px;padding:4px 10px;border:1px solid var(--acc);background:#fff;color:var(--acc);border-radius:6px;cursor:pointer}
.wg button.on{background:var(--acc);color:#fff}
.wg .out{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px;background:var(--code);border-radius:6px;padding:8px 10px;margin-top:6px;white-space:pre-wrap}
.wg .hint{font-family:system-ui,sans-serif;font-size:13px;color:var(--muted);margin-top:4px}
.wg table td,.wg table th{padding:4px 6px;font-size:13px}
.lock{color:#8a6d3b;background:#fff6e5;font-weight:600}
.chosen{background:#eef7ee}
.err{color:#c0392b;font-weight:600}
.flow2{display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-family:system-ui,sans-serif;font-size:13.5px;margin:10px 0}
.flow2 span{background:var(--def);border:1px solid var(--line);border-radius:6px;padding:5px 8px}
.flow2 i{font-style:normal;color:var(--muted)}
</style>"""

body = r"""
<p class="lead">You know a dense (Linear) layer: every output looks at every input through its own weight. A convolution is a dense layer that looks at <b>only a small window</b> and is <b>reused at every position</b>. That one idea explains every parameter. Then the only question left for any modality is: <b>which axis is "position", and which axis is "channel"?</b></p>

<h2 id="answer">0. The answer first</h2>
<p>A conv layer is <b>C_out small pattern detectors</b> (kernels). Each kernel is a little block of weights that is <b>as deep as the input</b> (C_in) and <b>k positions wide</b>. It slides along the position axis; at each stop it takes one dot product (one number). One kernel slid all the way along gives one output row (a "feature map"). C_out kernels give C_out rows. Those rows are the output's channels.</p>
<div class="flow2"><span>input (C_in, L)</span><i>→</i><span>C_out kernels, each (C_in, k)</span><i>→</i><span>slide with stride s, padding p</span><i>→</i><span>output (C_out, L_out)</span></div>
<table><tr><th>Parameter</th><th>Who decides it</th><th>Why</th></tr>
<tr class="lock"><td><code>in_channels</code> (C_in)</td><td><b>forced</b> by the input</td><td>Must equal the channel count of the tensor coming in: 3 for RGB, 1 for mono audio, 80 for log-mel, d for text, or the previous layer's C_out.</td></tr>
<tr class="lock"><td>kernel depth</td><td><b>forced</b> = C_in</td><td>A kernel always looks at <em>all</em> input channels at once. You never set it; it follows from C_in.</td></tr>
<tr class="chosen"><td><code>out_channels</code> (C_out)</td><td><b>you choose</b></td><td>How many different patterns to detect. Bigger = more capacity, more parameters.</td></tr>
<tr class="chosen"><td><code>kernel_size</code> (k)</td><td><b>you choose</b></td><td>How wide a window each detector sees (3 is the usual choice).</td></tr>
<tr class="chosen"><td><code>stride</code> (s)</td><td><b>you choose</b></td><td>How far to jump between stops. 2 halves the length.</td></tr>
<tr class="chosen"><td><code>padding</code> (p)</td><td>you choose, but often <b>forced by a goal</b></td><td>To keep the length unchanged (stride 1, odd k) it must be p = (k − 1)/2.</td></tr>
<tr class="lock"><td>output length L_out</td><td><b>forced</b> by the formula</td><td>⌊(L + 2p − d(k − 1) − 1)/s⌋ + 1. You can only change it through k, s, p, d.</td></tr>
<tr class="lock"><td>next layer's C_in</td><td><b>forced</b> = this layer's C_out</td><td>The chain rule of shapes.</td></tr>
<tr class="lock"><td>Linear <code>in_features</code> after flatten</td><td><b>forced</b> = C_last × L_last</td><td>Flatten lays every number out in one row; the Linear must accept exactly that many.</td></tr>
<tr class="lock"><td>weight shape, number of parameters</td><td><b>forced</b></td><td>(C_out, C_in, k); params = C_out × (C_in × k + 1). Notice: no L in it.</td></tr></table>
<div class="box trick"><b class="tag">Memory trick</b><b>"In is inherited, out is opted."</b> C_in is inherited from whatever comes in; C_out is your option. Everything else downstream is arithmetic.</div>

<h2 id="orders">0b. Three fixed orders you must know (and how to check them)</h2>
<p>Nothing in the numbers tells you which one is the batch, the channels or the length. <b>PyTorch fixes the order</b>, and every layer reads by position. There are three orders, and they are easy to mix up:</p>
<table><tr><th>What</th><th>Fixed order</th><th>Example</th></tr>
<tr><td><b>1. Data shape</b> going into Conv1d</td><td>(N, C, L) = (batch, channels, length)<br>Conv2d: (N, C, H, W)</td><td>(8, 3, 50): 8 examples, 3 channels, 50 long</td></tr>
<tr><td><b>2. Settings</b> when you build the layer</td><td><code>Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True)</code></td><td><code>Conv1d(3, 16, 5)</code>: in 3, out 16, kernel 5</td></tr>
<tr><td><b>3. Weight shape</b> inside the layer</td><td>(C_out, C_in, k): <b>out first!</b></td><td><code>conv.weight.shape</code> = (16, 3, 5)</td></tr></table>
<div class="box trap"><b class="tag">Trap: in-out vs out-in</b>When you <em>build</em> the layer you say <b>in, then out</b>: <code>Conv1d(3, 16, 5)</code>. The weight tensor is stored <b>out, then in</b>: (16, 3, 5), i.e. "16 cutters, each 3 tall and 5 long". <code>nn.Linear(in, out)</code> does the same: built as Linear(768, 128), its weight is (128, 768).</div>
<div class="box trick"><b class="tag">Memory trick</b><b>Data: "who, what, where"</b>: which example (N) → what is measured (C) → where/when (L). <b>Settings: "in, out, size, step, pad"</b>: what comes in → how many cutters → how long each is → how far it jumps → how much is added at the edges.</div>
<p><b>How to check instead of remembering</b>, any time:</p>
<ul><li><b>The official docs</b>: <a href="https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html">pytorch.org/docs/stable/generated/torch.nn.Conv1d.html</a> lists the arguments in order and says "Input: (N, C_in, L_in)". The same page exists for <a href="https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html">Conv2d</a> and <a href="https://pytorch.org/docs/stable/generated/torch.nn.Linear.html">Linear</a>.</li>
<li><b>In a notebook</b>: <code>help(nn.Conv1d)</code>, or <code>nn.Conv1d?</code> in Jupyter/Colab, or hover over the name in VS Code / Colab.</li>
<li><b>Print it</b>: <code>print(nn.Conv1d(3, 16, 5))</code> shows <code>Conv1d(3, 16, kernel_size=(5,), stride=(1,))</code>, and <code>.weight.shape</code> shows (16, 3, 5).</li>
<li><b>Read the error</b>: give it the wrong order and PyTorch tells you what it expected, e.g. <i>"expected input[8, 50, 3] to have 3 channels, but got 50 channels instead"</i>. The middle number of your input is the one it treats as channels.</li></ul>
<p><b>In the exam</b>: assume PyTorch's orders unless the question says otherwise. If the code passes settings by name (<code>in_channels=…, out_channels=…</code>) the order doesn't matter; if by position, it's always in, out, kernel, stride, padding.</p>

<h2 id="slide">1. One kernel, one channel, sliding</h2>
<dl class="terms"><dt>kernel (filter)</dt><dd>A short list of weights, e.g. [−1, 0, 1]. It's the pattern being looked for.</dd>
<dt>window</dt><dd>The k input values the kernel currently sits on.</dd>
<dt>dot product</dt><dd>Multiply kernel and window element by element, add up (plus a bias). One number: "how much does this window look like the pattern?"</dd>
<dt>feature map</dt><dd>The row of dot products, one per kernel position.</dd></dl>
<p>Same move as an attention score or a dense layer's neuron: a dot product between weights and inputs. The differences: the window is small, and <b>the same weights are reused at every position</b> ("weight sharing"). So a kernel that detects a rising edge detects it wherever it happens.</p>
<div class="wg" id="w1"><div class="ttl">Widget 1 · Slide a kernel along a sequence (Conv1d, C_in = 1, C_out = 1)</div>
<div class="ctl"><label>input <select id="w1in"><option value="step">step (0 → 1)</option><option value="spike">single spike</option><option value="ramp">ramp up then down</option><option value="wave">wave</option></select></label>
<label>kernel <select id="w1k"><option value="edge">edge detector [−1, 0, 1]</option><option value="smooth">smoother [⅓, ⅓, ⅓]</option><option value="peak">peak detector [−1, 2, −1]</option><option value="wide">wide smoother k=5</option><option value="one">identity k=1 [1]</option></select></label></div>
<div class="ctl"><label>stride <input type="range" id="w1s" min="1" max="3" value="1"> <b id="w1sv"></b></label>
<label>padding <input type="range" id="w1p" min="0" max="3" value="0"> <b id="w1pv"></b></label>
<label>dilation <input type="range" id="w1d" min="1" max="3" value="1"> <b id="w1dv"></b></label>
<label>output position <input type="range" id="w1t" min="0" max="9" value="3"> <b id="w1tv"></b></label><button id="w1play">▶ animate</button></div>
<canvas id="w1c" data-h="230"></canvas><div class="out" id="w1out"></div>
<div class="hint">Top: input (dashed grey cells = zero padding). Middle: the kernel sitting on its window. Bottom: the output row, the current cell in orange. Try the edge detector on the step: the output is non-zero only where the input changes.</div></div>

<h2 id="knobs">2. Stride, padding, dilation: the length formula as a story</h2>
<p>Count how many places the kernel can stand. The input, with padding on both sides, is <b>L + 2p</b> long. A kernel of size k with dilation d covers <b>d(k − 1) + 1</b> cells. The first stop is at 0; the last stop must still fit, so there are <b>L + 2p − d(k − 1) − 1</b> cells of room to move. Jumping s at a time gives ⌊room / s⌋ jumps, plus the starting stop:</p>
<p style="text-align:center;font-size:18px"><b>L_out = ⌊(L + 2p − d(k − 1) − 1) / s⌋ + 1</b> &nbsp;&nbsp;(with d = 1: ⌊(L + 2p − k) / s⌋ + 1)</p>
<table><tr><th>Knob</th><th>Effect on L_out</th><th>Why you'd use it</th></tr>
<tr><td>bigger <b>k</b></td><td>shorter</td><td>see a wider context in one step</td></tr>
<tr><td>bigger <b>s</b></td><td>÷ s (roughly)</td><td>downsample: Wav2Vec2 uses s = 5, 2, 2, … to go from 16 000 to 49</td></tr>
<tr><td>bigger <b>p</b></td><td>longer</td><td>keep the edges; <b>p = (k − 1)/2 keeps L unchanged</b> when s = 1 ("same" padding)</td></tr>
<tr><td>bigger <b>d</b></td><td>shorter</td><td>see further without more weights (WaveNet stacks d = 1, 2, 4, … 512)</td></tr>
<tr><td>C_in, C_out</td><td><b>no effect</b></td><td>channels never change the length (2025T3 Q208)</td></tr></table>
<div class="box trap"><b class="tag">Trap</b>2025T1 Q195: Conv1d(64 → 128, k = 5, s = 1, <b>p = 2</b>) on length 100 → (100 + 4 − 5)/1 + 1 = <b>100</b>, not 96. Padding 2 with kernel 5 is exactly "same" padding. Then MaxPool(2, 2) → 50.</div>

<h2 id="depth">3. C_in: why the kernel depth is forced</h2>
<p>Now let the input have several rows: <b>channels</b>. At each position there's a small vector of C_in numbers (RGB at a pixel: 3; mel bands at a time step: 80; embedding of a token: d). A kernel must decide "does this window match my pattern?" using <b>all</b> of that information, so it has one weight per (channel, offset) pair: a block of shape <b>(C_in, k)</b>. The dot product runs over both: Σ over channels, Σ over the k offsets. Still <b>one number</b> per position per kernel.</p>
<p style="text-align:center"><code>out[o, t] = b[o] + Σ<sub>c=0..C_in−1</sub> Σ<sub>j=0..k−1</sub> W[o, c, j] · x[c, t·s + j − p]</code></p>
<p>So you never choose the depth: if 80 channels come in, every kernel is 80 deep. Set <code>in_channels</code> to anything else and PyTorch raises a shape error.</p>
<div class="box analogy"><b class="tag">Analogy</b>Tasting a dish. Each taster (kernel) takes one spoonful (a window of k positions), and that spoonful contains <em>every</em> ingredient (every channel). A taster who only tastes salt isn't a conv kernel. The number of tasters is your choice; the ingredients are whatever is in the pot.</div>
<div class="wg" id="w2"><div class="ttl">Widget 2 · Channels in, channels out: click an output cell</div>
<div class="ctl"><label>C_in <input type="range" id="w2ci" min="1" max="4" value="3"> <b id="w2civ"></b></label>
<label>C_out <input type="range" id="w2co" min="1" max="4" value="2"> <b id="w2cov"></b></label>
<label>k <input type="range" id="w2k" min="1" max="3" value="3"> <b id="w2kv"></b></label>
<label>stride <input type="range" id="w2s" min="1" max="2" value="1"> <b id="w2sv"></b></label></div>
<canvas id="w2c" data-h="215"></canvas><div class="out" id="w2out"></div>
<div class="hint">Left: input (C_in rows × 8 positions). Middle: all C_out kernels, each a C_in × k block. Right: output (C_out rows). Orange = the cells used for the selected output. Its kernel block covers every input row: depth = C_in, always.</div></div>

<h2 id="cout">4. C_out: how many detectors you want</h2>
<p>One kernel finds one kind of pattern. You want many (rising edges, falling edges, a certain rhythm, a certain formant shape…), so you use C_out kernels, each with its own weights and bias. Each produces its own feature map; stacked, they're the output's C_out channels. This is the one big capacity knob: Wav2Vec2 uses 512, Whisper base 512, the week 5 head 128 then 256.</p>
<table><tr><th>Quantity</th><th>Formula</th><th>Week 5 conv2: Conv1d(128 → 256, k = 3)</th></tr>
<tr><td>weight shape</td><td>(C_out, C_in, k)</td><td>(256, 128, 3)</td></tr>
<tr><td>weights</td><td>C_out × C_in × k</td><td>98 304</td></tr>
<tr><td>biases</td><td>C_out (one per kernel)</td><td>256</td></tr>
<tr><td>parameters</td><td>C_out × (C_in × k + 1)</td><td><b>98 560</b>, whatever the length L</td></tr>
<tr><td>Conv2d</td><td>C_out × (C_in × k_h × k_w + 1)</td><td>e.g. Conv2d(3 → 64, 3×3): 64 × 28 = 1 792</td></tr></table>

<h2 id="chain">5. Chaining layers: watch what is forced</h2>
<p>Stack layers and two things become forced: each layer's <b>C_in = previous C_out</b>, and after flattening, the Linear's <b>in_features = channels × remaining length</b>. Change any chosen value below (green) and watch the forced ones (amber) follow. This is how you answer every "fill in the missing layer" and "what is in_features" question.</p>
<div class="wg" id="w3"><div class="ttl">Widget 3 · Network builder: chosen (green) vs forced (amber)</div>
<div class="ctl"><label>model <select id="w3m"></select></label></div>
<div id="w3t"></div><div class="out" id="w3out"></div>
<div class="hint">Edit any green number, including the input length. Amber cells are computed and can't be edited. If a length drops to zero or below, the row turns red: that network can't run on this input.</div></div>

<h2 id="modal">6. Text, image, audio: which axis is "channel", which is "position"?</h2>
<p>Conv layers don't know what modality they're in. They see a tensor <b>(batch, channels, positions…)</b> and slide along the positions. Each modality just has to decide which of its axes plays which role:</p>
<table><tr><th>Data</th><th>Natural shape</th><th>Channels (C_in) = …</th><th>Position axis</th><th>Layer</th></tr>
<tr><td>Image, colour</td><td>(3, H, W)</td><td>3 colours (R, G, B)</td><td>height <em>and</em> width</td><td>Conv2d</td></tr>
<tr><td>Audio, raw (Wav2Vec2)</td><td>(N,) → (1, N)</td><td>1 (mono)</td><td>time in samples</td><td>Conv1d</td></tr>
<tr><td>Audio, log-mel (Whisper)</td><td>(80, T)</td><td>80 mel bands</td><td>time in frames</td><td>Conv1d</td></tr>
<tr><td>Text (TextCNN)</td><td>(T, d) after embedding</td><td>d embedding dimensions</td><td>token positions</td><td>Conv1d, after a transpose</td></tr>
<tr><td>Week 5 lecture head</td><td>(768,) pooled vector → (1, 768)</td><td>1</td><td>the 768 features (unusual)</td><td>Conv1d</td></tr></table>
<div class="box trap"><b class="tag">Trap: channels-first</b>PyTorch's Conv1d wants <b>(B, C, L)</b>. Transformers and embeddings give <b>(B, T, d)</b>. For text you must <code>x.transpose(1, 2)</code> → (B, d, T) before the conv, or the conv will treat tokens as channels. Whisper does the same dance in reverse: log-mel (B, 80, 3000) → conv → (B, d, 1500) → <code>permute(0, 2, 1)</code> → (B, 1500, d) for the transformer.</div>
<div class="wg" id="w5"><div class="ttl">Widget 4 · The same Conv1d idea in every modality</div>
<div class="ctl"><button data-m="text" class="on">text</button><button data-m="img">image (RGB)</button><button data-m="raw">audio raw</button><button data-m="mel">audio log-mel</button><button data-m="lid">week 5 head</button>
<label>kernel position <input type="range" id="w5x" min="0" max="8" value="2"></label></div>
<canvas id="w5c" data-h="250"></canvas><div class="out" id="w5out"></div>
<div class="hint">Rows = channels, columns = positions. The orange box is one kernel: it always spans <b>every row</b> (all channels) and k columns, and slides only sideways (for images also downwards).</div></div>

<h2 id="conv2d">7. Conv2d: two position axes</h2>
<p>For images, position has two axes, so the kernel is a small square (k_h × k_w) that slides right and down. Everything else is identical: depth = C_in (3 for RGB, so a "3×3 kernel" is really 3×3×3 = 27 weights + 1 bias), C_out kernels → C_out feature maps, and the length formula applies to height and width separately.</p>
<div class="wg" id="w4"><div class="ttl">Widget 5 · A 3×3 kernel over a tiny image (C_in = 1)</div>
<div class="ctl"><label>kernel <select id="w4k"><option value="v">vertical edge</option><option value="h">horizontal edge</option><option value="b">blur</option><option value="s">sharpen</option></select></label>
<label><input type="checkbox" id="w4p"> padding 1 ("same")</label><span class="hint">click an output cell</span></div>
<canvas id="w4c" data-h="225"></canvas><div class="out" id="w4out"></div></div>
<div class="box nb"><b class="tag">One layer you already know is a Conv2d</b>A Vision Transformer's patch embedding is <code>Conv2d(3, 768, kernel_size=16, stride=16)</code>: kernel = stride, so the patches don't overlap, and each 16×16×3 patch becomes one 768-vector. 224×224 → 14×14 = 196 "tokens". The text analogue is the embedding lookup; here it's computed.</div>

<h2 id="pool">8. Pooling, flatten and the first Linear</h2>
<dl class="terms"><dt>max pool (k, s)</dt><dd>Slide a window and keep the largest value. <b>No weights.</b> Works channel by channel, so channels stay the same; length follows the same formula (MaxPool(2, 2) halves it).</dd>
<dt>global pool</dt><dd>Pool over the whole length: (C, L) → (C,). The mean over time in week 5 is a global average pool over Wav2Vec2's 49 frames.</dd>
<dt>flatten</dt><dd>Lay (C, L) out as one vector of C × L numbers. It's forced, and it fixes the Linear's <code>in_features</code>.</dd></dl>
<p>The lecture head, start to end: (1, 768) → conv 128 → (128, 768) → pool → (128, 384) → conv 256 → (256, 384) → pool → (256, 192) → flatten → <b>49 152</b> → Linear(49 152, 128) → Linear(128, 3). Change the input to 1024 features and fc1 must become 256 × 256 = 65 536. That's why a model that flattens only accepts one input length, and why global pooling is used when lengths vary.</p>

<h2 id="why">9. Why conv and not a dense layer?</h2>
<table><tr><th></th><th>Dense on 1 s of audio (16 000 → 512)</th><th>Wav2Vec2 conv1 (1 → 512, k = 10)</th></tr>
<tr><td>Each output looks at</td><td>all 16 000 samples</td><td>10 neighbouring samples</td></tr>
<tr><td>Weights</td><td>16 000 × 512 = 8 192 000</td><td>512 × 1 × 10 = 5 120</td></tr>
<tr><td>Works for 2 s of audio?</td><td>no, new weights needed</td><td>yes, same kernels just slide further</td></tr>
<tr><td>A pattern at 0.3 s vs 0.7 s</td><td>learned separately at each place</td><td>found by the same kernel at both</td></tr></table>
<p>Three ideas, all from "small window, reused": <b>locality</b> (nearby samples / pixels / tokens belong together), <b>weight sharing</b> (the same pattern can appear anywhere), and <b>length independence</b> (the parameter count has no L in it).</p>

<h2 id="k1">10. Kernel size 1 = a Linear layer at every position</h2>
<p>With k = 1 the window is one position: out[:, t] = W · x[:, t] + b, with W of shape (C_out, C_in). That's a Linear(C_in → C_out) applied separately to every position, exactly what a transformer's <b>position-wise feed-forward network</b> does to every token. Wav2Vec2's "feature projection" 512 → 768 is this. (Widget 1: choose "identity k = 1".)</p>

<h2 id="rf">11. Receptive field: how far one output can see</h2>
<p>One layer with kernel k sees k inputs. Stack layers and each output sees further. Each new layer adds (k − 1) × (product of all earlier strides). Wav2Vec2: 10 → 20 → 40 → 80 → 160 → 240 → <b>400</b> samples (25 ms), with total stride 5 · 2⁶ = <b>320</b> (20 ms). The Concepts page has a widget that traces this layer by layer: <a href="concepts.html#conv">Concepts §10</a>.</p>

<h2 id="pyq">12. Past-paper numericals with the method</h2>
<table><tr><th>Question</th><th>Method</th><th>Answer</th></tr>
<tr><td>Conv1d(64→128, k5, s1, p2) on (1, 64, 100), then MaxPool(2,2) (2025T1 Q195)</td><td>(100+4−5)/1+1; then ÷2. Channels → C_out.</td><td>(1, 128, 100), (1, 128, 50)</td></tr>
<tr><td>Which changes shorten the output? (2025T1 Q196, 2025T3 Q208)</td><td>formula</td><td>↑k, ↑s, ↓p, ↑pool. Never channels.</td></tr>
<tr><td>Missing conv2 after Conv1d(input_dim → 128) (2026T2 Q14)</td><td>C_in forced = 128</td><td><code>nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)</code></td></tr>
<tr><td>fc1 in_features, train_data (100, 1, 768) (2026T2 Q15)</td><td>768 → 384 → 192 after two pools; × 256 channels</td><td>49 152</td></tr>
<tr><td>Params of Conv1d(1→128, k3)</td><td>128 × (1×3 + 1)</td><td>512</td></tr>
<tr><td>Params of Conv1d(128→256, k3)</td><td>256 × (128×3 + 1)</td><td>98 560</td></tr>
<tr><td>Wav2Vec2 frames for 1 s</td><td>apply the formula 7 times (widget 3, "Wav2Vec2")</td><td>16 000 → 3199 → 1599 → 799 → 399 → 199 → 99 → 49</td></tr>
<tr><td>Whisper stem on (80, 3000)</td><td>conv k3 p1 s1 keeps 3000; conv k3 p1 s2 → ⌊2999/2⌋+1</td><td>(d, 1500)</td></tr></table>

<h2 id="pairs">13. Confusable pairs</h2>
<table><tr><th>This</th><th>vs that</th></tr>
<tr><td><b>C_in</b>: inherited from the input, also the kernel depth</td><td><b>C_out</b>: your choice, the number of kernels</td></tr>
<tr><td><b>Kernel size</b>: how many positions one kernel covers</td><td><b>Number of kernels</b>: C_out</td></tr>
<tr><td><b>Channels</b>: the feature axis (RGB, mel bands, embedding dims, previous C_out)</td><td><b>Length / height / width</b>: the position axes the kernel slides along</td></tr>
<tr><td><b>Conv layer</b>: has weights (C_out, C_in, k) + bias</td><td><b>Pool layer</b>: no weights</td></tr>
<tr><td><b>Padding</b>: adds positions → longer output</td><td><b>Stride</b>: skips positions → shorter output</td></tr>
<tr><td><b>Conv1d</b>: one position axis (audio, text, a vector)</td><td><b>Conv2d</b>: two position axes (images)</td></tr>
<tr><td>Conv weights: no L in the count</td><td>Linear after flatten: in_features = C × L, so depends on input length</td></tr>
<tr><td>Text tensors (B, T, d)</td><td>Conv1d wants (B, d, T): transpose first</td></tr></table>

<h2 id="check">14. Check yourself</h2>
<div class="q"><p>1. Input (8, 3, 50) goes into Conv1d(?, 16, kernel_size=5). What must ? be, what's the output shape (p = 0, s = 1), and how many parameters?</p><details><summary>Answer</summary>? = 3 (forced by the input's channels). L_out = 50 − 5 + 1 = 46 → (8, 16, 46). Params = 16 × (3×5 + 1) = 256.</details></div>
<div class="q"><p>2. You need the length to stay 3000 with kernel 7, stride 1. Padding?</p><details><summary>Answer</summary>p = (7 − 1)/2 = 3.</details></div>
<div class="q"><p>3. A sentence of 40 tokens, embedding d = 300, batch 16, comes out of nn.Embedding as (16, 40, 300). You apply Conv1d(300, 100, 3) directly. What goes wrong?</p><details><summary>Answer</summary>Conv1d reads (B, C, L) = (16, 40, 300): 40 channels, not 300, so it errors (in_channels 300 ≠ 40). Transpose to (16, 300, 40) first. Output: (16, 100, 38).</details></div>
<div class="q"><p>4. Conv2d(3, 64, kernel_size=3) on a 32×32 RGB image, padding 1. Output shape, params, and the true shape of one kernel?</p><details><summary>Answer</summary>(64, 32, 32). Params 64 × (3·3·3 + 1) = 1 792. One kernel is 3 × 3 × 3 (depth 3 = C_in).</details></div>
<div class="q"><p>5. Whisper's first conv takes (80, 3000). What are C_in and the kernel's true size if kernel_size = 3 and d = 512?</p><details><summary>Answer</summary>C_in = 80 (mel bands are channels). Each of the 512 kernels is 80 × 3 = 240 weights. Params = 512 × (240 + 1) = 123 392.</details></div>
<div class="q"><p>6. Why do the Wav2Vec2 conv parameters stay the same for a 1 s and a 10 s clip, while the week 5 head's fc1 would have to change if the pooled vector were 1024 long?</p><details><summary>Answer</summary>Conv weights are (C_out, C_in, k): no length in them; the kernels just slide further. The head flattens (256, L/4) into one vector, so fc1's in_features = 256 × L/4 depends on L.</details></div>
"""

SCRIPT = r"""<script>
(() => {
const $ = id => document.getElementById(id);
function setup(cv){ const dpr = window.devicePixelRatio || 1, w = cv.clientWidth || 860, h = +cv.dataset.h;
  cv.style.height = h + "px"; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  const c = cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h); c.font = "12px system-ui,sans-serif"; c.textAlign = "center"; c.textBaseline = "middle"; return [c, w, h]; }
const ORANGE = "#e67e22", BLUE = "#1f5f8b", CH = ["#d9534f", "#5cb85c", "#428bca", "#9b59b6"];
const r1 = v => (Math.round(v * 100) / 100).toString();
function cell(c, x, y, s, txt, fill, stroke, dashed){ c.fillStyle = fill || "#fff"; c.fillRect(x, y, s, s); c.strokeStyle = stroke || "#bbb"; if (dashed) c.setLineDash([3, 3]); c.strokeRect(x + .5, y + .5, s - 1, s - 1); c.setLineDash([]); c.fillStyle = "#222"; c.fillText(txt, x + s / 2, y + s / 2); }

// ---------- W1: one kernel sliding
const INPUTS = {step: [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1], spike: [0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0], ramp: [0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0, 0], wave: [0, 2, 3, 2, 0, -2, -3, -2, 0, 2, 3, 2]};
const KERNELS = {edge: [-1, 0, 1], smooth: [1 / 3, 1 / 3, 1 / 3], peak: [-1, 2, -1], wide: [.2, .2, .2, .2, .2], one: [1]};
function w1(){
  const x = INPUTS[$("w1in").value], K = KERNELS[$("w1k").value], k = K.length, s = +$("w1s").value, p = +$("w1p").value, d = +$("w1d").value, L = x.length;
  ["s", "p", "d"].forEach(n => $("w1" + n + "v").textContent = $("w1" + n).value);
  const span = d * (k - 1) + 1, Lout = Math.floor((L + 2 * p - span) / s) + 1;
  const [c, w, h] = setup($("w1c"));
  if (Lout < 1){ $("w1out").textContent = `L_out = ⌊(${L} + 2·${p} − ${d}·(${k} − 1) − 1)/${s}⌋ + 1 = ${Lout} → the kernel does not fit. Add padding or use a smaller kernel.`; return; }
  $("w1t").max = Lout - 1; if (+$("w1t").value > Lout - 1) $("w1t").value = Lout - 1; const t = +$("w1t").value; $("w1tv").textContent = t;
  const xp = Array(p).fill(0).concat(x, Array(p).fill(0)), n = xp.length, sz = Math.min(44, (w - 20) / n), x0 = (w - n * sz) / 2;
  c.fillStyle = "#555"; c.textAlign = "left"; c.fillText("input (padded)", x0, 12); c.textAlign = "center";
  const out = []; for (let i = 0; i < Lout; i++){ let v = 0; for (let j = 0; j < k; j++) v += K[j] * xp[i * s + j * d]; out.push(v); }
  xp.forEach((v, i) => { const inWin = i >= t * s && i <= t * s + d * (k - 1) && (i - t * s) % d === 0; cell(c, x0 + i * sz, 24, sz, r1(v), inWin ? "#fde3c8" : (i < p || i >= p + L ? "#f3f3f3" : "#fff"), inWin ? ORANGE : null, i < p || i >= p + L); });
  for (let j = 0; j < k; j++) cell(c, x0 + (t * s + j * d) * sz, 24 + sz + 22, sz, r1(K[j]), "#e3edf6", BLUE);
  c.fillStyle = "#555"; c.textAlign = "left"; c.fillText("kernel", 4, 24 + sz + 22 + sz / 2); c.fillText("output", 4, 24 + 2 * sz + 60 + sz / 2); c.textAlign = "center";
  const ox0 = x0 + (n * sz - Lout * sz) / 2;
  out.forEach((v, i) => cell(c, ox0 + i * sz, 24 + 2 * sz + 60, sz, i <= t ? r1(v) : "", i === t ? "#fde3c8" : "#fff", i === t ? ORANGE : null));
  const terms = []; for (let j = 0; j < k; j++) terms.push(`${r1(K[j])}·${r1(xp[t * s + j * d])}`);
  $("w1out").textContent = `out[${t}] = ${terms.join(" + ")} = ${r1(out[t])}\nL_out = ⌊(L + 2p − d(k−1) − 1)/s⌋ + 1 = ⌊(${L} + ${2 * p} − ${d * (k - 1)} − 1)/${s}⌋ + 1 = ${Lout}\nweights: ${k} (+1 bias), reused at all ${Lout} positions`; }
let anim = null;
$("w1play").onclick = () => { clearInterval(anim); $("w1t").value = 0; w1(); anim = setInterval(() => { const t = +$("w1t").value; if (t >= +$("w1t").max){ clearInterval(anim); return; } $("w1t").value = t + 1; w1(); }, 550); };
["w1in", "w1k", "w1s", "w1p", "w1d", "w1t"].forEach(id => $(id).oninput = w1);

// ---------- W2: channels in, channels out
let sel2 = [0, 1];
const X2 = [[1, 2, 0, 1, 3, 1, 0, 2], [0, 1, 2, 2, 1, 0, 1, 1], [2, 0, 1, 0, 1, 2, 2, 0], [1, 1, 0, 2, 0, 1, 1, 2]];
const W2 = (o, ci, j) => [[1, 0, -1], [0, 1, 0], [-1, 1, 1], [1, -1, 0]][(o + ci) % 4][j];
let geo2 = null;
function w2(){
  const Ci = +$("w2ci").value, Co = +$("w2co").value, k = +$("w2k").value, s = +$("w2s").value, L = 8, Lout = Math.floor((L - k) / s) + 1;
  [["ci", Ci], ["co", Co], ["k", k], ["s", s]].forEach(([n, v]) => $("w2" + n + "v").textContent = v);
  if (sel2[0] >= Co) sel2[0] = 0; if (sel2[1] >= Lout) sel2[1] = 0; const [o, t] = sel2;
  const [c, w, h] = setup($("w2c")); const sz = Math.min(30, (w - 60) / (L + k * Co + Lout + 6)), y0 = 36;
  const xIn = 10, xK = xIn + (L + 1.5) * sz, xOut = xK + (k * Co + (Co - 1) * .6 + 1.5) * sz;
  c.fillStyle = "#555"; c.textAlign = "left"; c.fillText(`input (C_in=${Ci}, L=${L})`, xIn, 14); c.fillText(`${Co} kernels, each (C_in=${Ci}) × (k=${k})`, xK, 14); c.fillText(`output (C_out=${Co}, L_out=${Lout})`, xOut, 14); c.textAlign = "center";
  for (let ci = 0; ci < Ci; ci++) for (let i = 0; i < L; i++){ const on = i >= t * s && i < t * s + k; cell(c, xIn + i * sz, y0 + ci * sz, sz, X2[ci][i], on ? "#fde3c8" : "#fff", on ? ORANGE : CH[ci]); }
  for (let oo = 0; oo < Co; oo++){ const kx = xK + oo * (k + .6) * sz;
    for (let ci = 0; ci < Ci; ci++) for (let j = 0; j < k; j++) cell(c, kx + j * sz, y0 + ci * sz, sz, W2(oo, ci, j), oo === o ? "#fde3c8" : "#e3edf6", oo === o ? ORANGE : CH[ci]);
    c.fillStyle = "#555"; c.fillText("k" + oo, kx + k * sz / 2, y0 + Ci * sz + 12); }
  const outv = (oo, tt) => { let v = 0; for (let ci = 0; ci < Ci; ci++) for (let j = 0; j < k; j++) v += W2(oo, ci, j) * X2[ci][tt * s + j]; return v; };
  for (let oo = 0; oo < Co; oo++) for (let tt = 0; tt < Lout; tt++) cell(c, xOut + tt * sz, y0 + oo * sz, sz, outv(oo, tt), oo === o && tt === t ? "#fde3c8" : "#fff", oo === o && tt === t ? ORANGE : null);
  geo2 = {xOut, y0, sz, Co, Lout};
  c.fillStyle = "#555"; c.textAlign = "left"; c.font = "13px system-ui,sans-serif";
  c.fillText("each kernel spans ALL " + Ci + " input rows (forced) · there are " + Co + " kernels (chosen) · bias omitted in the numbers", xIn, h - 14);
  const terms = []; for (let ci = 0; ci < Ci; ci++){ const tj = []; for (let j = 0; j < k; j++) tj.push(`${W2(o, ci, j)}·${X2[ci][t * s + j]}`); terms.push("(" + tj.join(" + ") + ")"); }
  $("w2out").textContent = `out[${o}, ${t}] = ${terms.join("  +  ")}  = ${outv(o, t)}      ← one term per input channel\nweight shape (C_out, C_in, k) = (${Co}, ${Ci}, ${k})    params = C_out × (C_in × k + 1) = ${Co} × (${Ci}×${k} + 1) = ${Co * (Ci * k + 1)}\nnn.Conv1d(in_channels=${Ci}, out_channels=${Co}, kernel_size=${k}, stride=${s})   (${Ci}, ${L}) → (${Co}, ${Lout})`; }
$("w2c").onclick = e => { if (!geo2) return; const r = $("w2c").getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  const tt = Math.floor((x - geo2.xOut) / geo2.sz), oo = Math.floor((y - geo2.y0) / geo2.sz); if (tt >= 0 && tt < geo2.Lout && oo >= 0 && oo < geo2.Co){ sel2 = [oo, tt]; w2(); } };
["w2ci", "w2co", "w2k", "w2s"].forEach(id => $(id).oninput = w2);

// ---------- W3: network builder (chosen vs forced)
const MODELS = {
  "Week 5 LID head (lecture)": {inp: [1, 768], bias: true, layers: [["conv", 128, 3, 1, 1], ["pool", 2, 2], ["conv", 256, 3, 1, 1], ["pool", 2, 2], ["flat"], ["lin", 128], ["lin", 3]]},
  "2025T1 Q195": {inp: [64, 100], bias: true, layers: [["conv", 128, 5, 1, 2], ["pool", 2, 2]]},
  "Wav2Vec2 feature encoder (1 s)": {inp: [1, 16000], bias: false, layers: [["conv", 512, 10, 5, 0], ["conv", 512, 3, 2, 0], ["conv", 512, 3, 2, 0], ["conv", 512, 3, 2, 0], ["conv", 512, 3, 2, 0], ["conv", 512, 2, 2, 0], ["conv", 512, 2, 2, 0], ["proj", 768]]},
  "Whisper base encoder stem (30 s)": {inp: [80, 3000], bias: true, layers: [["conv", 512, 3, 1, 1], ["conv", 512, 3, 2, 1]]},
  "TextCNN (50 tokens, d = 300)": {inp: [300, 50], bias: true, layers: [["conv", 100, 3, 1, 0], ["gmax"], ["lin", 2]]},
  "Image CNN (28×28 grayscale, Conv2d)": {inp: [1, 28, 28], bias: true, layers: [["conv", 32, 3, 1, 1], ["pool", 2, 2], ["conv", 64, 3, 1, 1], ["pool", 2, 2], ["flat"], ["lin", 128], ["lin", 10]]},
  "ViT patch embedding (224×224 RGB)": {inp: [3, 224, 224], bias: true, layers: [["conv", 768, 16, 16, 0]]},
};
let M3;
function sh(a){ return "(" + a.join(", ") + ")"; }
function w3(){
  const m = M3, rows = []; let cur = m.inp.slice(), total = 0, bad = false;
  const ed = (path, v) => `<input type="number" min="0" data-p="${path}" value="${v}">`;
  rows.push(`<tr><td>input</td><td class="chosen">C = ${ed("inp.0", m.inp[0])} (your data)</td><td class="chosen">${m.inp.slice(1).map((v, i) => (m.inp.length > 2 ? ["H", "W"][i] : "L") + " = " + ed("inp." + (i + 1), v)).join(" ")}</td><td>${sh(cur)}</td><td>–</td></tr>`);
  const dims2 = m.inp.length - 1;
  m.layers.forEach((Ly, i) => {
    const typ = Ly[0]; let out, params = 0, forced = "", chosen = "", name = "";
    if (typ === "conv"){ const [_, co, k, s, p] = Ly, ci = cur[0]; name = dims2 === 2 ? "Conv2d" : "Conv1d";
      const sp = cur.slice(1).map(L => Math.floor((L + 2 * p - k) / s) + 1); out = [co, ...sp];
      params = co * (ci * k ** dims2 + (m.bias ? 1 : 0));
      forced = `in_channels = <b>${ci}</b> 🔒`;
      chosen = `out ${ed(i + ".1", co)} k ${ed(i + ".2", k)} s ${ed(i + ".3", s)} p ${ed(i + ".4", p)}`; }
    else if (typ === "pool"){ const [_, k, s] = Ly; name = "MaxPool"; out = [cur[0], ...cur.slice(1).map(L => Math.floor((L - k) / s) + 1)];
      forced = `channels stay <b>${cur[0]}</b> 🔒, no weights`; chosen = `k ${ed(i + ".1", k)} s ${ed(i + ".2", s)}`; }
    else if (typ === "gmax"){ name = "global max over positions"; out = [cur[0]]; forced = "no weights, length disappears"; chosen = ""; }
    else if (typ === "flat"){ name = "Flatten"; out = [cur.reduce((a, b) => a * b, 1)]; forced = `${cur.join(" × ")} = <b>${out[0]}</b> 🔒`; }
    else if (typ === "lin" || typ === "proj"){ const inF = typ === "proj" ? cur[0] : cur.reduce((a, b) => a * b, 1); name = typ === "proj" ? "Linear per frame (k=1)" : "Linear";
      out = typ === "proj" ? [Ly[1], ...cur.slice(1)] : [Ly[1]]; params = inF * Ly[1] + Ly[1];
      forced = `in_features = <b>${inF}</b> 🔒`; chosen = `out ${ed(i + ".1", Ly[1])}`; }
    const ok = out.every(v => v >= 1 && Number.isFinite(v)); if (!ok) bad = true;
    total += params;
    rows.push(`<tr${ok ? "" : ' class="err"'}><td>${name}</td><td class="lock">${forced}</td><td class="chosen">${chosen}</td><td>${ok ? sh(out) : sh(out) + " ✗ too short"}</td><td>${params ? params.toLocaleString() : "0"}</td></tr>`);
    cur = out; });
  $("w3t").innerHTML = `<table><tr><th>layer</th><th>forced 🔒</th><th>chosen (edit)</th><th>output shape (C, …)</th><th>params</th></tr>${rows.join("")}</table>`;
  $("w3t").querySelectorAll("input").forEach(inp => inp.onchange = () => { const [a, b] = inp.dataset.p.split("."), v = Math.max(0, Math.round(+inp.value));
    if (a === "inp") M3.inp[+b] = Math.max(1, v); else M3.layers[+a][+b] = (+b === 3 || +b === 2) && M3.layers[+a][0] !== "lin" ? Math.max(1, v) : v; setTimeout(w3, 0); });
  $("w3out").textContent = (bad ? "✗ some length dropped below 1: this network can't run on this input.\n" : "") +
    `total parameters: ${total.toLocaleString()}${m.bias ? "" : "  (this model's convs have no bias: conv_bias=False)"}\nrule: each conv's in_channels = previous out (forced); Linear in_features = everything flattened (forced).`; }
const msel = $("w3m"); Object.keys(MODELS).forEach(k => { const o = document.createElement("option"); o.textContent = k; msel.appendChild(o); });
msel.onchange = () => { M3 = JSON.parse(JSON.stringify(MODELS[msel.value])); w3(); };

// ---------- W4: Conv2d on a tiny image
const IMG = [[0, 0, 0, 0, 0, 0, 0], [0, 9, 9, 9, 9, 9, 0], [0, 9, 0, 0, 0, 0, 0], [0, 9, 9, 9, 9, 0, 0], [0, 9, 0, 0, 0, 0, 0], [0, 9, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]];
const K2 = {v: [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], h: [[-1, -1, -1], [0, 0, 0], [1, 1, 1]], b: [[1, 1, 1], [1, 1, 1], [1, 1, 1]].map(r => r.map(v => v / 9)), s: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]};
let sel4 = [1, 1], geo4 = null;
function w4(){
  const K = K2[$("w4k").value], p = $("w4p").checked ? 1 : 0, N = 7, Np = N + 2 * p, O = Np - 2;
  if (sel4[0] >= O) sel4[0] = 0; if (sel4[1] >= O) sel4[1] = 0; const [oy, ox] = sel4;
  const [c, w, h] = setup($("w4c")); const sz = Math.min(26, (h - 40) / 9), y0 = 26, xI = 10, xK = xI + (Np + 1.5) * sz, xO = xK + 4.5 * sz;
  const px = (y, x) => (y < p || x < p || y >= N + p || x >= N + p) ? 0 : IMG[y - p][x - p];
  c.fillStyle = "#555"; c.textAlign = "left"; c.fillText(`image ${N}×${N} (C_in = 1)${p ? " + padding" : ""}`, xI, 12); c.fillText("3×3 kernel", xK, 12); c.fillText(`output ${O}×${O}`, xO, 12); c.textAlign = "center";
  for (let y = 0; y < Np; y++) for (let x = 0; x < Np; x++){ const on = y >= oy && y < oy + 3 && x >= ox && x < ox + 3, v = px(y, x); cell(c, xI + x * sz, y0 + y * sz, sz, v ? v : "", on ? "#fde3c8" : (v ? "#c9d6e2" : "#fff"), on ? ORANGE : null, y < p || x < p || y >= N + p || x >= N + p); }
  for (let y = 0; y < 3; y++) for (let x = 0; x < 3; x++) cell(c, xK + x * sz, y0 + y * sz, sz, r1(K[y][x]), "#e3edf6", BLUE);
  const outv = (y, x) => { let v = 0; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) v += K[a][b] * px(y + a, x + b); return v; };
  let mx = 1; for (let y = 0; y < O; y++) for (let x = 0; x < O; x++) mx = Math.max(mx, Math.abs(outv(y, x)));
  for (let y = 0; y < O; y++) for (let x = 0; x < O; x++){ const v = outv(y, x), a = Math.abs(v) / mx; cell(c, xO + x * sz, y0 + y * sz, sz, Math.round(v), y === oy && x === ox ? "#fde3c8" : (v > 0 ? `rgba(46,139,87,${a * .6})` : v < 0 ? `rgba(192,57,43,${a * .6})` : "#fff"), y === oy && x === ox ? ORANGE : null); }
  geo4 = {xO, y0, sz, O};
  $("w4out").textContent = `out[${oy}, ${ox}] = Σ over the 3×3 window of kernel × pixel = ${r1(outv(oy, ox))}\noutput side = (${N} + 2·${p} − 3)/1 + 1 = ${O}      weights: 3×3×C_in(1) + 1 bias = 10\nwith an RGB image (C_in = 3) the same "3×3 kernel" would be 3×3×3 = 27 weights + 1.   green = positive, red = negative`; }
$("w4c").onclick = e => { if (!geo4) return; const r = $("w4c").getBoundingClientRect(), x = Math.floor((e.clientX - r.left - geo4.xO) / geo4.sz), y = Math.floor((e.clientY - r.top - geo4.y0) / geo4.sz); if (x >= 0 && y >= 0 && x < geo4.O && y < geo4.O){ sel4 = [y, x]; w4(); } };
["w4k", "w4p"].forEach(id => $(id).oninput = w4);

// ---------- W5: modalities
const MOD = {
  text: {rows: ["dim 0", "dim 1", "dim 2", "…", "dim 299"], cols: ["the", "cat", "sat", "on", "the", "mat", "and", "slept", "well", "."], k: 3, out: "TextCNN: nn.Embedding gives (B, T, d) = (B, 50, 300) → x.transpose(1, 2) → (B, 300, 50)\nConv1d(in_channels=300 (forced: d), out_channels=100, kernel_size=3): each kernel reads 3 whole token vectors = a learned trigram detector\nchannels = embedding dimensions · positions = tokens"},
  img: {rows: ["R", "G", "B"], cols: null, k: 3, out: "Image: (B, 3, H, W). Conv2d(in_channels=3 (forced: RGB), out_channels=64, kernel_size=3)\neach kernel is 3 × 3 × 3: a 3×3 square through all three colour planes · slides right AND down\nchannels = colours · positions = (row, column)"},
  raw: {rows: ["mono"], cols: Array.from({length: 10}, (_, i) => "x" + (i + 3200)), k: 3, out: "Raw audio (Wav2Vec2): (N,) → (B, 1, N). Conv1d(in_channels=1 (forced: mono), out_channels=512, kernel_size=10, stride=5)\neach kernel reads 10 consecutive samples of the single channel\nchannels = 1 · positions = samples (16 000 per second)"},
  mel: {rows: ["mel 0", "mel 1", "mel 2", "…", "mel 79"], cols: Array.from({length: 10}, (_, i) => "f" + i), k: 3, out: "Log-mel (Whisper): (B, 80, 3000). Conv1d(in_channels=80 (forced: mel bands), out_channels=512, kernel_size=3, padding=1)\neach kernel reads 3 consecutive frames × all 80 bands = 240 numbers · never slides across frequency\nchannels = mel bands · positions = 10 ms frames"},
  lid: {rows: ["1 channel"], cols: Array.from({length: 10}, (_, i) => "h" + i), k: 3, out: "Week 5 head: pooled Wav2Vec2 vector (768,) → unsqueeze → (B, 1, 768). Conv1d(in_channels=1 (forced), out_channels=128, kernel_size=3, padding=1)\nthe kernel slides over the 768 FEATURES, not over time (time was already averaged away)\nchannels = 1 · positions = feature index 0…767"}};
let mod = "text";
function w5(){
  const M = MOD[mod], [c, w, h] = setup($("w5c")), xk = +$("w5x").value;
  if (mod === "img"){ const n = 7, sz = 22, xs = 60, ys = 30;
    for (let pl = 2; pl >= 0; pl--){ const ox = xs + pl * 26, oy = ys + pl * 18;
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++){ const on = x >= xk % 5 && x < xk % 5 + 3 && y >= 2 && y < 5; c.fillStyle = on ? "rgba(230,126,34,.55)" : ["rgba(217,83,79,.18)", "rgba(92,184,92,.18)", "rgba(66,139,202,.18)"][pl]; c.fillRect(ox + x * sz, oy + y * sz, sz - 1, sz - 1); }
      c.fillStyle = CH[pl]; c.fillText(M.rows[pl], ox + n * sz + 12, oy + 10); }
    c.fillStyle = "#555"; c.textAlign = "left"; c.fillText("orange: one 3×3 kernel through all 3 planes (depth = C_in = 3)", 330, 60); c.fillText("slider moves it right; it also slides down", 330, 80); }
  else { const R = M.rows.length, C = M.cols.length, cw = Math.min(70, (w - 90) / C), rh = Math.min(34, (h - 40) / R), x0 = 80, y0 = 26;
    for (let r = 0; r < R; r++){ c.fillStyle = "#555"; c.textAlign = "right"; c.fillText(M.rows[r], x0 - 6, y0 + r * rh + rh / 2); c.textAlign = "center";
      for (let col = 0; col < C; col++){ const on = col >= xk && col < xk + M.k; c.fillStyle = on ? "rgba(230,126,34,.5)" : (M.rows[r] === "…" ? "#f7f7f7" : "#e3edf6"); c.fillRect(x0 + col * cw, y0 + r * rh, cw - 2, rh - 2); } }
    M.cols.forEach((t, col) => { c.fillStyle = "#333"; c.fillText(t, x0 + col * cw + cw / 2, y0 + R * rh + 10); });
    c.strokeStyle = ORANGE; c.lineWidth = 2.5; c.strokeRect(x0 + xk * cw - 1, y0 - 2, M.k * cw, R * rh + 2); c.lineWidth = 1;
    c.fillStyle = "#555"; c.textAlign = "left"; c.fillText("↑ channels (all of them inside the kernel)       → positions (the kernel slides this way)", x0, 12); }
  $("w5out").textContent = M.out; }
document.querySelectorAll("#w5 button[data-m]").forEach(b => b.onclick = () => { mod = b.dataset.m; document.querySelectorAll("#w5 button[data-m]").forEach(x => x.classList.toggle("on", x === b)); $("w5x").max = mod === "img" ? 4 : 7; if (+$("w5x").value > +$("w5x").max) $("w5x").value = 0; w5(); });
$("w5x").oninput = w5; $("w5x").max = 7;

function all(){ [w1, w2, w3, w4, w5].forEach(f => { try { f(); } catch (e) { console.error(e); } }); }
M3 = JSON.parse(JSON.stringify(MODELS[msel.value])); all();
let rt; window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(all, 200); });
})();
</script>"""

open("../cnn.html", "w").write(render("CNN, parameter by parameter", "C_in, C_out, kernel, stride, padding, dilation · what you choose vs what is forced · text, images, audio · live widgets", CSS + body + SCRIPT, toc,
     home="index.html", footer="DLP · Quiz 2 · CNN parameters · all widgets compute in your browser"))
print("ok")
