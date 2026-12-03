from page import render

toc = [("read","How to read this page"),("shapes","Shapes: what the numbers mean"),("mlp","Block 1 · Linear layer and MLP"),
       ("conv","Block 2 · Convolution"),("rnn","Block 3 · RNN and LSTM"),("attn","Block 4 · Attention"),
       ("tf","The transformer"),("fe","Front-ends: every data type → (N, d)"),("audio","Speech 1 · Audio foundations"),
       ("w2v","Speech 2 · Wav2Vec2"),("whisper","Speech 3 · Whisper"),("dia","Speech 4 · Diarization and TTS"),
       ("pairs","Confusable pairs"),("hooks","Memory hooks"),("num","Numericals cheat list"),("check","Check yourself")]

body = r"""
<p class="lead">Every model in this course is built from four blocks, wired in one pattern. Learn the blocks once, then each speech model is just a choice of front-end and head around the same transformer body.</p>

<div class="diagram"><div class="flow"><span>front-end<br><small>per data type</small></span><i>→</i><span>transformer body<br><small>shared</small></span><i>→</i><span>head<br><small>per task</small></span></div></div>

<h2 id="read">0. How to read this page</h2>
<p>Each block follows the same order: terms → dimensions → formula → one small worked number → where it reappears. <code>⌊x⌋</code> means round down. Audio is 16 kHz unless stated.</p>
<table><tr><th>Symbol</th><th>Meaning</th><th>Typical value</th></tr>
<tr><td>B</td><td>Batch size: how many examples are processed together</td><td>8, 32</td></tr>
<tr><td>N or T</td><td>Sequence length: number of tokens or frames</td><td>196 patches; 49 audio frames per second</td></tr>
<tr><td>d</td><td>Model width: length of every token vector inside the transformer</td><td>768 (base), 1024 (large)</td></tr>
<tr><td>H, W</td><td>Height and width of an image (or feature map)</td><td>32, 224</td></tr>
<tr><td>K</td><td>Kernel size: width of a convolution window</td><td>3, 16, 400</td></tr>
<tr><td>S</td><td>Stride: how far the kernel moves per step</td><td>1, 2, 320</td></tr>
<tr><td>P</td><td>Padding: zeros added on each side</td><td>0, 1</td></tr>
<tr><td>C_in, C_out</td><td>Channels into and out of a conv layer</td><td>3 (RGB), 512</td></tr>
<tr><td>V</td><td>Vocabulary size</td><td>32 000; 51 865 (Whisper)</td></tr>
<tr><td>sr</td><td>Sample rate: audio samples per second</td><td>16 000 Hz</td></tr>
<tr><td>h, d_k</td><td>Number of attention heads; width per head = d / h</td><td>12, 64</td></tr>
<tr><td>L</td><td>Number of transformer layers (blocks)</td><td>12 (base), 24 (large)</td></tr></table>

<dl class="terms">
<dt>tensor</dt><dd>An array of numbers with a shape. A vector is 1-D, a matrix 2-D.</dd>
<dt>token</dt><dd>One unit the model handles: a subword, an image patch, or 20 ms of audio.</dd>
<dt>embedding</dt><dd>The vector of length d that stands for one token.</dd>
<dt>layer</dt><dd>One learnable transformation, tensor in, tensor out. A <i>hidden</i> layer is any layer whose output you never read directly.</dd>
<dt>parameter</dt><dd>A number the optimizer changes during training (a weight or a bias). Parameter count is the usual size measure.</dd>
<dt>activation</dt><dd>Two meanings. (1) A fixed non-linear function such as ReLU. (2) The tensor a layer outputs for one input. Context decides.</dd>
<dt>architecture vs model</dt><dd>Architecture = the wiring plan, no learned numbers. Model = architecture + trained weights.</dd>
</dl>

<h2 id="shapes">1. Shapes: what the numbers mean</h2>
<p>A shape lists the size of each axis. The numbers only mean something once you know the axis order, and two orders are in common use.</p>
<table><tr><th>Data</th><th>One example</th><th>With batch (PyTorch order)</th><th>Axes</th></tr>
<tr><td>RGB image</td><td><code>32×32×3</code> (textbook, channels last) = <code>(3, 32, 32)</code> (PyTorch, channels first)</td><td><code>(B, 3, 32, 32)</code></td><td>channels, height, width</td></tr>
<tr><td>Raw waveform, mono</td><td><code>(1, 16000)</code> per second</td><td><code>(B, 1, 16000)</code></td><td>channels, time</td></tr>
<tr><td>Log-mel spectrogram</td><td><code>(80, 3000)</code> per 30 s</td><td><code>(B, 80, 3000)</code></td><td>mel bins (used as channels), time</td></tr>
<tr><td>Token sequence</td><td><code>(N, d)</code></td><td><code>(B, N, d)</code></td><td>position, feature</td></tr></table>
<div class="box trick"><b class="tag">Rules</b>
<ul><li>Three numbers for an image = one image, no batch. Four numbers = batch included, and PyTorch puts B first.</li>
<li>Parameter counts and output sizes never depend on B. The batch axis just rides along.</li>
<li>Images have <b>two</b> spatial axes (H, W). Audio has <b>one</b> (time). So images use 2-D conv, audio uses 1-D conv.</li>
<li>"Channels" means colour planes for an image, microphones for a waveform (mono = 1), and frequency bins for a spectrogram (80 for Whisper).</li></ul></div>

<h2 id="mlp">2. Block 1 · Linear layer and MLP</h2>
<p>A linear layer assumes nothing about the input: every input number connects to every output number. Most general block, most wasteful one.</p>
<dl class="terms">
<dt>linear layer</dt><dd><code>y = xW + b</code>. W is the weight matrix, b the bias vector. Also called dense or fully connected.</dd>
<dt>activation function</dt><dd>A fixed non-linear function applied to each number, e.g. ReLU = max(0, x), or GELU. Without it, stacked linear layers collapse into one.</dd>
<dt>MLP (ANN)</dt><dd>Multi-layer perceptron: linear → activation → linear, repeated.</dd>
<dt>logits</dt><dd>Raw output numbers before softmax.</dd>
<dt>softmax</dt><dd>Turns logits into probabilities that sum to 1.</dd>
<dt>loss</dt><dd>One number saying how wrong the output is. Cross-entropy for classification, MSE for regression.</dd>
</dl>
<pre><code>shapes:     x (B, d_in) · W (d_in, d_out) · b (d_out) → y (B, d_out)
parameters: d_in · d_out + d_out        ← ONE layer; bias count = d_out (one per output neuron)</code></pre>
<p>A network has several layers, so apply the formula <b>once per layer and add</b>. The output size of one layer is the input size of the next. Example: MNIST, 28×28 flattened to 784 → hidden 128 → 10 classes.</p>
<table><tr><th>Layer</th><th>d_in</th><th>d_out</th><th>Weights d_in·d_out</th><th>Biases d_out</th><th>Total</th></tr>
<tr><td>1 (784 → 128)</td><td>784</td><td>128</td><td>100 352</td><td>128</td><td>100 480</td></tr>
<tr><td>2 (128 → 10)</td><td>128</td><td>10</td><td>1 280</td><td>10</td><td>1 290</td></tr>
<tr><td><b>Network</b></td><td></td><td></td><td></td><td></td><td><b>101 770</b></td></tr></table>
<div class="box trap"><b class="tag">Trap</b>The bias term is <code>+ d_out</code>, not <code>+ d_in</code>. Layer 1 has 128 output neurons, so 128 biases, not 784.</div>
<h3>Training loop (identical for every architecture on this page)</h3>
<ol><li><b>Forward pass</b>: push a batch through the layers, get logits.</li>
<li><b>Loss</b>: compare logits with targets, get one number.</li>
<li><b>Backward pass (backprop)</b>: the chain rule gives the gradient of the loss for every parameter.</li>
<li><b>Optimizer step</b>: <code>W ← W − lr · gradient</code> (SGD). Adam/AdamW scale each step by running averages of past gradients.</li></ol>
<p>Only the forward pass changes between architectures.</p>
<p><b>Where it reappears:</b> inside every transformer block as the FFN (d → 4d → d), at the end of a CNN as the classifier, and as the projector mapping image/audio vectors into an LLM.</p>
<p><b>Limits that motivate the other blocks:</b> input length must be fixed; shift the image one pixel and the weights see a new problem; parameters grow with input size (a 224×224×3 image into a 1000-wide layer is 150 M weights).</p>

<h2 id="conv">3. Block 2 · Convolution</h2>
<p>A convolution assumes nearby values matter and a pattern means the same thing wherever it appears. One small kernel slides over the whole input, so parameter count does not depend on input size.</p>
<dl class="terms">
<dt>kernel (filter)</dt><dd>A small block of weights. 2-D: shape <code>K × K × C_in</code>. 1-D: <code>K × C_in</code>.</dd>
<dt>convolution</dt><dd>At each position, multiply the kernel with the block of input under it element by element, sum everything (across all channels too), add the bias. One dot product → one number. Slide and repeat.</dd>
<dt>stride S</dt><dd>Step size of the slide. S = 2 halves the output size.</dd>
<dt>padding P</dt><dd>Zeros added around the border. With K = 3, P = 1, S = 1 the size stays the same ("same" padding).</dd>
<dt>channel</dt><dd>Depth of the input. Each kernel produces one output channel, called a <i>feature map</i>.</dd>
<dt>pooling</dt><dd>Downsampling by taking max or mean over a window. No weights.</dd>
<dt>receptive field</dt><dd>How much of the original input one output number can see. Grows with depth: edges → textures → objects.</dd>
<dt>1×1 conv</dt><dd>K = 1. Mixes channels only. Used to change channel count cheaply.</dd>
<dt>weight sharing</dt><dd>The same kernel weights are used at every position. This is why conv is cheap.</dd>
</dl>

<div class="box trick"><b class="tag">The rule that connects input, kernel and output</b>
<ul><li><b>Kernel depth = C_in, always.</b> It is forced, so people leave it out: "16 kernels of 3×3" on an RGB image really means 16 kernels of <b>3×3×3</b>.</li>
<li><b>Number of kernels = C_out, by choice.</b></li>
<li>Each kernel sums over all input channels, so the input's depth is <i>consumed</i>. The kernel count becomes the output's depth.</li></ul></div>

<pre><code>output size (each spatial axis):  N_out = ⌊ (N_in + 2P − K) / S ⌋ + 1
parameters:                        (K · K · C_in + 1) · C_out        ← multiply by C_out
                                    └ one kernel ┘ └bias┘   └ how many kernels</code></pre>
<p>Read the size formula as a story: <code>N_in + 2P</code> is the padded track; subtract K for the room left after the first placement; divide by S to count further steps; add 1 for the first placement. Image size does not appear in the parameter formula: that is weight sharing.</p>
<p>Shapes: 2-D input <code>(B, C_in, H, W)</code> → <code>(B, C_out, H_out, W_out)</code>. 1-D (audio) input <code>(B, C_in, T)</code> → <code>(B, C_out, T_out)</code>. Same formula, one axis.</p>

<h3>Worked examples, every symbol filled in</h3>
<table><tr><th></th><th>A · small CNN</th><th>B · same, stride 2</th><th>C · ViT patch embedding</th><th>D · Wav2Vec2 layer 1</th></tr>
<tr><td>Input (one example)</td><td>32×32×3</td><td>32×32×3</td><td>224×224×3</td><td>mono waveform, 16 000 samples</td></tr>
<tr><td>H, W (or T)</td><td>32, 32</td><td>32, 32</td><td>224, 224</td><td>T = 16 000</td></tr>
<tr><td>C_in</td><td>3</td><td>3</td><td>3</td><td>1</td></tr>
<tr><td>K (chosen)</td><td>3</td><td>3</td><td>16</td><td>10</td></tr>
<tr><td>Full kernel (depth forced = C_in)</td><td>3×3×<b>3</b> = 27</td><td>3×3×<b>3</b> = 27</td><td>16×16×<b>3</b> = 768</td><td>10×<b>1</b> = 10</td></tr>
<tr><td>C_out = number of kernels (chosen)</td><td>16</td><td>16</td><td>768</td><td>512</td></tr>
<tr><td>S, P</td><td>1, 1</td><td>2, 1</td><td>16, 0</td><td>5, 0</td></tr>
<tr><td>Output size</td><td>⌊(32+2−3)/1⌋+1 = 32</td><td>⌊(32+2−3)/2⌋+1 = 16</td><td>⌊(224−16)/16⌋+1 = 14</td><td>⌊(16000−10)/5⌋+1 = 3199</td></tr>
<tr><td>Output tensor</td><td>32×32×16</td><td>16×16×16</td><td>14×14×768</td><td>(512, 3199)</td></tr>
<tr><td>Parameters</td><td>(27+1)·16 = 448</td><td>448 (stride changes size, not weights)</td><td>(768+1)·768 = 590 592</td><td>(10+1)·512 = 5 632 by the formula; Wav2Vec2-base sets <code>conv_bias=False</code>, so 5 120</td></tr></table>
<div class="box nb"><b class="tag">Why C has two 768s</b>16·16·3 = 768 is the size of one kernel. 768 kernels is a choice: the ViT sets C_out = d so each patch becomes one d-vector. Same number, different meaning.</div>

<h3>Stacking layers: the chain</h3>
<div class="diagram"><div class="flow"><span>3×32×32</span><i>→ 16 kernels of 3×3×<b>3</b> →</i><span>16×32×32</span><i>→ 32 kernels of 3×3×<b>16</b> →</i><span>32×32×32</span></div></div>
<p>Layer 2's kernels are 16 deep because layer 1 produced 16 channels. Layer 2 parameters = (3·3·16 + 1)·32 = 4 640. Same idea as the MLP: one layer's output is the next layer's input.</p>
<p><b>Why conv beats an MLP here:</b> example A maps 3 072 inputs to 16 384 outputs. An MLP doing that needs about 50 M weights. The conv needs 448.</p>
<p><b>Stacked strides multiply.</b> Seven 1-D conv layers with strides 5, 2, 2, 2, 2, 2, 2 give total stride 5·2⁶ = 320. That one number drives all the Wav2Vec2 numericals.</p>
<p><b>Classic CNN</b> (LeNet, VGG, ResNet): [conv + activation + pool] repeated, then flatten, then an MLP classifier. ResNet adds residual connections (section 6) so very deep stacks still train.</p>

<h2 id="rnn">4. Block 3 · RNN and LSTM</h2>
<p>An RNN assumes order matters. It reads one step at a time and carries a running memory. It ruled speech and text from about 2014 to 2018 and still appears inside diarization models.</p>
<dl class="terms">
<dt>hidden state h_t</dt><dd>The memory vector after reading step t. Shape <code>(d_h)</code>.</dd>
<dt>recurrence</dt><dd>The same weights at every step: <code>h_t = tanh(W_x x_t + W_h h_{t−1} + b)</code>.</dd>
<dt>vanishing gradient</dt><dd>Backprop through many steps shrinks the gradient towards zero, so early inputs stop influencing the loss.</dd>
<dt>LSTM / GRU</dt><dd>RNN variants with gates (sigmoid switches) that decide what to keep, forget and output. They fix vanishing gradients for a few hundred steps.</dd>
<dt>bidirectional</dt><dd>Two RNNs, one reading forward and one backward, outputs concatenated.</dd>
<dt>seq2seq</dt><dd>An encoder RNN compresses the input into a final h; a decoder RNN writes the output from it.</dd>
</dl>
<pre><code>shapes:     (B, T, d_in) → (B, T, d_h)  all states, or  (B, d_h)  last state only
parameters: plain RNN = d_h·(d_in + d_h) + d_h        LSTM ≈ 4 × that (4 gates)</code></pre>
<p>Sample: d_in = 80 mel bins, d_h = 256. Plain RNN = 256·(80+256) + 256 = 86 272. LSTM ≈ 4 · 86 272 = 345 088 (PyTorch keeps two bias vectors per gate, so it reports 4·256 = 1 024 more).</p>
<p><b>Why attention replaced it:</b> step t cannot be computed before step t−1, so training cannot run in parallel across time; and the whole past must fit in one fixed vector.</p>

<h2 id="attn">5. Block 4 · Attention</h2>
<p>Attention lets every token look at every other token, weighted by how similar their contents are. No fixed memory, no reading in order, so it runs in parallel and reaches far back.</p>
<dl class="terms">
<dt>query Q</dt><dd>What the current token is looking for.</dd>
<dt>key K</dt><dd>What each token advertises about itself. (Not the kernel K from section 3.)</dd>
<dt>value V</dt><dd>What each token hands over if attended to.</dd>
<dt>projections</dt><dd>Q, K, V all come from the same input X through three linear layers: <code>Q = XW_Q</code>, <code>K = XW_K</code>, <code>V = XW_V</code>.</dd>
<dt>attention weights</dt><dd>Softmax of the query–key dot products. Each row sums to 1.</dd>
<dt>self-attention</dt><dd>Q, K, V from the same sequence.</dd>
<dt>cross-attention</dt><dd>Q from one sequence (decoder), K and V from another (encoder). How Whisper's text decoder reads the audio.</dd>
<dt>causal (masked)</dt><dd>A token may attend only to earlier positions. Used in decoders.</dd>
<dt>head</dt><dd>One independent attention computation on a slice of width d_k = d / h. Multi-head = h of them, concatenated.</dd>
</dl>
<pre><code>Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V

shapes (one head):  X (N, d) → Q, K, V (N, d_k) → Q·Kᵀ (N, N) → output (N, d_k)</code></pre>
<div class="box analogy"><b class="tag">The formula as a story</b><code>Q·Kᵀ</code> is the core: a table of dot products, one per (query, key) pair. <code>√d_k</code> is only a normaliser so the numbers do not grow with width and saturate the softmax. Softmax turns each row into weights. Multiplying by V takes a weighted average of the values.</div>
<p><b>Sample:</b> N = 4, d_k = 2. Query of token 1 = (1, 0). Keys = (1, 0), (0, 1), (1, 1), (−1, 0).</p>
<table><tr><th>Step</th><th>Key 1</th><th>Key 2</th><th>Key 3</th><th>Key 4</th></tr>
<tr><td>dot product q·k</td><td>1</td><td>0</td><td>1</td><td>−1</td></tr>
<tr><td>÷ √2 ≈ 1.41</td><td>0.71</td><td>0</td><td>0.71</td><td>−0.71</td></tr>
<tr><td>softmax</td><td>0.37</td><td>0.18</td><td>0.37</td><td>0.09</td></tr></table>
<p>Token 1's output = 0.37·v₁ + 0.18·v₂ + 0.37·v₃ + 0.09·v₄.</p>
<p><b>Cost:</b> the (N, N) table grows with N². Double the sequence, quadruple the cost. This is why audio is compressed to ~50 tokens per second before it reaches attention.</p>
<p><b>Parameters</b> of one multi-head attention: four d×d matrices (W_Q, W_K, W_V, output W_O) = 4d². d = 768 → ≈ 2.36 M.</p>
<p>Attention is order-blind: shuffle the tokens and the outputs shuffle identically. Position must be added separately (next section).</p>

<h2 id="tf">6. The transformer</h2>
<p>A transformer is a stack of L identical blocks. Each block has two sub-layers: attention, which mixes information <i>across</i> tokens, and an FFN, which transforms <i>each</i> token on its own. Residual connections and layer norm wrap both.</p>
<div class="diagram"><div class="flow" style="flex-direction:column">
<span>input (B, N, d)</span><i>↓</i>
<span>Layer norm</span><i>↓</i>
<span><b>Multi-head self-attention</b> · tokens talk · 4d² params</span><i>↓</i>
<span>Add input back (residual)</span><i>↓</i>
<span>Layer norm</span><i>↓</i>
<span><b>FFN: d → 4d → d</b> · per token · 8d² params</span><i>↓</i>
<span>Add input back (residual)</span><i>↓</i>
<span>output (B, N, d) · same shape · repeat L times</span></div></div>
<dl class="terms">
<dt>FFN</dt><dd>Feed-forward network: the MLP from Block 1, applied to each token separately. Linear d → 4d, GELU, linear 4d → d. Its first linear is called fc1.</dd>
<dt>residual (skip)</dt><dd><code>output = input + sublayer(input)</code>. Each block only learns a correction; gradients flow straight back through the sum.</dd>
<dt>layer norm</dt><dd>For each token, rescale its d numbers to mean 0 and variance 1, then scale and shift with two learned vectors. Pre-norm (above) is the modern layout.</dd>
<dt>positional encoding</dt><dd>A vector added to each embedding so the model knows position. Sinusoidal (fixed), learned, rotary (RoPE), or a conv (Wav2Vec2).</dd>
<dt>encoder</dt><dd>Blocks with bidirectional attention: each token sees the whole input.</dd>
<dt>decoder</dt><dd>Blocks with causal attention. In an encoder-decoder, each decoder block also has a cross-attention sub-layer reading the encoder output.</dd>
<dt>head (task head)</dt><dd>The final layer(s) after the stack: linear d → V for next-token or CTC; mean-pool then linear d → classes for classification.</dd>
</dl>
<p>The shape never changes inside the stack: <code>(B, N, d)</code> in and out of every block. Only the front-end and the head change shapes.</p>
<pre><code>per block:  attention 4d²  +  FFN 2·(d·4d) = 8d²  ≈ 12d²      (biases and norms ignored)
d = 768:    2.36 M          +  4.72 M             ≈ 7.1 M
12 blocks ≈ 85 M  (+ embeddings → BERT-base / Wav2Vec2-base ≈ 95 M)</code></pre>
<p>The FFN holds two thirds of the weights. The past-paper "fc1 = 256 × 768/4 = 49 152" is a lecture Conv1d head whose in_features came from 256 channels × (768/4) positions; it uses the same in_features × out_features logic.</p>
<table><tr><th>Variant</th><th>Attention</th><th>Sees</th><th>Examples</th><th>Typical use</th></tr>
<tr><td>Encoder-only</td><td>bidirectional self</td><td>whole input</td><td>BERT, ViT, Wav2Vec2, HuBERT</td><td>classify, embed, CTC transcribe</td></tr>
<tr><td>Decoder-only</td><td>causal self</td><td>past only</td><td>GPT, Llama</td><td>generate text (LLMs)</td></tr>
<tr><td>Encoder-decoder</td><td>encoder bidirectional; decoder causal + cross</td><td>decoder reads full encoder output</td><td>T5, Whisper, SpeechT5</td><td>translate, transcribe, synthesize</td></tr></table>
<div class="box nb"><b class="tag">Naming, smallest to largest</b>attention = an operation · block = attention + FFN + norm + residual · transformer = the stacked architecture · model = a transformer with trained weights (<code>whisper-small</code>) · LLM = a model, almost always decoder-only, trained on text to predict the next token · product = an LLM plus post-training, serving and a UI. Some LLMs are not transformers (Mamba, RWKV); many transformers are not LLMs (ViT, Wav2Vec2).</div>

<h2 id="fe">7. Front-ends: every data type → (N, d)</h2>
<p>A transformer never takes raw text, pixels or samples. It takes N vectors of width d. Each data type needs a front-end to get there.</p>
<table><tr><th>Data</th><th>Raw shape</th><th>Front-end</th><th>Output</th><th>Token =</th></tr>
<tr><td>Text</td><td>string</td><td>tokenizer (BPE/SentencePiece) → ids <code>(N,)</code> → embedding table <code>(V, d)</code></td><td>(N, d)</td><td>a subword</td></tr>
<tr><td>Image (ViT)</td><td>(3, 224, 224)</td><td>patchify + linear = <code>Conv2d(K=16, S=16)</code></td><td>(196, d)</td><td>a 16×16 patch</td></tr>
<tr><td>Waveform (Wav2Vec2)</td><td>(1, 16 000 per s)</td><td>7 conv1d layers, total stride 320</td><td>(49 per s, d)</td><td>20 ms</td></tr>
<tr><td>Log-mel (Whisper)</td><td>(80, 3000 per 30 s)</td><td>2 conv1d layers, second stride 2</td><td>(1500, d)</td><td>20 ms</td></tr></table>
<ul><li><b>Text:</b> the tokenizer is not a neural network and not "the encoder"; it outputs integers. V = 32 000, d = 768 → embedding table of 24.6 M parameters.</li>
<li><b>Image:</b> you flatten <i>per patch</i> (16·16·3 = 768 numbers), not the whole image. Flattening all 150 528 numbers into one row is the MLP approach and loses which pixels are neighbours.</li>
<li><b>Multimodal LLM</b> (LLaVA style): image → vision encoder (a ViT such as CLIP or SigLIP) → MLP projector into the LLM's d → placed next to the text embeddings.</li>
<li><b>Video:</b> patches per frame, or 3-D tubelets across frames, then a transformer.</li></ul>
<div class="box trap"><b class="tag">Why audio gets a conv front-end, not an RNN</b>Text is a sequence too, so "temporal" is not the dividing line. Audio is different because it is continuous (no natural tokens), long (16 000 numbers per second), and its meaning sits in short local windows (a phoneme lasts tens of ms). A conv compresses local detail to ~50 tokens per second, which attention can afford. One second of raw samples as tokens would need a 16 000 × 16 000 attention table, 256 M entries per head per layer, and one sample alone means almost nothing.</div>

<h2 id="audio">8. Speech 1 · Audio foundations (M0)</h2>
<p>Every model in weeks 5–8 starts by cutting audio into 20–25 ms frames, the shortest stretch that carries a stable sound. Full detail: <a href="M0_audio_foundations.html">M0 page</a>.</p>
<dl class="terms">
<dt>sample</dt><dd>One amplitude measurement, float in [−1, 1] or int16.</dd>
<dt>sample rate sr</dt><dd>Samples per second. Speech models: 16 kHz. Resample before feeding a model. <code>librosa.load</code> without <code>sr</code> resamples to 22 050.</dd>
<dt>Nyquist</dt><dd>Highest frequency representable = sr / 2. 16 kHz keeps up to 8 kHz, enough for speech.</dd>
<dt>frame, hop</dt><dd>Window of 25 ms = 400 samples, moved by 10 ms = 160 samples. Frames overlap.</dd>
<dt>STFT, spectrogram</dt><dd>Fourier transform per frame → energy per frequency per frame. n_fft = 400 gives 201 frequency bins.</dd>
<dt>mel filterbank</dt><dd>80 triangular filters squashing 201 bins into 80 bands on a hearing-like scale.</dd>
<dt>log-mel</dt><dd>log of the mel energies, shape <code>(80, frames)</code>. Input of Whisper; target of TTS.</dd>
</dl>
<pre><code>samples = sr × seconds          frames ≈ samples / hop (+1 if centred)</code></pre>
<table><tr><th>Quantity</th><th>Computation</th><th>Result</th></tr>
<tr><td>3 s at 16 kHz</td><td>16 000 × 3</td><td>48 000 samples</td></tr>
<tr><td>25 ms window / 10 ms hop</td><td>0.025 × 16 000 / 0.010 × 16 000</td><td>400 / 160 samples</td></tr>
<tr><td>Frames in 30 s</td><td>480 000 / 160</td><td>3000 → Whisper input <code>(1, 80, 3000)</code></td></tr>
<tr><td>3 s as int16 / float32</td><td>48 000 × 2 B / × 4 B</td><td>96 kB / 192 kB</td></tr></table>
<p>A spectrogram <code>(80, T)</code> can be read two ways: as a 1-channel image (slide a 2-D kernel over frequency and time) or as an 80-channel 1-D signal (slide along time only, Whisper's choice). The axis you slide along decides which.</p>

<h2 id="w2v">9. Speech 2 · Wav2Vec2 (M1 language ID, M3 CTC)</h2>
<p>Encoder-only transformer with a 1-D CNN front-end on raw waveform. Pretrained by self-supervision on unlabeled audio, then fine-tuned with a small head. Detail: <a href="M1_language_id.html">M1</a>, <a href="M1b_week5_convolutions_stepped.html">M1b</a>, <a href="M3_asr.html">M3</a>.</p>
<ol><li>Waveform <code>(B, samples)</code>, normalised by the processor to mean 0, variance 1.</li>
<li>Feature encoder: 7 conv1d, 512 channels each, kernels 10,3,3,3,3,2,2, strides 5,2,2,2,2,2,2 → <code>(B, T, 512)</code>.</li>
<li>Feature projection: layer norm + linear 512 → 768.</li>
<li>Positional conv (grouped conv1d, kernel 128) added in.</li>
<li>12 encoder blocks, d = 768, 12 heads → <code>(B, T, 768)</code>.</li>
<li>Task head.</li></ol>
<p>The frame formula is section 3's output formula applied to the whole stack: receptive field K = 400, total stride S = 320, P = 0.</p>
<pre><code>T = ⌊ (N_samples − 400) / 320 ⌋ + 1   ≈ N_samples / 320</code></pre>
<table><tr><th>Audio</th><th>Computation</th><th>T</th></tr>
<tr><td>1 s = 16 000</td><td>⌊15 600/320⌋ + 1 = 48 + 1</td><td>49</td></tr>
<tr><td>2 s = 32 000</td><td>⌊31 600/320⌋ + 1 = 98 + 1</td><td>99</td></tr>
<tr><td>10 s = 160 000</td><td>⌊159 600/320⌋ + 1 = 498 + 1</td><td>499</td></tr>
<tr><td>"factor 320" wording</td><td>N / 320 (3.5 s → 56 000/320)</td><td>175</td></tr></table>
<p>Each frame adds 320/16 000 = 20 ms and looks at a 25 ms window.</p>
<p><b>Pretraining:</b> mask some frames, quantise the true frames into discrete codes, train the transformer to pick the right code among distractors (contrastive loss). No transcripts needed.</p>
<p><b>Head 1, language ID</b> (sequence → one label): mean-pool over T → <code>(B, 768)</code> → linear → classes. 10 languages: 768·10 + 10 = 7 690 parameters.</p>
<p><b>Head 2, CTC ASR</b> (sequence → shorter sequence): linear 768 → V on every frame → <code>(B, T, V)</code>, V = characters + blank.</p>
<dl class="terms">
<dt>blank ∅</dt><dd>"No new character here". Lets T frames spell a text shorter than T.</dd>
<dt>collapse rule</dt><dd>Merge repeats, then drop blanks: <code>h h ∅ e e ∅ l l ∅ l o</code> → <code>hello</code>. The blank between the l's keeps them separate.</dd>
<dt>CTC loss</dt><dd>−log of the summed probability of all alignments that collapse to the target (dynamic programming).</dd>
<dt>greedy decoding</dt><dd>Argmax per frame, then collapse. Beam search + LM improves it.</dd>
<dt>constraint</dt><dd>T ≥ target length (+ blanks between repeats). 2 s → 99 frames → at most 99 characters.</dd>
</dl>
<pre><code>WER = (S + D + I) / N_ref        S substitutions · D deletions · I insertions · N_ref reference words</code></pre>
<p>Sample: 10 reference words, 2 substituted, 1 missing, 1 extra → (2+1+1)/10 = 40%. Can exceed 100%. CER = same at character level. Never run Whisper's <code>BasicTextNormalizer</code> on Devanagari before scoring: it strips the matras.</p>

<h2 id="whisper">10. Speech 3 · Whisper (M3, NPPE-2)</h2>
<p>Encoder-decoder transformer. The encoder reads a 30 s log-mel; the decoder is a small text language model that writes the transcript token by token while cross-attending to the encoder. Trained supervised on 680 000 hours of web audio with transcripts.</p>
<ol><li>Pad or cut audio to 30 s → 480 000 samples.</li>
<li>Log-mel, n_fft 400, hop 160, 80 bins → <code>(B, 80, 3000)</code>.</li>
<li>Conv1d(80 → d, K=3, S=1, P=1) + GELU → <code>(B, d, 3000)</code>. Here C_in = 80: the mel bins are the channels.</li>
<li>Conv1d(d → d, K=3, S=2, P=1) + GELU → <code>(B, d, 1500)</code>, transposed to <code>(B, 1500, d)</code>.</li>
<li>+ sinusoidal positions → encoder blocks → <code>(B, 1500, d)</code>.</li>
<li>Decoder starts from <code>&lt;|startoftranscript|&gt; &lt;|hi|&gt; &lt;|transcribe|&gt; &lt;|notimestamps|&gt;</code>, then predicts tokens (V = 51 865) with causal self-attention + cross-attention to the 1500 encoder vectors.</li></ol>
<p>Stride-2 conv by section 3's formula: ⌊(3000 + 2 − 3)/2⌋ + 1 = 1499 + 1 = <b>1500</b>. 30 s → 1500 tokens, 50 per second, same rate as Wav2Vec2. First conv parameters for whisper-small (d = 768): (3·80 + 1)·768 = 185 088.</p>
<table><tr><th>Size</th><th>d</th><th>Layers</th><th>Heads</th><th>Parameters</th></tr>
<tr><td>tiny</td><td>384</td><td>4</td><td>6</td><td>39 M</td></tr>
<tr><td>base</td><td>512</td><td>6</td><td>8</td><td>74 M</td></tr>
<tr><td>small</td><td>768</td><td>12</td><td>12</td><td>244 M</td></tr>
<tr><td>medium</td><td>1024</td><td>24</td><td>16</td><td>769 M</td></tr>
<tr><td>large</td><td>1280</td><td>32</td><td>20</td><td>1.55 B</td></tr></table>
<table><tr><th></th><th>Wav2Vec2 + CTC</th><th>Whisper</th></tr>
<tr><td>Architecture</td><td>encoder-only</td><td>encoder-decoder</td></tr>
<tr><td>Input</td><td>raw waveform, any length</td><td>log-mel, fixed 30 s</td></tr>
<tr><td>Output</td><td>one token per frame, collapsed</td><td>autoregressive text, any length</td></tr>
<tr><td>Blank symbol</td><td>yes</td><td>no</td></tr>
<tr><td>Punctuation, casing</td><td>only if in the character set</td><td>yes, it is a language model</td></tr>
<tr><td>Hallucination</td><td>rare</td><td>yes, especially on silence</td></tr>
<tr><td>Decoding cost</td><td>one forward pass</td><td>one decoder step per output token</td></tr></table>
<dl class="terms">
<dt>autoregressive</dt><dd>Each output token is fed back as input for the next step.</dd>
<dt>teacher forcing</dt><dd>In training the decoder gets the ground-truth previous tokens, so all positions train in parallel.</dd>
<dt>hallucination</dt><dd>Fluent output with no support in the audio.</dd>
</dl>
<p><b>NPPE-2 link:</b> keep the encoder and front-end (frozen or low learning rate), train the decoder on Hindi audio paired with text that keeps the disfluencies; generate with <code>generate(language='hi', task='transcribe')</code>; score WER/CER on raw Devanagari.</p>

<h2 id="dia">11. Speech 4 · Diarization (M2) and TTS (M4)</h2>
<p>Diarization answers "who spoke when". TTS runs ASR backwards. Detail: <a href="M2_diarization.html">M2</a>, <a href="M4_tts.html">M4</a>.</p>
<h3>Diarization</h3>
<div class="diagram"><div class="flow"><span>VAD</span><i>→</i><span>segment 1.5–3 s</span><i>→</i><span>speaker embedding per segment</span><i>→</i><span>cluster (cosine)</span><i>→</i><span>(start, end, speaker)</span></div></div>
<dl class="terms">
<dt>VAD</dt><dd>Voice activity detection: speech vs silence.</dd>
<dt>speaker embedding</dt><dd>One vector per segment capturing voice identity, not words. x-vector (TDNN = dilated 1-D CNN, 512-d) or ECAPA-TDNN (192-d). Trained as speaker classification; keep the penultimate layer.</dd>
<dt>clustering</dt><dd>Group embeddings by cosine similarity: agglomerative, spectral, k-means (speaker count given) or DBSCAN (count found).</dd>
<dt>cosine similarity</dt><dd>Dot product of two unit-length vectors; 1 = same direction.</dd>
<dt>DER</dt><dd>(missed speech + false alarm + speaker confusion) / total speech time.</dd>
<dt>pyannote segmentation</dt><dd>SincNet conv front-end + bidirectional LSTM: where RNNs survive.</dd>
</dl>
<pre><code>embedding values = speakers × segments × dim        memory = values × 4 B / 1024²  (MiB)</code></pre>
<p>Samples: 150 × 20 × 512 = 1 536 000 values. 200 × 15 × 512 = 1 536 000 values × 4 B = 5.86 MiB ≈ 6 MB.</p>
<h3>TTS (SpeechT5)</h3>
<div class="diagram"><div class="flow"><span>text → characters</span><i>→</i><span>encoder</span><i>→</i><span>decoder + speaker x-vector (512)</span><i>→</i><span>mel frames, r per step</span><i>→</i><span>post-net</span><i>→</i><span>HiFi-GAN vocoder</span><i>→</i><span>waveform</span></div></div>
<dl class="terms">
<dt>reduction factor r</dt><dd>Mel frames predicted per decoder step. r = 2 halves the steps; target length rounds down to a multiple of r.</dd>
<dt>vocoder</dt><dd>Turns a spectrogram back into a waveform. HiFi-GAN uses transposed convs; Griffin-Lim is the non-neural one.</dd>
<dt>transposed conv</dt><dd>A conv that lengthens. Size: <code>N_out = (N_in − 1)·S + K − 2P</code>.</dd>
<dt>losses</dt><dd>L1/L2 on mel frames; binary cross-entropy on the stop token.</dd>
</dl>
<p>The speaker embedding conditions SpeechT5 (the decoder), not the vocoder.</p>
<table><tr><th>Question</th><th>Computation</th><th>Result</th></tr>
<tr><td>200 mel frames, hop 160</td><td>200 × 160</td><td>32 000 samples = 2 s</td></tr>
<tr><td>target 201 frames, r = 2</td><td>⌊201/2⌋ × 2</td><td>200 frames, 100 steps</td></tr>
<tr><td>3 s of speech as mel</td><td>48 000 / 160</td><td>300 frames → (80, 300)</td></tr></table>
<div class="box trick"><b class="tag">Symmetry</b>ASR convs downsample 16 000 samples/s to 50 frames/s at the start. The TTS vocoder upsamples 100 mel frames/s back to 16 000 samples/s at the end.</div>

<h2 id="pairs">12. Confusable pairs</h2>
<table><tr><th>This</th><th>vs that</th><th>Difference</th></tr>
<tr><td><code>tokenizer.encode()</code></td><td>transformer encoder</td><td>string → ids, no learning vs a stack of attention blocks</td></tr>
<tr><td>Wav2Vec2 "feature encoder"</td><td>Wav2Vec2 "encoder"</td><td>CNN front-end vs the 12 transformer blocks</td></tr>
<tr><td>vision encoder</td><td>patch embedding</td><td>a whole ViT vs its single first conv</td></tr>
<tr><td>kernel size K</td><td>full kernel shape</td><td>3 vs 3×3×C_in</td></tr>
<tr><td>kernel depth</td><td>number of kernels</td><td>forced = C_in vs chosen = C_out</td></tr>
<tr><td>K (kernel)</td><td>K (key)</td><td>conv window size vs attention keys</td></tr>
<tr><td>channels-last 32×32×3</td><td>channels-first (3, 32, 32)</td><td>same image, different axis order</td></tr>
<tr><td>embedding</td><td>hidden state</td><td>token vector at input vs after some blocks; both width d</td></tr>
<tr><td>stride</td><td>hop</td><td>same idea; conv vs STFT</td></tr>
<tr><td>STFT frame</td><td>Wav2Vec2 frame</td><td>10 ms hop, 25 ms window vs 20 ms stride, 25 ms window</td></tr>
<tr><td>kernel size</td><td>receptive field</td><td>one layer's window vs input seen by a deep output</td></tr>
<tr><td>parameters</td><td>activations</td><td>learned weights vs per-input tensors that scale with B and N</td></tr>
<tr><td>transformer</td><td>LLM</td><td>architecture vs a model built from it on text</td></tr>
<tr><td>CTC</td><td>autoregressive decoding</td><td>one token per frame, collapsed vs one token per step, fed back</td></tr>
<tr><td>WER</td><td>CER</td><td>word vs character edit distance</td></tr>
<tr><td>diarization</td><td>speaker ID</td><td>who spoke when, no names vs matching a known person</td></tr>
<tr><td>spectrogram</td><td>mel spectrogram</td><td>201 linear bins vs 80 perceptual bins</td></tr></table>

<h2 id="hooks">13. Memory hooks</h2>
<ul><li>Four blocks, four assumptions: <b>E</b>veryone, <b>N</b>ear, <b>N</b>ext, <b>A</b>nyone (MLP, Conv, RNN, Attention).</li>
<li>Conv size: "pad, place, step, plus one" = ⌊(N + 2P − K)/S⌋ + 1.</li>
<li>Kernels: "depth is given, count is chosen" (depth = C_in, count = C_out).</li>
<li>Parameters: per layer, then add. Bias = one per output.</li>
<li>Attention: Q·Kᵀ is the table, √d_k only normalises, softmax makes weights, V gets averaged.</li>
<li>Speech rates per second: 16 k samples · 100 STFT frames · 50 model tokens.</li>
<li>Whisper 3000 → 1500: one stride-2 conv.</li>
<li>ASR downsamples at the start; TTS upsamples at the end.</li></ul>

<h2 id="num">14. Numericals cheat list</h2>
<table><tr><th>Formula</th><th>Example</th></tr>
<tr><td>linear params = d_in·d_out + d_out, per layer</td><td>784·128+128 = 100 480</td></tr>
<tr><td>conv out = ⌊(N + 2P − K)/S⌋ + 1</td><td>(32+2−3)/1 → 32; (3000+2−3)/2 → 1500</td></tr>
<tr><td>conv params = (K·K·C_in + 1)·C_out</td><td>(9·3+1)·16 = 448</td></tr>
<tr><td>samples = sr × s</td><td>16 000 × 3 = 48 000</td></tr>
<tr><td>Wav2Vec2 T = ⌊(N − 400)/320⌋ + 1</td><td>1 s → 49; "factor 320" → N/320</td></tr>
<tr><td>ViT patches = (H/p)·(W/p)</td><td>(224/16)² = 196</td></tr>
<tr><td>attention table = N × N per head</td><td>1500² = 2.25 M</td></tr>
<tr><td>block params ≈ 12d²</td><td>d = 768 → 7.1 M</td></tr>
<tr><td>WER = (S + D + I)/N_ref</td><td>(2+1+1)/10 = 40%</td></tr>
<tr><td>embedding memory = count × dim × 4 B / 1024²</td><td>200×15×512 → 5.86 MiB</td></tr>
<tr><td>Whisper input</td><td>(1, 80, 3000) per ≤ 30 s</td></tr>
<tr><td>TTS samples = frames × hop</td><td>200 × 160 = 32 000</td></tr>
<tr><td>reduction factor r</td><td>round target frames down to a multiple of r</td></tr></table>

<h2 id="check">15. Check yourself</h2>
<div class="q"><div class="src">Shapes</div>Is <code>64×64×3</code> one image or a batch? What is it in PyTorch order with batch 8?
<details><summary>Answer</summary>One image (three numbers). With batch: <code>(8, 3, 64, 64)</code>.</details></div>
<div class="q"><div class="src">Conv</div>Input 64×64×3, 32 kernels of 5×5, S = 1, P = 2. Full kernel shape, output tensor, parameters?
<details><summary>Answer</summary>Kernel 5×5×3. Output ⌊(64+4−5)/1⌋+1 = 64 → 64×64×32. Parameters (75+1)·32 = 2 432.</details></div>
<div class="q"><div class="src">Chain</div>A second conv on that output uses 64 kernels of 3×3. Kernel depth and parameters?
<details><summary>Answer</summary>Depth 32 (= previous C_out). (9·32+1)·64 = 18 496.</details></div>
<div class="q"><div class="src">MLP</div>784 → 256 → 64 → 10. Total parameters?
<details><summary>Answer</summary>(784·256+256) + (256·64+64) + (64·10+10) = 200 960 + 16 448 + 650 = 218 058.</details></div>
<div class="q"><div class="src">Speech</div>Why not feed the raw 16 kHz waveform straight into a transformer, one sample per token?
<details><summary>Answer</summary>Attention cost grows as N²: 16 000 tokens per second is a 256 M-entry table per head per layer. And one sample alone carries almost no meaning; a phoneme spans hundreds of samples. A conv front-end compresses to ~50 meaningful tokens per second first.</details></div>
<div class="q"><div class="src">Whisper</div>Parameters of Whisper-tiny's first conv (d = 384, K = 3, C_in = 80)?
<details><summary>Answer</summary>(3·80 + 1)·384 = 92 544.</details></div>
"""

open("../pages/F0_dl_building_blocks.html","w").write(render(
    "Foundations · DL building blocks → transformer → speech",
    "DLP Quiz 2 prep · read before M0 · MLP, convolution, RNN, attention, transformer, and how each speech model is assembled from them",
    body, toc))
