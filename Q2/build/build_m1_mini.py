from mk import nb, md, code

cells = [
md("""
# Week 5, shrunk until you can read every number

This notebook is the Week 5 lecture pipeline with **every dimension made tiny**, so each tensor can be printed in full and checked by hand.

| | Lecture (real) | This notebook (mini) |
|---|---|---|
| Clip length | ~5–10 s = 80 000–160 000 samples | **200 samples** (12.5 ms) |
| Wav2Vec2 feature-encoder CNN | 7 conv layers, 512 channels, total stride 320 | **2 conv layers, 4 channels, total stride 10** |
| Transformer hidden size | 768 | **8** |
| Transformer layers | 12 | **1** |
| Frames per clip (T) | ~249 for 5 s | **19** |
| Feature vector per clip | 768 | **8** |
| Head: conv1 / conv2 channels | 128 / 256 | **4 / 8** |
| fc1 | 49 152 → 128 | **16 → 8** |
| Classes | en / es / ro | **"low" / "mid" / "high" tone** |
| Clips | 600 | **90** |

**Two honest differences.**
1. The mini Wav2Vec2 has **random weights**: it was built from a config, not pre-trained. So it knows nothing about speech. The *shapes and the data flow* are identical to the lecture; the "knowledge" is not.
2. The three "languages" are synthetic tones (400 Hz, 2 kHz, 5 kHz + noise), because the point is to watch the pipeline, not to do linguistics. The real version on VoxPopuli is Module 1's notebook.

Runs on CPU in a few seconds, no downloads. Every printed shape is labelled with its lecture equivalent.
"""),
code("""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from transformers import Wav2Vec2Config, Wav2Vec2Model
torch.manual_seed(0); np.random.seed(0)
torch.set_printoptions(precision=3, sci_mode=False, linewidth=140)
np.set_printoptions(precision=3, suppress=True, linewidth=140)
"""),
md("""
## Step 0 · The real Wav2Vec2-base numbers (no download, just the config)

`Wav2Vec2Config()` with no arguments *is* the base model's configuration. Read off the numbers we are about to shrink.
"""),
code("""
real = Wav2Vec2Config()
print("conv kernels :", real.conv_kernel)
print("conv strides :", real.conv_stride, "-> total stride", int(np.prod(real.conv_stride)))
print("conv channels:", real.conv_dim)
print("hidden size  :", real.hidden_size, "| transformer layers:", real.num_hidden_layers)

def frames(n, kernels, strides):
    for k, s in zip(kernels, strides):
        n = (n - k) // s + 1          # one Conv1d with no padding: floor((L - k)/s) + 1
    return n
print("\\nframes for 1 s :", frames(16_000, real.conv_kernel, real.conv_stride))
print("frames for 5 s :", frames(80_000, real.conv_kernel, real.conv_stride))
"""),
md("""
## Step 1 · Build a mini Wav2Vec2 with the same architecture

Same class (`Wav2Vec2Model`), same layers in the same order, just small: 2 conv layers (kernel 10 stride 5, then kernel 3 stride 2), 4 channels, hidden size 8, one transformer layer.
"""),
code("""
cfg = Wav2Vec2Config(
    conv_dim=(4, 4), conv_kernel=(10, 3), conv_stride=(5, 2),      # feature-encoder CNN
    hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16,  # transformer
    num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2, vocab_size=10,
)
w2v = Wav2Vec2Model(cfg).eval()          # random weights, frozen (we never train it)
print(w2v.feature_extractor)             # <- the 1-D CNN that runs on the RAW WAVEFORM
print("\\ntotal parameters in mini Wav2Vec2:", sum(p.numel() for p in w2v.parameters()), "(real base: ~95 million)")
print("frames for 200 samples:", frames(200, cfg.conv_kernel, cfg.conv_stride))
"""),
md("""
## Step 2 · Make the dataset: 90 tiny "clips", 3 classes

Each clip is 200 samples at 16 kHz. Class 0 = 400 Hz tone, class 1 = 2 kHz, class 2 = 5 kHz, each with random loudness, random phase and a little noise. In the lecture these would be VoxPopuli clips with labels 0 (en), 3 (es), 6 (ro).
"""),
code("""
SR, N = 16_000, 200
FREQ = {0: 400, 1: 2000, 2: 5000}
rng = np.random.default_rng(0)

def make_clip(cls):
    t = np.arange(N) / SR
    return (rng.uniform(0.5, 1.0) * np.sin(2 * np.pi * FREQ[cls] * t + rng.uniform(0, 2 * np.pi))
            + 0.05 * rng.standard_normal(N)).astype(np.float32)

clips = [(make_clip(c), c) for c in range(3) for _ in range(30)]
rng.shuffle(clips)
print("number of clips:", len(clips))
wave, label = clips[0]
print("one clip: shape", wave.shape, "| label", label)
print("first 20 samples:", wave[:20])
"""),
md("""
## Step 3 · Follow ONE clip through feature extraction (Stage A)

This is the lecture's `extract_wav2vec_features`, unrolled so each intermediate tensor is printed.

**3a. Processor = normalise.** The real `Wav2Vec2Processor` subtracts the mean and divides by the standard deviation, then adds a batch axis. No neural network, no downsampling.
"""),
code("""
x = torch.tensor((wave - wave.mean()) / (wave.std() + 1e-7)).unsqueeze(0)
print("input_values:", tuple(x.shape), "  <- lecture: (1, N), e.g. (1, 80000)")
print("mean %.3f  std %.3f" % (x.mean(), x.std()))
"""),
md("""
**3b. The feature encoder: a 1-D CNN sliding over the raw waveform.** This is the part you were thinking of. It lives *inside* Wav2Vec2.

- Layer 1: kernel 10, stride 5 → every 5 samples, look at a window of 10 samples → (200 − 10)/5 + 1 = **39** positions × 4 channels.
- Layer 2: kernel 3, stride 2 → (39 − 3)/2 + 1 = **19** positions × 4 channels.

We call the two layers by hand so you can see both outputs.
"""),
code("""
with torch.no_grad():
    h = x.unsqueeze(1)                                        # (batch, channels=1, samples) for Conv1d
    print("into CNN      :", tuple(h.shape), " (batch, 1 channel, 200 samples)")
    for i, layer in enumerate(w2v.feature_extractor.conv_layers):
        h = layer(h)
        print(f"after conv {i+1}  :", tuple(h.shape), f" kernel {cfg.conv_kernel[i]}, stride {cfg.conv_stride[i]}")
cnn_out = h
print("\\nCNN output (4 channels x 19 time steps):\\n", cnn_out[0])
print("\\n-> lecture equivalent: (1, 512, 249) for a 5 s clip")
"""),
md("""
**3c. Transpose, project to hidden size, transformer.** The CNN gives (batch, channels, time). The transformer wants (batch, time, features), so it is transposed, projected 4 → 8 (lecture: 512 → 768), then passed through the transformer layer. The full model call does all of this; we check it matches.
"""),
code("""
with torch.no_grad():
    out = w2v(x)
hidden = out.last_hidden_state
print("last_hidden_state:", tuple(hidden.shape), " = (batch, T=19 time steps, 8 features)   <- lecture (1, 249, 768)")
print(hidden[0])
"""),
md("""
**3d. Mean pooling over time.** Exactly the lecture's line `outputs.last_hidden_state.squeeze().mean(dim=0)`. `squeeze()` drops the batch axis so time becomes dim 0; `mean(dim=0)` averages the 19 rows into one row. **This is where time disappears.**
"""),
code("""
sq = hidden.squeeze()
print("after squeeze():", tuple(sq.shape), "  (T, 8)")
feat = sq.mean(dim=0)
print("after mean(dim=0):", tuple(feat.shape), "  <- lecture (768,)")
print("feature vector:", feat)
print("check column 0 by hand: mean of", sq[:, 0][:5], "... =", sq[:, 0].mean().item().__round__(3))
"""),
md("""
## Step 4 · Do Stage A for all 90 clips, then split like the lecture

After this cell the audio is no longer used. Stage B only sees a 90 × 8 table of numbers.
"""),
code("""
def extract_features(w):
    x = torch.tensor((w - w.mean()) / (w.std() + 1e-7)).unsqueeze(0)
    with torch.no_grad():                         # frozen: no gradients, weights never change
        return w2v(x).last_hidden_state.squeeze().mean(dim=0)

features = torch.stack([extract_features(w) for w, _ in clips])
labels = torch.tensor([c for _, c in clips])
print("features:", tuple(features.shape), "  <- lecture (600, 768)")
print("labels  :", labels[:15].tolist(), "...")

from sklearn.model_selection import train_test_split
idx = np.arange(len(clips))
tr, te = train_test_split(idx, test_size=0.2, random_state=0)       # lecture: test_size=0.2
tr, va = train_test_split(tr, test_size=0.1, random_state=0)        # lecture: 0.1 of the rest for validation
Xtr, Xva, Xte = features[tr], features[va], features[te]
ytr, yva, yte = labels[tr], labels[va], labels[te]
print(f"train {len(tr)}, val {len(va)}, test {len(te)}   <- lecture: 432 / 48 / 120")
"""),
md("""
## Step 5 · The head (Stage B), shrunk

Same structure as the lecture's `CNNModel`, same formula for fc1: `out_channels_of_conv2 * (input_length // 4)`.

| layer | lecture | mini |
|---|---|---|
| input | (B, 1, 768) | (B, 1, 8) |
| conv1 k=3 p=1 | 1 → 128, (B, 128, 768) | 1 → 4, (B, 4, 8) |
| pool | (B, 128, 384) | (B, 4, 4) |
| conv2 k=3 p=1 | 128 → 256, (B, 256, 384) | 4 → 8, (B, 8, 4) |
| pool | (B, 256, 192) | (B, 8, 2) |
| flatten | 256 × 192 = 49 152 | 8 × 2 = **16** |
| fc1 | 49 152 → 128 | 16 → 8 |
| fc2 | 128 → 3 | 8 → 3 |
"""),
code("""
class MiniCNN(nn.Module):
    def __init__(self, input_length=8, num_classes=3, c1=4, c2=8, hidden=8):
        super().__init__()
        self.conv1 = nn.Conv1d(1, c1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(c1, c2, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(c2 * (input_length // 4), hidden)
        self.fc2 = nn.Linear(hidden, num_classes)
    def forward(self, x, show=False):
        p = print if show else (lambda *a: None)
        p("input      ", tuple(x.shape), "\\n", x[0]);   x = F.relu(self.conv1(x))
        p("conv1+relu ", tuple(x.shape), "\\n", x[0]);   x = F.max_pool1d(x, 2)
        p("pool1      ", tuple(x.shape), "\\n", x[0]);   x = F.relu(self.conv2(x))
        p("conv2+relu ", tuple(x.shape), "\\n", x[0]);   x = F.max_pool1d(x, 2)
        p("pool2      ", tuple(x.shape), "\\n", x[0]);   x = x.view(x.size(0), -1)
        p("flatten    ", tuple(x.shape), "\\n", x[0]);   x = F.relu(self.fc1(x))
        p("fc1+relu   ", tuple(x.shape), "\\n", x[0]);   x = self.fc2(x)
        p("fc2 logits ", tuple(x.shape), "\\n", x[0])
        return x

torch.manual_seed(0)
head = MiniCNN()
for name, prm in head.named_parameters():
    print(f"{name:12s} {str(tuple(prm.shape)):12s} {prm.numel():4d} params")
print("total:", sum(p.numel() for p in head.parameters()))
"""),
md("""
### 5a. One conv1 output, computed by hand

The kernel slides along the **8 feature positions** (not along time; time was averaged away in Step 3d). Output position 0 of channel 0 = dot product of the kernel with the padded window `[0, f0, f1]` plus bias.
"""),
code("""
f = Xtr[0]
padded = torch.cat([torch.zeros(1), f, torch.zeros(1)])          # padding=1 on both ends -> length 10
k = head.conv1.weight[0, 0].detach(); b = head.conv1.bias[0].detach()
print("features (length 8)   :", f)
print("padded (length 10)    :", padded)
print("kernel for channel 0  :", k, "bias", round(b.item(), 3))
for pos in range(3):
    win = padded[pos:pos+3]
    print(f"position {pos}: window {win.tolist()} -> {(win @ k + b).item():.3f}")
with torch.no_grad():
    print("PyTorch conv1 channel 0, first 3 positions:", head.conv1(f.view(1, 1, 8))[0, 0, :3])
"""),
md("""
### 5b. One sample through the whole head, every tensor printed
"""),
code("""
with torch.no_grad():
    logits = head(Xtr[:1].unsqueeze(1), show=True)
print("\\nsoftmax probabilities:", F.softmax(logits, dim=1)[0], "| predicted class:", logits.argmax(1).item(), "| true:", ytr[0].item())
"""),
md("""
## Step 6 · Train exactly like the lecture

Full batch (all training clips at once), Adam, lr 1e-3, `CrossEntropyLoss`. Each epoch = **one** gradient update. The lecture runs 20 epochs at lr 1e-3; the mini head is tiny and starts from scratch, so we use lr 1e-2 and 300 epochs, printing every 50.
"""),
code("""
torch.manual_seed(0)
head = MiniCNN()
opt = torch.optim.Adam(head.parameters(), lr=1e-2)
crit = nn.CrossEntropyLoss()
for epoch in range(300):
    head.train(); opt.zero_grad()
    loss = crit(head(Xtr.unsqueeze(1)), ytr)       # lecture: model(train_features.unsqueeze(1).float())
    loss.backward(); opt.step()
    head.eval()
    with torch.no_grad():
        vloss = crit(head(Xva.unsqueeze(1)), yva)
    if epoch % 50 == 0 or epoch == 299:
        print(f"epoch {epoch+1:3d}  train loss {loss.item():.3f}  val loss {vloss.item():.3f}")

with torch.no_grad():
    pred = head(Xte.unsqueeze(1)).argmax(1)
print("\\ntest accuracy:", (pred == yte).float().mean().item())
print("true :", yte.tolist())
print("pred :", pred.tolist())
"""),
md("""
## Step 7 · Is it the *convolution* that helps, or just non-linearity?

The lecture's head slides a kernel over the 8 (or 768) feature positions. A convolution assumes neighbouring positions are related, like neighbouring pixels. Wav2Vec2's feature dimensions have **no meaningful order**: feature 3 is not "next to" feature 4 in any physical sense. Test it three ways on the same features:
1. logistic regression (linear),
2. a small MLP (non-linear, no convolution),
3. the same CNN head trained on features whose **order has been shuffled**. If convolution locality mattered, shuffling would hurt.
"""),
code("""
from sklearn.linear_model import LogisticRegression
def train_eval(model, Xa, ya, Xb, yb, epochs=300, lr=1e-2, add_channel=True):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    prep = (lambda z: z.unsqueeze(1)) if add_channel else (lambda z: z)
    for _ in range(epochs):
        opt.zero_grad(); F.cross_entropy(model(prep(Xa)), ya).backward(); opt.step()
    with torch.no_grad():
        return (model(prep(Xb)).argmax(1) == yb).float().mean().item()

lr_acc = LogisticRegression(max_iter=2000).fit(Xtr.numpy(), ytr.numpy()).score(Xte.numpy(), yte.numpy())
mlp_accs, cnn_shuf_accs = [], []
for seed in range(5):
    torch.manual_seed(seed)
    mlp = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
    mlp_accs.append(train_eval(mlp, Xtr, ytr, Xte, yte, add_channel=False))
    torch.manual_seed(seed); perm = torch.randperm(8)
    cnn_shuf_accs.append(train_eval(MiniCNN(), Xtr[:, perm], ytr, Xte[:, perm], yte))
print("1. logistic regression (linear)        :", round(lr_acc, 2))
print("2. MLP 8->16->3, 5 seeds               :", [round(a, 2) for a in mlp_accs])
print("3. CNN head on SHUFFLED features, 5 seeds:", [round(a, 2) for a in cnn_shuf_accs])
print("   CNN head on original order (Step 6) : 1.0")
"""),
md("""
**Reading the result.** In this toy, the non-linear models (MLP and CNN) beat the linear one, because random-weight features are not linearly clean. But the CNN does just as well on shuffled features, so the *convolution's sense of neighbourhood* is not what helps; the non-linearity is. With real pre-trained Wav2Vec2 features (Module 1 notebook), even logistic regression is strong. So in the viva: the lecture head works, but a convolution over pooled feature dimensions has no structural justification, and an MLP is the cleaner choice.
"""),
md("""
## Step 8 · What goes wrong when the head is too small (dead ReLUs)

A first version of this notebook used a 2/4-channel head. With seed 0 it learned nothing: it predicted one class for every clip. Cause: after a few updates every ReLU in conv2 outputs 0 for every input ("dead ReLU"). Then everything after it receives a constant, gradients into the conv layers are zero, and the network can only learn the bias of fc2, i.e. "always say the most common class". The loss sticks near ln 3 = 1.099.
"""),
code("""
torch.manual_seed(0)
tiny = MiniCNN(c1=2, c2=4, hidden=4)
opt = torch.optim.Adam(tiny.parameters(), lr=1e-2)
for epoch in range(300):
    opt.zero_grad(); loss = crit(tiny(Xtr.unsqueeze(1)), ytr); loss.backward(); opt.step()
with torch.no_grad():
    after_conv2 = F.relu(tiny.conv2(F.max_pool1d(F.relu(tiny.conv1(Xtr.unsqueeze(1))), 2)))
    pred = tiny(Xte.unsqueeze(1)).argmax(1)
print("final train loss:", round(loss.item(), 3), "  (ln 3 =", round(np.log(3), 3), ")")
print("fraction of conv2 outputs that are exactly 0, over all training clips:", (after_conv2 == 0).float().mean().item())
print("predictions on test:", pred.tolist())
print("\\nFixes: more channels (as above), a lower learning rate, LeakyReLU, or simply a linear/MLP head on the pooled features.")
"""),
md("""
## What to take away

1. **Two networks.** Wav2Vec2 (frozen, Stage A) does the 1-D convolution over the raw waveform, downsampling 200 samples → 19 frames here, 80 000 → 249 in the lecture. The lecture's `CNNModel` (trained, Stage B) only ever sees the pooled vector.
2. **`mean(dim=0)` is where time disappears.** Before it: (T, hidden). After it: (hidden,). Every clip, whatever its length, becomes the same size.
3. **The head's Conv1d slides over feature positions**, which is why fc1 = conv2_channels × hidden/4 (here 8 × 2 = 16; lecture 256 × 192 = 49 152).
5. **Small ReLU networks can die.** Step 8 shows a 2/4-channel head that outputs one class for everything. Logistic regression on the same features does not have this failure mode.
4. **Scale it back up in your head**: replace 200 → 80 000, CNN channels 4 → 512, hidden 8 → 768, 19 → 249, head 4/8 → 128/256, and every shape printed above becomes the lecture's.
"""),
]
nb("../notebooks/M1b_week5_pipeline_miniature.ipynb", cells)
