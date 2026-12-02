from mk import nb, md, code

cells = [
md("""
# Module 1 · Spoken Language Identification with Wav2Vec2 features — the notebook

Companion to the **Module 1 explainer page**. This rebuilds the Week 5 lecture notebook, but with every tensor shape printed, a proper `Dataset`/`DataLoader`, a simpler baseline, and the experiments the quiz asks about.

**GPU recommended** (Runtime → Change runtime type → T4). CPU works but feature extraction takes ~10 min instead of ~1.

Sections: 1.1 data (VoxPopuli, 3 languages, streaming) → 1.2 processor vs model → 1.3 the shape story (N → T × 768 → 768) → 1.4 extract features for all clips → 1.5 baseline: logistic regression → 1.6 the lecture's Conv1d head, rebuilt with a DataLoader → 1.7 experiments (short clips, noise) → 1.8 quiz checks
"""),
code("""
%pip install -q datasets transformers torchaudio torchcodec scikit-learn
"""),
code("""
import torch, numpy as np, random, time
from datasets import load_dataset
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE)
"""),
md("""
## 1.1 Data: VoxPopuli, three languages, streamed

**Streaming** (`streaming=True`) means rows are downloaded one at a time as you iterate, instead of downloading the whole 100 GB corpus first. You get an `IterableDataset`: no `len()`, no random indexing, just a loop. That is why the lecture collects rows with `for i, ex in enumerate(ds): if i >= 200: break`.

We take **40 clips per language** (en, es, ro) — enough to see the effect, small enough to run in minutes. Language labels in VoxPopuli are integers (en=0, es=3, ro=6 in the lecture); we remap them to 0,1,2 ourselves.
"""),
code("""
LANGS = ["en", "es", "ro"]
PER_LANG = 40
subset = []
for li, lang in enumerate(LANGS):
    ds = load_dataset("facebook/voxpopuli", lang, split="train", streaming=True)
    n = 0
    for ex in ds:
        a = ex["audio"]
        arr = np.asarray(a["array"], dtype=np.float32)
        if len(arr) < 16_000: continue            # skip clips shorter than 1 s
        subset.append({"wav": arr, "sr": a["sampling_rate"], "label": li, "lang": lang, "orig_label": ex["language"]})
        n += 1
        if n >= PER_LANG: break
    print(f"{lang}: collected {n} clips (dataset label id = {subset[-1]['orig_label']})")
random.seed(0); random.shuffle(subset)
print("total clips:", len(subset), "| sampling rates:", set(s["sr"] for s in subset))
durs = [len(s["wav"]) / s["sr"] for s in subset]
print(f"duration: min {min(durs):.1f}s  mean {np.mean(durs):.1f}s  max {max(durs):.1f}s")
"""),
md("""
## 1.2 Processor vs model: one is plumbing, one is a network

- `Wav2Vec2Processor` = `Wav2Vec2FeatureExtractor` (waveform → normalised, padded `input_values`) + `Wav2Vec2CTCTokenizer` (text ↔ ids, only needed for ASR). **Zero learnable parameters.**
- `Wav2Vec2Model` = CNN feature encoder (7 conv layers, total stride 320) + Transformer encoder (12 layers, hidden size 768 for "base"). **~95 M parameters.** Outputs `last_hidden_state` of shape `(batch, T, 768)`.

Past paper 2025T1 Q188 asks exactly this: which of the two "involves deep neural networks" and which one "converts raw audio into input_values".
"""),
code("""
from transformers import Wav2Vec2Processor, Wav2Vec2Model
CKPT = "facebook/wav2vec2-base-960h"
processor = Wav2Vec2Processor.from_pretrained(CKPT)
model = Wav2Vec2Model.from_pretrained(CKPT).to(DEVICE).eval()

n_params = sum(p.numel() for p in model.parameters())
print(f"Wav2Vec2Model parameters: {n_params/1e6:.1f} M")
print("Processor has parameters? ->", hasattr(processor, "parameters"))
print("\\nFeature encoder (CNN) conv strides:", model.config.conv_stride, "-> product =", int(np.prod(model.config.conv_stride)))
print("Feature encoder kernel sizes:", model.config.conv_kernel)
print("Transformer layers:", model.config.num_hidden_layers, "| hidden size:", model.config.hidden_size)
"""),
md("""
## 1.3 The shape story: N samples → T frames × 768 → one 768-vector

Follow one clip through. Three shapes to memorise:

1. **Processor out**: `(1, N)` — same length as the waveform. No downsampling. (2025T1 Q181: 12 000 samples in → (1, 12000) out)
2. **Model out**: `(1, T, 768)` with `T = ⌊(N − 400)/320⌋ + 1` ≈ N/320 → 1 s = 16 000 samples → **49** frames. (2025T3 Q202)
3. **Mean-pooled**: `(768,)` — one fixed-length vector for the whole clip, whatever its duration. This is what a classifier needs. (2026T1 Q2, 2026T2 Q9)
"""),
code("""
def hf_frames(n_samples, kernels=(10,3,3,3,3,2,2), strides=(5,2,2,2,2,2,2)):
    \"\"\"Exact Wav2Vec2 output length: apply each conv layer's floor((L - k)/s) + 1.\"\"\"
    L = n_samples
    for k, s in zip(kernels, strides):
        L = (L - k) // s + 1
    return L

clip = subset[0]["wav"][:16_000]                       # exactly 1 second
inputs = processor(clip, sampling_rate=16_000, return_tensors="pt", padding=True)
print("waveform            :", clip.shape)
print("processor input_values:", tuple(inputs.input_values.shape), " <- (1, N): no downsampling, just normalise")
print("  normalised? mean=%.4f std=%.4f" % (inputs.input_values.mean(), inputs.input_values.std()))

with torch.no_grad():                                  # 2026T1 Q3: this is how you skip gradients
    out = model(inputs.input_values.to(DEVICE))
h = out.last_hidden_state
print("last_hidden_state   :", tuple(h.shape), " <- (1, T, 768)")
print("T from exact formula:", hf_frames(16_000), "| from (N-400)//320+1:", (16_000-400)//320+1, "| from N/320:", 16_000/320)

pooled = h.mean(dim=1)                                  # average over the time axis
print("mean pooled         :", tuple(pooled.shape), " <- fixed length regardless of duration")
"""),
code("""
# Same thing on a 3.5-second clip: T changes, pooled size does not.
clip35 = subset[1]["wav"][:56_000]
with torch.no_grad():
    h35 = model(processor(clip35, sampling_rate=16_000, return_tensors="pt").input_values.to(DEVICE)).last_hidden_state
print("3.5 s clip -> hidden:", tuple(h35.shape), "| exact:", hf_frames(56_000), "| N/320 =", 56_000/320, "(2025T3 Q213 key says 175)")
print("pooled:", tuple(h35.mean(dim=1).shape))
print("\\nOther poolings of the same (1, T, 768) tensor:")
print("  max over time :", tuple(h35.max(dim=1).values.shape), "  fixed")
print("  sum over time :", tuple(h35.sum(dim=1).shape), "  fixed but scales with duration (bad)")
print("  flatten       :", tuple(h35.flatten(1).shape), "  depends on T (useless for a classifier)")
"""),
md("""
## 1.4 Extract one 768-vector per clip

The lecture does this clip by clip with `torch.no_grad()`. Same here. We keep the raw waveforms too, for the experiments later.
"""),
code("""
def embed(wav):
    iv = processor(wav, sampling_rate=16_000, return_tensors="pt").input_values.to(DEVICE)
    with torch.no_grad():
        return model(iv).last_hidden_state.mean(dim=1).squeeze(0).cpu().numpy()

t0 = time.time()
X = np.stack([embed(s["wav"]) for s in subset])
y = np.array([s["label"] for s in subset])
print("features X:", X.shape, "| labels y:", y.shape, "| took %.0fs" % (time.time() - t0))
"""),
md("""
## 1.5 Baseline: logistic regression on the pooled features

Before building any neural head, check how much the pretrained features already know. A linear classifier on 768 numbers is the honest baseline. If it is already good, the fancy head is doing little.
"""),
code("""
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
print("logistic regression test accuracy:", accuracy_score(yte, clf.predict(Xte)))
print("confusion matrix (rows=true en,es,ro):\\n", confusion_matrix(yte, clf.predict(Xte)))
"""),
md("""
## 1.6 The lecture's Conv1d head, rebuilt properly

The lecture feeds the pooled vector `(B, 768)` into a **1-D CNN** by adding a channel axis: `(B, 1, 768)`. Important: this convolution slides over the **768 feature dimensions**, not over time (time was already averaged away). Follow the shapes:

| layer | in | out |
|---|---|---|
| `Conv1d(1→128, k=3, p=1)` | (B, 1, 768) | (B, 128, 768) |
| `max_pool1d(2)` | | (B, 128, 384) |
| `Conv1d(128→256, k=3, p=1)` | | (B, 256, 384) |
| `max_pool1d(2)` | | (B, 256, 192) |
| flatten | | (B, 256×192 = **49152**) |
| `Linear(49152→128)`, `Linear(128→3)` | | (B, 3) |

That 49152 is a past-paper answer (2026T2 Q15). The lecture also trains on the *whole* training set as one batch and uses `labels.apply_()` to remap ids; below we do it with a `TensorDataset` + `DataLoader` and a standard loop — the version you should be able to write live in the viva.
"""),
code("""
import torch.nn as nn, torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

class CNNHead(nn.Module):
    def __init__(self, input_len=768, num_classes=3):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 128, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(256 * (input_len // 4), 128)   # two max-pools of 2 -> length/4
        self.fc2 = nn.Linear(128, num_classes)
    def forward(self, x, verbose=False):
        say = print if verbose else (lambda *a: None)
        say(" input   ", tuple(x.shape))
        x = F.relu(self.conv1(x));  say(" conv1   ", tuple(x.shape))
        x = F.max_pool1d(x, 2);     say(" pool1   ", tuple(x.shape))
        x = F.relu(self.conv2(x));  say(" conv2   ", tuple(x.shape))
        x = F.max_pool1d(x, 2);     say(" pool2   ", tuple(x.shape))
        x = x.flatten(1);           say(" flatten ", tuple(x.shape), "<- fc1 in_features")
        x = F.relu(self.fc1(x))
        return self.fc2(x)

head = CNNHead().to(DEVICE)
print("fc1.in_features =", head.fc1.in_features)
_ = head(torch.zeros(4, 1, 768).to(DEVICE), verbose=True)
"""),
code("""
# Dataset / DataLoader / training loop — the viva drill
Xtr_t = torch.tensor(Xtr).unsqueeze(1)   # (B, 1, 768): add the channel axis the Conv1d expects
Xte_t = torch.tensor(Xte).unsqueeze(1)
train_dl = DataLoader(TensorDataset(Xtr_t, torch.tensor(ytr)), batch_size=16, shuffle=True)
test_dl  = DataLoader(TensorDataset(Xte_t, torch.tensor(yte)), batch_size=32)

head = CNNHead().to(DEVICE)
opt = torch.optim.Adam(head.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()           # takes raw logits; applies log-softmax inside

def evaluate(dl):
    head.eval(); correct = n = 0
    with torch.no_grad():
        for xb, yb in dl:
            pred = head(xb.to(DEVICE)).argmax(dim=1).cpu()
            correct += (pred == yb).sum().item(); n += len(yb)
    return correct / n

for epoch in range(15):
    head.train(); tot = 0
    for xb, yb in train_dl:
        opt.zero_grad()                                   # 1. clear old gradients
        loss = loss_fn(head(xb.to(DEVICE)), yb.to(DEVICE))  # 2. forward + loss
        loss.backward()                                   # 3. gradients
        opt.step()                                        # 4. update
        tot += loss.item() * len(yb)
    if epoch % 3 == 2:
        print(f"epoch {epoch+1:2d} train loss {tot/len(Xtr_t):.3f} | test acc {evaluate(test_dl):.2f}")
"""),
md("""
## 1.7 Experiments the quiz asks about (2026T2 Q2)

"Which factors adversely impact language-ID accuracy?" — background noise, very short utterances, code-switching. Let's *cause* two of them and watch the logistic-regression accuracy fall.
"""),
code("""
def eval_variant(transform, name):
    Xv = np.stack([embed(transform(s["wav"])) for s in subset])
    _, Xv_te, _, yv_te = train_test_split(Xv, y, test_size=0.25, random_state=0, stratify=y)
    print(f"{name:30s} accuracy = {accuracy_score(yv_te, clf.predict(Xv_te)):.2f}")

eval_variant(lambda w: w, "full clips (reference)")
eval_variant(lambda w: w[:8_000], "first 0.5 s only")
eval_variant(lambda w: w[:3_200], "first 0.2 s only")
rng = np.random.default_rng(0)
eval_variant(lambda w: w + 0.05 * rng.standard_normal(len(w)).astype(np.float32), "white noise added (SNR low)")
"""),
md("""
## 1.8 Quiz checks

Work each one by hand first, then run the cell.
1. 1 s clip → model output shape?  2. 3.5 s clip, "downsample factor 320" → time steps?  3. 40 languages, 1000 clips each, 1024-d embedding, batch 64 → values in the (batch, dim) tensor?  4. Which pooling gives a fixed-length vector?  5. What does `torch.no_grad()` change?
"""),
code("""
print("1.", (1, (16_000-400)//320+1, 768))
print("2.", 3.5*16_000/320, "(answer key: 175; exact conv arithmetic:", hf_frames(56_000), ")")
print("3.", 64*1024, "(the 40 languages and 1000 clips are distractors)")
print("4. mean or max over the time axis; flatten depends on T; sum scales with duration")
x = torch.randn(3, requires_grad=True)
with torch.no_grad(): yv = (x*2).sum()
print("5. inside no_grad -> requires_grad:", yv.requires_grad, "; outside ->", (x*2).sum().requires_grad)
"""),
]
nb("../notebooks/M1_language_id_wav2vec2.ipynb", cells)
