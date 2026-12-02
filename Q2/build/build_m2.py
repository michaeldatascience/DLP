from mk import nb, md, code

cells = [
md("""
# Module 2 · Speaker diarization — the notebook

Companion to the **Module 2 explainer page**. Diarization answers *"who spoke when?"*. The Week 6 lecture does it with: Whisper for segments → ECAPA speaker embeddings → agglomerative clustering. We rebuild that, but on a **synthetic 2-speaker conversation stitched from LibriSpeech clips**, so we know the true speaker of every second and can measure what each design choice does.

**GPU optional.** Whisper-tiny and ECAPA run fine on CPU for a 1-minute file (~2 min total).

Sections: 2.1 build a conversation with known truth → 2.2 segmentation (Whisper timestamps vs fixed windows) → 2.3 a toy VAD → 2.4 speaker embeddings (ECAPA) and the stereo trap → 2.5 similarity matrix and dendrogram → 2.6 agglomerative clustering, linkages, unknown K → 2.7 scoring and merging → 2.8 failure experiment: short segments → 2.9 ECAPA vs x-vector → 2.10 quiz checks
"""),
code("""
%pip install -q datasets transformers torchaudio torchcodec speechbrain scikit-learn scipy
"""),
code("""
import torch, numpy as np, matplotlib.pyplot as plt, itertools
from datasets import load_dataset
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
SR = 16_000
from collections import Counter
print(Counter(ds["speaker_id"]))
"""),
md("""
## 2.1 Build a conversation with known truth

Take two speakers, alternate their clips (A, B, A, B, …) with 0.4 s of near-silence between turns. Save the true `(start, end, speaker)` of every turn: that is our **reference diarization**.
"""),
code("""
spk_ids = [s for s, c in Counter(ds["speaker_id"]).most_common(2)]
A = [i for i, s in enumerate(ds["speaker_id"]) if s == spk_ids[0]][:4]
B = [i for i, s in enumerate(ds["speaker_id"]) if s == spk_ids[1]][:4]
order = list(itertools.chain(*zip(A, B)))              # A0 B0 A1 B1 ...
gap = np.random.default_rng(0).normal(0, 1e-4, int(0.4 * SR)).astype(np.float32)  # "silence" = tiny noise

pieces, truth, t = [], [], 0.0
for idx in order:
    w = np.asarray(ds[idx]["audio"]["array"], dtype=np.float32)
    spk = "A" if ds[idx]["speaker_id"] == spk_ids[0] else "B"
    truth.append((t, t + len(w)/SR, spk)); pieces += [w, gap]; t += (len(w) + len(gap)) / SR
conv = np.concatenate(pieces)
print(f"conversation: {len(conv)/SR:.1f} s, {len(truth)} turns, speakers {spk_ids}")
for s, e, k in truth: print(f"  {s:6.2f}-{e:6.2f}  {k}")
from IPython.display import Audio, display; display(Audio(conv, rate=SR))
"""),
md("""
## 2.2 Segmentation: cut the audio into pieces to embed

The lecture uses **Whisper's segment timestamps** as the cut points. That works because Whisper tends to break at pauses, and it gives you the text for free. But note: Whisper does **no** speaker work (2025T1 Q189, 2026T1 Q9). It only gives text + time ranges.

A simpler alternative, common in real systems: **fixed sliding windows** (e.g. 1.5 s, hop 0.75 s). We keep both so you can compare.
"""),
code("""
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="openai/whisper-tiny", device=0 if DEVICE == "cuda" else -1)
res = asr({"raw": conv, "sampling_rate": SR}, return_timestamps=True, chunk_length_s=30,
          generate_kwargs={"language": "en", "task": "transcribe"})
segments = []
for ch in res["chunks"]:
    s, e = ch["timestamp"]; e = e if e is not None else len(conv)/SR
    segments.append({"start": s, "end": e, "text": ch["text"].strip()})
print(len(segments), "Whisper segments")
for sg in segments: print(f"  [{sg['start']:6.2f} - {sg['end']:6.2f}] {sg['text'][:60]}")
"""),
code("""
win, hop = 1.5, 0.75
fixed = [{"start": s, "end": min(s + win, len(conv)/SR), "text": ""} for s in np.arange(0, len(conv)/SR - 0.5, hop)]
print(len(fixed), "fixed windows of", win, "s")
"""),
md("""
## 2.3 A toy Voice Activity Detector (VAD)

Real pipelines first drop non-speech (silence, music) so that clustering never sees "silence embeddings". A VAD decides *speech / not speech* per short frame. Modern ones are small neural nets (silero, pyannote); the idea is visible with plain energy: frames whose RMS is below a threshold are not speech.
"""),
code("""
frame = int(0.03 * SR); n = len(conv) // frame
rms = np.sqrt((conv[:n*frame].reshape(n, frame) ** 2).mean(axis=1))
thr = 0.1 * rms.max()
speech = rms > thr
print(f"frames: {n}, speech frames: {speech.sum()}, non-speech: {(~speech).sum()}  (threshold {thr:.4f})")
plt.figure(figsize=(12, 2.5)); plt.plot(np.arange(n)*0.03, rms, lw=0.8); plt.axhline(thr, color="r", ls="--", label="threshold")
for s, e, k in truth: plt.axvspan(s, e, alpha=0.12, color="g" if k == "A" else "b")
plt.legend(); plt.title("frame RMS energy; shaded = true speech turns (green A, blue B)"); plt.xlabel("s"); plt.show()
"""),
md("""
## 2.4 Speaker embeddings with ECAPA-TDNN

An embedding model maps a variable-length speech segment to a **fixed vector that encodes voice identity** (timbre, pitch range, speaking style) and ideally nothing else. `speechbrain/spkrec-ecapa-voxceleb` → **192-d**. Trained on VoxCeleb to tell thousands of speakers apart; the penultimate layer is the embedding.

Input: **16 kHz mono waveform tensor `(batch, samples)`**, any length; SpeechBrain computes the filterbank features inside the model (2026T2 Q4). Output `(batch, 1, 192)`.
"""),
code("""
try:
    from speechbrain.inference.speaker import EncoderClassifier
except ImportError:
    from speechbrain.pretrained import EncoderClassifier     # older speechbrain
ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir="/tmp/ecapa", run_opts={"device": DEVICE})

conv_t = torch.tensor(conv).unsqueeze(0)      # (1, N): channel/batch axis first, like torchaudio.load
def embed_segments(segs, wave=conv_t):
    E = []
    for sg in segs:
        a, b = int(sg["start"] * SR), int(sg["end"] * SR)
        with torch.no_grad():
            e = ecapa.encode_batch(wave[:, a:b].to(DEVICE))   # (1, 1, 192)
        E.append(e.squeeze().cpu().numpy())
    return np.stack(E)

with torch.no_grad():
    one = ecapa.encode_batch(conv_t[:, :SR*2].to(DEVICE))
print("encode_batch on (1, 32000) ->", tuple(one.shape), " = (batch, 1, 192)")
emb_w = embed_segments(segments); emb_f = embed_segments(fixed)
print("Whisper-segment embeddings:", emb_w.shape, "| fixed-window embeddings:", emb_f.shape)
"""),
code("""
# The stereo trap (2026T2 Q16): a (2, N) tensor is read as a batch of two mono clips.
stereo = torch.stack([conv_t[0, :SR*2], 0.5 * conv_t[0, :SR*2]])     # (2, 32000)
with torch.no_grad():
    two = ecapa.encode_batch(stereo.to(DEVICE))
print("encode_batch on (2, 32000) ->", tuple(two.shape), " <- TWO embeddings, no error. Fix: stereo.mean(dim=0, keepdim=True)")
"""),
md("""
## 2.5 Similarity matrix and dendrogram

Embeddings of the same speaker should point in the same direction: **cosine similarity** close to 1. Plot the full matrix; with alternating A/B turns you should see a checkerboard. Then a **dendrogram** (`scipy` ward linkage): the tree that agglomerative clustering builds by repeatedly merging the two closest groups. Cut it at height h to get clusters.
"""),
code("""
from sklearn.metrics.pairwise import cosine_similarity
import scipy.cluster.hierarchy as shc

def truth_label(sg):
    mid = (sg["start"] + sg["end"]) / 2
    for s, e, k in truth:
        if s <= mid <= e: return k
    return "?"
tw = [truth_label(sg) for sg in segments]
S = cosine_similarity(emb_w)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
im = ax[0].imshow(S, vmin=0, vmax=1, cmap="viridis"); ax[0].set_title("cosine similarity between Whisper segments"); plt.colorbar(im, ax=ax[0])
ax[0].set_xticks(range(len(tw))); ax[0].set_xticklabels(tw); ax[0].set_yticks(range(len(tw))); ax[0].set_yticklabels(tw)
shc.dendrogram(shc.linkage(emb_w, method="ward"), labels=tw, ax=ax[1]); ax[1].set_title("ward dendrogram (labels = true speaker)"); plt.show()
print("mean same-speaker similarity :", np.mean([S[i,j] for i in range(len(tw)) for j in range(len(tw)) if i<j and tw[i]==tw[j]]).round(3))
print("mean cross-speaker similarity:", np.mean([S[i,j] for i in range(len(tw)) for j in range(len(tw)) if i<j and tw[i]!=tw[j]]).round(3))
"""),
md("""
## 2.6 Agglomerative clustering: linkages, metrics, unknown K

**Agglomerative (hierarchical) clustering**: start with every segment as its own cluster; repeatedly merge the two closest clusters; stop at K clusters (or at a distance threshold). "Closest" depends on the **linkage**:

| linkage | distance between clusters | character |
|---|---|---|
| single | nearest pair | chains, sensitive to noise |
| complete | farthest pair | compact clusters |
| average | mean of all pairs | balanced; usual choice with cosine |
| ward | increase in within-cluster variance | sklearn default; euclidean only |

Valid linkages: ward, single, complete, average. "Web" and "hierarchical" are not linkages (2026T2 Q20). The lecture calls `AgglomerativeClustering(n_clusters=2)` → **ward + euclidean** by default. To use cosine distance (what the quiz describes, 2025T3 Q200) you must say `metric="cosine", linkage="average"`.
"""),
code("""
from sklearn.cluster import AgglomerativeClustering

def purity(pred, true):
    \"\"\"Fraction of segments whose cluster matches the truth under the best label permutation (2 speakers).\"\"\"
    true01 = np.array([0 if t == "A" else 1 for t in true]); pred = np.asarray(pred)
    return max((pred == true01).mean(), (pred != true01).mean())

configs = {
  "ward + euclidean (lecture default)": dict(n_clusters=2),
  "average + cosine"                 : dict(n_clusters=2, metric="cosine", linkage="average"),
  "complete + cosine"                : dict(n_clusters=2, metric="cosine", linkage="complete"),
  "single + cosine"                  : dict(n_clusters=2, metric="cosine", linkage="single"),
}
for name, kw in configs.items():
    lab = AgglomerativeClustering(**kw).fit_predict(emb_w)
    print(f"{name:36s} labels={lab.tolist()}  purity={purity(lab, tw):.2f}")
"""),
code("""
# Unknown number of speakers: cut the tree at a distance threshold instead of fixing K.
for thr in [0.3, 0.5, 0.7, 0.9]:
    lab = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, metric="cosine", linkage="average").fit_predict(emb_w)
    print(f"cosine distance threshold {thr}: {lab.max()+1} speakers found  labels={lab.tolist()}")
"""),
md("""
## 2.7 Attach labels, merge consecutive segments, score

The lecture's last step: label each segment `SPEAKER k`, then **merge consecutive segments with the same speaker** into one row (start, end, speaker, text). Below we also compute a crude **diarization error**: fraction of time assigned to the wrong speaker (the real metric, DER, also counts missed and false-alarm speech).
"""),
code("""
import pandas as pd
lab = AgglomerativeClustering(n_clusters=2, metric="cosine", linkage="average").fit_predict(emb_w)
for sg, l in zip(segments, lab): sg["speaker"] = f"SPEAKER {l+1}"

rows = []
for sg in segments:
    if rows and rows[-1]["Speaker"] == sg["speaker"]:
        rows[-1]["End"] = sg["end"]; rows[-1]["Text"] += " " + sg["text"]
    else:
        rows.append({"Start": round(sg["start"], 2), "End": round(sg["end"], 2), "Speaker": sg["speaker"], "Text": sg["text"]})
display(pd.DataFrame(rows))

def time_error(segs, labels):
    # map each predicted cluster to the truth speaker it overlaps most, then measure wrongly-labelled time
    grid = np.arange(0, len(conv)/SR, 0.01); pred = np.full(len(grid), -1); true = np.full(len(grid), -1)
    for sg, l in zip(segs, labels): pred[(grid >= sg["start"]) & (grid < sg["end"])] = l
    for s, e, k in truth: true[(grid >= s) & (grid < e)] = 0 if k == "A" else 1
    m = (pred >= 0) & (true >= 0)
    return min(((pred != true) & m).sum(), ((pred == true) & m).sum()) / m.sum()
print("speaker-confusion time error:", round(time_error(segments, lab), 3))
"""),
md("""
## 2.8 Failure experiment: segments that are too short

The most-asked diarization question: *"one speaker's turns get split into several different labels, but the transcript is correct"*. The root cause is always the same: **that speaker's embeddings landed far apart**, so clustering put them in different groups. Two ways it happens, both keyed in past papers: **segments too short** → noisy embeddings (2025T1 Q189), or **the voice itself changed a lot** (pitch/tone) → very different x-vectors (2025T2 Q339). This cell shows the first one: watch purity collapse as the window shrinks.
"""),
code("""
for w in [2.0, 1.0, 0.5, 0.25]:
    segs = [{"start": s, "end": min(s + w, len(conv)/SR)} for s in np.arange(0, len(conv)/SR - w, w)]
    E = embed_segments(segs); tl = [truth_label(sg) for sg in segs]
    lab = AgglomerativeClustering(n_clusters=2, metric="cosine", linkage="average").fit_predict(E)
    flips = sum(1 for i in range(1, len(lab)) if lab[i] != lab[i-1] and tl[i] == tl[i-1])   # label changes inside a true turn
    print(f"window {w:4.2f}s: {len(segs):3d} segments | purity {purity(lab, tl):.2f} | label flips inside a single speaker's turn: {flips}")
"""),
md("""
## 2.9 ECAPA (W6) vs x-vector (W8): same job, different size

Week 8's SpeechT5 notebook uses `speechbrain/spkrec-xvect-voxceleb` to make **512-d** speaker embeddings (SpeechT5 was trained with x-vectors). Week 6 uses ECAPA, **192-d**. Both: 16 kHz mono in, fixed vector out. Don't mix the numbers up in a memory numerical.
"""),
code("""
xvec = EncoderClassifier.from_hparams(source="speechbrain/spkrec-xvect-voxceleb", savedir="/tmp/xvect", run_opts={"device": DEVICE})
with torch.no_grad():
    ex_e = ecapa.encode_batch(conv_t[:, :SR*3].to(DEVICE)); ex_x = xvec.encode_batch(conv_t[:, :SR*3].to(DEVICE))
print("ECAPA  :", tuple(ex_e.shape), "| x-vector:", tuple(ex_x.shape))
print("memory for 200 speakers x 15 segments of 512-d float32:", 200*15*512*4/1024**2, "MB  (2025T3 Q214 -> 6)")
"""),
md("""
## 2.10 Quiz checks
1. Which components are essential in an embedding-based diarization system? 2. Role of agglomerative clustering? 3. Does Whisper diarize? 4. Stereo (2, N) into ECAPA → ? 5. Default linkage/metric in sklearn's `AgglomerativeClustering`?
"""),
code("""
print("1. VAD/segmentation, speaker-embedding extraction (x-vector/ECAPA), distance computation, clustering. NOT: transcription, language ID, TTS, POS/NER")
print("2. compare distances between segment embeddings and iteratively merge the closest until K clusters (speakers) remain")
print("3. no - it transcribes and gives timestamps; speaker labels come from embeddings + clustering")
print("4. two embeddings (batch of 2), no error")
print("5. ward linkage with euclidean metric; cosine needs metric='cosine' and a non-ward linkage")
"""),
]
nb("../notebooks/M2_speaker_diarization.ipynb", cells)
