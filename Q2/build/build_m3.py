from mk import nb, md, code

cells = [
md("""
# Module 3 · Automatic Speech Recognition: CTC (Wav2Vec2) and seq2seq (Whisper), WER — the notebook

Companion to the **Module 3 explainer page**. This is the week that NPPE-2 builds on, so it is the longest notebook. Two model families, side by side, with the full Hugging Face fine-tuning pipeline for each.

**GPU recommended.** Cells marked *(optional, GPU)* actually train for a few steps; everything else runs on CPU in a few minutes.

Sections: 3.1 Wav2Vec2-CTC inference and raw logits → 3.2 CTC collapse by hand → 3.3 WER by hand vs jiwer → 3.4 the Wav2Vec2 fine-tuning pipeline (vocab, tokenizer, processor, collator, model, Trainer) → 3.5 Whisper: features, special tokens, generate, teacher forcing, collator → 3.6 Hindi zero-shot and the Devanagari normaliser trap → 3.7 CTC vs seq2seq recap → 3.8 quiz checks
"""),
code("""
%pip install -q datasets transformers torchaudio torchcodec jiwer accelerate
"""),
code("""
import torch, numpy as np, json, re
from datasets import load_dataset, Audio
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")  # 73 English clips, 16 kHz
print(DEVICE, "|", ds)
print(ds[0]["text"])
"""),
md("""
## 3.1 Wav2Vec2-CTC inference: what the logits look like

`Wav2Vec2ForCTC` = `Wav2Vec2Model` + one linear layer (`lm_head`) from 768 → vocabulary size. For every one of the T frames it outputs a score for every token, **including a blank token**. Shape `(batch, T, vocab)`. These are **raw unnormalised logits** (2025T1 Q186, 2025T3 Q203): no softmax yet.
"""),
code("""
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
CKPT = "facebook/wav2vec2-base-960h"
processor = Wav2Vec2Processor.from_pretrained(CKPT)
ctc_model = Wav2Vec2ForCTC.from_pretrained(CKPT).to(DEVICE).eval()

vocab = processor.tokenizer.get_vocab()
print("vocab size:", len(vocab))
print("vocab:", dict(sorted(vocab.items(), key=lambda kv: kv[1])))
print("pad/blank token id:", processor.tokenizer.pad_token_id, "| word delimiter:", processor.tokenizer.word_delimiter_token)
"""),
code("""
ex = ds[0]; wav = np.asarray(ex["audio"]["array"], dtype=np.float32)
iv = processor(wav, sampling_rate=16_000, return_tensors="pt").input_values.to(DEVICE)
with torch.no_grad():
    logits = ctc_model(iv).logits
print("waveform samples:", len(wav), "-> logits:", tuple(logits.shape), "= (1, T, vocab)   T ≈ N/320 =", len(wav)//320)
ids = logits.argmax(dim=-1)[0].cpu().tolist()         # greedy: best token per frame
print("\\nfirst 60 frame-level ids :", ids[:60])
inv = {v: k for k, v in vocab.items()}
print("as tokens (blank shown as '_'):", "".join("_" if i == processor.tokenizer.pad_token_id else inv[i] for i in ids[:60]))
print("\\nprocessor.batch_decode ->", processor.batch_decode(logits.argmax(-1))[0])
print("reference               ->", ex["text"])
"""),
md("""
## 3.2 CTC collapse, by hand

The frame sequence has ~50 entries per second but the transcript has ~15 characters per second. **CTC** (Connectionist Temporal Classification) bridges the two with one rule and one special symbol:

1. **Blank** `_` (in HF it is reused as the `[PAD]` token): "no new character here".
2. **Collapse rule**: first merge consecutive repeats, then delete blanks.

So `HH_EE_LL_L_OO` → merge repeats `H_E_L_L_O` → drop blanks `HELLO`. Note the double L survives *only because a blank separated them*. Without a blank, `HELLO` could never be produced from a frame sequence; that is the blank's job: **aligning sequences of different lengths** (2026T2 Q13), not marking silence.

The CTC *loss* is −log of the total probability of **all** frame sequences that collapse to the target. You never provide an alignment.
"""),
code("""
def ctc_collapse(frame_ids, blank_id):
    out, prev = [], None
    for i in frame_ids:
        if i != prev and i != blank_id:    # keep a token only when it changes, and never the blank
            out.append(i)
        prev = i
    return out

B = processor.tokenizer.pad_token_id
demo = [vocab[c] if c != "_" else B for c in "HH_EE_LL_L_OO"]
print("HH_EE_LL_L_OO ->", "".join(inv[i] for i in ctc_collapse(demo, B)))
demo2 = [vocab[c] if c != "_" else B for c in "HHEELLLLOO"]
print("HHEELLLLOO    ->", "".join(inv[i] for i in ctc_collapse(demo2, B)), "   <- no blank between the L's: one L lost")

mine = "".join(inv[i] for i in ctc_collapse(ids, B)).replace("|", " ")
print("\\nmy collapse of the real logits:", mine)
print("matches processor.batch_decode :", mine.strip() == processor.batch_decode(logits.argmax(-1))[0].strip())
"""),
md("""
## 3.3 Word Error Rate, by hand and with jiwer

**WER = (S + D + I) / N**, N = words in the **reference**. S/D/I come from the minimum-edit alignment (Levenshtein distance on words). Two things people get wrong:
- Count errors on the *aligned* pair, not by position. "the quick fox" vs "quick fox" is **1 deletion**, not 3 substitutions.
- WER can exceed 1.0 (many insertions).

Below: a tiny dynamic-programming aligner that also reports which words were S/D/I, checked against `jiwer`.
"""),
code("""
import jiwer

def wer_by_hand(ref, hyp):
    r, h = ref.split(), hyp.split()
    D = np.zeros((len(r)+1, len(h)+1), dtype=int)
    D[:, 0] = np.arange(len(r)+1); D[0, :] = np.arange(len(h)+1)
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            D[i, j] = min(D[i-1, j] + 1,                      # deletion
                          D[i, j-1] + 1,                      # insertion
                          D[i-1, j-1] + (r[i-1] != h[j-1]))   # substitution or match
    # backtrace to label the operations
    i, j, ops = len(r), len(h), []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i-1, j-1] + (r[i-1] != h[j-1]):
            ops.append(("=" if r[i-1] == h[j-1] else "S", r[i-1], h[j-1])); i, j = i-1, j-1
        elif i > 0 and D[i, j] == D[i-1, j] + 1:
            ops.append(("D", r[i-1], "")); i -= 1
        else:
            ops.append(("I", "", h[j-1])); j -= 1
    ops.reverse()
    S = sum(o[0] == "S" for o in ops); Dl = sum(o[0] == "D" for o in ops); I = sum(o[0] == "I" for o in ops)
    return (S + Dl + I) / len(r), dict(S=S, D=Dl, I=I, N=len(r)), ops

cases = [  # (reference, hypothesis, source)
 ("the quick brown fox jumps over the lazy dog", "the quick fox jumped over a lazy dog", "2025T3 Q212 -> 0.33"),
 ("the quick brown fox jumps over the lazy black dog", "the fast brown fox jumped over lazy black dog today", "2026T2 Q8 -> 0.40"),
 ("hello world", "hello there big wide world", "WER > 1 is possible"),
]
for ref, hyp, src in cases:
    w, counts, ops = wer_by_hand(ref, hyp)
    print(f"{src}\\n  by hand: WER={w:.2f} {counts}\\n  jiwer  : WER={jiwer.wer(ref, hyp):.2f}")
    print("  alignment:", " ".join(f"[{o}:{a or '-'}>{b or '-'}]" if o != '=' else a for o, a, b in ops), "\\n")
"""),
md("""
## 3.4 The Wav2Vec2 fine-tuning pipeline (Week 7 lecture, step by step)

Six objects, in this order. Each cell builds one and prints what it holds.

1. **Vocabulary**: the set of characters in the training transcripts, plus `|` for space, `[UNK]`, `[PAD]`.
2. **`Wav2Vec2CTCTokenizer`** from that vocab.json: text ↔ ids.
3. **`Wav2Vec2FeatureExtractor`**: waveform → normalised `input_values`.
4. **`Wav2Vec2Processor`** = 2 + 3.
5. **`prepare_dataset`** map: produces `input_values`, `input_length`, `labels` per row.
6. **Data collator**: pads inputs and labels per batch; sets padded label positions to **−100** so the loss ignores them.

Then the model (`AutoModelForCTC` with a *new* `lm_head` sized to the vocab), `freeze_feature_encoder()`, `TrainingArguments`, `Trainer`.
"""),
code("""
# 1. vocabulary from the transcripts
def extract_all_chars(batch):
    all_text = " ".join(batch["text"])
    return {"vocab": [list(set(all_text))], "all_text": [all_text]}

vocabs = ds.map(extract_all_chars, batched=True, batch_size=-1, keep_in_memory=True, remove_columns=ds.column_names)
vocab_list = sorted(set(vocabs["vocab"][0]))
vocab_dict = {v: k for k, v in enumerate(vocab_list)}
vocab_dict["|"] = vocab_dict.pop(" ")          # make the space visible as '|'
vocab_dict["[UNK]"] = len(vocab_dict)
vocab_dict["[PAD]"] = len(vocab_dict)          # [PAD] doubles as the CTC blank
json.dump(vocab_dict, open("vocab.json", "w"))
print("unique characters (incl. space):", len(vocab_list), "| final vocab size with | [UNK] [PAD]:", len(vocab_dict))
# 2026T1 Q15 asks for len(vocab_list): unique characters incl. space, BEFORE the two special tokens are added
print(vocab_dict)
"""),
code("""
# 2-4. tokenizer, feature extractor, processor
from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor
tok = Wav2Vec2CTCTokenizer("./vocab.json", unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|")
fe  = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16_000, padding_value=0.0, do_normalize=True, return_attention_mask=False)
proc = Wav2Vec2Processor(feature_extractor=fe, tokenizer=tok)

print("tokenize 'HELLO WORLD' ->", tok("HELLO WORLD").input_ids)
print("decode back          ->", tok.decode(tok("HELLO WORLD").input_ids))
print("pad_token_id (= blank):", tok.pad_token_id, "| len(tokenizer):", len(tok))
"""),
code("""
# 5. prepare_dataset: one row -> model-ready fields
def prepare_dataset(batch):
    audio = batch["audio"]
    batch["input_values"] = proc(audio["array"], sampling_rate=audio["sampling_rate"]).input_values[0]  # [0]: un-batch (2025T1 Q182)
    batch["input_length"] = len(batch["input_values"])
    batch["labels"] = proc(text=batch["text"]).input_ids         # text= instead of the old as_target_processor()
    return batch

ctc_ds = ds.map(prepare_dataset, remove_columns=ds.column_names)
row = ctc_ds[0]
print("input_values:", len(row["input_values"]), "| input_length:", row["input_length"], "| labels:", len(row["labels"]), row["labels"][:15])
"""),
code("""
# 6. the collator: pad inputs (with 0.0) and labels (with -100) per batch
from dataclasses import dataclass
from typing import Dict, List, Union

@dataclass
class DataCollatorCTCWithPadding:
    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True
    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_values": f["input_values"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]
        batch = self.processor.pad(input_features, padding=self.padding, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, padding=self.padding, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)  # ignore padding in the loss
        batch["labels"] = labels
        return batch

collator = DataCollatorCTCWithPadding(processor=proc)
b = collator([ctc_ds[i] for i in range(3)])
print("batch input_values:", tuple(b["input_values"].shape), " <- padded to the longest of the 3 (dynamic padding)")
print("batch labels      :", tuple(b["labels"].shape))
print("labels row 0 tail :", b["labels"][0, -12:].tolist(), " <- -100 = ignored by the loss")
print("individual lengths:", [ctc_ds[i]["input_length"] for i in range(3)])
"""),
code("""
# model: pre-trained encoder + NEW lm_head sized to OUR vocabulary
from transformers import AutoModelForCTC
model = AutoModelForCTC.from_pretrained(
    "facebook/wav2vec2-base",                 # self-supervised only, no ASR head yet
    ctc_loss_reduction="mean",
    pad_token_id=proc.tokenizer.pad_token_id, # 2026T2 Q11: these two kwargs
    vocab_size=len(proc.tokenizer),
)
print("lm_head:", model.lm_head, " <- freshly initialised (the 'MISSING' keys in the load report)")
total = sum(p.numel() for p in model.parameters())
model.freeze_feature_encoder()                # CNN front-end stays fixed: it is generic and tiny data would wreck it
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"params: total {total/1e6:.1f}M | trainable after freeze_feature_encoder {trainable/1e6:.1f}M")
"""),
code("""
# metric + Trainer. (optional, GPU) set RUN_TRAIN = True to actually train ~40 steps on the 73 clips.
from transformers import TrainingArguments, Trainer
RUN_TRAIN = False

def compute_metrics(pred):
    pred_ids = np.argmax(pred.predictions, axis=-1)
    pred.label_ids[pred.label_ids == -100] = proc.tokenizer.pad_token_id   # undo the -100 before decoding
    pred_str = proc.batch_decode(pred_ids)
    label_str = proc.batch_decode(pred.label_ids, group_tokens=False)      # labels are real text: do not CTC-collapse them
    return {"wer": jiwer.wer(label_str, pred_str)}

split = ctc_ds.train_test_split(test_size=0.15, seed=42)
args = TrainingArguments(
    output_dir="w2v2-ctc-demo", per_device_train_batch_size=4, per_device_eval_batch_size=4,
    gradient_checkpointing=True, fp16=(DEVICE == "cuda"),
    learning_rate=1e-4, warmup_steps=20, max_steps=40, weight_decay=0.005,
    eval_strategy="steps", eval_steps=20, logging_steps=10, save_strategy="no", report_to="none",
    group_by_length=True, length_column_name="input_length",   # 2025T2 Q348: batch similar lengths -> less padding
)
trainer = Trainer(model=model, args=args, data_collator=collator, compute_metrics=compute_metrics,
                  train_dataset=split["train"], eval_dataset=split["test"], processing_class=proc)
print("Trainer ready. Steps:", args.max_steps, "| group_by_length:", args.group_by_length)
if RUN_TRAIN:
    trainer.train()
"""),
md("""
## 3.5 Whisper: the seq2seq family

Whisper is an **encoder–decoder Transformer**. Encoder: log-mel `(80, 3000)` → hidden states. Decoder: a text language model that attends to those hidden states and emits tokens one at a time. The objective is plain **sequence-to-sequence cross-entropy** (2025T1 Q184), not CTC, not CLM, not MLM.

The decoder starts from a fixed prefix of **special tokens** that tell it what to do: `<|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|>`. Change `<|en|>` to `<|hi|>` and it transcribes Hindi.
"""),
code("""
from transformers import WhisperProcessor, WhisperForConditionalGeneration
wproc = WhisperProcessor.from_pretrained("openai/whisper-tiny")
wmodel = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny").to(DEVICE).eval()

feats = wproc.feature_extractor(wav, sampling_rate=16_000, return_tensors="pt").input_features
print("input_features:", tuple(feats.shape), "= (1, 80 mels, 3000 frames) for a", round(len(wav)/16000, 1), "s clip (padded to 30 s)")
with torch.no_grad():
    gen = wmodel.generate(feats.to(DEVICE), language="en", task="transcribe", max_new_tokens=100)
print("generated ids:", gen[0][:12].tolist(), "...")
print("WITH special tokens   :", wproc.batch_decode(gen, skip_special_tokens=False)[0])
print("without special tokens:", wproc.batch_decode(gen, skip_special_tokens=True)[0])
print("reference             :", ex["text"])
"""),
code("""
# Labels: the tokenizer prepends the same prefix tokens, so the model is trained to produce them too.
wproc.tokenizer.set_prefix_tokens(language="en", task="transcribe")
lab = wproc.tokenizer(ex["text"].lower()).input_ids
print("label ids:", lab[:8], "...", lab[-2:])
print("decoded  :", wproc.tokenizer.decode(lab, skip_special_tokens=False))
print("decoder_start_token_id:", wmodel.config.decoder_start_token_id, "=", wproc.tokenizer.decode([wmodel.config.decoder_start_token_id]))
"""),
md("""
**Teacher forcing**. (2026T2 Q12 asks this; its keyed answer is *"the tokens predicted by the decoder up to the previous time step"*, the only option that is a decoder input at all. The precise statement is below.) During *training* the decoder input is the ground-truth token sequence shifted right by one (so it always sees the correct previous tokens), and the loss compares its predictions to the unshifted labels. During *inference* it sees its own previous predictions. Hugging Face does the shift for you when you pass `labels=`.
"""),
code("""
from transformers.models.whisper.modeling_whisper import shift_tokens_right
labels_t = torch.tensor([lab])
dec_in = shift_tokens_right(labels_t, wmodel.config.pad_token_id, wmodel.config.decoder_start_token_id)
print("labels          :", labels_t[0, :6].tolist())
print("decoder_input_ids:", dec_in[0, :6].tolist(), " <- shifted right, starts with <|startoftranscript|>")
with torch.no_grad():
    out = wmodel(input_features=feats.to(DEVICE), labels=labels_t.to(DEVICE))
print("training-mode loss (cross-entropy) on this clip: %.3f" % out.loss.item(), "| logits:", tuple(out.logits.shape), "= (1, label_len, vocab)")
"""),
code("""
# The seq2seq collator (HF fine-tuning recipe). Compare with the CTC one: inputs are padded log-mels, not waveforms.
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: WhisperProcessor
    decoder_start_token_id: int
    def __call__(self, features):
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)   # 2026T2 Q5: -100
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]        # the model prepends <|startoftranscript|> itself via shift_tokens_right
        batch["labels"] = labels
        return batch

def prep_whisper(batch):
    a = batch["audio"]
    batch["input_features"] = wproc.feature_extractor(a["array"], sampling_rate=a["sampling_rate"]).input_features[0]
    batch["labels"] = wproc.tokenizer(batch["text"].lower()).input_ids
    return batch

wds = ds.select(range(8)).map(prep_whisper, remove_columns=ds.column_names)
wcoll = DataCollatorSpeechSeq2SeqWithPadding(wproc, wmodel.config.decoder_start_token_id)
wb = wcoll([wds[i] for i in range(3)])
print("batch input_features:", tuple(wb["input_features"].shape), "| labels:", tuple(wb["labels"].shape))
print("labels row 0:", wb["labels"][0].tolist()[:6], "...", wb["labels"][0].tolist()[-4:])
"""),
code("""
# (optional, GPU) Seq2SeqTrainer for ~20 steps, exactly the NPPE-2 skeleton.
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer
RUN_WHISPER_TRAIN = False

def compute_metrics_whisper(pred):
    pred_ids, label_ids = pred.predictions, pred.label_ids
    label_ids[label_ids == -100] = wproc.tokenizer.pad_token_id
    pred_str = wproc.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = wproc.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    return {"wer": jiwer.wer(label_str, pred_str)}

wsplit = ds.map(prep_whisper, remove_columns=ds.column_names).train_test_split(test_size=0.15, seed=42)
wargs = Seq2SeqTrainingArguments(
    output_dir="whisper-tiny-demo", per_device_train_batch_size=8, gradient_accumulation_steps=1,
    learning_rate=1e-5, warmup_steps=5, max_steps=20, gradient_checkpointing=True, fp16=(DEVICE == "cuda"),
    eval_strategy="steps", eval_steps=10, logging_steps=5, save_strategy="no", report_to="none",
    predict_with_generate=True, generation_max_length=64,
)
wmodel.config.use_cache = False       # incompatible with gradient checkpointing
wtrainer = Seq2SeqTrainer(model=wmodel, args=wargs, train_dataset=wsplit["train"], eval_dataset=wsplit["test"],
                          data_collator=wcoll, compute_metrics=compute_metrics_whisper, processing_class=wproc)
if RUN_WHISPER_TRAIN:
    wtrainer.train()
print("ready")
"""),
md("""
## 3.6 Hindi zero-shot, and the Devanagari normaliser trap (NPPE-2 relevant)

Whisper is multilingual: pass `language="hi"`. We pull one Hindi clip from FLEURS (streaming). If that dataset is unavailable in your session, skip the first cell; the normaliser cell is pure Python.
"""),
code("""
try:
    hi = next(iter(load_dataset("google/fleurs", "hi_in", split="validation", streaming=True)))
    hw = np.asarray(hi["audio"]["array"], dtype=np.float32); hsr = hi["audio"]["sampling_rate"]
    if hsr != 16_000:
        import torchaudio.functional as AF
        hw = AF.resample(torch.tensor(hw), hsr, 16_000).numpy()
    hf = wproc.feature_extractor(hw, sampling_rate=16_000, return_tensors="pt").input_features.to(DEVICE)
    with torch.no_grad():
        g = wmodel.generate(hf, language="hi", task="transcribe", max_new_tokens=120)
    print("reference :", hi["transcription"])
    print("whisper-tiny (expect it to be poor; small/medium or a Hindi fine-tune is much better):")
    print("prediction:", wproc.batch_decode(g, skip_special_tokens=True)[0])
except Exception as e:
    print("FLEURS not available here:", type(e).__name__, e)
"""),
code("""
# Whisper's BasicTextNormalizer is built for Latin scripts. On Devanagari it strips the vowel signs (matras).
from transformers.models.whisper.english_normalizer import BasicTextNormalizer
norm = BasicTextNormalizer()
s = "मैं अं बाजार गया था"
print("original  :", s)
print("normalised:", norm(s), "   <- matras gone; WER computed on this would be meaningless")
print("safe Hindi cleanup:", re.sub(r"[।,?!.\\-]", " ", s).split())
"""),
md("""
## 3.7 CTC vs seq2seq, in one table (printed so you can copy it into notes)
"""),
code("""
rows = [
 ("input",            "raw waveform (B, N)",                    "log-mel (B, 80, 3000)"),
 ("architecture",     "encoder only + linear head",             "encoder + autoregressive decoder"),
 ("output per step",  "one token per 20 ms frame (incl. blank)","one text token per decoder step"),
 ("loss",             "CTC (sums over alignments)",             "cross-entropy with teacher forcing"),
 ("decoding",         "argmax per frame -> collapse",           "generate(): greedy or beam search"),
 ("needs alignment?", "no (CTC handles it)",                    "no (attention handles it)"),
 ("vocabulary",       "characters you define (vocab.json)",     "fixed BPE, multilingual"),
 ("HF classes",       "Wav2Vec2ForCTC, Wav2Vec2Processor, Trainer", "WhisperForConditionalGeneration, WhisperProcessor, Seq2SeqTrainer"),
 ("padding in labels","-100",                                   "-100 (and drop leading <|startoftranscript|>)"),
]
print(f"{'':18s}{'CTC / Wav2Vec2':42s}{'seq2seq / Whisper'}")
for r in rows: print(f"{r[0]:18s}{r[1]:42s}{r[2]}")
"""),
md("""
## 3.8 Quiz checks
1. Logits shape for a 2 s clip through `wav2vec2-base-960h`? 2. WER of ref "a b c d" vs hyp "a x c d e"? 3. What does `group_by_length` do? 4. Why freeze the encoder on a tiny dataset? 5. Character tokenizer vs BPE: main disadvantage? 6. Decoder input during Whisper training?
"""),
code("""
print("1.", (1, (32_000-400)//320+1, 32))
print("2.", wer_by_hand("a b c d", "a x c d e")[0], "(1 S + 1 I over 4 words)")
print("3. batches samples of similar input length -> less padding, faster training (not sorting the whole set, not equal lengths)")
print("4. prevents catastrophic forgetting of the pre-trained representations")
print("5. longer output sequences (one token per character)")
print("6. the ground-truth tokens shifted right (teacher forcing); at inference its own previous predictions")
"""),
]
nb("../notebooks/M3_asr_ctc_whisper_wer.ipynb", cells)
