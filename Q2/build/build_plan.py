"""Build Q2/plan.html: the one-day Quiz 2 plan (about 11 h including breaks), every step a link.
Run from Q2/build:  python build_plan.py
Time per week follows past-paper marks: W5 + audio ~16 of 50, W6 ~10, W7 + WER ~12, W8 ~6, training args ~6.
2026T2 (the latest paper) is held back all day and used as the unseen final mock.
"""
from page import render

P = "pages/"
LN = "pages/lecture_notes.html#"
def a(href, text): return f'<a href="{href}">{text}</a>'

# each block: (id, clock, title, minutes, why, [steps])  — a step is HTML
blocks = [
("b0", "0:00", "Orientation", 20, "Know the whole map before any detail, so every later section has a place to land.", [
  a("concepts.html#answer", "Concepts §0 · the answer first") + " (5 min). If sound representation feels abstract, the whole Concepts page replaces M0 §4–8 in block 1.",
  a(P + "M0_audio_foundations.html#tasks", "M0 §3 · the map: audio tasks and their I/O"),
  a("cheatsheet.html#pipes", "Cheatsheet §4 · the four pipelines, one line each"),
  a("cheatsheet.html#nums", "Cheatsheet §1 · numbers to know") + " (skim only; they will make sense by evening)",
]),
("b1", "0:20", "Audio foundations", 60, "≈ 3 marks directly, but every shape question in every week builds on it.", [
  a(P + "M0_audio_foundations.html#sampling", "M0 §4 Sampling") + " → " + a(P + "M0_audio_foundations.html#channels", "§5 Channels") + " → " + a(P + "M0_audio_foundations.html#frames", "§6 Frames → spectrogram"),
  a(P + "M0_audio_foundations.html#mel", "M0 §7 Mel, log-mel") + " (definitions only) → " + a(P + "M0_audio_foundations.html#inputs", "§8 What each model eats"),
  a(P + "F0_dl_building_blocks.html#conv", "F0 §3 Convolution") + " (the length formula L′ = (L + 2p − k)/s + 1 sits behind most W5 shape questions). Skip the rest of F0.",
  a(P + "M0_audio_foundations.html#num", "M0 §10 Numericals") + " → " + a(P + "M0_audio_foundations.html#quiz", "§12 Past-paper questions"),
  '<b>Practice</b>: ' + a("mock.html", "mock page") + ' → Week = <i>Audio basics</i>, Paper = <i>all except 2026T2</i>.',
]),
("b2", "1:20", "Week 5 · Language ID, Wav2Vec2", 100, "The biggest week: 8–16 of 50 marks per paper, usually about 14.", [
  a(P + "M1_language_id.html#task", "M1 §2 Task and recipe") + " → " + a(P + "M1_language_id.html#w2v", "§3 Wav2Vec2 inside") + " (read the 49 / 175 / 327 / 320 trap box twice)",
  a(P + "M1_language_id.html#pretrain", "M1 §4 Pre-training") + " → " + a(P + "M1_language_id.html#procmodel", "§5 Processor vs Model") + " → " + a(P + "M1_language_id.html#pool", "§6 Pooling"),
  a(P + "M1_language_id.html#head", "M1 §7 The CNN head, shape by shape") + " (49 152) → " + a(P + "M1_language_id.html#factors", "§9 What hurts LID"),
  a(LN + "2-language-identification-as-pattern-classification-week-5", "Lecture notes L2") + " (heights-and-weights analogy) and " + a(LN + "3-language-id-colab-walkthrough-week-5", "L3") + " (Colab specifics; the input_dim = 1 slip). 10 min.",
  a(P + "M1_language_id.html#num", "M1 §11 Numericals") + " → " + a(P + "M1_language_id.html#quiz", "§13 Past-paper questions"),
  "<i>If C_in / C_out / padding feel shaky:</i> " + a("cnn.html#answer", "CNN page §0") + ", " + a("cnn.html#depth", "§3") + " and " + a("cnn.html#chain", "§5 widget 3") + " (20 min). "
  + "<i>Only if the conv head still feels abstract:</i> " + a(P + "M1b_week5_convolutions_stepped.html", "M1b") + " steps 4–6 (15 min). Skip M1 §8 (that is viva material).",
  '<b>Practice</b>: Week = <i>W5</i>, Paper = <i>all except 2026T2</i> (14 questions).',
]),
("br1", "3:00", "Break", 15, "", []),
("b3", "3:15", "Week 7 · ASR: CTC, Whisper, WER", 120, "≈ 12 marks a paper, and WER numericals are the cheapest marks there are.", [
  a(P + "M3_asr.html#problem", "M3 §2 The ASR problem") + " → " + a(P + "M3_asr.html#family", "§3 Model timeline") + " → " + a(P + "M3_asr.html#ctc", "§4 CTC"),
  a(P + "M3_asr.html#w2vpipe", "M3 §5 The Wav2Vec2 fine-tuning pipeline") + " (vocab building, processor, collator, batch-axis trap)",
  a(P + "M3_asr.html#whisper", "M3 §6 Whisper") + " → " + a(P + "M3_asr.html#tf", "§7 Teacher forcing and −100") + " (read the 2026T2 Q12 box)",
  a(P + "M3_asr.html#wer", "M3 §8 WER") + ": learn the <b>per-gap rule</b>, then do all five worked examples on paper without looking.",
  a(LN + "9-asr-workflow-pre-training-wav2vec2-ctc-fine-tuning-wer-l28-week-7", "Lecture notes L9") + " (BERT ↔ Wav2Vec2) and " + a(LN + "10-asr-colab-walkthrough-week-7", "L10") + " (vocab steps, TrainingArguments values). 10 min.",
  a(P + "M3_asr.html#num", "M3 §12 Numericals") + " → " + a(P + "M3_asr.html#quiz", "§14 Past-paper questions") + ". Skip §10 (NPPE bridge).",
  '<b>Practice</b>: Week = <i>W7</i>, then Week = <i>WER</i>, both with Paper = <i>all except 2026T2</i>.',
]),
("br2", "5:15", "Lunch", 45, "", []),
("b4", "6:00", "Week 6 · Diarization", 90, "≈ 10 marks a paper; the failure-mode question appears almost every time.", [
  a(P + "M2_diarization.html#task", "M2 §2 Task and pipeline") + " → " + a(P + "M2_diarization.html#emb", "§4 Speaker embeddings") + " (ECAPA 192 vs x-vector 512)",
  a(P + "M2_diarization.html#clu", "M2 §5 Clustering") + " (cosine vs ward/euclidean box, DBSCAN table)",
  a(P + "M2_diarization.html#fail", "M2 §7 Failure modes") + " (the quiz's favourite; learn the direction trick) → " + a(P + "M2_diarization.html#lecture", "§8 The notebook line by line"),
  a(LN + "5-speaker-embeddings-euclidean-vs-cosine-the-segment-pipeline-week-6", "Lecture notes L5") + " (cosine <i>similarity</i> vs <i>distance</i> trap) and " + a(LN + "6-agglomerative-clustering-step-by-step-week-6", "L6") + " (7 → 2 merges, 21 pairs). 10 min.",
  a(P + "M2_diarization.html#num", "M2 §10 Numericals") + " → " + a(P + "M2_diarization.html#quiz", "§12 Past-paper questions"),
  '<b>Practice</b>: Week = <i>W6</i>, Paper = <i>all except 2026T2</i>.',
]),
("b5", "7:30", "Week 8 · Text-to-speech", 75, "≈ 6 marks a paper: mostly 'what does the vocoder / speaker embedding / FastSpeech do'.", [
  a(P + "M4_tts.html#problem", "M4 §2 The TTS problem") + " → " + a(P + "M4_tts.html#history", "§3 Four generations"),
  a(P + "M4_tts.html#taco", "M4 §6 Tacotron2") + " → " + a(P + "M4_tts.html#fast", "§7 FastSpeech") + " → " + a(P + "M4_tts.html#voc", "§8 Vocoders"),
  a(P + "M4_tts.html#speecht5", "M4 §9 SpeechT5 recipe") + " (speaker embedding → SpeechT5, not the vocoder; r = 2; collator)",
  a(LN + "13-history-of-tts-l32-week-8", "Lecture notes L13") + " (TTS history: not in M4), " + a(LN + "15-lexicon-asr-recap-tts-pipeline-vocoder-speaker-embedding-l34-week-8", "L15") + " (TTS = ASR backwards), " + a(LN + "17-tts-colab-walkthrough-speecht5-on-voxpopuli-dutch-l36-week-8", "L17") + " (Colab specifics). 15 min.",
  a(P + "M4_tts.html#num", "M4 §12 Numericals") + " → " + a(P + "M4_tts.html#quiz", "§14 Past-paper questions") + ". Skip §4, §5, §10.",
  '<b>Practice</b>: Week = <i>W8</i>, Paper = <i>all except 2026T2</i>.',
]),
("br3", "8:45", "Break", 15, "", []),
("b6", "9:00", "Training arguments and API blanks", 30, "≈ 5 marks a paper, all pure recall.", [
  a("cheatsheet.html#train", "Cheatsheet §6 Training arguments") + " → " + a("cheatsheet.html#api", "§5 Fill-in-the-blank API"),
  '<b>Practice</b>: Week = <i>Training &amp; HF plumbing</i>, Paper = <i>all except 2026T2</i>.',
]),
("b7", "9:30", "Final mock: 2026T2, unseen", 90, "The one paper you have not touched all day: a fair test.", [
  a("mock.html", "Mock page") + " → <i>Timed mock</i> tab → Paper = <b>2026T2</b> → 60 minutes (set the real quiz duration if you know it) → Start. No notes.",
  "Submit, then 30 min reading the explanation on every card you got wrong. Note which week the lost marks came from.",
]),
("b8", "11:00", "Close the gaps", 45, "", [
  a("mock.html", "Practice") + " → tick <i>Only my mistakes</i>, Paper = <i>all</i>. Redo until the list is empty.",
  "Re-read the M-page section behind any week that lost more than 3 marks in the mock.",
  a("cheatsheet.html#traps", "Cheatsheet §8 Keyed traps") + " and " + a(LN + "slips-to-put-in-the-errata-list", "lecture slips table") + ".",
]),
]

skip = """<div class="box trap"><b class="tag">Skip today (no time, not in past papers)</b>
Running notebooks · F0 except §3 · M1 §8 (training loop) · M3 §10 (NPPE bridge) · M4 §4, §5, §10 · lecture notes L1, L4, L7, L8, L11, L12, L14, L16, L18 (motivation and demos) · all "edge cases" sections except a quick skim if a block finishes early.</div>"""

rules = """<div class="box nb"><b class="tag">Three rules for the day</b>
1. <b>Hold out 2026T2.</b> In every practice step set Paper = <i>all except 2026T2</i>, so the final mock is genuinely unseen.<br>
2. <b>Page first, then practice, never the reverse.</b> The practice explanations are short; they assume you have read the section.<br>
3. <b>Time-box.</b> When a block's time is up, do its practice step anyway and move on. Unfinished reading goes to block 8.</div>"""

morning = """<div class="box trick"><b class="tag">Quiz morning (30 min)</b>
""" + a("cheatsheet.html#nums", "Cheatsheet §1") + " → " + a("cheatsheet.html#formulas", "§2") + " → " + a("cheatsheet.html#traps", "§8") + " → " + a("cheatsheet.html#method", "§9 How to attack a question") + ".</div>"

rows = []
for bid, clock, title, mins, why, steps in blocks:
    if not steps:
        rows.append(f'<div class="brk">{clock} · {title} ({mins} min)</div>')
        continue
    lis = "".join(f'<li><label><input type="checkbox" data-k="{bid}-{i}"> <span>{s}</span></label></li>' for i, s in enumerate(steps))
    rows.append(f'<div class="blk" id="{bid}"><h3><span class="clk">{clock}</span> {title} <span class="mins">{mins} min</span></h3>'
                + (f'<p class="why">{why}</p>' if why else "") + f'<ol>{lis}</ol></div>')

css = """<style>.blk{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 18px;margin:12px 0}
.blk h3{margin:4px 0}.clk{font-family:system-ui,sans-serif;font-size:13px;background:#1f2328;color:#fff;border-radius:5px;padding:2px 7px;margin-right:6px}
.mins{font-family:system-ui,sans-serif;font-size:13px;color:var(--muted);font-weight:400}.why{margin:4px 0 2px;color:var(--muted);font-size:15px}
.blk ol{margin:6px 0 6px;padding-left:22px}.blk li{margin:5px 0}.blk li label{cursor:pointer}.blk li input:checked+span{opacity:.45;text-decoration:line-through}
.brk{font-family:system-ui,sans-serif;font-size:13px;color:var(--muted);text-align:center;margin:8px 0}
#prog{font-family:system-ui,sans-serif;font-size:14px;margin:6px 0 0}</style>"""
script = """<script>
// tick-box progress is kept in this browser only; if storage is blocked the boxes still work for this visit
let done = {}; try { done = JSON.parse(localStorage.getItem("dlp-q2-plan") || "{}"); } catch (e) {}
const boxes = [...document.querySelectorAll("input[data-k]")];
function prog(){ const n = boxes.filter(b => b.checked).length; document.getElementById("prog").textContent = n + " of " + boxes.length + " steps done"; }
boxes.forEach(b => { b.checked = !!done[b.dataset.k]; b.onchange = () => { done[b.dataset.k] = b.checked; try { localStorage.setItem("dlp-q2-plan", JSON.stringify(done)); } catch (e) {} prog(); }; });
prog();
</script>"""

body = (css + '<p class="lead">Everything in one day, about 11 hours with breaks. Clock times are hours from when you start. '
        'Time per week follows how many marks that week carries in the past papers. Every step links to the exact section.</p>'
        '<p id="prog"></p>' + rules + "".join(rows) + skip + morning + script)
toc = [(b[0], f"{b[1]} {b[2]}") for b in blocks if b[5]]
open("../plan.html", "w").write(render("Quiz 2 in one day", "DLP (DA5013) · speech weeks 5–8 · the exact sections, in order, with practice and a final unseen mock", body, toc,
     home="index.html", footer="DLP · Quiz 2 one-day plan · 3 Dec 2026"))
print("ok")
