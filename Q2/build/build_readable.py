"""Render every Q2 notebook to a plain HTML page under Q2/read/, so it can be read in the browser
from GitHub Pages without opening GitHub or Colab. Also builds the lecture-notes page from notes/.
Run from Q2/build:  python build_readable.py      (needs: pip install nbconvert markdown)
"""
import os, re, nbformat, markdown
from nbconvert import HTMLExporter
from page import render

NOTEBOOKS = [  # (path under Q2/notebooks, short title)
    ("M0_audio_foundations.ipynb", "M0 · Audio foundations"),
    ("M1_language_id_wav2vec2.ipynb", "M1 · Language ID with Wav2Vec2"),
    ("M1b_week5_pipeline_miniature.ipynb", "M1b · Week 5 pipeline in miniature"),
    ("M2_speaker_diarization.ipynb", "M2 · Speaker diarization"),
    ("M3_asr_ctc_whisper_wer.ipynb", "M3 · ASR: CTC, Whisper, WER"),
    ("M4_text_to_speech.ipynb", "M4 · Text-to-speech"),
    ("live_sessions/2026-12-02_quiz2_revision_weeks5-8.ipynb", "Live session 2 Dec · Quiz 2 revision"),
    ("lecture/Week-5_lecture_colab.ipynb", "Lecture Colab · Week 5 · Language ID"),
    ("lecture/Week-6_lecture_colab.ipynb", "Lecture Colab · Week 6 · Diarization"),
    ("lecture/Week-7_lecture_colab.ipynb", "Lecture Colab · Week 7 · ASR (Wav2Vec2 + CTC)"),
    ("lecture/Week-8_lecture_colab.ipynb", "Lecture Colab · Week 8 · TTS (SpeechT5)"),
    ("lecture/archive/Week-6_lecture_colab_old.ipynb", "Archive · older Week 6 notebook"),
    ("lecture/archive/old_version_speaker_diarization.ipynb", "Archive · older diarization notebook"),
]
COLAB = "https://colab.research.google.com/github/michaeldatascience/DLP/blob/main/Q2/notebooks/"
os.makedirs("../read", exist_ok=True)

exporter = HTMLExporter(template_name="lab")
for rel, title in NOTEBOOKS:
    nb = nbformat.read(os.path.join("../notebooks", rel), as_version=4)
    has_out = any(c.get("outputs") for c in nb.cells if c.cell_type == "code")
    html, _ = exporter.from_notebook_node(nb)
    note = "" if has_out else " · saved without outputs: run it in Colab to see the results"
    banner = (f'<div style="position:sticky;top:0;z-index:99;background:#1f2328;color:#fff;padding:10px 18px;'
              f'font:14px system-ui,sans-serif"><a href="index.html" style="color:#9cc4e4">← all notebooks</a> · '
              f'<a href="../index.html" style="color:#9cc4e4">Q2 index</a> · <b>{title}</b>{note} · '
              f'<a href="{COLAB}{rel}" style="color:#9cc4e4">open in Colab to run</a></div>')
    html = re.sub(r"<title>.*?</title>", f"<title>{title}</title>", html, count=1, flags=re.S)
    html = re.sub(r"(<body[^>]*>)", r"\1" + banner, html, count=1)
    out = "../read/" + os.path.basename(rel).replace(".ipynb", ".html")
    open(out, "w").write(html)
    print(f"{out}  {len(html)//1024} KB  outputs={has_out}")

# a small index of the readable notebooks
rows = "".join(f'<tr><td><a href="{os.path.basename(r).replace(".ipynb", ".html")}">{t}</a></td><td><a href="{COLAB}{r}">Colab</a></td></tr>' for r, t in NOTEBOOKS)
body = f'<p class="lead">Every notebook in the kit, rendered so you can read it here. To run one, use its Colab link.</p><table><tr><th>Notebook (read in browser)</th><th>Run</th></tr>{rows}</table>'
open("../read/index.html", "w").write(render("Q2 notebooks · read in the browser", "DLP (DA5013) · module notebooks, live session, lecture Colabs", body, [], home="../index.html"))

# lecture notes: markdown in Q2/notes/ -> page
md_src = open("../notes/quiz2-lecture-notes.md").read()
md = markdown.Markdown(extensions=["tables", "toc", "sane_lists"])
body = md.convert(md_src)
body = re.sub(r"^<h1[^>]*>.*?</h1>", "", body, count=1, flags=re.S)        # title goes in the header
toc = [(t["id"], t["name"]) for h1 in md.toc_tokens for t in h1["children"]]
open("../pages/lecture_notes.html", "w").write(render("Quiz 2 lecture notes · weeks 5–8, lecture by lecture",
     "18 speech lectures: key points, numbers, slips vs the notebooks, and what our pages cover", body, toc))
print("lecture notes:", len(toc), "sections")
