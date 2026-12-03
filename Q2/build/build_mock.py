"""Build Q2/mock.html: all 81 past Quiz 2 questions with official keys, as a practice + timed-mock page.
Run from Q2/build:  python build_mock.py
Questions live in mock_bank.py. Page styling reuses page.py's CSS so it matches the module pages.
"""
import json
from page import CSS
from mock_bank import Q, TOPICS

# give every question a stable id like "2025T1-181"
for q in Q:
    q["id"] = f'{q["paper"]}-{q["qno"]}'

data = json.dumps({"q": Q, "topics": TOPICS}, ensure_ascii=False).replace("</", "<\\/")
papers = sorted({q["paper"] for q in Q})
total_marks = sum(q["marks"] for q in Q)

EXTRA_CSS = """
.bar{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin:0 0 18px;font-family:system-ui,sans-serif;font-size:14px;position:sticky;top:0;z-index:5}
.bar select,.bar input,.bar button{font:inherit;padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:#fff}
.bar button{cursor:pointer;background:var(--acc);color:#fff;border-color:var(--acc)}
.bar button.ghost{background:#fff;color:var(--acc)}
.bar .score{margin-left:auto;font-weight:600}
.tabs{display:flex;gap:6px;margin:0 0 10px;font-family:system-ui,sans-serif}
.tabs button{font:inherit;font-size:14px;padding:7px 14px;border:1px solid var(--line);border-radius:8px 8px 0 0;background:#efede7;cursor:pointer}
.tabs button.on{background:var(--card);border-bottom-color:var(--card);font-weight:600}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin:14px 0}
.card .meta{font-family:system-ui,sans-serif;font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;display:flex;gap:10px;flex-wrap:wrap}
.card .meta b{color:var(--ink)}
.card .stem{margin:8px 0}
.opt{display:flex;gap:10px;align-items:flex-start;padding:7px 10px;border:1px solid var(--line);border-radius:8px;margin:6px 0;cursor:pointer;font-size:15px}
.opt:hover{background:#faf8f3}
.opt input{margin-top:4px}
.opt.right{background:var(--ok);border-color:#2e8b57}
.opt.wrong{background:#fdecea;border-color:#c0392b}
.opt.missed{border:2px dashed #2e8b57}
.num{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;width:180px}
.actions{margin-top:10px;display:flex;gap:10px;align-items:center;font-family:system-ui,sans-serif;font-size:14px}
.actions button{font:inherit;padding:5px 12px;border-radius:6px;border:1px solid var(--acc);background:#fff;color:var(--acc);cursor:pointer}
.verdict{font-weight:600}
.verdict.ok{color:#2e7d32}.verdict.no{color:#c0392b}
.explain{margin-top:10px;padding:10px 14px;background:var(--def);border-radius:8px;font-size:15px;display:none}
.explain.show{display:block}
.kind{display:inline-block;padding:0 6px;border-radius:4px;background:#efede7;color:var(--ink)}
#timer{font-variant-numeric:tabular-nums}
.result{background:var(--card);border:2px solid var(--acc);border-radius:10px;padding:14px 18px;margin:14px 0;font-family:system-ui,sans-serif}
.result table{font-size:14px}
.hint{font-family:system-ui,sans-serif;font-size:13px;color:var(--muted)}
"""

body = r"""
<div class="box nb"><b class="tag">How to use this page</b>
<b>Practice</b>: filter by week or paper, answer, press <i>Check</i>. You see the official key and why. <b>Timed mock</b>: a fresh ~50-mark paper drawn across all weeks (like the real quiz), no feedback until you submit. <b>Revise</b>: every question with its answer shown, for a last read. Scoring follows the papers: MCQ and MSQ give full marks only for exactly the right set of options; numericals accept the range the answer key accepts. Your wrong answers are remembered in this browser, so <i>Only my mistakes</i> lets you re-drill them.</div>
<div class="tabs"><button id="t-practice" class="on">Practice</button><button id="t-mock">Timed mock</button><button id="t-revise">Revise (answers shown)</button></div>
<div class="bar" id="bar"></div>
<div id="result"></div>
<div id="list"></div>
<script>
const DATA = __DATA__;
const Q = DATA.q, TOPICS = DATA.topics, PAPERS = __PAPERS__;
const KIND = {mcq: "MCQ · one answer", msq: "MSQ · one or more", num: "Numerical"};
let mode = "practice", state = {}, timerId = null, deadline = 0, submitted = false;

// browser storage is optional: if it is blocked the page still works, it just forgets
function load(){ try { return JSON.parse(localStorage.getItem("dlp-q2-mock") || "{}"); } catch(e){ return {}; } }
function save(h){ try { localStorage.setItem("dlp-q2-mock", JSON.stringify(h)); } catch(e){} }
let hist = load();          // id -> "ok" | "no"

function shuffle(a){ a = a.slice(); for (let i = a.length - 1; i > 0; i--){ const j = Math.floor(Math.random()*(i+1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
function esc(s){ return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;"); }

function barHTML(){
  if (mode === "mock") {
    return `<label>Minutes <input id="mins" type="number" value="60" min="5" max="180" style="width:70px"></label>
      <label>Target marks <input id="tm" type="number" value="50" min="10" max="120" style="width:70px"></label>
      <label>Paper <select id="mp"><option value="">mixed draw</option>${PAPERS.map(p => `<option>${p}</option>`).join("")}</select></label>
      <button id="start">Start a new mock</button>
      <span class="hint">questions are drawn from every week in proportion to the past papers</span>
      <span class="score"><span id="timer"></span></span>`;
  }
  const topicOpts = Object.entries(TOPICS).map(([k,v]) => `<option value="${k}">${v}</option>`).join("");
  const paperOpts = PAPERS.map(p => `<option>${p}</option>`).join("") + PAPERS.map(p => `<option value="!${p}">all except ${p}</option>`).join("");
  return `<label>Week <select id="ft"><option value="">all</option>${topicOpts}</select></label>
    <label>Paper <select id="fp"><option value="">all</option>${paperOpts}</select></label>
    <label>Type <select id="fk"><option value="">all</option><option value="mcq">MCQ</option><option value="msq">MSQ</option><option value="num">Numerical</option></select></label>
    ${mode === "practice" ? `<label><input type="checkbox" id="fw"> Only my mistakes</label><button id="shuf" class="ghost">Shuffle</button><button id="reset" class="ghost">Clear history</button>` : ""}
    <span class="score" id="score"></span>`;
}

function filtered(){
  const t = val("ft"), p = val("fp"), k = val("fk"), w = document.getElementById("fw")?.checked;
  const paperOk = q => !p || (p[0] === "!" ? q.paper !== p.slice(1) : q.paper === p);
  return Q.filter(q => (!t || q.topic === t) && paperOk(q) && (!k || q.type === k) && (!w || hist[q.id] === "no"));
}
function val(id){ const e = document.getElementById(id); return e ? e.value : ""; }

function cardHTML(q, n, reveal){
  let inner;
  if (q.type === "num") {
    inner = `<input class="num" type="text" inputmode="decimal" placeholder="your answer" data-id="${q.id}">`;
  } else {
    const typ = q.type === "mcq" ? "radio" : "checkbox";
    inner = q.options.map((o, i) => `<label class="opt" data-i="${i}"><input type="${typ}" name="${q.id}" value="${i}"><span>${o}</span></label>`).join("");
  }
  const key = q.type === "num"
    ? (q.answer[0] === q.answer[1] ? `<b>${q.answer[0]}</b>` : `<b>${q.answer[0]} – ${q.answer[1]}</b>`)
    : q.answer.map(i => `<b>${String.fromCharCode(65+i)}</b>`).join(", ");
  return `<div class="card" id="c-${q.id}">
    <div class="meta"><span><b>${n}.</b></span><span>${q.paper} Q${q.qno}</span><span>${q.marks} mark${q.marks>1?"s":""}</span><span class="kind">${KIND[q.type]}</span><span>${TOPICS[q.topic]}</span></div>
    <div class="stem">${q.q}</div>${inner}
    ${mode === "practice" ? `<div class="actions"><button data-check="${q.id}">Check</button><span class="verdict" id="v-${q.id}"></span></div>` : `<div class="actions"><span class="verdict" id="v-${q.id}"></span></div>`}
    <div class="explain${reveal ? " show" : ""}" id="e-${q.id}">Official key: ${key}<br>${q.explain}</div></div>`;
}

function letterize(){
  // put A/B/C… in front of options so the key letters mean something
  document.querySelectorAll(".card").forEach(c => c.querySelectorAll(".opt span").forEach((s, i) => {
    if (!s.dataset.l) { s.innerHTML = `<b>${String.fromCharCode(65+i)}.</b> ` + s.innerHTML; s.dataset.l = 1; }
  }));
}

function grade(q){
  const card = document.getElementById("c-" + q.id);
  if (q.type === "num") {
    const raw = card.querySelector(".num").value.replace(/[,\s_]/g, "");
    if (raw === "") return null;
    const x = parseFloat(raw);
    return !isNaN(x) && x >= q.answer[0] - 1e-9 && x <= q.answer[1] + 1e-9;
  }
  const picked = [...card.querySelectorAll("input:checked")].map(e => +e.value).sort();
  if (!picked.length) return null;
  const want = q.answer.slice().sort();
  return picked.length === want.length && picked.every((v, i) => v === want[i]);
}

function paint(q, ok){
  const card = document.getElementById("c-" + q.id), v = document.getElementById("v-" + q.id);
  if (q.type !== "num") {
    card.querySelectorAll(".opt").forEach(o => {
      const i = +o.dataset.i, picked = o.querySelector("input").checked, right = q.answer.includes(i);
      o.classList.remove("right", "wrong", "missed");
      if (right && picked) o.classList.add("right");
      else if (!right && picked) o.classList.add("wrong");
      else if (right) o.classList.add("missed");
    });
  }
  v.className = "verdict " + (ok ? "ok" : "no");
  v.textContent = ok === null ? "not answered" : (ok ? `correct · +${q.marks}` : "wrong · 0");
  document.getElementById("e-" + q.id).classList.add("show");
}

function renderList(qs, reveal){
  const list = document.getElementById("list");
  list.innerHTML = qs.length ? qs.map((q, i) => cardHTML(q, i + 1, reveal)).join("") : `<p class="hint">No questions match these filters.</p>`;
  letterize();
  if (reveal) qs.forEach(q => { if (q.type !== "num") document.querySelectorAll(`#c-${q.id} .opt`).forEach(o => { if (q.answer.includes(+o.dataset.i)) o.classList.add("right"); }); });
  state = {shown: qs, done: {}};
  updateScore();
}

function updateScore(){
  const s = document.getElementById("score"); if (!s) return;
  const done = Object.entries(state.done || {});
  const got = done.filter(([id, ok]) => ok).reduce((a, [id]) => a + Q.find(q => q.id === id).marks, 0);
  const tried = done.reduce((a, [id]) => a + Q.find(q => q.id === id).marks, 0);
  const avail = (state.shown || []).reduce((a, q) => a + q.marks, 0);
  s.textContent = mode === "practice" ? `${(state.shown||[]).length} questions · score ${got} / ${tried} attempted (of ${avail})` : `${(state.shown||[]).length} questions · ${avail} marks`;
}

// ---- timed mock: pick questions so each week appears roughly as often as in the papers
function drawMock(target){
  const byTopic = {}; Q.forEach(q => (byTopic[q.topic] = byTopic[q.topic] || []).push(q));
  Object.keys(byTopic).forEach(t => byTopic[t] = shuffle(byTopic[t]));
  const all = Q.reduce((a, q) => a + q.marks, 0);
  let pick = [], marks = 0;
  // first pass: proportional share per topic
  for (const t of Object.keys(byTopic)) {
    const share = target * byTopic[t].reduce((a, q) => a + q.marks, 0) / all;
    let m = 0;
    while (byTopic[t].length && m + byTopic[t][0].marks <= share + 1) { const q = byTopic[t].shift(); pick.push(q); m += q.marks; }
    marks += m;
  }
  // second pass: top up, always from the week that is furthest below its share
  const share = t => target * Q.filter(q => q.topic === t).reduce((a, q) => a + q.marks, 0) / all;
  const have = t => pick.filter(q => q.topic === t).reduce((a, q) => a + q.marks, 0);
  while (marks < target) {
    const open = Object.keys(byTopic).filter(t => byTopic[t].length && marks + byTopic[t][0].marks <= target + 2);
    if (!open.length) break;
    open.sort((a, b) => (have(a) - share(a)) - (have(b) - share(b)));
    const q = byTopic[open[0]].shift(); pick.push(q); marks += q.marks;
  }
  const order = Object.keys(TOPICS);
  return pick.sort((a, b) => order.indexOf(a.topic) - order.indexOf(b.topic));
}

function startMock(){
  const mins = +val("mins") || 60, target = +val("tm") || 50;
  submitted = false;
  const one = val("mp");
  const qs = one ? Q.filter(q => q.paper === one) : drawMock(target);
  renderList(qs, false);
  const list = document.getElementById("list");
  list.insertAdjacentHTML("beforeend", `<div class="actions"><button id="submit" style="background:var(--acc);color:#fff">Submit mock</button></div>`);
  document.getElementById("submit").onclick = submitMock;
  document.getElementById("result").innerHTML = "";
  deadline = Date.now() + mins * 60000;
  clearInterval(timerId);
  timerId = setInterval(tick, 500); tick();
}
function tick(){
  const t = document.getElementById("timer"); if (!t) return;
  const left = Math.max(0, deadline - Date.now());
  const m = Math.floor(left / 60000), s = Math.floor(left / 1000) % 60;
  t.textContent = `time left ${m}:${String(s).padStart(2, "0")}`;
  if (left <= 0 && !submitted) submitMock();
}
function submitMock(){
  if (submitted) return; submitted = true; clearInterval(timerId);
  const per = {}; let got = 0, avail = 0;
  state.shown.forEach(q => {
    const ok = grade(q); paint(q, ok);
    if (ok !== null) hist[q.id] = ok ? "ok" : "no";
    avail += q.marks; if (ok) got += q.marks;
    const t = TOPICS[q.topic]; per[t] = per[t] || [0, 0]; per[t][1] += q.marks; if (ok) per[t][0] += q.marks;
  });
  save(hist);
  const rows = Object.entries(per).map(([t, [g, a]]) => `<tr><td>${t}</td><td>${g} / ${a}</td></tr>`).join("");
  document.getElementById("result").innerHTML = `<div class="result"><b>Score: ${got} / ${avail} (${Math.round(100*got/avail)} %)</b>
    <table><tr><th>Week</th><th>Marks</th></tr>${rows}</table>
    <span class="hint">Every card below now shows the key and the reasoning. Wrong ones are saved for <i>Practice → Only my mistakes</i>.</span></div>`;
  document.getElementById("timer").textContent = "submitted";
  window.scrollTo({top: 0, behavior: "smooth"});
}

function setMode(m){
  mode = m; clearInterval(timerId);
  ["practice", "mock", "revise"].forEach(x => document.getElementById("t-" + x).classList.toggle("on", x === m));
  document.getElementById("bar").innerHTML = barHTML();
  document.getElementById("result").innerHTML = "";
  if (m === "mock") {
    document.getElementById("start").onclick = startMock;
    document.getElementById("list").innerHTML = `<p class="hint">Set the time and marks, then press <i>Start a new mock</i>. Each press draws a different paper.</p>`;
    return;
  }
  const refresh = (shuf) => renderList(shuf ? shuffle(filtered()) : filtered(), m === "revise");
  ["ft", "fp", "fk", "fw"].forEach(id => { const e = document.getElementById(id); if (e) e.onchange = () => refresh(false); });
  const sh = document.getElementById("shuf"); if (sh) sh.onclick = () => refresh(true);
  const rs = document.getElementById("reset"); if (rs) rs.onclick = () => { hist = {}; save(hist); refresh(false); };
  refresh(false);
}

document.getElementById("list").addEventListener("click", e => {
  const id = e.target.dataset && e.target.dataset.check; if (!id) return;
  const q = Q.find(x => x.id === id), ok = grade(q);
  paint(q, ok);
  if (ok !== null) { state.done[id] = ok; hist[id] = ok ? "ok" : "no"; save(hist); }
  updateScore();
});
document.getElementById("t-practice").onclick = () => setMode("practice");
document.getElementById("t-mock").onclick = () => setMode("mock");
document.getElementById("t-revise").onclick = () => setMode("revise");
setMode("practice");
</script>
"""

title = "Quiz 2 · Past-paper practice and mock"
subtitle = f"DLP (DA5013) · weeks 5–8 speech · {len(Q)} questions from {len(papers)} papers ({', '.join(papers)}) · {total_marks} marks · official answer keys"
html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{CSS}{EXTRA_CSS}</style></head>
<body><header><div class="wrap"><h1>{title}</h1><p>{subtitle} · <a href="index.html" style="color:#c8ccd2">← Q2 index</a></p></div></header>
<main>{body.replace("__DATA__", data).replace("__PAPERS__", json.dumps(papers))}</main>
<footer>Keys read from the IITM answer-key PDFs (green ticks). Where a key looks debatable, the explanation says so and tells you which option the paper expects.</footer></body></html>"""
open("../mock.html", "w").write(html)
print("wrote ../mock.html", len(html) // 1024, "KB,", len(Q), "questions")
