CSS = """
:root{--bg:#fbfaf7;--ink:#1f2328;--muted:#5b6470;--line:#e3e0d8;--acc:#1f5f8b;--acc2:#b4532a;--card:#ffffff;--warn:#fff6e5;--ok:#eef7ee;--def:#f1f4f9;--code:#f4f2ed}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Georgia,"Times New Roman",serif}
header{background:var(--ink);color:#fff;padding:28px 20px}
header .wrap{max-width:900px;margin:0 auto}
header h1{margin:0 0 6px;font-size:28px;font-weight:600}
header p{margin:0;color:#c8ccd2;font-family:system-ui,sans-serif;font-size:14px}
main{max-width:900px;margin:0 auto;padding:24px 20px 80px}
nav.toc{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin:0 0 28px;font-family:system-ui,sans-serif;font-size:14px}
nav.toc ol{margin:6px 0 0;padding-left:20px;columns:2}
nav.toc a{color:var(--acc);text-decoration:none}
h2{font-size:22px;margin:40px 0 10px;padding-top:12px;border-top:2px solid var(--line);font-weight:600}
h3{font-size:17px;margin:22px 0 6px;font-weight:600;color:var(--acc)}
p{margin:8px 0}
.lead{font-size:17px;color:var(--muted)}
dl.terms{display:grid;grid-template-columns:max-content 1fr;gap:6px 16px;background:var(--def);border-radius:10px;padding:14px 18px;font-size:15px}
dl.terms dt{font-weight:700;font-family:system-ui,sans-serif;font-size:14px}
dl.terms dd{margin:0}
.box{border-left:4px solid var(--acc);background:var(--card);padding:10px 14px;margin:14px 0;border-radius:0 8px 8px 0}
.box.analogy{border-color:#7a4ea3;background:#f7f3fb}
.box.trick{border-color:#2e8b57;background:var(--ok)}
.box.trap{border-color:var(--acc2);background:var(--warn)}
.box.nb{border-color:#999;background:#f3f3f3;font-family:system-ui,sans-serif;font-size:14px}
.box b.tag{font-family:system-ui,sans-serif;font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);display:block;margin-bottom:4px}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:14.5px;font-family:system-ui,sans-serif}
th,td{border:1px solid var(--line);padding:7px 9px;text-align:left;vertical-align:top}
th{background:#efede7}
code,pre{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13.5px}
code{background:var(--code);padding:1px 5px;border-radius:4px}
pre{background:var(--code);padding:12px 14px;border-radius:8px;overflow:auto;line-height:1.45}
pre code{background:none;padding:0}
.q{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin:12px 0}
.q .src{font-family:system-ui,sans-serif;font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
details{margin-top:6px}
summary{cursor:pointer;color:var(--acc);font-family:system-ui,sans-serif;font-size:14px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}
.pair>div{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;font-size:15px}
.pair h4{margin:0 0 6px;font-size:15px;font-family:system-ui,sans-serif}
.diagram{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:14px 0;text-align:center}
.diagram svg{max-width:100%;height:auto}
.flow{font-family:system-ui,sans-serif;font-size:14px;display:flex;flex-wrap:wrap;gap:6px;align-items:center;justify-content:center}
.flow span{background:var(--def);border:1px solid var(--line);border-radius:8px;padding:6px 10px}
.flow i{color:var(--muted);font-style:normal}
footer{max-width:900px;margin:0 auto;padding:0 20px 40px;color:var(--muted);font-family:system-ui,sans-serif;font-size:13px}
@media print{header{background:none;color:#000;padding:0}header p,header a{color:#333!important}nav.toc,.box.nb{display:none}main{padding:0}h2{break-after:avoid}table,.box,.q{break-inside:avoid}}
@media(max-width:640px){nav.toc ol{columns:1}.pair{grid-template-columns:1fr}dl.terms{grid-template-columns:1fr}}
"""

def render(title, subtitle, body, toc, home="../index.html", footer="DLP · Quiz 2 study material · pairs with the module notebook · updated 3 Dec 2026"):
    toc_html = "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t in toc)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{CSS}</style></head>
<body><header><div class="wrap"><h1>{title}</h1><p>{subtitle} · <a href="{home}" style="color:#c8ccd2">← Q2 index</a></p></div></header>
<main><nav class="toc"><b>Contents</b><ol>{toc_html}</ol></nav>
{body}
</main><footer>{footer}</footer></body></html>"""
