"""CLI + zero-dependency Bilingual (AR RTL / EN LTR) local web server."""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .engine import ArabicRAGEngine, SAMPLE_DOCS

WEB_HTML = r"""<!doctype html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FETO-ArabicRAG — محرك بحث واسترجاع ذكي (AR / EN)</title>
<style>
:root{--bg:#f7f7f8;--card:#fff;--fg:#111113;--mut:#52525b;--bd:#e4e4e7;--acc:#111113;--acc-fg:#fff;}
@media (prefers-color-scheme:dark){:root{--bg:#0d0d0f;--card:#141417;--fg:#fafafa;--mut:#a1a1aa;--bd:#27272a;--acc:#fafafa;--acc-fg:#111113;}}
body{font-family:-apple-system,Segoe UI,Cairo,Tahoma,sans-serif;background:var(--bg);color:var(--fg);margin:0;padding:24px;}
.wrap{max-width:1040px;margin:0 auto;}
header{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:20px;flex-wrap:wrap;}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:18px;}
.logo{width:30px;height:30px;border-radius:8px;background:var(--acc);display:grid;grid-template-columns:1fr 1fr;gap:3px;padding:6px;box-sizing:border-box;}
.logo i{background:var(--acc-fg);border-radius:2px;display:block;}
.pill{font-size:12px;color:var(--mut);border:1px solid var(--bd);background:var(--card);padding:4px 10px;border-radius:99px;}
.grid{display:grid;grid-template-columns:1fr 1.15fr;gap:16px;}
@media(max-width:860px){.grid{grid-template-columns:1fr;}}
.card{background:var(--card);border:1px solid var(--bd);border-radius:14px;padding:18px;}
h2{font-size:13px;letter-spacing:.03em;color:var(--mut);margin:0 0 10px;text-transform:uppercase;}
textarea,input,select{width:100%;box-sizing:border-box;border:1px solid var(--bd);background:var(--bg);color:var(--fg);border-radius:10px;padding:10px 12px;font-family:inherit;font-size:13.5px;}
textarea{min-height:190px;resize:vertical;line-height:1.65;}
.row{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px;}
button{cursor:pointer;border:1px solid var(--bd);background:var(--card);color:var(--fg);border-radius:10px;padding:8px 14px;font-weight:600;font-size:13px;}
button.primary{background:var(--acc);color:var(--acc-fg);border-color:var(--acc);}
.ans{background:var(--bg);border:1px solid var(--bd);border-radius:12px;padding:14px;line-height:1.75;font-size:14px;margin-top:12px;min-height:68px;}
.cite{border:1px solid var(--bd);border-radius:10px;padding:10px 12px;margin-top:8px;font-size:12.5px;line-height:1.6;}
.meta{font-size:12px;color:var(--mut);margin-top:6px;}
.badge{display:inline-block;padding:2px 8px;border-radius:99px;font-size:11px;font-weight:600;border:1px solid var(--bd);margin-inline-end:6px;}
</style>
</head>
<body><div class="wrap">
<header>
  <div class="brand"><div class="logo"><i></i><i></i><i></i><i></i></div><span id="titleTxt">FETO-ArabicRAG — محرك RAG هجين (عربي / إنجليزي)</span></div>
  <div style="display:flex;gap:8px;align-items:center;">
    <span class="pill" id="modePill">Python · BM25 + TF-IDF RRF</span>
    <button id="langBtn" type="button">EN</button>
  </div>
</header>
<div class="grid">
  <div class="card">
    <h2 id="docHdr">المستندات (عربي أو إنجليزي)</h2>
    <input id="docId" value="policy_ar" placeholder="Document ID">
    <div style="height:8px"></div>
    <textarea id="docText"></textarea>
    <div class="row">
      <button id="addBtn" class="primary" type="button">فهرسة المستند</button>
      <button id="sampleArBtn" type="button">عينة عربي</button>
      <button id="sampleEnBtn" type="button">English Sample</button>
    </div>
    <div class="meta" id="indexStatus"></div>
  </div>
  <div class="card">
    <h2 id="askHdr">اسأل مستنداتك</h2>
    <input id="queryInput" value="كم يوم اجازة سنوية وهل ينفع الشغل عن بعد؟">
    <div class="row">
      <button id="askBtn" class="primary" type="button">بحث واسترجاع موثّق</button>
      <span class="pill" id="groundPill">—</span>
    </div>
    <div class="ans" id="answerBox">اضغط «بحث واسترجاع موثّق» لعرض الإجابة مع المصادر.</div>
    <h2 style="margin-top:16px" id="citeHdr">المصادر والنتائج الهجينة</h2>
    <div id="citesBox"></div>
  </div>
</div></div>
<script>
const I18N = {
  ar: {
    dir:'rtl', langBtn:'EN', title:'FETO-ArabicRAG — محرك RAG هجين (عربي / إنجليزي)',
    docHdr:'المستندات (عربي أو إنجليزي)', addBtn:'فهرسة المستند', askHdr:'اسأل مستنداتك',
    askBtn:'بحث واسترجاع موثّق', citeHdr:'المصادر والنتائج الهجينة',
    wait:'اضغط «بحث واسترجاع موثّق» لعرض الإجابة مع المصادر.',
    sampleQ:'كم يوم اجازة سنوية وهل ينفع الشغل عن بعد؟'
  },
  en: {
    dir:'ltr', langBtn:'عربي', title:'FETO-ArabicRAG — Hybrid Bilingual RAG Engine',
    docHdr:'Documents (Arabic or English)', addBtn:'Index Document', askHdr:'Ask Your Documents',
    askBtn:'Retrieve Grounded Answer', citeHdr:'Citations & Hybrid Scores',
    wait:'Click "Retrieve Grounded Answer" to run BM25 + TF-IDF RRF search.',
    sampleQ:'How does pmfetoai enforce tenant isolation?'
  }
};
let curLang = 'ar';
const $ = id => document.getElementById(id);

function applyLang(l) {
  curLang = l; const t = I18N[l];
  document.documentElement.lang = l; document.documentElement.dir = t.dir;
  $('langBtn').textContent = t.langBtn; $('titleTxt').textContent = t.title;
  $('docHdr').textContent = t.docHdr; $('addBtn').textContent = t.addBtn;
  $('askHdr').textContent = t.askHdr; $('askBtn').textContent = t.askBtn;
  $('citeHdr').textContent = t.citeHdr; $('queryInput').value = t.sampleQ;
}
$('langBtn').onclick = () => applyLang(curLang === 'ar' ? 'en' : 'ar');
$('sampleArBtn').onclick = () => {
  $('docId').value = 'policy_ar';
  $('docText').value = 'سياسة العمل والموارد البشرية في شركة أفق للتقنية: يحق لكل موظف بدوام كامل الحصول على 21 يوم إجازة سنوية مدفوعة الأجر. يمكن العمل عن بُعد يومين أسبوعياً بموافقة مدير المشروع المباشر. يتم صرف الرواتب في اليوم الثامن والعشرين من كل شهر ميلادي.';
  $('queryInput').value = 'كم يوم اجازة سنوية وهل ينفع الشغل عن بعد؟';
};
$('sampleEnBtn').onclick = () => {
  $('docId').value = 'pmfeto_en';
  $('docText').value = 'pmfetoai is a multi-tenant desktop PM Command Center built with Tauri v2, Next.js, FastAPI, and Supabase PostgreSQL. Tenant isolation is enforced using Row Level Security (RLS) and Security Definer RPC functions.';
  $('queryInput').value = 'How does pmfetoai enforce tenant isolation?';
};
$('addBtn').onclick = async () => {
  const res = await fetch('/api/index', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ doc_id: $('docId').value, text: $('docText').value }) });
  const data = await res.json();
  $('indexStatus').textContent = `Indexed +${data.added_chunks} chunks (Total: ${data.total_chunks})`;
};
$('askBtn').onclick = async () => {
  const res = await fetch('/api/ask', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ query: $('queryInput').value, lang: curLang }) });
  const data = await res.json();
  $('answerBox').textContent = data.answer;
  $('groundPill').textContent = `${data.grounded ? 'GROUNDED' : 'CHECK'} · ${Math.round(data.grounding_score*100)}%`;
  $('citesBox').innerHTML = (data.citations || []).map(c =>
    `<div class="cite"><div><span class="badge">${c.chunk_id}</span><span class="badge">RRF ${c.rrf_score}</span><span class="badge">BM25 ${c.bm25_score}</span><span class="badge">Cos ${c.cosine_score}</span></div><div style="margin-top:6px">${c.preview}</div></div>`
  ).join('');
};
$('sampleArBtn').click();
</script></body></html>"""


def make_server(engine: ArabicRAGEngine, host: str, port: int) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                self._send(200, WEB_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/health":
                self._send(200, json.dumps({"ok": True, "chunks": len(engine.chunks)}).encode(), "application/json")
            else:
                self._send(404, b'{"error":"not found"}', "application/json")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if self.path == "/api/index":
                added = engine.add_document(str(payload.get("doc_id", "doc")), str(payload.get("text", "")))
                self._send(200, json.dumps({"added_chunks": added, "total_chunks": len(engine.chunks)}).encode(), "application/json")
            elif self.path == "/api/ask":
                ans = engine.ask(str(payload.get("query", "")), lang=str(payload.get("lang", "auto")))
                self._send(200, json.dumps(ans.to_dict(), ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
            else:
                self._send(404, b'{"error":"not found"}', "application/json")

    return HTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="feto-rag", description="Bilingual (Arabic/English) Hybrid RAG Engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run bilingual AR + EN retrieval demo offline")
    p_demo.add_argument("--json", action="store_true")

    p_ask = sub.add_parser("ask", help="Index a folder and ask a question")
    p_ask.add_argument("--docs", required=True, help="Folder of .txt/.md documents")
    p_ask.add_argument("--query", required=True, help="Arabic or English question")
    p_ask.add_argument("--provider", choices=["local", "gemini"], default="local")
    p_ask.add_argument("--top-k", type=int, default=3)

    p_srv = sub.add_parser("serve", help="Start local bilingual RTL/LTR web UI")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8091)

    args = parser.parse_args(argv)
    engine = ArabicRAGEngine()

    if args.cmd == "demo":
        for k, v in SAMPLE_DOCS.items():
            engine.add_document(k, v)
        answers = [
            engine.ask("كم يوم اجازة سنوية وهل يمكن العمل عن بعد؟"),
            engine.ask("How does pmfetoai enforce tenant isolation?"),
        ]
        if args.json:
            print(json.dumps([a.to_dict() for a in answers], ensure_ascii=False, indent=2))
        else:
            for a in answers:
                print(f"\n[{a.language.upper()}] Q: {a.query}")
                print(f"A: {a.answer}")
                print(f"Grounding: {round(a.grounding_score*100,1)}% | Grounded: {a.grounded} | Sources: {[c['chunk_id'] for c in a.citations]}")
        return 0

    if args.cmd == "ask":
        counts = engine.add_folder(Path(args.docs))
        ans = engine.ask(args.query, top_k=args.top_k, provider=args.provider)
        print(json.dumps({"indexed": counts, **ans.to_dict()}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "serve":
        for k, v in SAMPLE_DOCS.items():
            engine.add_document(k, v)
        srv = make_server(engine, args.host, args.port)
        print(f"FETO-ArabicRAG UI running at http://{args.host}:{args.port} (AR RTL / EN LTR)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
