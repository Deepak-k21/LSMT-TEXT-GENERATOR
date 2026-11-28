"""FastAPI web demo: a JSON API plus a single-page UI at `/`.

Run with `lstm-textgen serve --checkpoint checkpoints/best.pt`
or `LSTM_TEXTGEN_CHECKPOINT=... uvicorn lstm_textgen.app:app`.
"""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from lstm_textgen import __version__
from lstm_textgen.generate import TextGenerator

app = FastAPI(title="LSTM Text Generator", version=__version__)


class GenerateRequest(BaseModel):
    prompt: str = Field("", max_length=2000)
    length: int = Field(200, ge=1, le=2000)
    temperature: float = Field(0.8, ge=0.0, le=3.0)
    top_k: int = Field(0, ge=0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    seed: int | None = None


class GenerateResponse(BaseModel):
    text: str
    prompt: str


@lru_cache(maxsize=1)
def get_generator() -> TextGenerator:
    path = os.environ.get("LSTM_TEXTGEN_CHECKPOINT", "checkpoints/best.pt")
    try:
        return TextGenerator.from_checkpoint(path, device=os.environ.get("LSTM_TEXTGEN_DEVICE", "auto"))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"{exc}. Train a model first.") from exc


@app.get("/health")
def health() -> dict:
    gen = get_generator()
    return {"status": "ok", "vocab_size": gen.tokenizer.vocab_size, "tokenizer": gen.tokenizer.kind}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    gen = get_generator()
    text = gen.generate(req.prompt, req.length, req.temperature, req.top_k, req.top_p, req.seed)
    return GenerateResponse(text=text, prompt=req.prompt)


INDEX_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LSTM Text Generator</title>
<style>
 :root{--bg:#f7f7f8;--card:#fff;--fg:#1a1a1a;--muted:#666;--accent:#2563eb;--border:#ddd}
 @media (prefers-color-scheme:dark){:root{--bg:#111;--card:#1b1b1d;--fg:#eee;--muted:#999;--accent:#60a5fa;--border:#333}}
 *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}
 main{max-width:760px;margin:0 auto;padding:32px 16px}
 .card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:20px}
 textarea{width:100%;min-height:90px;padding:10px;border-radius:8px;border:1px solid var(--border);background:var(--bg);color:var(--fg);font:inherit}
 .row{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:14px 0}
 label{font-size:13px;color:var(--muted);display:block} input{width:100%}
 button{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:10px 18px;font:inherit;cursor:pointer}
 button:disabled{opacity:.6} pre{white-space:pre-wrap;word-wrap:break-word;font:15px/1.6 ui-monospace,monospace;margin:0}
 #out{margin-top:16px} .err{color:#dc2626}
</style></head><body><main>
<h1>LSTM Text Generator</h1>
<div class="card">
 <label for="prompt">Prompt</label>
 <textarea id="prompt" placeholder="Start typing a seed text…"></textarea>
 <div class="row">
  <div><label>Length <span id="lenv">300</span></label><input id="length" type="range" min="20" max="1000" value="300"></div>
  <div><label>Temperature <span id="tempv">0.8</span></label><input id="temperature" type="range" min="0" max="2" step="0.05" value="0.8"></div>
  <div><label>Top-k (0 = off)</label><input id="top_k" type="number" min="0" value="0"></div>
  <div><label>Top-p</label><input id="top_p" type="number" min="0.05" max="1" step="0.05" value="1"></div>
 </div>
 <button id="go">Generate</button>
 <div id="out"></div>
</div></main>
<script>
const $=id=>document.getElementById(id);
$('length').oninput=e=>$('lenv').textContent=e.target.value;
$('temperature').oninput=e=>$('tempv').textContent=e.target.value;
$('go').onclick=async()=>{
 $('go').disabled=true;$('out').innerHTML='<p>Generating…</p>';
 try{
  const r=await fetch('/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
   prompt:$('prompt').value,length:+$('length').value,temperature:+$('temperature').value,
   top_k:+$('top_k').value,top_p:+$('top_p').value})});
  const d=await r.json(); if(!r.ok) throw new Error(d.detail?JSON.stringify(d.detail):r.statusText);
  const pre=document.createElement('pre');pre.textContent=d.text;$('out').replaceChildren(pre);
 }catch(e){$('out').innerHTML='';const p=document.createElement('p');p.className='err';p.textContent=e.message;$('out').append(p);}
 finally{$('go').disabled=false;}
};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_HTML
