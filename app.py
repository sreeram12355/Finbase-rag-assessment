from flask import Flask, request, jsonify
from rag import Index
app, index = Flask(__name__), Index()

PAGE = """<!doctype html><meta name=viewport content="width=device-width"><title>FinBase Support</title>
<style>
:root{color-scheme:light dark;font:16px system-ui}body{max-width:720px;margin:auto;padding:16px 16px 90px}
h4{margin:24px 0 8px;text-align:right}.a,details{white-space:pre-wrap;border:1px solid #8886;border-radius:10px;padding:10px;margin:6px 0}
details{font-size:14px}small{opacity:.7}
form{position:fixed;bottom:0;left:0;right:0;display:flex;gap:8px;max-width:720px;margin:auto;padding:12px;background:Canvas}
input{flex:1;padding:10px;font:inherit}button{padding:8px 14px;font:inherit}
</style>
<h2>FinBase Support Assistant</h2><p><small>Answers come only from FinBase policy documents.</small></p>
<p id=ex><button>What is the FD rate for senior citizens?</button> <button>When is a failed UPI payment refunded?</button> <button>What is the loan foreclosure charge?</button></p>
<main id=log></main>
<form id=f><input id=q placeholder="Ask a financial question" maxlength=500 required><button id=go>Ask</button></form>
<script>
const h=[];
ex.onclick=e=>{if(e.target.tagName==='BUTTON'){q.value=e.target.textContent;f.requestSubmit()}};
function add(tag,text,to=log){const e=document.createElement(tag);e.textContent=text;to.append(e);return e}
f.onsubmit=async ev=>{ev.preventDefault();const question=q.value;q.value='';add('h4',question);go.disabled=true;const w=add('p','Searching…');
try{const r=await(await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,history:h})})).json();
add('div',r.answer).className='a';add('small',`Match score ${r.confidence}`);r.sources.forEach((s,i)=>{const d=add('details','');add('summary',`[${i+1}] ${s.doc}, ${s.section}`,d);add('div',s.text,d)});h.push(question)}
catch(e){add('div','Request failed. Please try again.')}
finally{w.remove();go.disabled=false;scrollTo(0,document.body.scrollHeight)}}
</script>"""

@app.get("/")
def home(): return PAGE

@app.post("/api/ask")
def ask():
    data = request.get_json(silent=True) or {}
    q = str(data.get("question", "")).strip()[:500]
    if not q: return jsonify(error="question is required"), 400
    return jsonify(index.answer(q, [str(x)[:500] for x in data.get("history", [])][-3:]))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
