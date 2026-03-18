# frontend/app.py
"""
Crop AI Decision Support Dashboard
Run: streamlit run frontend/app.py
"""
import sys, os, requests
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.config import BACKEND_URL

st.set_page_config(
    page_title="Crop AI Decision Support",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Floating AI Advisor (injected into parent DOM via 1px iframe) ──────────────
components.html('<!DOCTYPE html>\n<html>\n<head><meta charset="utf-8">\n<style>html,body{margin:0;padding:0;overflow:hidden;background:transparent;width:100%;height:1px;}</style>\n</head>\n<body>\n<script>\n(function() {\n  var doc = window.parent ? window.parent.document : document;\n  var win = window.parent ? window.parent : window;\n\n  if (doc.getElementById(\'crop-ai-fab\')) return; // prevent duplicate\n\n  // ── CSS ──────────────────────────────────────────────────────────────────\n  var s = doc.createElement(\'style\');\n  s.id  = \'crop-ai-style\';\n  s.textContent = [\n    \'#crop-ai-fab{position:fixed;bottom:24px;right:24px;width:60px;height:60px;border-radius:50%;\',\n    \'background:linear-gradient(135deg,#2ecc71,#1a8a4a);color:white;font-size:26px;border:none;\',\n    \'cursor:pointer;box-shadow:0 4px 20px rgba(46,204,113,0.65);z-index:999999;\',\n    \'display:flex;align-items:center;justify-content:center;\',\n    \'transition:transform 0.18s,box-shadow 0.18s;outline:none;}\',\n    \'#crop-ai-fab:hover{transform:scale(1.1);box-shadow:0 6px 28px rgba(46,204,113,0.85);}\',\n    \'#crop-ai-badge{position:absolute;top:-3px;right:-3px;background:#e74c3c;color:white;\',\n    \'font-size:9px;font-weight:700;width:16px;height:16px;border-radius:50%;\',\n    \'display:none;align-items:center;justify-content:center;}\',\n    \'#crop-ai-panel{position:fixed;bottom:94px;right:20px;width:400px;height:580px;\',\n    \'background:#111827;border:1.5px solid #2ecc71;border-radius:16px;\',\n    \'box-shadow:0 12px 50px rgba(0,0,0,0.85);z-index:999998;\',\n    \'display:none;flex-direction:column;overflow:hidden;\',\n    \'font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}\',\n    \'#crop-ai-panel.cai-open{display:flex;}\',\n    \'#cai-hdr{background:linear-gradient(135deg,#1a8a4a,#2ecc71);padding:12px 14px;\',\n    \'display:flex;align-items:center;justify-content:space-between;flex-shrink:0;}\',\n    \'.cai-hl{display:flex;align-items:center;gap:9px;}\',\n    \'.cai-av{width:33px;height:33px;background:rgba(255,255,255,0.2);border-radius:50%;\',\n    \'display:flex;align-items:center;justify-content:center;font-size:16px;}\',\n    \'.cai-tt{color:white;font-weight:700;font-size:13.5px;}\',\n    \'.cai-st{color:rgba(255,255,255,0.75);font-size:10px;}\',\n    \'.cai-hr{display:flex;gap:6px;align-items:center;}\',\n    \'.cai-hb{background:rgba(255,255,255,0.15);border:none;color:white;width:26px;height:26px;\',\n    \'border-radius:50%;cursor:pointer;font-size:12px;display:flex;align-items:center;justify-content:center;}\',\n    \'.cai-hb:hover{background:rgba(255,255,255,0.28);}\',\n    \'#cai-dot{width:7px;height:7px;border-radius:50%;background:#6b7280;transition:background 0.3s;}\',\n    \'#cai-dot.on{background:#2ecc71;box-shadow:0 0 5px #2ecc71;}\',\n    \'#cai-settings{padding:6px 11px;background:#0d1117;border-bottom:1px solid #2ecc7122;display:flex;gap:7px;flex-shrink:0;}\',\n    \'.cai-sel{background:#1c2433;border:1px solid #2ecc7133;border-radius:7px;color:#9ca3af;\',\n    \'font-size:11px;padding:3px 7px;flex:1;outline:none;cursor:pointer;}\',\n    \'.cai-sel:focus{border-color:#2ecc71;color:#d1fae5;}\',\n    \'#cai-msgs{flex:1;overflow-y:auto;padding:11px;display:flex;flex-direction:column;gap:9px;background:#0d1117;}\',\n    \'#cai-msgs::-webkit-scrollbar{width:3px;}\',\n    \'#cai-msgs::-webkit-scrollbar-thumb{background:#2ecc7140;border-radius:3px;}\',\n    \'.cai-msg{max-width:86%;padding:9px 13px;border-radius:13px;font-size:12.5px;line-height:1.55;word-wrap:break-word;}\',\n    \'.cai-user{background:linear-gradient(135deg,#2ecc71,#1a8a4a);color:white;align-self:flex-end;\',\n    \'border-bottom-right-radius:3px;font-weight:500;}\',\n    \'.cai-bot{background:#1c2433;color:#d1fae5;align-self:flex-start;\',\n    \'border-bottom-left-radius:3px;border:1px solid #2ecc7118;}\',\n    \'.cai-thinking{color:#4ade80;font-style:italic;animation:cai-pulse 1.2s infinite;}\',\n    \'@keyframes cai-pulse{0%,100%{opacity:1}50%{opacity:0.3}}\',\n    \'.cai-meta{font-size:9px;color:#374151;margin-top:2px;}\',\n    \'.cai-sources{display:flex;flex-wrap:wrap;gap:3px;margin-top:6px;}\',\n    \'.cai-chip{background:#0d2818;border:1px solid #2ecc7130;border-radius:9px;padding:2px 7px;font-size:9.5px;color:#4ade80;}\',\n    \'#cai-sugg{padding:0 11px 6px;display:flex;flex-wrap:wrap;gap:4px;}\',\n    \'.cai-sugg{background:#0d2818;border:1px solid #2ecc7128;border-radius:11px;padding:3px 9px;\',\n    \'font-size:10.5px;color:#4ade80;cursor:pointer;white-space:nowrap;}\',\n    \'.cai-sugg:hover{background:#14532d;color:#d1fae5;}\',\n    \'#cai-inp-area{background:#111827;border-top:1px solid #2ecc7120;padding:9px 11px;flex-shrink:0;}\',\n    \'#cai-row{display:flex;gap:5px;align-items:flex-end;}\',\n    \'#cai-inp{flex:1;background:#1c2433;border:1px solid #2ecc7138;border-radius:14px;padding:8px 12px;\',\n    \'color:#d1fae5;font-size:12.5px;outline:none;resize:none;min-height:36px;max-height:80px;\',\n    \'line-height:1.4;font-family:inherit;overflow-y:auto;}\',\n    \'#cai-inp::placeholder{color:#374151;}\',\n    \'#cai-inp:focus{border-color:#2ecc71;}\',\n    \'.cai-ab{width:36px;height:36px;border-radius:50%;border:none;cursor:pointer;\',\n    \'display:flex;align-items:center;justify-content:center;font-size:15px;flex-shrink:0;outline:none;}\',\n    \'#cai-send{background:linear-gradient(135deg,#2ecc71,#1a8a4a);color:white;}\',\n    \'#cai-mic{background:#1c2433;color:#4ade80;border:1px solid #2ecc7130;}\',\n    \'#cai-mic.rec{background:#7f1d1d;color:#fca5a5;border-color:#ef4444;animation:cai-rp 0.9s infinite;}\',\n    \'@keyframes cai-rp{0%,100%{box-shadow:0 0 0 0 rgba(239,68,68,0.4)}50%{box-shadow:0 0 0 7px rgba(239,68,68,0)}}\',\n    \'#cai-hint{font-size:9.5px;color:#4b5563;text-align:center;margin-top:4px;min-height:13px;}\'\n  ].join(\'\');\n  doc.head.appendChild(s);\n\n  // ── HTML ─────────────────────────────────────────────────────────────────\n  var el = doc.createElement(\'div\');\n  el.id  = \'crop-ai-root\';\n  el.innerHTML = \'<button id="crop-ai-fab" title="AI Farm Advisor">🤖<span id="crop-ai-badge">!</span></button>\'\n    + \'<div id="crop-ai-panel">\'\n    +   \'<div id="cai-hdr">\'\n    +     \'<div class="cai-hl"><div class="cai-av">🌾</div>\'\n    +       \'<div><div class="cai-tt">AI Farm Advisor</div><div class="cai-st">RAG · Weather · Market · Voice</div></div>\'\n    +     \'</div>\'\n    +     \'<div class="cai-hr">\'\n    +       \'<span id="cai-dot" title="Backend status"></span>\'\n    +       \'<button class="cai-hb" id="cai-clr">🗑</button>\'\n    +       \'<button class="cai-hb" id="cai-cls">✕</button>\'\n    +     \'</div>\'\n    +   \'</div>\'\n    +   \'<div id="cai-settings">\'\n    +     \'<select class="cai-sel" id="cai-lang"><option value="English">🌐 English</option><option value="Bengali">🇧🇩 Bengali</option><option value="Hindi">🇮🇳 Hindi</option></select>\'\n    +     \'<select class="cai-sel" id="cai-model"><option value="llama3.2">llama3.2 (fast)</option><option value="llama3.1">llama3.1</option><option value="mistral">mistral</option><option value="gemma2">gemma2</option></select>\'\n    +   \'</div>\'\n    +   \'<div id="cai-msgs"><div class="cai-msg cai-bot">👋 Hello! I am your <b>AI Farm Advisor</b>.<br><br>🌤️ Live weather + crop suitability<br>📈 Market prices, MSP &amp; demand<br>📚 Farming guides &amp; soil advice<br>🌐 English · Bengali · Hindi<br><br>Type below or press 🎙️ to speak!</div></div>\'\n    +   \'<div id="cai-sugg"></div>\'\n    +   \'<div id="cai-inp-area"><div id="cai-row">\'\n    +     \'<textarea id="cai-inp" placeholder="Ask anything about farming…" rows="1"></textarea>\'\n    +     \'<button class="cai-ab" id="cai-mic">🎙️</button>\'\n    +     \'<button class="cai-ab" id="cai-send">➤</button>\'\n    +   \'</div><div id="cai-hint"></div></div>\'\n    + \'</div>\';\n  doc.body.appendChild(el);\n\n  // ── State ─────────────────────────────────────────────────────────────────\n  var API = \'http://localhost:8000\';\n  var isOpen = false, isRec = false, mRec = null, aChunks = [];\n  var SUGG = {\n    \'English\': [\'Weather forecast for my city?\',\'Top demand crops?\',\'Rice nitrogen needs?\',\'MSP prices 2024-25?\'],\n    \'Bengali\': [\'\\u0986\\u09ae\\u09be\\u09b0 \\u09b6\\u09b9\\u09b0\\u09c7\\u09b0 \\u0986\\u09ac\\u09b9\\u09be\\u0993\\u09af\\u09bc\\u09be?\',\'\\u0995\\u09cb\\u09a8 \\u09ab\\u09b8\\u09b2\\u09c7\\u09b0 \\u099a\\u09be\\u09b9\\u09bf\\u09a6\\u09be \\u09ac\\u09c7\\u09b6\\u09bf?\',\'\\u09a7\\u09be\\u09a8\\u09c7\\u09b0 \\u09a8\\u09be\\u0987\\u099f\\u09cd\\u09b0\\u09cb\\u099c\\u09c7\\u09a8?\'],\n    \'Hindi\': [\'\\u092e\\u0947\\u0930\\u0947 \\u09b6\\u09b9\\u09b0 \\u0915\\u093e \\u092e\\u094c\\u09b8\\u092e?\',\'\\u0915\\u093f\\u09a8 \\u092b\\u09b8\\u09b2\\u094b\\u0902 \\u0915\\u09c0 \\u092e\\u093e\\u0902\\u0917 \\u09b9\\u09c8?\',\'\\u091a\\u093e\\u09b5\\u09b2 \\u0915\\u09c7 \\u09b2\\u093f\\u090f \\u09a8\\u093e\\u0987\\u099f\\u09cd\\u09b0\\u094b\\u091c\\u09a8?\']\n  };\n\n  // ── Wire up event listeners (no inline onclick needed) ─────────────────────\n  function esc(t){ return String(t).replace(/&/g,\'&amp;\').replace(/</g,\'&lt;\').replace(/>/g,\'&gt;\').replace(/\\n/g,\'<br>\'); }\n  function now(){ var n=new Date(); return n.getHours()+\':\'+String(n.getMinutes()).padStart(2,\'0\'); }\n\n  function toggle(){\n    isOpen=!isOpen;\n    doc.getElementById(\'crop-ai-panel\').classList.toggle(\'cai-open\',isOpen);\n    doc.getElementById(\'crop-ai-badge\').style.display=\'none\';\n    if(isOpen) setTimeout(function(){ doc.getElementById(\'cai-inp\').focus(); },150);\n  }\n\n  doc.getElementById(\'crop-ai-fab\').addEventListener(\'click\', toggle);\n  doc.getElementById(\'cai-cls\').addEventListener(\'click\', toggle);\n  doc.getElementById(\'cai-clr\').addEventListener(\'click\', function(){\n    doc.getElementById(\'cai-msgs\').innerHTML=\'<div class="cai-msg cai-bot">Chat cleared! Ask me anything 🌾</div>\';\n  });\n\n  doc.getElementById(\'cai-lang\').addEventListener(\'change\', buildSugg);\n  doc.getElementById(\'cai-send\').addEventListener(\'click\', sendMsg);\n  doc.getElementById(\'cai-mic\').addEventListener(\'click\', toggleMic);\n\n  doc.getElementById(\'cai-inp\').addEventListener(\'keydown\', function(e){\n    if(e.key===\'Enter\'&&!e.shiftKey){ e.preventDefault(); sendMsg(); }\n  });\n  doc.getElementById(\'cai-inp\').addEventListener(\'input\', function(){\n    this.style.height=\'auto\';\n    this.style.height=Math.min(this.scrollHeight,80)+\'px\';\n  });\n\n  function addMsg(html, role, sources){\n    var msgs=doc.getElementById(\'cai-msgs\');\n    var d=doc.createElement(\'div\');\n    d.className=\'cai-msg cai-\'+role;\n    d.innerHTML=html;\n    if(sources&&sources.length){\n      var sc=doc.createElement(\'div\'); sc.className=\'cai-sources\';\n      sources.forEach(function(s){ var c=doc.createElement(\'span\'); c.className=\'cai-chip\'; c.textContent=\'📄 \'+s; sc.appendChild(c); });\n      d.appendChild(sc);\n    }\n    msgs.appendChild(d);\n    var m=doc.createElement(\'div\'); m.className=\'cai-meta\'; m.textContent=now();\n    m.style.textAlign=(role===\'user\')?\'right\':\'left\';\n    msgs.appendChild(m);\n    msgs.scrollTop=msgs.scrollHeight;\n    if(!isOpen) doc.getElementById(\'crop-ai-badge\').style.display=\'flex\';\n    return d;\n  }\n\n  function buildSugg(){\n    var lang=doc.getElementById(\'cai-lang\').value;\n    var box=doc.getElementById(\'cai-sugg\'); box.innerHTML=\'\';\n    (SUGG[lang]||SUGG[\'English\']).forEach(function(s){\n      var b=doc.createElement(\'button\'); b.className=\'cai-sugg\'; b.textContent=s;\n      b.addEventListener(\'click\',function(){ doc.getElementById(\'cai-inp\').value=s; sendMsg(); });\n      box.appendChild(b);\n    });\n  }\n  buildSugg();\n\n  function sendMsg(){\n    var inp=doc.getElementById(\'cai-inp\'); var text=inp.value.trim(); if(!text) return;\n    var lang=doc.getElementById(\'cai-lang\').value;\n    var model=doc.getElementById(\'cai-model\').value;\n    addMsg(esc(text),\'user\'); inp.value=\'\'; inp.style.height=\'auto\';\n    callStream(text,null,null,lang,model,addMsg(\'⏳ Thinking…\',\'bot cai-thinking\'));\n  }\n\n  async function toggleMic(){\n    if(!isRec){\n      try{\n        var stream=await navigator.mediaDevices.getUserMedia({audio:true});\n        var types=[\'audio/webm;codecs=opus\',\'audio/webm\',\'audio/ogg\',\'audio/mp4\'];\n        var mime=types.find(function(t){return MediaRecorder.isTypeSupported(t);})||\'\';\n        mRec=mime?new MediaRecorder(stream,{mimeType:mime}):new MediaRecorder(stream);\n        aChunks=[];\n        mRec.ondataavailable=function(e){if(e.data&&e.data.size>0)aChunks.push(e.data);};\n        mRec.onstop=function(){\n          var blob=new Blob(aChunks,{type:mRec.mimeType||\'audio/webm\'});\n          var ext=(mRec.mimeType||\'audio/webm\').split(\'/\')[1].split(\';\')[0];\n          var fr=new FileReader();\n          fr.onloadend=function(){\n            var b64=fr.result.split(\',\')[1];\n            callStream(null,b64,ext,doc.getElementById(\'cai-lang\').value,doc.getElementById(\'cai-model\').value,addMsg(\'🎙️ Transcribing…\',\'bot cai-thinking\'));\n          };\n          fr.readAsDataURL(blob);\n          stream.getTracks().forEach(function(t){t.stop();});\n        };\n        mRec.start(200); isRec=true;\n        doc.getElementById(\'cai-mic\').classList.add(\'rec\');\n        doc.getElementById(\'cai-mic\').innerHTML=\'⏹️\';\n        doc.getElementById(\'cai-hint\').textContent=\'🔴 Recording… click ⏹️ to stop\';\n      }catch(e){ addMsg(\'❌ Microphone denied. Allow mic in browser settings.\',\'bot\'); }\n    } else {\n      mRec.stop(); isRec=false;\n      doc.getElementById(\'cai-mic\').classList.remove(\'rec\');\n      doc.getElementById(\'cai-mic\').innerHTML=\'🎙️\';\n      doc.getElementById(\'cai-hint\').textContent=\'\';\n    }\n  }\n\n  async function callStream(query,audioB64,audioExt,lang,model,thinkingDiv){\n    try{\n      var resp=await fetch(API+\'/agent/stream\',{\n        method:\'POST\',headers:{\'Content-Type\':\'application/json\'},\n        body:JSON.stringify({query:query||\'\',audio_base64:audioB64||null,audio_ext:audioExt||\'webm\',language:lang,model:model,history:[]})\n      });\n      if(!resp.ok){var err={};try{err=await resp.json();}catch(_){}\n        thinkingDiv.innerHTML=\'⚠️ Error \'+resp.status+\': \'+esc(err.detail||resp.statusText);\n        thinkingDiv.classList.remove(\'cai-thinking\'); return;\n      }\n      var reader=resp.body.getReader(); var dec=new TextDecoder();\n      var full=\'\'; var sources=[];\n      thinkingDiv.className=\'cai-msg cai-bot\'; thinkingDiv.innerHTML=\'\';\n      while(true){\n        var r=await reader.read(); if(r.done) break;\n        var lines=dec.decode(r.value,{stream:true}).split(\'\\n\');\n        for(var i=0;i<lines.length;i++){\n          var line=lines[i]; if(!line.startsWith(\'data:\')) continue;\n          var data=line.slice(5).trim();\n          if(data===\'[DONE]\') continue;\n          if(data.startsWith(\'[SOURCES]:\')){sources=data.slice(10).split(\',\').filter(Boolean);continue;}\n          full+=data.replace(/\\\\n/g,\'\\n\');\n          thinkingDiv.innerHTML=esc(full);\n          doc.getElementById(\'cai-msgs\').scrollTop=999999;\n        }\n      }\n      if(sources.length){var sc=doc.createElement(\'div\');sc.className=\'cai-sources\';\n        sources.forEach(function(s){var c=doc.createElement(\'span\');c.className=\'cai-chip\';c.textContent=\'📄 \'+s;sc.appendChild(c);});\n        thinkingDiv.appendChild(sc);}\n      doc.getElementById(\'cai-msgs\').scrollTop=999999;\n    }catch(e){\n      var msg=String(e.message||e);\n      thinkingDiv.innerHTML=(msg.indexOf(\'fetch\')!==-1||msg.indexOf(\'Failed\')!==-1||msg.indexOf(\'Network\')!==-1)\n        ?\'⚠️ <b>Cannot reach backend.</b><br>1. <code>python -m backend.main</code><br>2. <code>ollama serve</code>\'\n        :\'⚠️ \'+esc(msg);\n      thinkingDiv.classList.remove(\'cai-thinking\');\n    }\n  }\n\n  // Ping backend\n  fetch(API+\'/\').then(function(r){\n    if(r.ok){var d=doc.getElementById(\'cai-dot\');d.classList.add(\'on\');d.title=\'Backend online ✓\';}\n  }).catch(function(){var d=doc.getElementById(\'cai-dot\');if(d)d.title=\'Backend offline\';});\n\n})();\n</script>\n</body>\n</html>', height=1, scrolling=False)

# ── Dashboard helpers ──────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def fetch_crops():
    try:
        r = requests.get(f"{BACKEND_URL}/crops", timeout=5)
        return r.json()["crops"]
    except Exception:
        return []

def call_predict(payload):
    try:
        r = requests.post(f"{BACKEND_URL}/predict", json=payload, timeout=60)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach backend. Run: python -m backend.main")
    except Exception as e:
        st.error(f"Prediction error: {e}")

def call_optimize(payload):
    try:
        r = requests.post(f"{BACKEND_URL}/optimize", json=payload, timeout=300)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach backend.")
    except Exception as e:
        st.error(f"Optimization error: {e}")

def risk_label(risk):
    if risk < 0.05:   return "Low 🟢",    "#2ecc71"
    elif risk < 0.12: return "Medium 🟡", "#f39c12"
    else:             return "High 🔴",   "#e74c3c"

def make_options(start, stop, step, unit="", decimals=0):
    vals = np.round(np.arange(start, stop + step, step), decimals)
    if decimals == 0:
        return [f"{int(v)} {unit}".strip() for v in vals]
    return [f"{v:.{decimals}f} {unit}".strip() for v in vals]

def find_index(opts, target):
    for i, o in enumerate(opts):
        if o.startswith(target): return i
    return 0

def parse_val(s): return float(s.split()[0])

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5e/WheatField.jpg/320px-WheatField.jpg",
    use_container_width=True,
)
st.sidebar.title("🌾 Crop AI System")
st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Simulation Settings")
n_sim = st.sidebar.slider("Climate Simulations", 50, 500, 200, step=50)
st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style="background:#0d2818;border:1px solid #2ecc7155;border-radius:10px;
padding:12px;font-size:12px;color:#4ade80;line-height:1.7;">
🤖 <b>AI Advisor</b><br>
Press the green 🤖 button at the <b>bottom-right</b>.<br><br>
✅ Live weather · Market data<br>
✅ Knowledge base RAG<br>
✅ Voice / microphone<br>
✅ English · Bengali · Hindi
</div>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🌾 Crop AI Decision Support System")
st.markdown(
    "Powered by **XGBoost** · **Monte Carlo** · **NSGA-II** · **Agentic RAG** &nbsp;|&nbsp; "
    "💬 *Press the 🤖 button (bottom-right) to chat with the AI advisor.*"
)

# ── Section 1: Crop ────────────────────────────────────────────────────────────
st.markdown("### 🌱 Step 1 — Select Your Crop")
crops = fetch_crops()
if not crops:
    st.warning("Backend offline — using sample crop list.")
    crops = ["apple","banana","blackgram","chickpea","coconut","coffee","cotton",
             "grapes","jute","kidneybeans","lentil","maize","mango","mothbeans",
             "mungbean","muskmelon","orange","papaya","pigeonpeas","pomegranate",
             "rice","watermelon","wheat"]

CROP_EMOJIS = {
    "apple":"🍎","banana":"🍌","blackgram":"🫘","chickpea":"🟡","coconut":"🥥",
    "coffee":"☕","cotton":"🌿","grapes":"🍇","jute":"🌾","kidneybeans":"🫘",
    "lentil":"🟤","maize":"🌽","mango":"🥭","mothbeans":"🫘","mungbean":"🟢",
    "muskmelon":"🍈","orange":"🍊","papaya":"🍈","pigeonpeas":"🫛",
    "pomegranate":"🍎","rice":"🌾","watermelon":"🍉","wheat":"🌾",
}
crop_display = [f"{CROP_EMOJIS.get(c,'🌿')} {c.title()}" for c in crops]
default_idx  = crops.index("rice") if "rice" in crops else 0
col_crop, col_info = st.columns([2, 3])
with col_crop:
    sel_display   = st.selectbox("Crop", crop_display, index=default_idx, label_visibility="collapsed")
    selected_crop = crops[crop_display.index(sel_display)]
with col_info:
    st.info(f"**{selected_crop.title()}** selected — set parameters below, then run prediction.")
st.markdown("---")

# ── Section 2: Soil ────────────────────────────────────────────────────────────
st.markdown("### 🧪 Step 2 — Soil Nutrient Parameters")
st.caption("Select from each dropdown. Hover the label for guidance.")
c1, c2, c3, c4 = st.columns(4)
with c1:
    n_opts = make_options(0, 140, 5, "mg/kg")
    N_val  = parse_val(st.selectbox("🌿 Nitrogen (N)", n_opts, index=find_index(n_opts,"60"), help="40-100 mg/kg for most crops"))
with c2:
    p_opts = make_options(5, 145, 5, "mg/kg")
    P_val  = parse_val(st.selectbox("🟠 Phosphorus (P)", p_opts, index=find_index(p_opts,"50"), help="20-80 mg/kg typical"))
with c3:
    k_opts = make_options(5, 205, 5, "mg/kg")
    K_val  = parse_val(st.selectbox("🔵 Potassium (K)", k_opts, index=find_index(k_opts,"40"), help="20-100 mg/kg typical"))
with c4:
    ph_opts = make_options(3.5, 10.0, 0.1, "pH", decimals=1)
    ph_val  = parse_val(st.selectbox("⚗️ Soil pH", ph_opts, index=find_index(ph_opts,"6.5"), help="Most crops prefer 6.0-7.5"))
st.markdown("---")

# ── Section 3: Climate ─────────────────────────────────────────────────────────
st.markdown("### 🌤️ Step 3 — Climate & Environmental Parameters")
st.caption("Select environmental conditions for the growing season.")
c5, c6, c7 = st.columns(3)
with c5:
    temp_opts = make_options(8.0, 44.0, 0.5, "°C", decimals=1)
    temp_val  = parse_val(st.selectbox("🌡️ Temperature", temp_opts, index=find_index(temp_opts,"25.0"), help="Optimal 20-30°C for most crops"))
with c6:
    hum_opts = make_options(14, 100, 1, "%")
    hum_val  = parse_val(st.selectbox("💧 Humidity", hum_opts, index=find_index(hum_opts,"70"), help="50-80% preferred"))
with c7:
    rain_opts = make_options(20, 300, 5, "mm")
    rain_val  = parse_val(st.selectbox("🌧️ Rainfall", rain_opts, index=find_index(rain_opts,"100"), help="Rice needs >150 mm"))
st.markdown("---")

with st.expander("🔬 Derived Features (auto-calculated)", expanded=False):
    fi = (N_val + P_val + K_val) / 3
    wi = rain_val * hum_val / 100
    sh = ph_val * fi
    cs = abs(temp_val - 25)
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Fertility Index", f"{fi:.2f}")
    d2.metric("Water Index",     f"{wi:.2f}")
    d3.metric("Soil Health",     f"{sh:.2f}")
    d4.metric("Climate Stress",  f"{cs:.2f}")
st.markdown("---")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_predict, tab_optimize, tab_about = st.tabs(
    ["📊 Prediction & Risk", "⚡ Optimization", "ℹ️ About"]
)

with tab_predict:
    st.subheader(f"Yield Prediction for **{selected_crop.title()}**")
    if st.button("🚀 Run Prediction"):
        payload = dict(N=N_val, P=P_val, K=K_val, temperature=temp_val,
                       humidity=hum_val, ph=ph_val, rainfall=rain_val,
                       crop=selected_crop, n_simulations=n_sim)
        with st.spinner("Running prediction and climate simulations …"):
            result = call_predict(payload)
        if result:
            label, colour = risk_label(result["risk_score"])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("📈 Predicted Yield", f"{result['yield']:.2f}")
            m2.metric("📉 Mean Sim. Yield", f"{result['mean_yield']:.2f}")
            m3.metric("📊 Std Dev",         f"{result['std_yield']:.2f}")
            m4.metric("⚠️ Risk Score",      f"{result['risk_score']:.4f}")
            st.markdown(
                f"**Climate Risk:** <span style='color:{colour};font-size:1.2em'>{label}</span>",
                unsafe_allow_html=True)
            lo, mid, hi = result["percentile_5"], result["mean_yield"], result["percentile_95"]
            fig = go.Figure(go.Bar(
                x=["P5 (Worst)", "Mean", "P95 (Best)"], y=[lo, mid, hi],
                marker_color=["#e74c3c","#3498db","#2ecc71"],
                text=[f"{v:.2f}" for v in [lo, mid, hi]], textposition="outside"))
            fig.update_layout(yaxis_title="Yield", height=340, plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("#### 📋 Input Summary")
            st.dataframe(pd.DataFrame({
                "Parameter":["Crop","N","P","K","Temperature","Humidity","pH","Rainfall"],
                "Value":[selected_crop.title(), N_val, P_val, K_val,
                         f"{temp_val} °C", f"{hum_val} %", ph_val, f"{rain_val} mm"],
            }), use_container_width=True, hide_index=True)
            st.markdown("#### 💡 Recommended Strategy")
            rs = result["risk_score"]
            if rs < 0.05:   st.success("✅ Stable conditions. Proceed with standard farming practice.")
            elif rs < 0.12: st.warning("⚠️ Moderate risk. Consider irrigation backup and micro-nutrient supplements.")
            else:           st.error("🚨 High climate risk. Press 🤖 (bottom-right) for crop alternatives.")

with tab_optimize:
    st.subheader("⚡ NSGA-II Multi-Objective Optimization")
    st.markdown("Finds optimal config to maximise yield & profit and minimise climate risk.")
    pref = st.radio("Preference", ["balanced","max_yield","max_profit"], horizontal=True)
    op1, op2, op3 = st.columns(3)
    pop_size = op1.number_input("Population Size", 10, 200, 50, step=10)
    n_gen    = op2.number_input("Generations",      5, 200, 30, step=5)
    nsim     = op3.number_input("Simulations/eval",10, 100, 30, step=10)
    if st.button("⚡ Run Optimization"):
        with st.spinner(f"Running NSGA-II for {selected_crop} …"):
            res = call_optimize(dict(crop=selected_crop, preference=pref,
                                     pop_size=int(pop_size), n_gen=int(n_gen), n_sim=int(nsim)))
        if res:
            st.success("Optimization complete!")
            oc1, oc2, oc3 = st.columns(3)
            oc1.metric("🌾 Optimal Yield", f"{res['yield']:.2f}")
            oc2.metric("💰 Profit",        f"${res['profit']:.2f}")
            oc3.metric("⚠️ Risk Score",    f"{res['risk_score']:.4f}")
            st.dataframe(pd.DataFrame({
                "Parameter":     ["N","P","K","Temperature","Humidity","pH","Rainfall"],
                "Optimal Value": [res["N"],res["P"],res["K"],res["temperature"],
                                  res["humidity"],res["ph"],res["rainfall"]],
                "Unit":          ["mg/kg","mg/kg","mg/kg","°C","%","pH","mm"],
            }), use_container_width=True, hide_index=True)
            cats = ["N","P","K","Humidity","Rainfall","N"]
            vals = [res["N"]/140, res["P"]/145, res["K"]/205,
                    res["humidity"]/100, res["rainfall"]/300, res["N"]/140]
            fig_r = go.Figure(go.Scatterpolar(r=vals, theta=cats, fill="toself",
                                              line_color="#3498db", name="Optimal"))
            fig_r.update_layout(polar=dict(radialaxis=dict(visible=True,range=[0,1])), height=380)
            st.plotly_chart(fig_r, use_container_width=True)

with tab_about:
    st.subheader("ℹ️ About This System")
    st.markdown("""
### How the Floating AI Button Works
The 🤖 button is rendered via `st.components.v1.html()` — a real iframe that can
call `fetch()` to `localhost:8000` freely. The iframe is styled as a full-page
transparent overlay via CSS, with `pointer-events:none` so scrolling still works.

**Flow:** Browser JS → `POST /agent/stream` → FastAPI → intent → tools → RAG → Ollama → SSE tokens

### Backend Endpoints
| Endpoint | Purpose |
|---|---|
| `POST /agent/stream` | Streaming RAG chat (SSE tokens) |
| `POST /agent/chat` | Full RAG response (JSON) |
| `POST /agent/transcribe` | Audio → text (Whisper) |
| `GET /agent/weather/{city}` | Live 7-day forecast |
| `GET /agent/market/{crop}` | Market intelligence |

### Quick Start
```bash
python -m training.train_model
python -m backend.main       # terminal 1
streamlit run frontend/app.py  # terminal 2
ollama serve                 # terminal 3
ollama pull llama3.2
```
""")