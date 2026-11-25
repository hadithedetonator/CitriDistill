"""Live demo of the distilled AgriVision-L5 model: a small web page that classifies a webcam stream or a photo.
Runs on the CPU (does not disturb training on the GPU). No extra packages needed.

Start (from the project root):
    ~/citri_env/bin/python live_demo.py              # page at http://localhost:8765 on this PC only
    ~/citri_env/bin/python live_demo.py --lan        # also reachable from other devices on the network (photo mode)

Ways to use it:
  * Webcam live stream: open the page through "localhost" in a browser on a machine with a camera.
    From your own laptop:  ssh -L 8765:localhost:8765 i257817@<lab-pc-address>   then open http://localhost:8765
    (browsers only allow the camera on https or localhost pages; the SSH tunnel makes it a localhost page).
  * Photo: "Take / choose a photo" works everywhere, also on a phone with --lan (opens the phone camera).

Note: the model only knows four field classes (blackspot, canker, dieback, healthy) and always answers one of them,
even when no citrus fruit is in view. Point the camera at a single fruit, close up, as in the training photos.
"""
import os, io, json, argparse
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "CitriDistill/models/ro2_kd/v4_same_checkpoint/citridistill_student_primary_best_val_loss.keras"
CLASSES = ["blackspot", "canker", "dieback", "healthy"]

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CitriDistill live demo</title>
<style>
 body{font-family:system-ui,sans-serif;margin:16px;max-width:760px;background:#fafafa;color:#222}
 h1{font-size:20px;margin:0 0 4px} .sub{color:#666;font-size:13px;margin-bottom:12px}
 .row{display:flex;gap:12px;flex-wrap:wrap;margin:10px 0} button,label.btn{padding:8px 14px;border:1px solid #888;border-radius:6px;background:#fff;cursor:pointer;font-size:14px}
 video,img#shot{width:100%;max-width:420px;border-radius:8px;background:#ddd;display:block}
 .top{font-size:26px;font-weight:600;margin:10px 0 6px} .bar{height:20px;background:#e3e3e3;border-radius:4px;margin:3px 0;position:relative}
 .fill{height:100%;background:#2e7d32;border-radius:4px} .lbl{position:absolute;left:8px;top:1px;font-size:13px}
 .note{font-size:12px;color:#666;margin-top:14px} #err{color:#b00020;font-size:13px}
</style></head><body>
<h1>CitriDistill: citrus disease classifier (AgriVision-L5, distilled)</h1>
<div class="sub">206,372 parameters · runs on the lab PC's CPU · classes: blackspot, canker, dieback, healthy</div>
<div class="row"><button id="start">Start webcam (live)</button><button id="stop">Stop</button>
<label class="btn">Take / choose a photo<input id="file" type="file" accept="image/*" capture="environment" hidden></label></div>
<div id="err"></div>
<video id="v" autoplay playsinline muted></video><img id="shot" hidden>
<div class="top" id="top">–</div><div id="bars"></div><div class="sub" id="ms"></div>
<div class="note">The model always answers one of the four classes, even with no fruit in view. Hold one citrus fruit close to the camera, like the training photos.
Webcam needs this page to be opened via <b>localhost</b> (on the lab PC, or through an SSH tunnel from your laptop).</div>
<canvas id="c" width="256" height="256" hidden></canvas>
<script>
const v=document.getElementById('v'),c=document.getElementById('c'),ctx=c.getContext('2d');let stream=null,timer=null,busy=false;
function show(r){document.getElementById('top').textContent=r.top+'  '+(100*r.probs[r.top]).toFixed(1)+' %';
 document.getElementById('bars').innerHTML=Object.entries(r.probs).sort((a,b)=>b[1]-a[1]).map(([k,p])=>
 `<div class="bar"><div class="fill" style="width:${(100*p).toFixed(1)}%"></div><span class="lbl">${k} ${(100*p).toFixed(1)} %</span></div>`).join('');
 document.getElementById('ms').textContent='model time '+r.ms.toFixed(0)+' ms';}
async function send(blob){const t=await fetch('/predict',{method:'POST',body:blob});show(await t.json());}
function grab(){if(busy||!v.videoWidth)return;busy=true;const s=Math.min(v.videoWidth,v.videoHeight);
 ctx.drawImage(v,(v.videoWidth-s)/2,(v.videoHeight-s)/2,s,s,0,0,256,256);c.toBlob(b=>send(b).finally(()=>busy=false),'image/jpeg',0.92);}
document.getElementById('start').onclick=async()=>{document.getElementById('err').textContent='';
 try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment'}});v.srcObject=stream;v.hidden=false;
 document.getElementById('shot').hidden=true;timer=setInterval(grab,350);}
 catch(e){document.getElementById('err').textContent='Camera not available here ('+e.name+'). Use "Take / choose a photo", or open the page via localhost (SSH tunnel).';}};
document.getElementById('stop').onclick=()=>{clearInterval(timer);if(stream)stream.getTracks().forEach(t=>t.stop());};
document.getElementById('file').onchange=e=>{const f=e.target.files[0];if(!f)return;const im=document.getElementById('shot');
 im.src=URL.createObjectURL(f);im.hidden=false;v.hidden=true;send(f);};
</script></body></html>"""


def make_handler(model):
    import time

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = PAGE.encode()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_POST(self):
            if self.path != "/predict":
                self.send_error(404); return
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > 20_000_000:
                self.send_error(400); return
            try:
                img = Image.open(io.BytesIO(self.rfile.read(n))).convert("RGB").resize((256, 256), Image.BILINEAR)
            except Exception:
                self.send_error(400, "not an image"); return
            t0 = time.perf_counter()
            p = model(np.asarray(img, np.float32)[None], training=False).numpy()[0]
            ms = 1000 * (time.perf_counter() - t0)
            out = json.dumps({"top": CLASSES[int(p.argmax())], "probs": {c: float(v) for c, v in zip(CLASSES, p)}, "ms": ms}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--lan", action="store_true", help="listen on all network interfaces (default: this PC only)")
    a = ap.parse_args()
    import keras
    model = keras.models.load_model(a.model)
    model(np.zeros((1, 256, 256, 3), np.float32), training=False)          # warm-up
    host = "0.0.0.0" if a.lan else "127.0.0.1"
    srv = ThreadingHTTPServer((host, a.port), make_handler(model))
    print(f"model loaded ({model.count_params():,} parameters). Open http://localhost:{a.port}"
          + (f"  (or http://<this-pc-address>:{a.port} from other devices, photo mode)" if a.lan else "") + "   Ctrl+C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
