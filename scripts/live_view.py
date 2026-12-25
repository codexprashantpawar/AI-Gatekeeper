"""Live web view: http://localhost:8000  (Ctrl+C = quit)"""
import argparse
import json
import os
import re
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
import cv2
import torch

from app.config import load_profile, settings
from app.evidence import crop, save_event
from app.faces import FaceEngine, Gallery
from app.live_preview import PreviewRate, draw, fresh_events, gray, overlay, preview
from app.motion_scan import MotionWorker
from app.pipeline import Pipeline
from app.plate_display import PlateDisplay
from app.plate_score import current_plate, scores
from app.roi import load_zone, save_zone
from app.stream_health import StreamHealth
from app.types import Detection

INFER_W = 640
MAX_EVENTS = 30
IMG = {".jpg", ".jpeg", ".png", ".bmp"}
OK_EXT = IMG | {".mp4", ".avi", ".mov", ".mkv"}
MAX_UP = 500 << 20
UP = settings.output_dir / "uploads"

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AI-IDIN</title>
<style>@font-face{font-family:"Material Symbols Outlined";src:url(/static/icons.woff2) format("woff2")}.material-symbols-outlined{font-family:"Material Symbols Outlined";font-weight:400;font-style:normal;line-height:1;letter-spacing:normal;text-transform:none;display:inline-block;white-space:nowrap;direction:ltr;font-feature-settings:"liga";-webkit-font-smoothing:antialiased}</style>
<script src="/static/tw.js"></script>
<script>tailwind.config={theme:{extend:{colors:{primary:"#001229","primary-container":"#0f2744","on-primary":"#fff",secondary:"#006c49","secondary-fixed":"#6ffbbe","on-secondary-fixed-variant":"#005236","surface-container-lowest":"#fff","surface-container-low":"#eff4ff","surface-container":"#e5eeff","surface-container-high":"#dce9ff","surface-variant":"#d3e4fe","on-surface":"#0b1c30","on-surface-variant":"#44474d",error:"#ba1a1a","error-container":"#ffdad6","on-error-container":"#93000a",outline:"#74777e",background:"#f8f9ff"},fontFamily:{sans:["Inter","Segoe UI","sans-serif"],head:["Plus Jakarta Sans","Segoe UI","sans-serif"]},fontSize:{"label-sm":["11px",{lineHeight:"14px",letterSpacing:"0.04em",fontWeight:"600"}],"label-md":["12px",{lineHeight:"16px",fontWeight:"500"}],"label-lg":["14px",{lineHeight:"20px",fontWeight:"600"}],"body-md":["14px","20px"],"body-sm":["12px","16px"],"code-sm":["12px",{lineHeight:"16px",fontWeight:"500"}],"headline-sm":["16px",{lineHeight:"24px",fontWeight:"600"}],"headline-lg":["24px",{lineHeight:"32px",fontWeight:"600"}],"display-lg":["32px",{lineHeight:"40px",fontWeight:"700"}]}}}}</script>
<style>
::-webkit-scrollbar{width:6px}::-webkit-scrollbar-thumb{background:#c4c6ce;border-radius:3px}
.scan{position:absolute;inset:0;z-index:2;display:none;flex-direction:column;align-items:center;justify-content:center;gap:18px;background:radial-gradient(#0f2744e6,#001229f5);overflow:hidden;color:#6ffbbe}
.beam{position:absolute;left:0;right:0;top:0;height:3px;background:#6ffbbe;box-shadow:0 0 22px 8px #6ffbbe55;animation:sw 1.8s ease-in-out infinite alternate}
@keyframes sw{to{top:calc(100% - 3px)}}
.ring{width:120px;height:120px;border:3px dashed #6ffbbe;border-radius:50%;animation:sp 4s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}
.scan b{font-size:20px;letter-spacing:6px;animation:bl 1s steps(2) infinite}
@keyframes bl{50%{opacity:.4}}
.scan i{font-style:normal;font-size:12px;letter-spacing:3px;opacity:.8}
</style></head>
<body class="bg-background text-on-surface text-body-md font-sans antialiased">
<aside class="fixed left-0 top-0 h-screen w-64 bg-white shadow z-50 flex flex-col justify-between">
 <div>
  <div class="h-16 px-6 flex items-center gap-3">
   <div class="w-9 h-9 rounded-lg bg-primary-container text-secondary-fixed flex items-center justify-center"><span class="material-symbols-outlined">shield</span></div>

  </div>
  <div class="px-4 py-2"><div class="h-px bg-surface-container"></div></div>
  <nav id="nav" class="flex flex-col gap-1 px-4"></nav>
 </div>
 <div class="p-4"><div class="h-px bg-surface-container mb-2"></div>
  <a data-g="" class="flex items-center gap-3 px-4 py-2 rounded-lg text-error hover:bg-error-container text-label-lg cursor-pointer"><span class="material-symbols-outlined text-[20px]">logout</span><span>Logout</span></a></div>
</aside>

<div class="pl-64 min-h-screen">
<header class="fixed top-0 left-64 right-0 h-16 bg-white/90 backdrop-blur-xl shadow-sm z-40 px-6 flex items-center justify-between gap-4">
 <div class="flex-1 max-w-xl relative flex items-center"><span class="material-symbols-outlined absolute left-3 text-outline text-[20px]">search</span>
  <input id="q" oninput="draw()" type="search" placeholder="Search detections (person, car, plate, name)..." class="w-full h-10 pl-10 pr-4 rounded-lg bg-surface-container-low placeholder:text-outline focus:outline-none focus:ring-1 focus:ring-primary-container"></div>
 <div class="flex items-center gap-4">
  <div class="flex items-center gap-2 px-3 py-1.5 rounded-full bg-secondary-fixed/40 text-on-secondary-fixed-variant text-label-md"><span id="cd" class="w-2 h-2 rounded-full bg-secondary"></span><span id="cs">Camera Online</span></div>
  <div class="hidden md:flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-surface-container text-on-surface-variant text-label-md"><span class="material-symbols-outlined text-[16px] text-secondary">shield</span>AI Engine: Active</div>
  <div class="relative p-2 text-on-surface-variant"><span class="material-symbols-outlined">notifications</span><span id="bl" class="absolute top-1 right-1 min-w-4 h-4 px-1 flex items-center justify-center rounded-full bg-error text-white text-[10px]">0</span></div>
  <div class="h-6 w-px bg-surface-container"></div>
  <div class="flex items-center gap-2"><div class="text-right leading-tight"><div class="text-label-lg text-on-surface">Admin</div><div class="text-body-sm text-on-surface-variant">Security Ops</div></div>
   <div class="w-8 h-8 rounded-full bg-primary-container text-white flex items-center justify-center text-label-lg">A</div></div>
 </div>
</header>

<main class="pt-16 px-6 pb-12"><div class="flex flex-col gap-6 pt-6">

 <div class="flex flex-wrap items-center justify-between gap-4 bg-white p-6 rounded-xl shadow-sm">
  <div class="flex flex-col gap-1">
   <div class="flex items-center gap-3 flex-wrap"><h1 class="font-head text-headline-lg text-primary tracking-tight">Gate Operations &amp; Security Command Center</h1>
    <span class="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-secondary-fixed/40 text-on-secondary-fixed-variant text-label-sm"><span class="w-1.5 h-1.5 rounded-full bg-secondary animate-pulse"></span>Live &bull; <span id="clk"></span></span></div>
   <div class="text-body-sm text-on-surface-variant flex items-center gap-1"><span class="material-symbols-outlined text-[16px] text-secondary">sensors</span><span id="hs">...</span></div>
  </div>
  <div class="flex items-center gap-2 flex-wrap">
   <button onclick="fetch('/camera',{method:'POST'})" class="flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-surface-container text-primary hover:bg-surface-variant text-label-lg"><span class="material-symbols-outlined text-[18px]">videocam</span>Live Camera</button>
   <button onclick="go('reg');$('fn').focus()" class="flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-surface-container text-primary hover:bg-surface-variant text-label-lg"><span class="material-symbols-outlined text-[18px]">person_add</span>Register Face</button>
   <button onclick="save()" class="flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-surface-container text-primary hover:bg-surface-variant text-label-lg"><span class="material-symbols-outlined text-[18px]">file_download</span>Save Evidence</button>
   <button onclick="go('feed')" class="flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-error text-white hover:opacity-90 text-label-lg"><span class="material-symbols-outlined text-[18px]">warning</span><span id="ab">Alerts (0)</span></button>
  </div>
 </div>

 <div id="ban" class="hidden items-center justify-between gap-4 p-4 rounded-xl bg-error-container/40 shadow-sm">
  <div class="flex items-center gap-4"><div class="p-2 rounded-lg bg-error text-white flex"><span class="material-symbols-outlined">farsight_digital</span></div>
   <div><div class="flex items-center gap-2"><span class="text-label-lg text-error">UNKNOWN FACE ALERT</span><span id="bt" class="text-code-sm text-on-surface-variant"></span></div>
    <p>A face that is not in the register was detected. Check the detection log and verify the person.</p></div></div>
  <button onclick="ackIt()" class="px-3.5 py-1.5 rounded-lg bg-white text-on-surface hover:bg-surface-container text-label-sm shadow-sm">Acknowledge</button>
 </div>

 <div class="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-4" id="cards"></div>

 <div class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
  <div class="lg:col-span-8 flex flex-col gap-4">

   <section id="vid" class="scroll-mt-20 bg-white rounded-xl shadow-sm overflow-hidden">
    <div class="px-4 py-3 flex items-center justify-between gap-3 bg-surface-container-low">
     <div class="flex items-center gap-2"><span class="relative flex h-2.5 w-2.5"><span class="animate-ping absolute h-full w-full rounded-full bg-error opacity-75"></span><span class="relative rounded-full h-2.5 w-2.5 bg-error"></span></span><span class="font-head text-headline-sm text-primary">Live Monitoring</span></div>
     <span id="st" class="text-code-sm text-on-surface-variant truncate">...</span>
    </div>
    <div class="relative h-[520px] bg-primary flex items-center justify-center">
     <img id="v" alt="" class="max-w-full max-h-full" draggable="false">
     <canvas id="laneOverlay" class="absolute" style="pointer-events:none"></canvas>
     <div class="scan" id="ov"><div class="beam"></div><div class="ring"></div><b>AI SCANNING</b><i>PERSON // FACE // VEHICLE // PLATE</i></div>
    </div>
    <div class="p-4 flex flex-col gap-2">
     <div class="flex flex-wrap items-center gap-3">
      <b class="text-primary">Distant plates</b>
      <label><input type="checkbox" id="laneOn"> Enable</label>
      <label><input type="checkbox" id="laneAuto"> Auto tilt</label>
      <label>Plate tilt (°) <input id="laneRoll" type="number" min="-90" max="90" step="any" value="0" class="w-16 border rounded p-1" title="Positive if the plate slopes down to the right"></label>
      <button id="laneDraw" class="px-3 py-2 rounded-lg bg-surface-container">Draw lane</button>
      <button id="laneSave" class="px-3 py-2 rounded-lg bg-secondary text-white">Save lane</button>
      <button id="laneCancel" class="px-2 py-2">Cancel</button>
      <span id="laneMsg" role="status" class="text-body-sm"></span>
     </div>
     <div id="laneActive" class="text-secondary font-bold" role="status"></div>
     <div id="laneDebug" class="text-code-sm text-on-surface-variant whitespace-pre-line"></div>
    </div>
   </section>

   <div class="grid md:grid-cols-2 gap-4">
    <section id="reg" class="scroll-mt-20 bg-white p-4 rounded-xl shadow-sm flex flex-col gap-3">
     <div class="flex items-center gap-2"><span class="material-symbols-outlined text-[20px] text-primary">face</span><span class="font-head text-headline-sm text-primary">Face Registry</span></div>
     <input id="fn" placeholder="Full name" class="h-10 px-3 rounded-lg bg-surface-container-low focus:outline-none focus:ring-1 focus:ring-primary-container">
     <div class="flex gap-2">
      <button onclick="reg()" class="flex-1 px-3 py-2 rounded-lg bg-secondary text-white hover:opacity-90 text-label-md">Register Face</button>
      <button onclick="clr()" class="px-3 py-2 rounded-lg bg-surface-container text-primary hover:bg-surface-variant text-label-md">Clear All</button>
     </div>
     <div id="fm" class="text-body-sm text-on-surface-variant min-h-4"></div>
     <div id="fl" class="flex flex-col gap-2 max-h-48 overflow-y-auto"></div>
    </section>
    <section class="bg-white p-4 rounded-xl shadow-sm flex flex-col gap-3">
     <div class="flex items-center gap-2"><span class="material-symbols-outlined text-[20px] text-primary">upload_file</span><span class="font-head text-headline-sm text-primary">Upload Video / Image</span></div>
     <input type="file" id="f" accept="image/*,video/*" hidden>
     <button onclick="$('f').click()" class="px-3 py-2 rounded-lg bg-surface-container text-primary hover:bg-surface-variant text-label-md">Choose File</button>
     <div id="pv" class="rounded-lg bg-primary overflow-hidden empty:hidden [&>*]:w-full [&>*]:max-h-40 [&>*]:object-contain"></div>
     <button id="sc" class="hidden px-3 py-2 rounded-lg bg-primary text-white hover:bg-primary-container text-label-md">Scan</button>
    </section>
   </div>
  </div>

  <div class="lg:col-span-4 flex flex-col gap-4">
   <section id="plt" class="scroll-mt-20 bg-white p-4 rounded-xl shadow-sm">
    <div class="flex items-center gap-2 mb-3"><span class="material-symbols-outlined text-[20px] text-primary">pin</span><span class="font-head text-headline-sm text-primary">Number Plate</span></div>
    <img id="pi" alt="" class="hidden w-full max-h-32 object-contain bg-primary rounded-lg">
    <div id="pt" class="text-display-lg text-primary text-center mt-2 tracking-widest break-all">-- -- ----</div>
    <div id="pm" class="text-center text-body-sm text-on-surface-variant">no plate yet</div>
   </section>
   <section id="feed" class="scroll-mt-20 bg-white p-4 rounded-xl shadow-sm flex flex-col">
    <div class="flex items-center gap-2 pb-3"><span class="material-symbols-outlined text-[20px] text-secondary">dynamic_feed</span><h2 class="font-head text-headline-sm text-primary">Live Detection Feed</h2></div>
    <div id="ev" class="flex flex-col gap-2 overflow-y-auto max-h-[640px] pr-1"></div>
   </section>
  </div>
 </div>
</div></main></div>
<div id="toast" class="hidden fixed bottom-6 right-6 z-50 px-4 py-2 rounded-lg bg-primary text-white text-label-md shadow-lg"></div>

<script src="/static/lane.js"></script>
<script>
const $=i=>document.getElementById(i),esc=t=>String(t).replace(/[&<>"']/g,c=>"&#"+c.charCodeAt(0)+";");
let last=-1,lp=-1,lm=-1,evs=[],ack=-1,file=null;
const NAV=[["grid_view","Dashboard","top"],["videocam","Live Monitoring","vid"],["history_toggle_off","Detections Log","feed"],["face","Face Registry","reg"],["directions_car","Vehicles & Plates","plt"],["warning","Alerts","feed"],["assessment","Reports",""],["linked_camera","Cameras",""],["badge","Users & Roles",""],["tune","Settings",""]];
const CARDS=[["Persons","groups","n1"],["Vehicles","directions_car","n2"],["Plates Read","pin","n3"],["Known Faces","verified_user","n4"],["Unknown Faces","help_center","n5"],["Active Alerts","crisis_alert","n6"]];
$("nav").innerHTML=NAV.map(([i,t,g],k)=>`<a data-g="${g}" class="flex items-center justify-between px-4 py-2 rounded-lg text-label-lg cursor-pointer hover:opacity-80 ${k?"text-on-surface-variant":"bg-primary-container text-on-primary"}"><span class="flex items-center gap-3"><span class="material-symbols-outlined text-[20px]">${i}</span>${t}</span>${t==="Alerts"?'<span id="bd" class="px-1.5 rounded-full bg-error-container text-on-error-container text-label-sm">0</span>':""}</a>`).join("");
$("cards").innerHTML=CARDS.map(([t,i,n],k)=>`<div class="p-4 rounded-xl bg-white shadow-sm"><div class="flex items-center justify-between"><span class="text-label-sm text-on-surface-variant uppercase">${t}</span><span class="p-1.5 rounded-lg ${k>4?"bg-error-container text-on-error-container":"bg-surface-container text-primary"} flex"><span class="material-symbols-outlined text-[18px]">${i}</span></span></div><div id="${n}" class="mt-3 text-display-lg ${k>4?"text-error":"text-primary"}">0</div></div>`).join("");
document.addEventListener("click",e=>{const a=e.target.closest("a[data-g]");if(!a)return;
 if(a.dataset.g)for(const x of $("nav").children){const on=x===a;x.classList.toggle("bg-primary-container",on);x.classList.toggle("text-on-primary",on);x.classList.toggle("text-on-surface-variant",!on);}
 go(a.dataset.g);});
setInterval(()=>$("clk").textContent=new Date().toLocaleTimeString(),500);
function toast(t){const e=$("toast");e.textContent=t;e.classList.remove("hidden");setTimeout(()=>e.classList.add("hidden"),2000);}
function go(id){if(id==="top")scrollTo({top:0,behavior:"smooth"});else if(id)$(id).scrollIntoView({behavior:"smooth",block:"start"});else toast("Not available in this version");}
function ackIt(){ack=+$("n6").textContent;$("ban").classList.add("hidden");$("ban").classList.remove("flex");}
async function save(){await fetch("/save",{method:"POST"});toast("Evidence saved");}
function draw(){const q=$("q").value.trim().toLowerCase();
 const l=evs.filter(e=>!q||((e.text||e.label)+" "+e.kind).toLowerCase().includes(q));
 $("ev").innerHTML=l.length?l.map(e=>{const u=e.text==="UNKNOWN";
  return `<div class="flex gap-3 p-2 rounded-lg bg-surface-container-low ${u?"border-l-4 border-amber-500":e.kind==="plate"?"border-l-4 border-secondary":""}"><img src="/img/${e.id}" alt="" class="w-16 h-12 rounded-lg object-cover bg-black shrink-0"><div class="min-w-0 flex-1"><div class="flex justify-between gap-2"><b class="truncate text-label-lg text-primary">${esc((e.text||e.label).toUpperCase())}</b><span class="text-code-sm text-on-surface-variant">${e.time}</span></div><div class="text-body-sm text-on-surface-variant">${e.kind} &middot; ${e.conf_source==="ocr"?"OCR ":""}${e.conf}</div></div></div>`;}).join(""):'<div class="text-body-sm text-outline">no detections</div>';}
async function tick(){
 try{
  const s=await (await fetch("/api/state")).json(),c=s.cnt||{},a=c.unknown||0,off=/disconnected/.test(s.status);
  window.updateLane(s);
  if(s.no_faces)$("reg").style.display="none";
  $("st").textContent=$("hs").textContent=s.status.toUpperCase();
  $("cs").textContent=off?"Camera Offline":"Camera Online";$("cd").className="w-2 h-2 rounded-full "+(off?"bg-error":"bg-secondary");
  for(const [k,i] of [["person","n1"],["vehicle","n2"],["plate","n3"],["known","n4"],["unknown","n5"]])$(i).textContent=c[k]||0;
  $("n6").textContent=$("bd").textContent=$("bl").textContent=a;$("bd").style.display=a?"":"none";$("ab").textContent="Alerts ("+a+")";
  const u=s.events.find(e=>e.text==="UNKNOWN"),show=a>0&&a!==ack;
  $("ban").classList.toggle("hidden",!show);$("ban").classList.toggle("flex",show);$("bt").textContent=u?"Last seen "+u.time:"";
  $("fl").innerHTML=s.faces.length?s.faces.map(n=>`<div class="flex items-center justify-between p-2 rounded-lg bg-surface-container-low"><span class="text-label-lg text-primary truncate">${esc(n)}</span><button data-n="${esc(n)}" onclick="del(this.dataset.n)" class="px-2 py-0.5 rounded bg-error-container text-on-error-container text-label-sm">Delete</button></div>`).join(""):'<div class="text-body-sm text-outline">registered: none</div>';
  $("ov").style.display=s.scan?"flex":"none";
  if(s.msg[0]!==lm){lm=s.msg[0];$("fm").textContent=s.msg[1];}
  if(s.plate&&s.plate.id!==lp){lp=s.plate.id;
   $("pi").src="/img/plate?"+lp;$("pi").classList.remove("hidden");
   $("pt").textContent=s.plate.text||"UNREAD";}
  if(s.plate){
    const p=s.plate;
    $("pm").textContent=p.time+(p.conf_source==="ocr"?
      " // OCR "+p.conf+" · "+p.reads+(p.reads===1?" read":" reads")+" · detector "+Math.round(100*p.detector_conf)+"%":
      " // detector "+p.conf);
  }
  if(!s.plate&&lp!==-1){lp=-1;$("pi").classList.add("hidden");$("pt").textContent="-- -- ----";$("pm").textContent="no plate yet";}
  const top=s.events.length?s.events[0].id:-1;
  if(top!==last){last=top;evs=s.events;draw();}
 }catch(e){}
}
async function del(n){if(!confirm("Delete "+n+"?"))return;
 $("fm").textContent=await (await fetch("/faces/delete?name="+encodeURIComponent(n),{method:"POST"})).text();}
async function clr(){if(confirm("Clear all registered faces?"))fetch("/faces/clear",{method:"POST"});}
async function reg(){const n=$("fn").value.trim();
 if(!n){$("fm").textContent="type a name first";return;}
 $("fm").textContent=await (await fetch("/faces/register?name="+encodeURIComponent(n),{method:"POST"})).text();}
$("f").onchange=e=>{file=e.target.files[0];if(!file)return;
 const u=URL.createObjectURL(file);
 $("pv").innerHTML=/(mp4|avi|mov|mkv)$/i.test(file.name)?`<video src="${u}" muted controls></video>`:`<img src="${u}" alt="">`;
 $("sc").classList.remove("hidden");};
$("sc").onclick=async()=>{if(!file)return;
 $("st").textContent="SCANNING "+file.name+"...";
 try{const r=await fetch("/upload?name="+encodeURIComponent(file.name),{method:"POST",body:file});
  if(!r.ok)alert("Upload failed: "+await r.text());}
 catch(_){alert("Upload rejected (jpg/png/bmp/mp4/avi/mov/mkv only, max 500 MB)");}};
async function vid(){
 try{const r=await fetch("/frame.jpg?"+Date.now());
  if(r.ok){const i=$("v"),o=i.src;i.src=URL.createObjectURL(await r.blob());if(o.startsWith("blob:"))URL.revokeObjectURL(o);}}
 catch(e){}
 setTimeout(vid,55);}
vid();
setInterval(tick,600);tick();
</script></body></html>"""


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpg, self.status, self.ms = None, "starting", 0
        self.events, self.imgs, self.plate = [], {}, None
        self.zone = load_zone(load_profile(), live=True)
        self.active_plates = []
        self.preview_fps = 0.0
        self.debug = {}
        self.nid, self.save = 0, False
        self.src, self.cam, self.label = None, "", "CAMERA"
        self.cnt = {}

    def add(self, d, img):
        if img.size == 0:
            return
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return
        text = d.extra.get("plate_text") or d.extra.get("text") or ""
        k = d.kind
        if k == "face":
            k = "known" if d.extra.get("known") else "unknown" if text == "UNKNOWN" else "face"
        with self.lock:
            self.cnt[k] = self.cnt.get(k, 0) + 1
            self.nid += 1
            ev = dict(id=self.nid, kind=d.kind, label=d.label, text=text,
                      time=time.strftime("%H:%M:%S"), **scores(d))
            self.imgs[self.nid] = buf.tobytes()
            self.events.insert(0, ev)
            for old in self.events[MAX_EVENTS:]:
                self.imgs.pop(old["id"], None)
            del self.events[MAX_EVENTS:]
            if d.kind == "plate" and (text or not (self.plate and self.plate["text"])):
                self.imgs["plate"] = self.imgs[self.nid]
                self.plate = ev

S = State()
S.enroll, S.still, S.msg = None, False, (0, "")


def say(t):
    S.msg = (S.msg[0] + 1, t)
G = Gallery()
S.last = None
S.scan = False
S.no_faces = False
S.reader = None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # Browsers cancel an in-flight JPEG when the page is reloaded.
            self.close_connection = True

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/":
            self.send(PAGE.encode(), "text/html; charset=utf-8")
        elif p == "/api/state":
            with S.lock:
                body = json.dumps(dict(status=S.status, plate=current_plate(S.plate, S.active_plates), active_plates=S.active_plates, events=list(S.events), scan=S.scan, msg=S.msg,
                                       no_faces=S.no_faces, zone=S.zone, diagnostics=S.debug, stream=S.reader.health.report() if S.reader else {}, preview_fps=S.preview_fps, cnt=S.cnt, faces=list(dict.fromkeys(list(G.names)))))
            self.send(body.encode(), "application/json")
        elif p.startswith("/img/"):
            k = p[5:]
            with S.lock:
                b = S.imgs.get(k if k == "plate" else int(k) if k.isdigit() else -1)
            self.send(b or b"", "image/jpeg", 200 if b else 404)
        elif p.startswith("/static/"):
            f = Path(__file__).resolve().parents[1] / "static" / Path(p).name
            b = f.read_bytes() if f.is_file() else None
            self.send(b or b"", "font/woff2" if f.suffix == ".woff2" else "text/javascript", 200 if b else 404)
        elif p == "/frame.jpg":
            b = S.jpg
            self.send(b or b"", "image/jpeg", 200 if b else 404)
        elif p == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            try:
                while True:
                    b = S.jpg
                    if b:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(b))
                        self.wfile.write(b + b"\r\n")
                    time.sleep(0.04)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError) as e:
                print(time.strftime("%H:%M:%S"), "stream closed:", repr(e))
        else:
            self.send(b"", "text/plain", 404)

    def do_POST(self):
        u = urlparse(self.path)
        if S.no_faces and u.path.startswith("/faces/"):
            return self.send(b"Face registry disabled for plate tests", "text/plain", 409)
        if u.path == "/api/zone":
            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= 1024 or self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected a small JSON zone")
                value = json.loads(self.rfile.read(n))
                with S.lock:
                    S.zone = save_zone(value)
                if S.still and S.reader:
                    with S.reader.lock:
                        S.reader.seq += 1
            except ValueError as e:
                return self.send(str(e).encode(), "text/plain", 400)
            except OSError:
                return self.send(b"Unable to save lane", "text/plain", 500)
        elif u.path == "/save":
            S.save = True
        elif u.path == "/faces/clear":
            G.clear()
        elif u.path == "/faces/delete":
            name = re.sub(r"[^\w\- ]", "_", parse_qs(u.query).get("name", [""])[0].strip())[:40]
            return self.send(f"deleted {G.remove(name)} saved angle(s) of {name}".encode(), "text/plain")
        elif u.path == "/faces/register":
            name = re.sub(r"[^\w\- ]", "_", parse_qs(u.query).get("name", [""])[0].strip())[:40]
            fr, fs = S.last or (None, [])
            if not name:
                return self.send(b"type a name first", "text/plain")
            if not S.still:
                S.enroll = dict(name=name, shots=G.enroll["shots"], saved=0, why={}, end=time.time() + G.enroll.get("timeout", 60))
                return self.send(f"enrolling {name}: look at the camera and slowly turn your head".encode(), "text/plain")
            if not fs:
                return self.send(b"no face in the current image", "text/plain")
            f = max(fs, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            why = G.try_add(name, f, fr)
            return self.send((f"not saved: {why}" if why else f"saved angle {G.names.count(name)} for {name}").encode(), "text/plain")
        elif u.path == "/camera":
            S.src = S.cam
        elif u.path == "/upload":
            n = int(self.headers.get("Content-Length") or 0)
            name = re.sub(r"[^\w.\-]", "_", Path(parse_qs(u.query).get("name", [""])[0]).name)
            if Path(name).suffix.lower() not in OK_EXT or not 0 < n <= MAX_UP:
                return self.send(b"unsupported file type or size", "text/plain", 400)
            UP.mkdir(parents=True, exist_ok=True)
            dst = UP / f"{int(time.time())}_{name}"
            with open(dst, "wb") as f:
                while n:
                    b = self.rfile.read(min(1 << 20, n))
                    if not b:
                        break
                    f.write(b)
                    n -= len(b)
            S.src = str(dst)
        self.send(b"ok", "text/plain")


class Reader(threading.Thread):
    """Keeps only the newest camera frame, so the display never lags."""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url = int(url) if str(url).isdigit() else url
        self.frame, self.lock = None, threading.Lock()
        self.stop, self.ok = False, False
        self.motion = None
        self.seq = self.seen = 0
        self.sync = False
        self.health = StreamHealth()
        self.replay_all = False
        self.published = -1
        self.clip_frame = 0
        self.clip_fps = 25

    def run(self):
        while not self.stop:
            url = self.url
            if url is None:  # no camera: wait for an uploaded file
                self.ok = False
                time.sleep(0.2)
                continue
            local = self.sync = Path(str(url)).is_file()
            if local and Path(str(url)).suffix.lower() in IMG:
                with self.lock:
                    self.frame = cv2.imread(str(url))
                    self.seq += 1
                self.ok = self.frame is not None
                while not self.stop and self.url == url:
                    time.sleep(0.1)
                continue
            network = isinstance(url, str) and not local
            if network:
                tmo = settings.camera_timeout_ms
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG,
                                       [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, tmo, cv2.CAP_PROP_READ_TIMEOUT_MSEC, tmo])
            else:
                cap = cv2.VideoCapture(url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                cap.release()
                if network:
                    self.health.open_failures += 1
                self.ok = False
                time.sleep(1)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            if self.replay_all and local:
                self.clip_frame, self.clip_fps = 0, fps if fps > 0 else 25
            while not self.stop and self.url == url:
                ok, f = self.health.read(cap) if network else cap.read()
                if not ok:
                    if self.motion:
                        self.motion.clear()
                    self.ok = local  # a file just ended: play it again
                    break
                with self.lock:
                    if url != self.url:
                        break
                    if self.replay_all and local:
                        self.clip_frame += 1
                    self.frame = f
                    self.seq += 1
                    self.ok = True
                    if self.motion and not local:
                        self.motion.offer(f, self.seq)
                if local:  # file: hold until the AI has seen this frame, then skip ahead to stay in real time
                    if self.replay_all:
                        while self.published < self.seq and not self.stop and self.url == url:
                            time.sleep(0.02)
                        continue
                    t = time.time()
                    while self.seen < self.seq and not self.stop and self.url == url and time.time() - t < 15:
                        time.sleep(0.02)
                    for _ in range(int((time.time() - t) * fps)):
                        cap.grab()
            cap.release()
            if not local and not self.ok:
                time.sleep(0.25)
            if self.replay_all and local:
                while not self.stop and self.url == url:
                    time.sleep(.1)

    def get(self):
        with self.lock:
            return self.frame, self.seq


class Detector(threading.Thread):
    """Runs AI in the background on the latest frame."""

    def __init__(self, reader, no_faces=False):
        super().__init__(daemon=True)
        self.reader, self.stop = reader, False
        self.pipe = Pipeline()
        self.reset_pending, self.last_seq = False, -1
        self.faces = None if no_faces else FaceEngine()
        self.out, self.ms = ([], None, 0, {}, None), 0

    def run(self):
        motion = MotionWorker(self.pipe, S, self.reader)
        if motion.options["enabled"] and self.pipe.reader is not None and self.pipe.cfg.tracking_enabled:
            self.reader.motion = motion
            motion.start()
        while not self.stop:
            with self.reader.lock:
                seq = self.reader.seq
                source = self.reader.url
                f = self.reader.frame
            if f is None:
                time.sleep(0.05)
                continue
            if seq == self.last_seq:  # same frame as last time: never count a frame twice
                time.sleep(0.01)
                continue
            self.last_seq = seq
            if self.reset_pending:  # source changed: forget old tracks / plate votes
                self.reset_pending = False
                self.pipe.reset()
            t = time.time()
            still = self.reader.sync and Path(str(self.reader.url)).suffix.lower() in IMG
            try:
                self.pipe.set_zone(S.zone)
                dets = [] if S.enroll and not still else self.pipe.analyse(f, tracking=not still, live=not self.reader.sync)
            except Exception:
                traceback.print_exc()
                dets = []
            for p in dets:
                if p.kind == "plate" and p.extra.get("plate_text"):
                    p.extra["text"] = p.extra["plate_text"]  # text is shown only once the plate is confirmed
            # ignore weak face hits (e.g. animals); threshold comes from settings.face_min_score
            fmin = float(getattr(settings, "face_min_score", 0.6))
            fs = [x for x in self.faces.faces(f) if x.score >= fmin] if self.faces else []
            S.last, S.still = (f, fs), still
            en = S.enroll
            if en and not still:
                done, m = G.enroll_step(en, fs, f, time.time())
                say(m)
                if done:
                    S.enroll = None
            for x in fs:
                n, sim = G.match(x.emb)
                dets.append(Detection("face", "face", sim if G.names else x.score, x.bbox,
                                      extra={"text": (n or "UNKNOWN") if G.names else "FACE", "known": n is not None}))
            if source != self.reader.url or self.reset_pending:
                continue
            debug = self.pipe.diagnostics
            if self.reader.replay_all and self.reader.sync and not still:
                debug = {**debug, "clip_frame": self.reader.clip_frame}
            S.debug = debug
            best = {i: self.pipe.best_plate(d) for i, d in enumerate(dets) if d.kind == "plate"}
            self.out = (dets, gray(f) if dets and not self.reader.sync else None, t, best, f)
            self.ms = int((time.time() - t) * 1000)
            self.reader.seen = seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=settings.camera_url if settings.camera_url.startswith("rtsp") else settings.camera_url.rstrip("/") + "/video",
                    help="phone URL, .../video stream, RTSP, or 0 for laptop webcam")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-camera", action="store_true", help="start without a camera (upload testing only)")
    ap.add_argument("--no-faces", action="store_true", help="plate testing without loading face weights")
    ap.add_argument("--every-frame", action="store_true", help="process uploaded clips once without skipping frames")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser automatically")
    a = ap.parse_args()
    S.no_faces = a.no_faces

    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) - 2)))
    reader = Reader(None if a.no_camera else a.url)
    S.cam = int(a.url) if str(a.url).isdigit() else a.url  # "Live Camera" button still works later
    S.reader = reader
    reader.replay_all = a.every_frame
    reader.start()
    detector = Detector(reader, no_faces=a.no_faces)
    detector.start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://localhost:{a.port}"
    print(f"Live view running at {url}  (Ctrl+C = quit)")
    if not a.no_browser:
        webbrowser.open(url)

    last = {}
    rate, rendered, announced = PreviewRate(), None, None
    display = PlateDisplay()
    try:
        while True:
            if S.src:
                S.active_plates = []
                display = PlateDisplay()
                rate = PreviewRate()
                with reader.lock:
                    reader.url, S.src = S.src, None
                    reader.frame = None
                    if reader.motion:
                        reader.motion.clear()
                    reader.health = StreamHealth()
                    detector.reset_pending = True
                S.jpg = None
                S.label = "CAMERA" if reader.url == S.cam else Path(reader.url).name.split("_", 1)[-1]
                last.clear()
                with S.lock:
                    S.events.clear()
                    S.imgs.clear()
                    S.plate = None
                    S.cnt = {}
                detector.out = ([], None, 0, {}, None)
                S.debug = {}
                S.last = None
                S.scan = Path(str(reader.url)).is_file()
                S.enroll = None
            if reader.replay_all and reader.sync and reader.published == reader.seq and not S.save:
                time.sleep(0.03)
                continue
            frame, seq = reader.get()
            if frame is None:
                if reader.url is None:
                    S.status = "camera disconnected - upload a file to scan"
                elif not reader.ok:
                    S.status = "camera disconnected - reconnecting"
                else:
                    S.status = "waiting for first frame"
                time.sleep(0.03)
                continue
            if reader.sync and reader.seen < reader.seq:  # uploaded file: show a frame only with its own boxes
                S.status = f"scanning {S.label}..."
                time.sleep(0.02)
                continue
            result = detector.out
            keyframe = (seq, result[2], reader.ok)
            moving = reader.motion.drain() if reader.motion else []
            if keyframe == rendered and not S.save and not moving:
                time.sleep(0.008)
                continue
            rendered = keyframe
            observed, ref, t0, best, source_frame = result
            dets = overlay(observed, ref, t0, frame, not reader.sync)
            online = reader.ok or reader.sync
            if online:
                dets = display.update(frame, dets, observed, source_frame, t0, time.monotonic(), moving)
                active = display.active
            else:
                # A stream outage freezes the last image. Keep visual references,
                # never count the frozen frame or report live vehicles from it.
                dets = display.frozen()
                active = []
                detector.reset_pending = True
                detector.out = ([], None, 0, {}, None)
            view, sx, sy = preview(frame, not reader.sync)
            replay = reader.replay_all and reader.sync and Path(str(reader.url)).suffix.lower() not in IMG
            # Frame-by-frame inference may take longer than the recorded passage.
            now = reader.clip_frame / reader.clip_fps if replay else time.time()
            draw(view, dets, sx, sy, show_score=True)
            still = reader.sync and Path(str(reader.url)).suffix.lower() in IMG
            # Never crop an old detection out of the new preview.
            if not online:
                cv2.rectangle(view, (0, 0), (view.shape[1], 34), (15, 45, 150), -1)
                cv2.putText(view, "RECONNECTING - LAST FRAME", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
            events = observed if online and t0 != announced else []
            main_count = len(events)
            if moving and online:
                events = events + [item.detection for item in moving]
            if reader.motion and not reader.sync:
                S.debug = {**S.debug, "motion": reader.motion.stats}
            for index, d in fresh_events(events, active, frame, last, now, settings.cooldown_seconds, still):
                if index >= main_count:
                    # Evidence comes from the capture, even after the vehicle exits.
                    S.add(d, moving[index - main_count].evidence)
                    continue
                picture = best.get(index)
                if picture is None:
                    picture = crop(source_frame, d.bbox, 0.1)
                S.add(d, picture)
            announced = t0
            if not online:
                S.save = False
                st = "camera disconnected - reconnecting"
            elif frame[::16, ::16].mean() < 15:
                st = "image too dark / camera covered"
            else:
                st = f"{S.label} | AI: {detector.ms} ms/frame | {detector.pipe.timings} | detections: {len(dets)}"

            ok, buf = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 80 if not reader.sync else 92])
            if S.debug.get("ocr_available") is False:
                st += " | OCR unavailable"
            rate.tick(seq)
            if not reader.sync:
                S.preview_fps = rate.fps if reader.ok else 0.0
                st += f" | preview: {S.preview_fps} fps"
            else:
                S.preview_fps = 0.0
            with S.lock:
                if ok:
                    S.jpg, S.scan = buf.tobytes(), False
                S.status, S.active_plates = st, active

            if S.save and online:
                meta, folder = save_event(frame, dets, settings.camera_id)
                print("saved", folder)
            S.save = False
            if reader.replay_all and reader.sync:
                reader.published = reader.seen
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop = detector.stop = True
        detector.join(5)
        srv.shutdown()


if __name__ == "__main__":
    main()
