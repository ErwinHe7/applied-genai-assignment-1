"use strict";
const $=id=>document.getElementById(id),scene=createScene($("sky"),$("stage"));
const cards=JSON.parse($("knowledge").textContent),model=JSON.parse($("weights").textContent);
const localAnalyze=OwnAlpha.build(cards,model);
const chapters=[
 ["Signal","The headline<br><em>is only the start.</em>","A local AI research desk turns a financial headline into one question worth investigating.","01 / OPENING SIGNAL","FIG. 01 · SIGNAL FIELD"],
 ["Method","Where the question<br><em>comes from.</em>","First, find a relevant desk playbook. Then use a small neural language model to write a follow-up, one word at a time.","02 / INSIDE THE MODEL","FIG. 02 · RETRIEVE / GENERATE / VERIFY"],
 ["Live desk","Read between<br><em>the lines.</em>","Try an English financial headline. Inspect the desk note, the generated question and the document you would open next.","03 / LIVE INFERENCE","FIG. 03 · READING APERTURE"],
 ["Field test","Knowing when<br><em>to pause.</em>","Thirty handwritten test headlines include unfamiliar phrasing and mixed events. Each cluster represents one test decision.","04 / EVALUATION","FIG. 04 · 24 CORRECT / 6 MISSED"],
 ["Signature","Put your name<br><em>in the signal.</em>","Type your name, then move your hand. The same particles that traced a headline now carry your signature.","05 / SIGNATURE","FIG. 05 · PARTICLE SIGNATURE"]
];
const hashes=["signal","method","desk","test","signature"];
let index=0, name="Erwin He", headline="Board approves a new stock buyback", variation=0, runId=0, timer=0;
try{name=localStorage.getItem("oa.display")||name;}catch{}
const btn=(label,action,style="")=>{const b=document.createElement("button");b.textContent=label;b.className=style;b.onclick=action;return b;};
function msg(text){$("toast").textContent=text;$("toast").style.display="block";clearTimeout(timer);timer=setTimeout(()=>$("toast").style.display="none",5800);}
function el(tag,text,cl){const n=document.createElement(tag);n.textContent=text;if(cl)n.className=cl;return n;}
function go(val){
 index=Math.max(0,Math.min(4,val));runId++;const [label,title,description,kicker,figure]=chapters[index];
 $("kicker").textContent=kicker;$("title").innerHTML=title;$("description").textContent=description;$("figure").textContent=figure;
 const box=$("controls");box.replaceChildren();$("result").hidden=true;
 $("counter").textContent="0"+(index+1)+" / 05";$("prev").disabled=index===0;$("next").disabled=index===4;
 for(const [i,b] of [...$("nav").children].entries()){b.classList.toggle("active",i===index);b.setAttribute("aria-current",i===index?"step":"false");}
 $("smallprint").textContent="";scene.change(index,name);
 if(index===0){box.append(btn("Enter the desk  ↗",()=>go(2),"primary"),btn("Start talk  →",()=>go(1),"quiet"));
 $("smallprint").textContent="Move your pointer to orbit · ← → to change scenes";}
 if(index===1){const wrap=el("div","","chips");["30 example headlines","6 playbooks","6,281 weights"].forEach(t=>wrap.append(el("span",t,"chip")));box.append(wrap,btn("Try a headline  →",()=>go(2),"primary"));$("smallprint").textContent="Reference notes are authored. Questions are generated.";}
 if(index===2){
  const label=el("label","Headline");label.htmlFor="headline";const input=el("textarea","");input.id="headline";input.maxLength=480;input.value=headline;
  input.oninput=()=>{headline=input.value;variation=0;runId++;$("result").hidden=true;};
  const run=btn("Analyze headline  ↗",()=>analyze(false),"primary");
  const sample=btn("Try mixed event",()=>{input.value="Earnings beat estimates but management cuts full-year guidance";input.oninput();analyze(false);},"quiet");
  box.append(label,input,run,sample);$("smallprint").textContent="Original teaching examples · English input";
 }
 if(index===3){for(const [v,l] of [["24 / 30","correct decisions"],["6 / 6","review cases caught"]]){
  const m=el("div","","metricbox");m.append(el("strong",v,"metric"),el("span",l));box.append(m);}
 $("smallprint").textContent="Amber = correct · Lilac = missed paraphrase";}
 if(index===4){
  const label=el("label","Presenter or team name");label.htmlFor="name";const input=el("input","");input.id="name";input.maxLength=32;input.value=name;
  input.oninput=()=>{name=input.value;scene.change(index,name);try{localStorage.setItem("oa.display",name);}catch{}};
  box.append(label,input,btn("Replay opening  ↺",()=>go(0),"quiet"));$("smallprint").textContent="Move to orbit · Pinch to draw the particles closer";
 }
 try{history.replaceState(null,"","#"+hashes[index]);}catch{}
}
async function analyze(again){
 const q=headline.trim();if(q.length<3){msg("Enter at least three characters.");return;}
 variation=again?(variation+1)%10000:0;const serial=++runId;
 const panel=$("result");panel.hidden=false;panel.replaceChildren(el("p","Reading headline…"));
 try{
 let r,mode;
 if(location.protocol==="file:"||!window.oaApi){r=localAnalyze(q,variation);mode="On-device model";}
 else{const res=await fetch("/api/analyze",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({headline:q,variation}),signal:AbortSignal.timeout(10000)});
 if(!res.ok)throw Error("API returned "+res.status);r=await res.json();mode="FastAPI · local model";}
 if(serial!==runId)return;
 panel.replaceChildren(el("div",r.source?"DESK NOTE  /  "+r.source:"REVIEW REQUEST","read-label"),el("h2",r.label),el("p",r.note),el("div",r.source?"GENERATED QUESTION":"CLARIFY THE INPUT","read-label"),el("blockquote",r.question),el("div","Open next · "+r.document,"receipt"),el("p",mode,"mono"));
 if(r.source)panel.append(btn("Generate another question",()=>analyze(true),"quiet"));
 }catch(error){if(serial===runId)panel.replaceChildren(el("p","Analysis could not finish. "+error.message),btn("Retry",()=>analyze(false)));}
}
chapters.forEach((c,i)=>$("nav").append(btn(c[0],()=>go(i))));
$("prev").onclick=()=>go(index-1);$("next").onclick=()=>go(index+1);
document.querySelector(".wordmark").onclick=e=>{e.preventDefault();go(0);};
document.onkeydown=e=>{if(/INPUT|TEXTAREA/.test(e.target.tagName))return;if(e.key==="ArrowRight")go(index+1);if(e.key==="ArrowLeft")go(index-1);};
$("full").onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();}catch{msg("Use the browser’s full-screen control.");}};
go(Math.max(0,hashes.indexOf(location.hash.slice(1))));
if(location.protocol!=="file:")fetch("/health",{signal:AbortSignal.timeout(2500)}).then(r=>r.json()).then(v=>{window.oaApi=v.model==="OwnAlpha CNLM-20";}).catch(()=>{});
const TRACKER="https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const TASK="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const edges=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
let detector=null,stream=null,cameraOn=false,busy=false,frameId=0,trail=[],lastSwipe=-2000,lastTime=-1,seen=0;
const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
function stopCamera(){cameraOn=false;cancelAnimationFrame(frameId);stream?.getTracks().forEach(t=>t.stop());stream=null;$("video").srcObject=null;scene.setTracking(false);$("tracking").hidden=true;$("camera").classList.remove("on");$("camera").lastElementChild.textContent="Enable hand tracking";trail=[];lastTime=-1;}
function track(time){
 if(!cameraOn)return;
 const vid=$("video");
 try{if(vid.readyState>=2&&vid.currentTime!==lastTime&&time-seen>38){
 lastTime=vid.currentTime;seen=time;
 const hand=detector.detectForVideo(vid,time).landmarks[0],ink=$("skeleton").getContext("2d");ink.clearRect(0,0,240,180);
 if(hand){
  const width=Math.max(.03,distance(hand[5],hand[17])),gap=distance(hand[4],hand[8])/width;
  const x=1-hand[9].x,y=hand[9].y,open=[8,12,16,20].filter(n=>distance(hand[n],hand[0])>1.12*distance(hand[n-2],hand[0])).length>=3;
  scene.setTracking(true);scene.aim((x-.5)*2.5,(y-.5)*2.4,Math.max(.65,Math.min(1.3,.66+gap*.34)));
  ink.strokeStyle="#f8be95";ink.lineWidth=1.8;
  for(const [a,b] of edges){ink.beginPath();ink.moveTo(hand[a].x*240,hand[a].y*180);ink.lineTo(hand[b].x*240,hand[b].y*180);ink.stroke();}
  ink.fillStyle="#f7eee6";for(const p of hand){ink.beginPath();ink.arc(p.x*240,p.y*180,2.1,0,Math.PI*2);ink.fill();}
  $("handstatus").textContent=gap<.4?"PINCH · GATHER":open?"OPEN PALM · SWIPE":"TRACKING · ORBIT";
  if(open&&gap>.45&&time-lastSwipe>1050){trail.push([time,x]);trail=trail.filter(v=>time-v[0]<460);
   const delta=x-trail[0][1];if(trail.length>=4&&Math.abs(delta)>.24){go(index+(delta<0?1:-1));trail=[];lastSwipe=time;}}
  else trail=[];
 }else{scene.setTracking(false);trail=[];$("handstatus").textContent="Looking for hand";}
 }}catch(e){stopCamera();msg("Tracking stopped. Enable it again or use the arrow keys.");return;}
 frameId=requestAnimationFrame(track);
}
$("camera").onclick=async()=>{
 if(busy)return;if(cameraOn){stopCamera();return;}busy=true;$("camera").disabled=true;
 try{
 if(!navigator.mediaDevices?.getUserMedia)throw Error("Open on localhost or HTTPS to enable the camera.");
 $("camera").lastElementChild.textContent="Starting camera…";
 stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:"user",width:{ideal:640},height:{ideal:480}},audio:false});
 if(!detector){
  $("camera").lastElementChild.textContent="Loading hand model…";
  const {FilesetResolver,HandLandmarker}=await import(TRACKER+"/vision_bundle.mjs");
  const files=await FilesetResolver.forVisionTasks(TRACKER+"/wasm");
  detector=await HandLandmarker.createFromOptions(files,{baseOptions:{modelAssetPath:TASK,delegate:"CPU"},runningMode:"VIDEO",numHands:1});
 }
 $("video").srcObject=stream;await $("video").play();cameraOn=true;$("tracking").hidden=false;
 $("camera").classList.add("on");$("camera").lastElementChild.textContent="Stop tracking";frameId=requestAnimationFrame(track);
 msg("Move to orbit. Pinch to gather. Swipe an open palm left for the next chapter.");
 }catch(e){stopCamera();msg(e.name==="NotAllowedError"?"Camera permission was denied. Use the pointer and arrow keys.":"Camera unavailable. Check webcam and internet, or use the pointer. "+e.message);}
 finally{busy=false;$("camera").disabled=false;}
};
window.addEventListener("pagehide",stopCamera);
