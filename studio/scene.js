function createScene(canvas,stage){
 const ctx=canvas.getContext("2d"),tau=Math.PI*2,count=5200,reduce=matchMedia("(prefers-reduced-motion: reduce)").matches;
 let seed=95321;const rng=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
 const points=Array.from({length:count},()=>({u:rng(),v:rng(),q:rng(),s:rng(),x:0,y:0,z:0}));
 const stars=Array.from({length:150},()=>[rng(),rng(),rng()]);
 const hues=["#ffebc7","#ffc99d","#f0a392","#c893bc","#ac97d9","#cbbde0"];
 let current=0,targets=[],size=1,yaw=0,pitch=0,xTo=0,yTo=0,scaleTo=1,tracking=false,first=true,w=0,h=0;
 function resize(){w=stage.clientWidth;h=stage.clientHeight;const d=Math.min(devicePixelRatio||1,1.6);canvas.width=w*d;canvas.height=h*d;ctx.setTransform(d,0,0,d,0,0);}
 new ResizeObserver(resize).observe(stage);resize();
 function signature(name){
   const layer=document.createElement("canvas");layer.width=920;layer.height=240;
   const ink=layer.getContext("2d",{willReadFrequently:true});let font=152;
   const value=name.trim()||"OwnAlpha";ink.font="bold "+font+"px Georgia, serif";
   font=Math.min(font,Math.floor(font*850/Math.max(1,ink.measureText(value).width)));
   ink.font="bold "+font+"px Georgia, serif";ink.textAlign="center";ink.textBaseline="middle";ink.fillStyle="white";ink.fillText(value,460,120);
   const raw=ink.getImageData(0,0,920,240).data,samples=[];
   for(let y=0;y<240;y+=2)for(let x=0;x<920;x+=2)if(raw[(y*920+x)*4+3]>100)samples.push([(x-460)/350,(120-y)/350]);
   return points.map(p=>{const v=samples[Math.floor(p.u*samples.length)]||[0,0];return [v[0],v[1],(p.q-.5)*.07];});
 }
 function change(index,name){current=index;
   targets=index===4?signature(name):points.map((p,i)=>{
     const a=p.u*tau,b=p.v*tau;
     if(index===0){const lane=(i%23-11)/11,t=a,r=.82+.15*Math.sin(3*t+.9)+.11*lane+.035*(p.q-.5);
       return [r*Math.cos(t),.51*Math.sin(t*2+.45)+.22*lane+.10*Math.sin(t*3+lane),r*Math.sin(t)];}
     if(index===1){const arm=i%3,t=p.u*5.9-2.95,rad=.30+.08*(p.v-.5);
       return [t*.37,rad*Math.cos(t*2.1+arm*tau/3)+.23*Math.sin(t),rad*Math.sin(t*2.1+arm*tau/3)];}
     if(index===2){const r=.50+.45*p.v;return [r*Math.cos(a),r*Math.sin(a)*.84,.22*Math.sin(3*a+p.v*3)+(p.q-.5)*.18];}
     const k=i%30,col=k%6,row=Math.floor(k/6),j=.09*Math.sqrt(p.v);
     return [(col-2.5)*.36+j*Math.cos(a),(2-row)*.32+j*Math.sin(a),.07*Math.sin(b)];});
   xTo=0;yTo=0;scaleTo=1;
 }
 function aim(x,y,scale){xTo=Math.max(-1,Math.min(1,x));yTo=Math.max(-1,Math.min(1,y));scaleTo=scale||1;}
 stage.onpointermove=e=>{if(!tracking){const r=stage.getBoundingClientRect();aim((e.clientX-r.left)/r.width*2-1,(e.clientY-r.top)/r.height*2-1,1);}};
 stage.onpointerleave=()=>{if(!tracking)aim(0,0,1);};change(0,"");
 function frame(ms){
   if(!w||!h){requestAnimationFrame(frame);return;}
   const t=reduce?0:ms*.00013; yaw+=(xTo-yaw)*.075;pitch+=(yTo-pitch)*.075;size+=(scaleTo-size)*.08;
   ctx.clearRect(0,0,w,h);const cx=w*.5,cy=h*.49,m=Math.min(w*.36,h*.48)*size;
   for(const [x,y,v] of stars){ctx.globalAlpha=.12+.38*v;ctx.fillStyle="#d4badc";ctx.fillRect(x*w,y*h,1,1);}
   ctx.globalAlpha=.65;ctx.strokeStyle="#80677c";ctx.lineWidth=.6;
   for(let j=0;j<2;j++){ctx.save();ctx.translate(cx,cy);ctx.rotate(-.38+j*.91);ctx.beginPath();ctx.setLineDash(j?[2,8]:[1,6]);ctx.ellipse(0,0,m*1.26,m*(j?.62:.41),0,0,tau);ctx.stroke();ctx.restore();}
   const turn=current===0?-.44+.27*Math.sin(t)+yaw*.85:current===4?yaw*.24:yaw*.52;
   const tilt=current===0?.30+.12*Math.cos(t*.8)+pitch*.45:pitch*.32;
   const co=Math.cos(turn),si=Math.sin(turn),ct=Math.cos(tilt),st=Math.sin(tilt),ease=first||reduce?1:.075;
   if(current===0){
     ctx.save();ctx.globalCompositeOperation="screen";ctx.lineWidth=.85;ctx.shadowBlur=6;ctx.shadowColor="#e6a6a6";
     for(let k=-9;k<=9;k++){const lane=k/9;ctx.beginPath();
       for(let j=0;j<=200;j++){const a=j*tau/200,r=.82+.15*Math.sin(3*a+.9)+.11*lane;
         const xx=r*Math.cos(a),yy=.51*Math.sin(2*a+.45)+.22*lane+.10*Math.sin(3*a+lane),zz=r*Math.sin(a);
         const zx=-xx*si+zz*co,dep=yy*st+zx*ct,f=3.8/(3.8-dep);
         const px=cx+(xx*co+zz*si)*m*f,py=cy-(yy*ct-zx*st)*m*f;
         if(j===0)ctx.moveTo(px,py);else ctx.lineTo(px,py);}
       ctx.globalAlpha=.18+Math.abs(lane)*.15;ctx.strokeStyle=k<0?"#e2a3ba":"#facda5";ctx.stroke();}
     ctx.restore();}
   for(let i=0;i<count;i++){const p=points[i],tar=targets[i];p.x+=(tar[0]-p.x)*ease;p.y+=(tar[1]-p.y)*ease;p.z+=(tar[2]-p.z)*ease;
     const x=p.x*co+p.z*si,z=-p.x*si+p.z*co,y=p.y*ct-z*st,depth=p.y*st+z*ct;
     const f=3.8/(3.8-depth),px=cx+x*m*f,py=cy-y*m*f;
     const tint=current===3?(i%30<24?1:4):Math.min(5,Math.floor((.5+.49*Math.sin(p.u*tau+.9))*5+p.s*.85));
     const radius=(.52+p.s*.88)*f*Math.max(.72,Math.min(1.35,w/750));
     ctx.fillStyle=hues[tint];ctx.globalAlpha=Math.min(.96,.31+.32*p.s+.26*(depth+1)/2);
     ctx.fillRect(px,py,radius*(current===4?1.8:1.5),radius*(current===4?1.8:1.5));
     if(p.s>.955){ctx.globalAlpha=.10;ctx.fillRect(px-radius,py-radius,radius*3,radius*3);}
   }
   ctx.globalAlpha=1;first=false;requestAnimationFrame(frame);
 }
 requestAnimationFrame(frame);return {change,aim,setTracking(v){tracking=v;if(!v)aim(0,0,1);}};
}
