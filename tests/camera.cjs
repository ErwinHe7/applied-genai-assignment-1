/* Test the real browser detector on Google's thumb-up reference photograph, streamed as video. */
const {chromium}=require("playwright-core");
const assert=require("node:assert/strict");
(async()=>{
 const browser=await chromium.launch({channel:"chrome",args:["--no-sandbox","--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader"]});
 try{
 const page=await browser.newPage({viewport:{width:1200,height:820}});
 const diagnostics=[];page.on("pageerror",e=>diagnostics.push(e.message));page.on("requestfailed",r=>diagnostics.push(r.url()+" "+r.failure()?.errorText));
 const picture=require("node:fs").readFileSync(process.argv[2]).toString("base64");
 await page.addInitScript(image=>{
 Object.defineProperty(navigator.mediaDevices,"getUserMedia",{value:async()=>{
 const img=new Image();img.src="data:image/jpeg;base64,"+image;await img.decode();
 const c=document.createElement("canvas");c.width=640;c.height=480;
 const ctx=c.getContext("2d"),z=Math.min(640/img.width,480/img.height),w=img.width*z,h=img.height*z;
 const draw=()=>ctx.drawImage(img,(640-w)/2,(480-h)/2,w,h);draw();setInterval(draw,80);
 return c.captureStream(12);
 }});
 },picture);
 await page.goto("http://localhost:8765/");
 await page.locator("#camera").click();
 try{await page.waitForFunction(()=>/PINCH|OPEN PALM|TRACKING/.test(document.getElementById("handstatus").textContent),null,{timeout:85000});}
 catch(e){console.log("Status:",await page.locator("#toast").textContent(),diagnostics);throw e;}
 assert(await page.locator("#tracking").isVisible());
 console.log("Real hand landmark detection passed with a reference photo streamed through the application's video path.");
 await page.locator("#camera").click();assert(!(await page.locator("#tracking").isVisible()));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
