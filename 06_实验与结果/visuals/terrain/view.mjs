// Local UI test. Launch an isolated Chromium profile over anonymous pipes.
// No account, network listener, dependencies or running browser are used.
import { spawn } from "node:child_process";
import { once } from "node:events";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { join, dirname, basename } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import assert from "node:assert/strict";

const dir = fileURLToPath(new URL(".",import.meta.url));
const build = join(dir,"build");
const page = pathToFileURL(join(dir,"E027-0658.html")).href;
const browser = [process.env.CHROME, "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"].find(s=>s && existsSync(s));
assert(browser,"Set CHROME to an installed Chromium browser.");
mkdirSync(build,{recursive:true});
const profile = mkdtempSync(join(build,"profile-"));
const proc = spawn(browser,["--headless","--disable-gpu","--no-first-run","--no-default-browser-check",
  "--disable-background-networking","--disable-extensions","--disable-sync","--remote-debugging-pipe",
  "--user-data-dir="+profile,"about:blank"],{windowsHide:true,stdio:["ignore","ignore","pipe","pipe","pipe"]});
let id=0, buffer="", sessionId;
const jobs = new Map(), errors = [], requests = new Set();
proc.stdio[4].setEncoding("utf8").on("data",chunk=>{
  buffer+=chunk;
  let end;
  while ((end=buffer.indexOf("\0"))>=0) {
    const msg=JSON.parse(buffer.slice(0,end));
    buffer=buffer.slice(end+1);
    if(msg.method==="Runtime.exceptionThrown") errors.push(msg.params.exceptionDetails.text);
    if(msg.method==="Network.requestWillBeSent") requests.add(msg.params.request.url);
    const done=jobs.get(msg.id);
    if(done) {jobs.delete(msg.id);done(msg);}
  }
});
proc.stderr.resume();
function cmd(method,params={},sid=sessionId) {
  return new Promise((resolve,reject)=>{
    const key=++id;
    const deadline=setTimeout(()=>reject(Error(method+" timed out")),10000);
    jobs.set(key,msg=>{
      clearTimeout(deadline);
      if (msg.error) reject(Error(method+" "+msg.error.message)); else resolve(msg.result);
    });
    proc.stdio[3].write(JSON.stringify({id:key,method,params,sessionId:sid})+"\0");
  });
}
async function js(expression) {
  const msg=await cmd("Runtime.evaluate",{expression,returnByValue:true,awaitPromise:true});
  if(msg.exceptionDetails) throw Error(msg.result.description);
  return msg.result.value;
}
const drawn=()=>js("new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve(true))))");
async function size(width,height) {
  await cmd("Emulation.setDeviceMetricsOverride",{width,height,deviceScaleFactor:1,mobile:false});
  await drawn();
}
async function shot(name) {
  const {data} = await cmd("Page.captureScreenshot",{format:"png"});
  writeFileSync(join(build,name+".png"),Buffer.from(data,"base64"));
}
async function load() {
  await cmd("Page.navigate",{url:page});
  for(let i=0;i<100;++i) {
    if(await js("location.href === "+JSON.stringify(page)+" && document.readyState === 'complete'")) {
      await drawn();
      return;
    }
    await new Promise(resolve=>setTimeout(resolve,50));
  }
  throw Error("page load timed out");
}
const click = async selector=>{
  await js("document.querySelector("+JSON.stringify(selector)+").click()");
  await drawn();
};
const value = async (id,value,type="input")=>{
  await js("(()=>{const e=document.getElementById('"+id+"');e.value="+JSON.stringify(value)+
    ";e.dispatchEvent(new Event('"+type+"'));})()");
  await drawn();
};
const text = id => js("document.getElementById('"+id+"').textContent");
const position = async id => js("document.getElementById('"+id+"').getBoundingClientRect().toJSON()");
async function pointer(start,end=start) {
  const mouse=(type,point,buttons)=>cmd("Input.dispatchMouseEvent",{
    type,button:"left",buttons,clickCount:1,x:point[0],y:point[1]});
  await mouse("mousePressed",start,1);
  if(end!==start) await mouse("mouseMoved",end,1);
  await mouse("mouseReleased",end,0);
  await drawn();
}
async function layout() {
  assert(await js("document.documentElement.scrollWidth<=document.documentElement.clientWidth"));
  const [a,b]=await Promise.all([position("map0"),position("map1")]);
  // Chromium assigns the remaining 1/64 CSS px to the second grid track.
  assert(Math.abs(a.width-b.width)<=1/64 && a.height===b.height);
  assert(await js("map0.width===map1.width && map0.height===map1.height"));
  assert(await js("[...document.querySelectorAll('.tick')].every(t=>t.getBoundingClientRect().left>0)"));
}
async function painted() {
  for(const id of ["map0","map1"]) {
    const [filled,n]=await js("(()=>{const c=document.getElementById('"+id+"'),n=c.width*c.height;"+
      "const p=c.getContext('2d').getImageData(0,0,c.width,c.height).data;"+
      "let s=0;for(let i=3;i<p.length;i+=4)s+=p[i]>0;return [s,n]})()");
    assert(filled>.1*n && filled<.95*n);
  }
}
try {
  const {targetInfos}=await cmd("Target.getTargets");
  const target=targetInfos.find(t=>t.type==="page" && t.url==="about:blank");
  ({sessionId}=await cmd("Target.attachToTarget",{targetId:target.targetId,flatten:true}));
  for(const name of ["Page","Runtime","Network"]) await cmd(name+".enable");
  await cmd("Network.emulateNetworkConditions",{offline:true,latency:0,downloadThroughput:0,uploadThroughput:0});
  await size(1420,1120);
  await load();
  await layout();
  await painted();
  await shot("desktop");
  assert.equal(await js("document.querySelector('#viewer').hidden"),false);
  assert.equal(await text("t"),"−4.272278 m");
  assert.equal(await text("p"),"−3.854217 m");
  assert.equal(await text("f"),"−3.853413 m");
  assert.equal(await text("diff"),"0.8038 mm");
  assert.equal(await js("document.querySelectorAll('#profile circle').length"),195);
  await value("pair","pf","change");
  assert.equal(await text("title0"),"稳健局部平面");
  await value("pair","tp","change");
  assert.equal(await text("title1"),"稳健局部平面");
  await click("[data-mode=error]");
  assert.equal(await text("read0"),"0.4181 m");
  assert.equal(await text("read1"),"0.4189 m");
  assert.equal(await text("legend0"),await text("legend1"));
  await shot("errors");
  const a=await position("map1");
  const x=a.x+a.width/2, y=a.y+a.height/2;
  await pointer([x,y],[x+100,y+40]);
  assert.deepEqual(await js("[az.value,pitch.value]"),["280","58"]);
  await value("ve","10");
  await value("pitch","15");
  await shot("low");
  assert.equal(await js("ve.nextElementSibling.textContent"),"10×");
  await click("#reset");
  await click("#minimum");
  assert.match(await text("ij"),/行 19 · 列 22/);
  assert.equal(await text("win"),"−2.835993 μm");
  assert.equal(await text("read0"),"−1.631 mm");
  assert.equal(await text("read1"),"−2.8360 μm");
  await shot("contrast");
  await click("#top");
  await shot("plan");
  await click("#grid");
  await click("#trace");
  await painted();

  // A plan-view projection is a square spanning the full 64 intervals.
  const plan=await position("map0");
  const cx=plan.x+plan.width/2,cy=plan.y+plan.height/2,cell=(plan.height-14)/64;
  await pointer([cx+11*cell,cy-7*cell]);
  assert.match(await text("ij"),/行 25 · 列 43/);
  await pointer([cx+31*cell,cy-7*cell]);
  assert.equal(await text("win"),"无完整窗");
  assert.equal(await text("read1"),"无完整窗");
  await value("north","32");
  await value("east","-32");
  assert.match(await text("ij"),/行 0 · 列 0/);
  await js("document.getElementById('map0').focus()");
  await cmd("Input.dispatchKeyEvent",{type:"keyDown",key:"ArrowRight",code:"ArrowRight"});
  await cmd("Input.dispatchKeyEvent",{type:"keyUp",key:"ArrowRight",code:"ArrowRight"});
  assert.match(await text("ij"),/行 0 · 列 1/);
  await click("#reset");
  await click("#zoom");
  assert.equal(await js("document.querySelectorAll('#profile circle').length"),51);
  const graph=await position("profile");
  await pointer([graph.x+34,graph.y+50],[graph.x+graph.width-12,graph.y+50]);
  assert.match(await text("ij"),/行 28 · 列 40/);
  await shot("zoom");
  await click("#origin");
  assert.equal(await text("t"),"−4.272278 m");
  for(const [width,height] of [[1280,800],[900,960],[710,1000],[320,1300],[390,1420]]) {
    await size(width,height);
    await layout();
    await painted();
  }
  await shot("mobile");
  await click("#minimum");
  await click("#top");
  await shot("narrow-plan");
  assert.deepEqual(errors,[]);
  assert.deepEqual([...requests],[page]);

  // Exercise the read-only route in two independent failure modes.
  await size(1000,880);
  await cmd("Page.addScriptToEvaluateOnNewDocument",
    {source:"HTMLCanvasElement.prototype.getContext = () => null;"});
  await load();
  assert(await js("!document.querySelector('#fallback').hidden && document.querySelector('#viewer').hidden"));
  assert.equal(await js("document.querySelectorAll('#fallback tbody tr').length"),65);
  await shot("fallback");
  await cmd("Emulation.setScriptExecutionDisabled",{value:true});
  await cmd("Page.navigate",{url:"about:blank"});
  await cmd("Page.navigate",{url:page});
  for(let tries=0;tries<100;tries++) {
    const {root} = await cmd("DOM.getDocument");
    const {nodeId}=await cmd("DOM.querySelector",{nodeId:root.nodeId,selector:"#fallback tbody tr:last-child"});
    if (nodeId>0 && (await cmd("DOM.getBoxModel",{nodeId})).model.width>0) break;
    assert(tries<99);
    await new Promise(resolve=>setTimeout(resolve,50));
  }
  await shot("no-script");
  assert.deepEqual(errors,[]);
  assert.deepEqual([...requests],[page]);
  console.log("OK: offline, rendering, pairing, rotation, sliders, grid picking, mask, profile, 2 fallbacks");
} finally {
  const exit = once(proc,"exit");
  if(proc.exitCode===null) {
    try {await cmd("Browser.close",{},null);} catch {proc.kill();}
    await exit;
  }
  assert.equal(dirname(profile), build);
  assert.match(basename(profile), /^profile-[a-zA-Z0-9]+$/);
  rmSync(profile,{force:true,recursive:true,maxRetries:4});
}
