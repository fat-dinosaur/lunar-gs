(() => {
"use strict";
const el = id => document.getElementById(id);
const maps = [el("map0"), el("map1")];
const contexts = maps.map(c => c.getContext("2d"));
if (contexts.some(c => !c)) return;
const data = JSON.parse(el("payload").textContent);
const n = 65, size = n*n, step = data.meta.grid.step_m;
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const number = (value, digits) => {
  const s = Math.abs(value).toFixed(digits);
  if (value !== 0 && +s === 0) return value.toExponential(2).replace("-","−");
  return (value < 0 ? "−" : "") + s;
};
const coord = i => String(step*i).replace("-", "−");
const heights = {
  t: data.t, p: data.t.map((v,k) => v + data.ep[k]),
  f: data.t.map((v,k) => v + data.ef[k])
};
const changes = data.ef.map((v,k) => 1000*(v - data.ep[k]));
const minima = data.w.indexOf(Math.min(...data.w));
const defaults = {az:328, pitch:44, ve:3, row:data.meta.grid.profile_row, col:28,
                  mode:"height", pair:"tf", zoom:false, trace:true, grid:true};
const view = {...defaults};
const names = {t:"模拟真形", p:"稳健局部平面", f:"全数据法"};
const messages = {
  height:["去面高程", "两图共用高程色标。细线间距 12 m，亮线标出当前剖面。"],
  error:["误差着色 · 高度为各自估计", "估计减真形，扣除整景平面。蓝色偏低，橙色偏高。"],
  change:["两图均以真形为底", "左图是去面高程差，右图是窗口加数。色标单位不同，灰边无完整窗。"]
};

// The colour lookup table and CSS ramp share the exact same RGB stops.
function scale(lo, hi, ticks, title, unit, digits, colors) {
  const stops = colors.split(" ").map(c => c.match(/../g).map(v => parseInt(v,16)));
  const lut = new Uint8ClampedArray(4097*3);
  for (let k = 0; k <= 4096; ++k) {
    const t = k/4096 * (stops.length-1), a = Math.min(Math.floor(t),stops.length-2);
    for (let j=0;j<3;++j) lut[3*k+j] = stops[a][j] + (t-a)*(stops[a+1][j]-stops[a][j]);
  }
  return {lo, hi, ticks, title, unit, digits, colors, lut};
}
const blueOrange = "195281 4c90b5 8bc5d4 cbe4e5 f8f4e9 f3d1a3 e7955f c35332 842d2c";
const elevation = scale(-4.5, 1.5, [-4.5,-3,-1.5,0,1.5], "去面高程", "m", 4,
  "233565 204d80 166d90 118d94 38ad9f 81cfb4 c4dec0 f1d394 dc814c");
const error = scale(-1.8, 1.8, [-1.8,-.9,0,.9,1.8], "去面误差", "m", 4, blueOrange);
const delta = scale(-90,90,[-90,-45,0,45,90],"全 − 平","mm",3, blueOrange);
const contribution = scale(-3,3,[-3,-1.5,0,1.5,3],"窗贡献","μm",4,
  "473267 72599e a791bc d4c7dc f7f5ef d1e6ce 8fc1a3 35987f 066658");
const windows = Array.from({length:size}, (_,k) => {
  const r = Math.floor(k/n), c = k%n;
  return r<2 || r>62 || c<2 || c>62 ? NaN : data.w[(r-2)*61+c-2];
});
function layers() {
  if (view.mode==="height") return Array.from(view.pair, k =>
    [names[k],heights[k],heights[k],elevation]);
  if (view.mode==="error") return [
    ["稳健平面误差",heights.p,data.ep,error],["全数据法误差",heights.f,data.ef,error]];
  return [["全数据法 − 稳健平面",heights.t,changes,delta],
          ["对 ΔB 的贡献",heights.t,windows,contribution]];
}
function legend(s) {
  const ramp = s.colors.split(" ").map(c => "#"+c).join(",");
  const ticks = s.ticks.map(t => '<span class="tick" style="left:' +
    (100*(t-s.lo)/(s.hi-s.lo)) + '%">' + String(t).replace("-","−") + '</span>').join("");
  return '<span>'+s.title+' / '+s.unit+'</span><div class="scale">' +
    '<div class="ramp" style="background:linear-gradient(to right,'+ramp+')"></div>' + ticks +
    '</div>' + (s===contribution ? '<span><i class="grey"></i>无窗</span>' : '');
}

// E = 1.5 (j−32), N = 1.5 (32−i). Camera depth grows towards the observer.
// Scale and clipping bounds are computed once for all three sets of vertices.
function camera() {
  const dpr = clamp(window.devicePixelRatio,1.5,2);
  const w = Math.round(maps[0].clientWidth*dpr), h = Math.round(maps[0].clientHeight*dpr);
  const az = view.az*Math.PI/180, pitch = view.pitch*Math.PI/180;
  const sa = Math.sin(az), ca = Math.cos(az), sp = Math.sin(pitch), cp = Math.cos(pitch);
  const x = new Float64Array(size), forward = new Float64Array(size);
  let ymin = Infinity, ymax = -Infinity;
  for(let k=0;k<size;++k) {
    const east = (k%n-32)*step, north = (32-Math.floor(k/n))*step;
    x[k] = east*ca - north*sa;
    forward[k] = east*sa + north*ca;
    for (const z of [heights.t[k],heights.p[k],heights.f[k]]) {
      const y = sp*forward[k]+cp*view.ve*z;
      ymin = Math.min(ymin,y); ymax = Math.max(ymax,y);
    }
  }
  const ppm = Math.min((w-12*dpr)/(96*(Math.abs(sa)+Math.abs(ca))),(h-14*dpr)/(ymax-ymin));
  const cy = h/2+ppm*(ymax+ymin)/2;
  for(let k=0;k<size;++k) x[k] = w/2+ppm*x[k];
  return {w,h,dpr,sa,ca,sp,cp,ppm,cy,x,forward};
}

// Software rasterization keeps the figure usable without a GPU or WebGL.
// Each pixel receives the frontmost triangle. Only original indices are picked.
function surface(cam, layer, ctx) {
  const [,z,field,s] = layer;
  const {w,h,ppm,sp,cp,cy,x,forward} = cam;
  const y = new Float64Array(size), depth = new Float64Array(size);
  for(let k=0;k<size;++k) {
    y[k] = cy - ppm*(sp*forward[k] + cp*view.ve*z[k]);
    depth[k] = -cp*forward[k] + sp*view.ve*z[k];
  }
  const zbuf = new Float32Array(w*h).fill(-Infinity);
  const pick = new Int16Array(w*h).fill(-1);
  const image = ctx.createImageData(w,h), rgba = image.data;
  const lut = s.lut, factor = 4096/(s.hi-s.lo);
  function triangle(a,b,c) {
    const x0=x[a], y0=y[a], ux=x[b]-x0, uy=y[b]-y0, vx=x[c]-x0, vy=y[c]-y0;
    const det = ux*vy - uy*vx;
    if (Math.abs(det)<1e-10) return;
    const minX = Math.max(0, Math.floor(Math.min(x0,x[b],x[c])));
    const maxX = Math.min(w-1, Math.ceil(Math.max(x0,x[b],x[c])));
    const minY = Math.max(0, Math.floor(Math.min(y0,y[b],y[c])));
    const maxY = Math.min(h-1, Math.ceil(Math.max(y0,y[b],y[c])));
    const z0=depth[a], dzb=depth[b]-z0, dzc=depth[c]-z0;
    const f0=field[a], dfb=field[b]-f0, dfc=field[c]-f0;
    const valid = Number.isFinite(dfb) && Number.isFinite(dfc);
    const col = a%n, row = Math.floor(a/n);
    const dc1 = b%n-col, dc2 = c%n-col;
    const dr1 = Math.floor(b/n)-row, dr2 = Math.floor(c/n)-row;
    // Analytic width of a projected grid line, in cell coordinates.
    const sw = Math.abs(cam.dpr/det);
    const cx = sw*Math.hypot(dc1*vy-dc2*uy,dc2*ux-dc1*vx);
    const ry = sw*Math.hypot(dr1*vy-dr2*uy,dr2*ux-dr1*vx);
    for(let j=minY;j<=maxY;++j) for(let i=minX;i<=maxX;++i) {
      const dx=i+.5-x0, dy=j+.5-y0;
      const u=(dx*vy-dy*vx)/det, v=(dy*ux-dx*uy)/det;
      if (u< -1e-8 || v< -1e-8 || u+v>1.00000001) continue;
      const k=j*w+i, d=z0+dzb*u+dzc*v;
      if(d<zbuf[k]) continue;
      zbuf[k]=d;
      const colf=col+dc1*u+dc2*v, rowf=row+dr1*u+dr2*v;
      pick[k]=Math.round(rowf)*n+Math.round(colf);
      const idx=3*clamp(Math.round((f0+dfb*u+dfc*v-s.lo)*factor),0,4096);
      const gx=Math.abs(colf-8*Math.round(colf/8))/cx;
      const gy=Math.abs(rowf-8*Math.round(rowf/8))/ry;
      const ink=view.grid ? 1-.28*Math.max(0, .9-Math.min(gx,gy)) : 1;
      const p=4*k;
      rgba[p]=(valid?lut[idx]:115)*ink;
      rgba[p+1]=(valid?lut[idx+1]:130)*ink;
      rgba[p+2]=(valid?lut[idx+2]:140)*ink;
      rgba[p+3]=255;
    }
  }
  for(let r=0;r<64;++r) for(let c=0;c<64;++c) {
    const a=r*n+c;
    triangle(a,a+1,a+n+1);
    triangle(a,a+n+1,a+n);
  }
  return {y,image,pick};
}

let cam, meshes = [], current;
function drawReference(ctx) {
  const {w,h,dpr:r,sa,ca,sp,cp,ppm} = cam;
  ctx.save(); ctx.scale(r,r);
  ctx.font = '12px "Segoe UI", "Microsoft YaHei", sans-serif';
  ctx.lineWidth = 1.3;
  ctx.strokeStyle = ctx.fillStyle = "#e7f4f1";
  ctx.shadowColor = "#06202e"; ctx.shadowBlur = 4*r;
  const x=27, y=33;
  const a = Math.atan2(-ca*sp,-sa), dx=Math.cos(a), dy=Math.sin(a);
  ctx.beginPath();
  ctx.moveTo(x-12*dx,y-12*dy); ctx.lineTo(x+12*dx,y+12*dy);
  ctx.moveTo(x+3*dx+4*dy,y+3*dy-4*dx);
  ctx.lineTo(x+12*dx,y+12*dy); ctx.lineTo(x+3*dx-4*dy,y+3*dy+4*dx);
  ctx.stroke();
  ctx.textAlign="center"; ctx.fillText("北",x+22*dx,y+22*dy+4);
  // A horizontal segment parallel to the camera's right axis has no foreshortening.
  const bottom=h/r-9, left=4, len=24*ppm/r;
  ctx.beginPath();ctx.moveTo(left,bottom-5);ctx.lineTo(left,bottom);
  ctx.lineTo(left+len,bottom);ctx.lineTo(left+len,bottom-5);ctx.stroke();
  ctx.fillText("24 m",left+len/2,bottom-8);
  if(view.pitch !== 90) {
    const right=w/r-5, high=ppm/r*view.ve*cp;
    ctx.beginPath();ctx.moveTo(right-4,bottom);ctx.lineTo(right,bottom);
    ctx.lineTo(right,bottom-high);ctx.lineTo(right-4,bottom-high);ctx.stroke();
    ctx.textAlign="right"; ctx.fillText("高 1 m",right-8,bottom-high/2+3);
  }
  ctx.restore();
}
// Determine visibility at the native sample, without modifying its elevation.
// A small neighbourhood avoids misclassifying a steep slope or a silhouette.
function occluded(i, k) {
  const {x,w,h}=cam, {y,pick}=meshes[i];
  const u=Math.floor(x[k]), v=Math.floor(y[k]);
  for(let row=Math.max(0,v-1);row<=Math.min(h-1,v+1);++row)
    for(let col=Math.max(0,u-1);col<=Math.min(w-1,u+1);++col) {
      const j=pick[row*w+col];
      if(j>=0 && Math.abs(j%n-k%n)<=1 && Math.abs(Math.floor(j/n)-Math.floor(k/n))<=1)
        return false;
    }
  return true;
}
function trace(ctx,i,start,k) {
  const {x,dpr:r}=cam, {y}=meshes[i];
  const mask=Array.from({length:n},(_,j)=>occluded(i,start+j));
  ctx.lineJoin = ctx.lineCap = "round";
  for(const hidden of [false,true]) {
    ctx.beginPath();
    for(let j=1;j<n;++j) {
      if((mask[j-1] || mask[j])!==hidden) continue;
      const a=start+j-1;
      ctx.moveTo(x[a],y[a]);ctx.lineTo(x[a+1],y[a+1]);
    }
    ctx.setLineDash(hidden?[2*r,4*r]:[]);
    ctx.lineWidth=3.2*r;ctx.strokeStyle="#102736ee";ctx.stroke();
    ctx.lineWidth=1.5*r;ctx.strokeStyle="#fffad4";ctx.stroke();
  }
  ctx.setLineDash([]);
  if(view.zoom) {
    for(const j of [start+24,start+40]) {
      ctx.beginPath();ctx.arc(x[j],y[j],3*r,0,2*Math.PI);
      ctx.fillStyle="#ffab2b";ctx.fill();
    }
  }
  if(view.mode==="change" && i===1 && Number.isFinite(windows[k])) {
    // Outline all 5 × 5 centres around the selected window centre.
    ctx.beginPath();
    for(let j=-2;j<=2;j++) ctx.lineTo(x[k-2*n+j],y[k-2*n+j]);
    for(let j=-1;j<=2;j++) ctx.lineTo(x[k+j*n+2],y[k+j*n+2]);
    for(let j=1;j>=-2;j--) ctx.lineTo(x[k+2*n+j],y[k+2*n+j]);
    for(let j=1;j>=-2;j--) ctx.lineTo(x[k+j*n-2],y[k+j*n-2]);
    ctx.lineWidth=r;ctx.strokeStyle="#101e39";ctx.stroke();
  }
  ctx.beginPath();ctx.arc(x[k],y[k],4.6*r,0,2*Math.PI);
  ctx.fillStyle="#ffe87d";ctx.fill();
  ctx.lineWidth=2*r;ctx.strokeStyle="#122537";ctx.stroke();
  if(mask[view.col]) {
    ctx.beginPath();ctx.arc(x[k],y[k],2*r,0,2*Math.PI);
    ctx.fillStyle="#122537";ctx.fill();
  }
}
function drawSelection(i) {
  const ctx=contexts[i], start=view.row*n, k=start+view.col;
  ctx.putImageData(meshes[i].image,0,0);
  if (view.trace) trace(ctx,i,start,k);
  drawReference(ctx);
  const [,,field,s] = current[i];
  el("read"+i).textContent = Number.isFinite(field[k]) ?
    number(field[k],s.digits)+" "+s.unit : "无完整窗";
}
const svg = el("profile");
let axis;
function plot() {
  const w=svg.clientWidth, h=svg.clientHeight;
  const left=34, right=w-12, top=24, bottom=h-32;
  const lo=view.zoom?24:0, hi=64-lo;
  axis = {left,right,lo,hi};
  const x = c => left+(c-lo)/(hi-lo)*(right-left);
  const y = v => top+(1.5-v)*(bottom-top)/6;
  const i = view.row*n;
  const blue="#1e3749", green="#057978", orange="#bd461c";
  let out = '<g font-family="Segoe UI,Microsoft YaHei,sans-serif" font-size="12" fill="#4f646a">';
  const line = (x0,y0,x1,y1,col) => '<path d="M'+x0+' '+y0+'L'+x1+' '+y1+'" stroke="'+col+'"/>';
  const text = (cx,cy,name,anchor="middle") => '<text x="'+cx+'" y="'+cy+
    '" text-anchor="'+anchor+'">'+name+'</text>';
  out+=text(1,13,"去面高程 / m","start");
  out+=text(right,13,"东距 / m","end");
  for (let v=-4;v<=1;++v) {
    out+=line(left,y(v),right,y(v),v===0?"#809599":"#d6e0df");
    out+=text(left-9,y(v)+4,String(v).replace("-","−"),"end");
  }
  const inc=(hi-lo)/(w<480?4:8);
  for (let c=lo;c<=hi;c+=inc) {
    out+=text(x(c),bottom+20,coord(c-32));
    out+=line(x(c),top,x(c),bottom,"#d6e0df");
  }
  out+=line(x(view.col),top,x(view.col),bottom,"#172f39");
  // Draw the open green markers last. Paired estimates can nearly coincide.
  for (const [key,color] of [["t",blue],["f",orange],["p",green]]) {
    const z=heights[key], points=[], marks=[];
    for(let c=lo;c<=hi;c++){
      const X=x(c), Y=y(z[i+c]);
      points.push(X+","+Y);
      const r = (key==="p"?3:1.8)*(w<480 && !view.zoom ? .7 : 1);
      marks.push('<circle cx="'+X+'" cy="'+Y+'" r="'+r+
        '" stroke="'+color+'" fill="'+(key==="p"?"none":color)+'"/>');
    }
    out+='<polyline points="'+points.join(" ")+'" fill="none" stroke="'+color+
      '" stroke-width="'+(key==="p"?1.4:1.7)+'" '+(key==="p"?'stroke-dasharray="5 4"':'')+'/>';
    out+=marks.join("");
  }
  svg.innerHTML=out+"</g>";
  const ratio = (bottom-top)/6*step*(hi-lo)/(right-left);
  el("profileNote").textContent = "北距 "+coord(32-view.row)+" m · "+(hi-lo+1)+
    " 个原格点 · 剖面垂直比例 "+ratio.toFixed(2)+" 倍。两估计线可重合，空心圈标出稳健平面。";
}

function readPoint() {
  drawSelection(0);drawSelection(1);
  const k=view.row*n+view.col;
  el("ij").textContent = "行 "+view.row+" · 列 "+view.col+"（从 0 起）";
  for(const [id,i] of [["north",32-view.row],["east",view.col-32]]) {
    const input = el(id);
    input.value = i;
    input.nextElementSibling.textContent = coord(i)+" m";
    input.setAttribute("aria-valuetext", coord(i)+" 米");
  }
  el("zoom").checked = view.zoom;
  for (const key of ["t","p","f"]) el(key).textContent=number(heights[key][k],6)+" m";
  el("diff").textContent=number(changes[k],4)+" mm";
  el("win").textContent=Number.isFinite(windows[k]) ? number(windows[k],6)+" μm":"无完整窗";
  plot();
}
function render() {
  cam=camera();
  current=layers();
  for(const key of ["az","pitch","ve"]) {
    const input=el(key);
    input.value=view[key];
    input.nextElementSibling.textContent=view[key]+(key==="ve"?"×":"°");
  }
  for(const b of document.querySelectorAll("[data-mode]"))
    b.setAttribute("aria-pressed",String(b.dataset.mode===view.mode));
  el("trace").checked=view.trace; el("grid").checked=view.grid;
  el("pair").hidden=view.mode!=="height";
  el("pair").value=view.pair;
  const [geometry,hint]=messages[view.mode];
  el("geometry").textContent=geometry;el("meaning").textContent=hint;
  for (let i=0;i<2;i++) {
    const canvas=maps[i];
    if(canvas.width!==cam.w) canvas.width=cam.w;
    if(canvas.height!==cam.h) canvas.height=cam.h;
    el("title"+i).textContent=current[i][0];
    el("legend"+i).innerHTML=legend(current[i][3]);
    meshes[i]=surface(cam,current[i],contexts[i]);
  }
  readPoint();
}
let frame=0;
function redraw() {
  if(!frame) frame=requestAnimationFrame(() => {frame=0;render();});
}
function select(row,col) {
  view.row=clamp(row,0,64);
  view.col=clamp(col,0,64);
  if (view.col<24 || view.col>40) view.zoom=false;
  readPoint();
}
for (const item of [...maps,svg]) item.addEventListener("keydown", e => {
  const delta={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]}[e.key];
  if(delta) {e.preventDefault();select(view.row+delta[0],view.col+delta[1]);}
});
for (const b of document.querySelectorAll("[data-mode]"))
  b.onclick=()=>{view.mode=b.dataset.mode;redraw();};
for (const key of ["az","pitch","ve"])
  el(key).oninput=e=>{view[key]=+e.target.value;redraw();};
el("trace").onchange=e=>{view.trace=e.target.checked;readPoint();};
el("grid").onchange=e=>{view.grid=e.target.checked;redraw();};
el("pair").onchange=e=>{view.pair=e.target.value;redraw();};
el("top").onclick=()=>{view.az=0;view.pitch=90;redraw();};
el("reset").onclick=()=>{Object.assign(view,defaults);redraw();};
el("north").oninput=e=>select(32-e.target.value,view.col);
el("east").oninput=e=>select(view.row,32+Number(e.target.value));
el("origin").onclick=()=>{view.zoom=false;select(defaults.row,defaults.col);};
el("minimum").onclick=()=>{
  view.mode="change";view.trace=true;
  view.row=Math.floor(minima/61)+2;view.col=minima%61+2;
  view.zoom=false;redraw();
};
el("zoom").onchange=e=>{
  view.zoom=e.target.checked;
  select(view.row,view.zoom ? clamp(view.col,24,40) : view.col);
};

maps.forEach((canvas,i)=>{
  let drag;
  canvas.onpointerdown = e=>{
    if(e.button!==0 || !e.isPrimary) return;
    canvas.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,az:view.az,pitch:view.pitch,moved:false,id:e.pointerId};
  };
  canvas.onpointermove = e=>{
    if(!drag || e.pointerId!==drag.id) return;
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if (!drag.moved && Math.hypot(dx,dy)<4) return;
    drag.moved=true;
    view.az=(Math.round(drag.az-dx*.48)%360+360)%360;
    view.pitch=clamp(Math.round(drag.pitch+dy*.35),15,90);
    redraw();
  };
  canvas.onpointerup = e=>{
    if (!drag || drag.id!==e.pointerId) return;
    if(!drag.moved) {
      const rect=canvas.getBoundingClientRect();
      const X=Math.floor((e.clientX-rect.left)*cam.w/rect.width);
      const Y=Math.floor((e.clientY-rect.top)*cam.h/rect.height);
      const k=meshes[i].pick[Y*cam.w+X];
      if(k>=0) select(Math.floor(k/n),k%n);
    }
    drag=null;
  };
  canvas.onlostpointercapture = canvas.onpointercancel = ()=>{drag=null;};
});
function along(e) {
  const u=(e.clientX-svg.getBoundingClientRect().left-axis.left)/(axis.right-axis.left);
  select(view.row,Math.round(axis.lo+clamp(u,0,1)*(axis.hi-axis.lo)));
}
svg.onpointerdown=e=>{
  if(e.isPrimary && e.button===0) {svg.setPointerCapture(e.pointerId);along(e);}
};
svg.onpointermove=e=>{if(svg.hasPointerCapture(e.pointerId)) along(e);};
window.addEventListener("resize",redraw);
el("viewer").hidden=false;
try {
  render();
  el("fallback").hidden=true;
} catch (err) {
  el("viewer").hidden=true;
  throw err;
}
})();
