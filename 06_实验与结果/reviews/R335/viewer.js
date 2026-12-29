'use strict';
const $ = id => document.getElementById(id);
const {kind,camera:K,frames,pivot,focus:initial} = JSON.parse($('pack').textContent);
const synthetic=kind==='demo', polar=kind==='polar';
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const sub=(a,b)=>a.map((x,i)=>x-b[i]);
const mul=(a,k)=>a.map(x=>x*k);
const mv=(B,p)=>B.map(row=>dot(row,p));
const clamp=(x,a,b)=>Math.max(a,Math.min(x,b));
const integer=n=>n.toLocaleString('en-US');
const fixed=(n,d=3)=>Math.abs(n)>=1e5 || (n && Math.abs(n)<.5*10**-d)?n.toExponential(2):n.toFixed(d);
const fmt3=(a,d)=>a.map(x=>fixed(x,d)).join('　');
const cool=['#405fc5','#288cb8','#27c0b3','#badb92','#ffe49b'];
const accent='#ffad59', inks=['#b64b17','#087e71','#3d59b6'];
const identity=[[1,0,0],[0,1,0],[0,0,1]];

// Columns of the active rotation, each scaled by one standard deviation.
function axes(o){
  const [w,x,y,z]=o.q;
  return [[1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)],
          [2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)],
          [2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)]].map((v,k)=>mul(v,o.s[k]));
}
function basis(yaw,pitch){
  const c=Math.cos(yaw),s=Math.sin(yaw),u=Math.cos(pitch),v=Math.sin(pitch);
  return [[c,0,-s],[v*s,u,v*c],[u*s,-v,u*c]];
}
function project(p,lens){
  return lens==='orbit'?p.slice(0,2):[K.cx+K.fx*p[0]/p[2], K.cy+K.fy*p[1]/p[2]];
}
function outline(o,B,lens,m){
  const p=mv(B,sub(o.p,[lens==='right'?K.baseline:0,0,0]));
  const cols=o.axes.map(v=>mul(mv(B,v),m));
  const [u,v,w]=[0,1,2].map(k=>cols.map(c=>c[k]));
  let r=u, t=v;
  const [x,y,z]=p, center=project(p,lens), h=center.slice();
  let ax=0,ay=0;
  if(lens!=='orbit'){
    const zz=dot(w,w);
    if(!(z>Math.sqrt(zz)))return null;
    const den=z*z-zz;
    // Exact perspective silhouette. The projected mean and conic centre differ.
    const dx=u.map((n,k)=>n-x/z*w[k]), dy=v.map((n,k)=>n-y/z*w[k]);
    ax=-K.fx*dot(dx,w)/den; ay=-K.fy*dot(dy,w)/den;
    h[0]+=ax; h[1]+=ay;
    r=mul(dx,K.fx/Math.sqrt(den)); t=mul(dy,K.fy/Math.sqrt(den));
  }
  const xx=dot(r,r)+ax*ax, yy=dot(t,t)+ay*ay, xy=dot(r,t)+ax*ay;
  const major=Math.sqrt(.5*(xx+yy+Math.hypot(xx-yy,2*xy)));
  // Gram determinant without subtracting nearly equal large products.
  let det=0;
  for(let j=0;j<3;j++){
    det+=(r[j]*ay-t[j]*ax)**2;
    for(let k=0;k<j;k++)det+=(r[j]*t[k]-r[k]*t[j])**2;
  }
  const minor=Math.sqrt(det)/major;
  if(!(minor>0 && Number.isFinite(major+minor)))return null;
  return {o,p,cols,center,h,major,minor,theta:.5*Math.atan2(2*xy,xx-yy),
          rx:Math.sqrt(xx),ry:Math.sqrt(yy),Q:[xx,xy,yy],lens};
}

// Non-axis-aligned regression case computed independently from the tangent cone.
function verifyProjection(){
  const o={p:[.32,-.12,3.5],s:[.09,.035,.16],q:[1,2,3,4].map(x=>x/Math.sqrt(30))};
  o.axes=axes(o);
  for(const [eye,want] of [
      ['left',[829.689170,120.347752,6057.036402,3000.048229,5396.488232,93.514361,52.044106]],
      ['right',[650.991740,120.347752,6101.719410,3114.335538,5396.488232,94.251461,51.135797]]]){
    const q=outline(o,identity,eye,1);
    if(!q || [...q.h,...q.Q,q.major,q.minor].some((v,i)=>Math.abs(v-want[i])>2e-6) ||
       outline({...o,p:[0,0,.001]},identity,eye,1)!==null)throw new Error(eye+' camera check');
  }
}
if(polar||synthetic)verifyProjection();
for(const f of frames){
  f.byId=new Map();
  for(const o of f.items){o.axes=axes(o);f.byId.set(o.id,o);}
}
const limits={};
for(const key of ['near','wide']){
  const z=frames.flatMap(f=>f[key].map(id=>f.byId.get(id).p[2])).sort((a,b)=>a-b);
  limits[key]=[.02,.98].map(q=>z[Math.floor(q*(z.length-1))]);
}
let [low,high]=limits.near;
let stage=0,area='near',lens='orbit',mode='depth',multiple=1,selected=initial;
let yaw=-.36,pitch=-.59,spin=.65,tilt=.25,centre=[0,0],span=1,turn=pivot;
let last=[],pending=false,pinned=null;
const active=()=>frames[stage];
const basisNow=()=>lens==='orbit'?basis(yaw,pitch):identity;
const viewItems=f=>f[area].map(id=>f.byId.get(id));
const projected=(f,extra=false)=>{
  const set=viewItems(f), B=basisNow();
  if(extra)set.push(f.byId.get(selected));
  return set.map(o=>outline(o,B,lens,multiple)).filter(Boolean);
};
const spanPx=(w,h)=>Math.min(w,h*1.60);
function color(o){
  if(mode!=='depth'){
    const v=Math.round(o[mode]*255);return 'rgb('+[v,v,v].join(',')+')';
  }
  const t=low===high?.5:clamp((o.p[2]-low)/(high-low),0,1);
  const f=t*(cool.length-1),i=Math.min(cool.length-2,Math.floor(f));
  const rgb=[1,3,5].map(k=>{
    const a=parseInt(cool[i].slice(k,k+2),16),b=parseInt(cool[i+1].slice(k,k+2),16);
    return Math.round(a+(b-a)*(f-i));
  });
  return 'rgb('+rgb.join(',')+')';
}
function fit(){
  turn=pivot;
  pinned=null;
  const items=frames.flatMap(f=>projected(f));
  if((lens!=='orbit' && area==='wide')||!items.length){
    centre=[(K.width-1)/2,(K.height-1)/2];
    span=1.1*Math.max(K.width,K.height*1.6);
  }else{
    const bounds=[Infinity,Infinity,-Infinity,-Infinity];
    for(const q of items){
      const [x,y]=q.h;
      bounds[0]=Math.min(bounds[0],x-q.rx); bounds[1]=Math.min(bounds[1],y-q.ry);
      bounds[2]=Math.max(bounds[2],x+q.rx); bounds[3]=Math.max(bounds[3],y+q.ry);
    }
    const [a,b,c,d]=bounds;
    centre=[(a+c)/2,(b+d)/2];span=1.28*Math.max(c-a,(d-b)*1.6,1e-9);
  }
  redraw();
}
function reset(){
  area='near'; lens='orbit'; yaw=-.36; pitch=-.59; spin=.65; tilt=.25;
  selected=initial; multiple=1; mode='depth';
  $('multiple').value=1; $('mode').value='depth'; $('sections').checked=true;
  fit();
}
function canvas(el){
  const w=el.clientWidth,h=el.clientHeight,dpr=Math.min(2,window.devicePixelRatio||1);
  if(el.width!==Math.round(w*dpr)||el.height!==Math.round(h*dpr)){
    el.width=Math.round(w*dpr);el.height=Math.round(h*dpr);
  }
  const c=el.getContext('2d');
  c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,w,h);
  c.font='12px system-ui,Microsoft YaHei,sans-serif';c.lineWidth=1;c.textAlign='left';
  return [c,w,h];
}
function stroke(c,x,y,u,v,col,width=1){
  c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.strokeStyle=col;c.lineWidth=width;c.stroke();
}
function scaleBar(c, x, y, scale, pixels, light, size){
  const ideal=size/scale,e=10**Math.floor(Math.log10(ideal));
  const len=(ideal/e>=5?5:ideal/e>=2?2:1)*e;
  const caption=pixels?Number(len.toPrecision(3))+' px':
        len>=1?Number(len.toPrecision(3))+' m':Number((len*1000).toPrecision(3))+' mm';
  const col=light?'#233e51':'#e0f1f5';
  c.save();
  if(!light){c.fillStyle='#0c2236d9';c.fillRect(x-6,y-25,Math.max(c.measureText(caption).width,len*scale)+12,33);}
  c.fillStyle=col;c.fillText(caption,x,y-8);
  stroke(c,x,y,x+len*scale,y,col,2);
  for(const a of [x,x+len*scale])stroke(c,a,y-3,a,y+3,col);
  c.restore();
}
function triad(c,B,x,y){
  c.save();c.font='bold 11px system-ui';
  for(let i=0;i<3;i++){
    const a=B[0][i],b=B[1][i],col=['#ffab74','#7fe2bf','#9cbaff'][i];
    if(Math.hypot(a,b)<.08){
      c.fillStyle=col;c.fillText('XYZ'[i]+(B[2][i]>0?' 入屏':' 出屏'),x-19,y-12);
      continue;
    }
    stroke(c,x,y,x+19*a,y+19*b,col,1.8);
    c.fillStyle=col;c.fillText('XYZ'[i],x+26*a-3,y+26*b+4);
  }
  c.restore();
}
const unit=Array.from({length:49},(_,i)=>[Math.cos(i*Math.PI/24),Math.sin(i*Math.PI/24)]);
function drawKernel(c,q,map,S,highlight,detail,show){
  const [x,y]=map(q.h),a=q.major*S,b=q.minor*S;
  if(!Number.isFinite(x+y+a+b)||a>1e7)return null;
  const col=detail?'#acd4dc':color(q.o);
  c.save();
  c.beginPath();c.ellipse(x,y,a,b,q.theta,0,Math.PI*2);
  c.fillStyle=col;c.globalAlpha=detail?.34:highlight?.87:.72;c.fill();c.globalAlpha=1;
  if(detail||highlight||a>1){
    c.strokeStyle=detail?'#35576b':highlight?accent:mode==='depth'?col:'#94a7b6';
    c.lineWidth=detail?1.35:highlight?2.15:.72;c.stroke();
  }
  if(show && (highlight||detail||a>=4)){
    // Each section lies in the plane of an actual pair of principal axes.
    for(let j=0;j<3;j++){
      const f=q.cols[(j+1)%3],g=q.cols[(j+2)%3];
      c.beginPath();
      for(const [co,si] of unit){
        const r=q.p.map((v,k)=>v+co*f[k]+si*g[k]);
        const u=map(project(r,q.lens));
        c.lineTo(u[0],u[1]);
      }
      c.strokeStyle=detail?inks[j]:highlight?'#ffefce':'#e2fffa';
      c.globalAlpha=detail?.55:highlight?.85:.48;c.lineWidth=detail?1.05:.75;c.stroke();
    }
  }
  c.globalAlpha=1;
  if(detail){
    for(let j=0;j<3;j++){
      const [dx,dy]=q.cols[j].map(x=>x*S);
      stroke(c,x-dx,y-dy,x+dx,y+dy,inks[j],1.8);
      c.fillStyle=inks[j];c.font='bold 12px system-ui';
      c.fillText(String(j+1),x+dx+(dx>=0?4:-10),y+dy+(dy>=0?10:-3));
    }
  }
  if(highlight){
    const u=map(q.center);
    c.fillStyle=detail?'#183c51':'#fff6d7';c.beginPath();c.arc(...u,2.1,0,Math.PI*2);c.fill();
    if(!detail && a<8){c.strokeStyle=accent;c.lineWidth=1;c.setLineDash([2,3]);c.beginPath();c.arc(x,y,10,0,Math.PI*2);c.stroke();}
  }
  c.restore();
  return {x,y,a,b,angle:q.theta,id:q.o.id};
}

function render(el,f,main){
  const [c,w,h]=canvas(el),S=spanPx(w,h)/span;
  const map=p=>[w/2+(p[0]-centre[0])*S,h/2+(p[1]-centre[1])*S];
  if(lens!=='orbit'){
    const [x,y]=map([-.5,-.5]);
    c.save();c.strokeStyle='#668599';c.setLineDash([5,5]);c.strokeRect(x,y,K.width*S,K.height*S);c.restore();
  }
  const extra=f.byId.has(selected)&&!f[area].includes(selected)&&pinned===selected;
  const objects=projected(f,extra),hits=[],rels=[];
  objects.sort((a,b)=>Number(a.o.id===selected)-Number(b.o.id===selected)||b.p[2]-a.p[2]);
  for(const q of objects){
    const [x,y]=map(q.h);
    if(x+q.rx*S<0||x-q.rx*S>w||y+q.ry*S<0||y-q.ry*S>h)continue;
    const item=drawKernel(c,q,map,S,q.o.id===selected,false,$('sections').checked);
    if(item){
      hits.push(item);
      if(!f.byId.has(selected)&&q.o.parent===selected)rels.push(item);
    }
  }
  if(rels.length){
    c.save();c.strokeStyle=accent;c.lineWidth=1.8;c.setLineDash([4,2]);
    for(const r of rels){
      c.beginPath();c.ellipse(r.x,r.y,r.a,r.b,r.angle,0,Math.PI*2);c.stroke();
    }
    c.restore();
  }
  if(!hits.length){
    c.textAlign='center';c.fillStyle='#b6cddb';
    c.fillText(objects.length?'当前取景内无核，请适配视图':'没有完整位于眼前的核',w/2,h/2);
    c.textAlign='left';
  }
  scaleBar(c,16,h-15,S,lens!=='orbit',false,Math.min(w*.22,94));
  if(!main)return;
  last=hits;
  triad(c,basisNow(),w-90,h-41);
  const skipped=f[area].length+Number(extra)-objects.length;
  $('sample').textContent=(area==='near'?'局部':'全场')+' '+integer(f[area].length)+' / '+integer(f.n)+' 核'+(extra?' + 所选':'');
  $('view').textContent='画内 '+hits.length+(skipped?' · 无有限轮廓 '+skipped:'')+' · '+multiple+'σ';
  $('pick').textContent=rels.length?'橙色虚线为子核':hits.some(e=>e.id===selected)?'已选 #'+selected:
      !f.byId.has(selected)?missing(f):!f[area].includes(selected)?'所选核在本组抽样外':'所选核不在画内';
}

function missing(f){
  return f.omitted.includes(selected)?'本期存在，但未导出此核':'本期没有此 ID';
}
function children(f){
  return f.items.filter(o=>o.parent===selected);
}
function element(tag,container,text){
  const el=document.createElement(tag);
  if(text!=null)el.textContent=text;
  container.appendChild(el);
  return el;
}
function activate(id,val){
  for(const el of $(id).children)el.setAttribute('aria-pressed',el.dataset.v===String(val));
}
function group(id,fn){
  for(const el of $(id).children)el.onclick=()=>fn(el.dataset.v);
}
function renderSingle(o){
  const [c,w,h]=canvas($('shape'));
  if(!o){
    c.textAlign='center';c.fillStyle='#536c7b';c.fillText(missing(active()),w/2,h/2-7);
    c.fillText('可在主图另选，或返回原时点',w/2,h/2+15);
    return;
  }
  const q=outline({...o,p:[0,0,0]},basis(spin,tilt),'orbit',multiple);
  if(!q)return;
  const S=Math.min(w*.32,h*.38)/(multiple*Math.max(...o.s));
  drawKernel(c,q,([x,y])=>[.54*w+x*S,.5*h+y*S],S,true,true,true);
  scaleBar(c,10,h-13,S,false,true,Math.min(46,w*.17));
}
function selectHere(id){
  selected=id;pinned=null;redraw();
}
function spacing(f,o,kids){
  const box=$('siblings');box.replaceChildren();
  const pair=kids.length===2?kids:o&&o.parent!=='-1'?f.items.filter(k=>k.parent===o.parent):[];
  if(pair.length!==2)return;
  const [a,b]=pair;
  const d=Math.hypot(...sub(a.p,b.p))*1000;
  element('strong',box,'样本子核 #'+a.id+'、#'+b.id+' 的中心距');
  element('div',box,'三维 '+fixed(d,2)+' mm　轴深差 '+fixed(Math.abs(a.p[2]-b.p[2])*1000,2)+' mm');
  if(Math.min(a.p[2],b.p[2])>0){
    const distance=base=>{
      const uv=p=>project(sub(p,[base,0,0]),'left');
      return fixed(Math.hypot(...sub(uv(a.p),uv(b.p))),2);
    };
    element('div',box,'左眼 '+distance(0)+' px　右眼 '+distance(K.baseline)+' px');
  }
}
function detail(){
  const f=active(), o=f.byId.get(selected), links=$('family');
  $('id').textContent='#'+selected;
  renderSingle(o);
  $('shapeLabel').textContent=o?'独立正交 · '+multiple+'σ · 自动适配':missing(f);
  $('axes').replaceChildren();
  for(let i=0;i<3;i++){
    const tr=element('tr',$('axes')),lab=element('td',tr);
    const sw=element('span',lab);sw.className='swatch';sw.style.background=inks[i];
    lab.appendChild(document.createTextNode('轴 '+(i+1)));
    const len=o?o.s[i]*1000:0;
    element('td',tr,o?fixed(len):'—');
    element('td',tr,o?fixed(len*len):'—');
  }
  $('xyz').replaceChildren();
  if(o){
    for(let i=0;i<3;i++)element('span',$('xyz'),'XYZ'[i]+' '+fixed(o.p[i],4));
    element('span',$('xyz'),'m');
  }
  $('photo').textContent=o?'不透明度 '+fixed(o.alpha)+'　模型灰度 '+fixed(o.gray):'未把其他核当作本期替代值。';
  $('aux').textContent=o?'wxyz　'+fmt3(o.q,3):'';
  if(o && o.p[2]>0){
    const [u,v]=project(o.p,'left'),r=project(sub(o.p,[K.baseline,0,0]),'right')[0];
    element('div',$('aux'),'左 u '+fixed(u,1)+'　右 u '+fixed(r,1)+'　v '+fixed(v,1)+' px');
  }
  links.replaceChildren();
  function link(id){
    if(f.byId.has(id)){const b=element('button',links,'#'+id);b.onclick=()=>selectHere(id);}
    else element('span',links,'#'+id);
  }
  if(o){
    element('span',links,'出生步 '+o.born+'　父核'+(o.parent==='-1'?' 无':''));
    if(o.parent!=='-1')link(o.parent);
  }
  const kids=children(f);
  spacing(f,o,kids);
  if(kids.length){
    element('span',links,'本期样本子核');
    kids.slice(0,6).forEach(k=>link(k.id));
    if(kids.length>6)element('span',links,'等 '+kids.length+' 个');
  }
  $('locate').disabled=!o && !kids.length;
  $('locate').textContent=o?'在主图定位所选核':kids.length?'查看样本子核 #'+kids[0].id:'此时点无可定位的样本';
}
function locate(){
  const f=active(), o=f.byId.get(selected)||children(f)[0];
  if(!o)return;
  selected=o.id;
  if(!f[area].includes(selected)){
    if(f.near.includes(selected))area='near';
    else if(f.wide.includes(selected))area='wide';
    else {area='near';}
  }
  let q=outline(o,basisNow(),lens,multiple);
  if(!q){lens='orbit';q=outline(o,basisNow(),lens,multiple);}
  turn=o.p;pinned=selected;centre=q.h.slice();span=Math.max(1e-9,10*q.major);redraw();
}

const picture=!!frames[0].views;
let layer='image';
function pictureRow(){
  if(!picture||!$('render').open)return;
  activate('layer',layer);
  for(const f of frames){
    const el=f.thumbnail, c=el.getContext('2d');
    const [w,h]=[el.width,el.height], bytes=atob(f.views[layer]), im=c.createImageData(w,h);
    for(let i=0;i<bytes.length;i++){
      const k=i*4, x=bytes.charCodeAt(i);
      im.data[k]=im.data[k+1]=im.data[k+2]=x;im.data[k+3]=255;
    }
    c.putImageData(im,0,0);
    const o=f.byId.get(selected);
    if(o && o.p[2]>0){
      const [u,v]=project(o.p,'left');
      if(u>=-.5&&v>=-.5&&u<K.width-.5&&v<K.height-.5){
        const x=(u+.5)*w/K.width, y=(v+.5)*h/K.height;
        c.beginPath();c.arc(x,y,9,0,Math.PI*2);c.lineWidth=2;c.strokeStyle=accent;c.stroke();
      }
    }
  }
  $('explain').textContent='各期封存的左眼模型输出，经区域平均缩小，非输入照片。'+
    (layer==='z'?'Z 用固定 0–12 m 灰阶，保留零值。':'固定 0–1 灰阶。')+
    '橙圈为该 ID 的中心投影，不表示可见性或核大小。';
}
function update(){
  pending=false;
  [low,high]=limits[area];
  activate('stages',stage);activate('area',area);activate('lens',lens);
  $('lo').textContent=mode==='depth'?fixed(low,3):'0';
  $('hi').textContent=mode==='depth'?fixed(high,3)+' m':'1';
  $('ramp').style.background='linear-gradient(to right,'+(mode==='depth'?cool.join(','):'#000,#fff')+')';
  $('ramp').style.border='1px solid #c8d5da';
  $('hint').textContent=(lens==='orbit'?'拖动旋转 · Shift 拖动平移':'标定透视 · 拖动平移 · 虚线为训练窗')+
      ' · 滚轮缩放 · 点击椭球选取 · 轮廓叠画不表示真实遮挡';
  render($('map'),active(),true);
  detail();
  if($('gallery').open)for(const f of frames){
    render(f.comparison,f,false);
    f.caption.textContent=f.label+'　'+(f[area].includes(selected)||pinned===selected&&f.byId.has(selected)?'选中 #'+selected:
      f.byId.has(selected)?'在抽样外':missing(f));
  }
  const frameKey=layer+':'+selected+':'+$('render').open;
  if(frameKey!==update.lastPic){pictureRow();update.lastPic=frameKey;}
}
function redraw(){if(!pending){pending=true;requestAnimationFrame(update);}}
function zoom(f,dx=0,dy=0){
  const old=span;
  span=clamp(old*f,1e-9,1e10);
  centre[0]+=dx*(old-span);centre[1]+=dy*(old-span);redraw();
}
function move(dx,dy,pan){
  const m=$('map');
  if(lens==='orbit'&&!pan){
    const old=mv(basisNow(),turn);
    yaw+=dx*.009;pitch=clamp(pitch+dy*.009,-1.566,1.566);
    const now=mv(basisNow(),turn);
    centre=centre.map((v,i)=>v+now[i]-old[i]);
  }else{
    const u=span/spanPx(m.clientWidth,m.clientHeight);
    centre[0]-=u*dx;centre[1]-=u*dy;
  }
  redraw();
}
function pick(x,y){
  let best=null,error=Infinity;
  for(let j=last.length-1;j>=0;j--){
    const e=last[j],dx=x-e.x,dy=y-e.y,co=Math.cos(e.angle),si=Math.sin(e.angle);
    const r=Math.hypot((co*dx+si*dy)/Math.max(e.a,3),(co*dy-si*dx)/Math.max(e.b,3));
    if(r<=1&&r<error){error=r;best=e;}
  }
  if(best)selectHere(best.id);
}
function controls(el,single){
  const touches=new Map();
  let moved=false,start;
  el.addEventListener('pointerdown',e=>{
    el.setPointerCapture(e.pointerId);touches.set(e.pointerId,[e.clientX,e.clientY]);
    moved=touches.size>1;start=[e.clientX,e.clientY];
  });
  el.addEventListener('pointermove',e=>{
    const prev=touches.get(e.pointerId);if(!prev)return;
    const dx=e.clientX-prev[0],dy=e.clientY-prev[1];
    touches.set(e.pointerId,[e.clientX,e.clientY]);
    if(touches.size===2&&!single){
      const [x,y]=[...touches.entries()].find(([k])=>k!==e.pointerId)[1];
      const a=Math.hypot(prev[0]-x,prev[1]-y), b=Math.hypot(e.clientX-x,e.clientY-y);
      if(a>3&&b>3)zoom(a/b);
      return;
    }
    moved=moved||Math.hypot(e.clientX-start[0],e.clientY-start[1])>3;
    if(!moved)return;
    if(single){spin+=dx*.017;tilt+=dy*.017;renderSingle(active().byId.get(selected));}
    else move(dx,dy,e.shiftKey||e.buttons===2);
  });
  el.addEventListener('pointerup',e=>{
    if(!moved&&!single&&touches.has(e.pointerId)){
      const r=el.getBoundingClientRect();pick(e.clientX-r.left,e.clientY-r.top);
    }
    touches.delete(e.pointerId);
  });
  for(const k of ['pointercancel','lostpointercapture'])el.addEventListener(k,e=>touches.delete(e.pointerId));
  el.oncontextmenu=e=>e.preventDefault();
}
function init(){
  $('origin').textContent=polar?'NASA Ames POLAR T11　A 站 · 30° 照明 · E062 adaptive':
      synthetic?'参数与增删均为构造示意，未训练':'外部场 · 使用指定相机约定';
  $('source').textContent=polar?'实拍拟合 · 开发集':synthetic?'合成自测':'外部模型';
  $('source').classList.toggle('demo',synthetic);
  $('calibration').textContent='投影窗 '+K.width+' × '+K.height+' px，像素中心从零计。焦距 ('+
      fixed(K.fx)+', '+fixed(K.fy)+') px，主点 ('+fixed(K.cx)+', '+fixed(K.cy)+
      ') px。右相机沿 +X 平移 '+fixed(K.baseline,6)+' m。'+
      (polar?'全图裁剪起点 (326, 408) px。照明标签 30°，灰度按 √(DN/4095) 编码，未估计其他光照。':'');
  frames.forEach((f,i)=>{
    const b=element('button',$('stages'));b.dataset.v=String(i);
    const head=element('div',b);head.className='row';
    element('b',head,f.label);element('span',head,integer(f.n)).className='num';
    element('small',b,i?'ID　+'+integer(f.added)+'　−'+integer(f.removed):'初始快照 · 全量核数');
    const div=element('div',$('compare'));f.comparison=element('canvas',div);f.caption=element('p',div);
    if(picture){
      const card=element('div',$('examples'));f.thumbnail=element('canvas',card);
      f.thumbnail.width=f.views.width;f.thumbnail.height=f.views.height;
      element('p',card,f.label);
    }
    const tr=element('tr',$('totals'));
    for(const text of [f.label,integer(f.n),i?integer(f.added):'—',i?integer(f.removed):'—',
      ...[0,1,2].map(k=>f.xyz_m.map(v=>fixed(v[k])).join(' … ')),
      fmt3(f.median_mm,2),...['alpha','gray'].map(k=>f[k].map(x=>fixed(x)).join(' … '))])
      element('td',tr,text);
  });
  if(picture)$('render').style.display='block';
  group('stages',v=>{stage=Number(v);redraw();});
  group('area',v=>{area=v;fit();});
  group('lens',v=>{lens=v;fit();});
  group('layer',v=>{layer=v;redraw();});
  $('multiple').onchange=e=>{multiple=+e.target.value;redraw();};
  $('mode').onchange=e=>{mode=e.target.value;redraw();};
  $('sections').onchange=redraw;
  $('gallery').ontoggle=redraw;$('render').ontoggle=redraw;
  $('fit').onclick=fit;$('home').onclick=reset;$('locate').onclick=locate;
  $('help').onclick=()=>$('guide').showModal();$('close').onclick=()=>$('guide').close();
  $('plus').onclick=()=>zoom(1/1.35);$('minus').onclick=()=>zoom(1.35);
  const m=$('map');controls(m,false);controls($('shape'),true);
  m.addEventListener('wheel',e=>{
    e.preventDefault();const r=m.getBoundingClientRect(),s=spanPx(r.width,r.height);
    zoom(Math.exp(clamp(e.deltaY*.0014,-.55,.55)),(e.clientX-r.left-r.width/2)/s,(e.clientY-r.top-r.height/2)/s);
  },{passive:false});
  m.onkeydown=e=>{
    const keys={ArrowLeft:[-14,0],ArrowRight:[14,0],ArrowUp:[0,-14],ArrowDown:[0,14]};
    if(keys[e.key])move(...keys[e.key],e.shiftKey);
    else if(['+','-','='].includes(e.key))zoom(e.key==='-'?1.3:1/1.3);
    else if(['[',']'].includes(e.key)){
      const ids=active()[area],i=ids.indexOf(selected);
      selectHere(ids[i<0?0:(ids.length+i+(e.key==='['?-1:1))%ids.length]);
    }else return;
    e.preventDefault();
  };
  const observer=new ResizeObserver(redraw);observer.observe(m);observer.observe($('shape'));
  window.addEventListener('resize',redraw);
  reset();
}
init();
