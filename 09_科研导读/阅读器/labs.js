// The controls implement the printed teaching examples. The final exercise
// displays the published, rounded j=0 rows without re-fitting any parameter.
const $ = (q, root=document) => root.querySelector(q);
const $$ = (q, root=document) => Array.from(root.querySelectorAll(q));
function options(box, labels, selected, update) {
    const buttons = labels.map((label, i) => {
        const b=document.createElement('button');
        b.type='button'; b.textContent=label; b.setAttribute('aria-pressed',String(i===selected));
        b.onclick=()=>{
            buttons.forEach((x,j)=>x.setAttribute('aria-pressed',String(i===j)));
            update(i);
        };
        box.append(b); return b;
    });
}
function stats(labels,values) {
    return labels.map((key,i)=>'<div><small>'+key+'</small><b>'+values[i]+'</b></div>').join('');
}
function rayLesson() {
    const box=$('#lab1');
    box.innerHTML='<h3>同样偏一点，两种后果</h3><div class="choices" role="group" aria-label="读数偏移方式"></div>'+
        '<label>每个记号偏了多少<input type="range" min="0" max="0.8" step="0.1" value="0.4"><output></output></label>'+
        '<svg viewBox="0 0 500 275" role="img" aria-label="两条视线和交点，横纵坐标按同一比例绘制"></svg>'+
        '<div class="data"></div><div class="note" aria-live="polite"></div><small>虚线是原来的视线。横纵同尺度，单位米。这里用两条直线帮助理解交会。</small>';
    const slider=$('input',box), y=z=>242-71.28*z;
    // Same scale on both axes. Use a buffered horizontal extent for annotation.
    const px=u=>250+(u-2)*71.28;
    function line(x1,y1,x2,y2,color,dash=false) {
        return '<line x1="'+x1+'" x2="'+x2+'" y1="'+y1+'" y2="'+y2+'" stroke="'+color+
           '" stroke-width="'+(dash?1.8:2.7)+'" '+(dash?'stroke-dasharray="6 5"':'')+'/>';
    }
    function label(xp,yp,text,color,side='middle') {
        return '<text x="'+xp+'" y="'+yp+'" text-anchor="'+side+'" font-size="18" fill="'+color+'">'+text+'</text>';
    }
    let choice=0;
    function update(i) {
        choice=i;
        const d=Number(slider.value), a=5-d, b=3+(choice?d:-d);
        const x0=(a+b)/4,z=(a-b)*.5/.4, u=px(x0), v=y(z);
        const grey='#70817e', A='#0a6158', B='#a8481f';
        let lines=line(15,y(0),483,y(0),'#a4b9b3')+label(22,226,'0 米',grey,'start');
        const ray=(anchor,dir,color,base)=>line(px(anchor+dir*.2*3.23),y(3.23),px(anchor),y(0),color,base);
        lines+=ray(2.5,-1,grey,true)+ray(1.5,1,grey,true)+ray(a/2,-1,A,false)+ray(b/2,1,B,false);
        lines+=line(u,v+5,u,241,grey,true);
        lines+='<circle cx="250" cy="'+y(2.5)+'" r="7" stroke="'+grey+'" stroke-width="1.8" fill="white"/>';
        lines+='<circle cx="'+u+'" cy="'+v+'" r="5.6" fill="'+B+'"/>';
        lines+=label(u+32,v+6,'高 '+z.toFixed(2)+' 米',A,'start');
        lines+=label(px(a/2)+5,266,'甲 '+a.toFixed(1)+' 像素',A,'start');
        lines+=label(px(b/2)-5,266,'乙 '+b.toFixed(1)+' 像素',B,'end');
        lines+=label(180,29,'甲',A)+label(319,29,'乙',B);
        $('svg',box).innerHTML=lines;
        $('output',box).textContent=d.toFixed(1)+' 像素';
        $('.data',box).innerHTML=stats(['读数之差','横坐标','高度'],[(a-b).toFixed(1)+' 像素',x0.toFixed(2)+' 米',z.toFixed(2)+' 米']);
        $('.note',box).textContent=!d?'还没移动。两个记号相隔 2 像素，换成 1 米的水平间隔。':
            choice?'平均位置没动，石头算低了 '+(2.5-z).toFixed(2)+' 米。两条线在更低的地方相遇。':
            '两个记号一起左移，差没变。石头算出来向左偏了 '+(2-x0).toFixed(2)+' 米，高度没变。';
    }
    options($('.choices',box),['一起向左偏','相向偏'],0,update);
    slider.oninput=()=>update(choice);update(0);
}
function layerLesson(){
    const box=$('#lab2');
    box.innerHTML='<h3>十枚硬币怎样分</h3><label>远层代表距离<input type="range" min="11" max="30" step="1" value="17"><output></output></label>'+
        '<div class="choices"><button type="button" data-value="17">回到 17 米</button><button type="button" data-value="24">移到 24 米</button></div>'+
        '<div class="strip" aria-hidden="true"><span class="near" style="width:40%"></span><span class="far" style="width:30%"></span><span class="bg" style="width:30%"></span></div>'+
        '<div class="legend"><span>近层 4 枚</span><span>远层 3 枚</span><span>背景 3 枚</span></div>'+
        '<svg role="img" aria-label="两层两点与平均读数，单位米" viewBox="0 0 500 158"></svg>'+
        '<div class="data"></div><div class="note" aria-live="polite"></div>';
    const slider=$('input',box);
    function update(){
        const d=Number(slider.value), mean=(40+3*d)/7, px=m=>20+(m-7)*19;
        $('output',box).textContent=d+' 米';
        const line=(m,y,t,color,side,dx=0)=>'<circle r="6" cx="'+px(m)+'" cy="80" fill="'+color+'"/>'+
        '<path d="M'+px(m)+' 80 V'+y+'" stroke="'+color+'" stroke-width="1.8"/>'+
        '<text font-size="19" text-anchor="'+side+'" x="'+(px(m)+dx)+'" y="'+(y<80?y-9:y+21)+'" fill="'+color+'">'+t+'</text>';
        $('svg',box).innerHTML='<path d="M20 80H480" stroke="#b4c8bc" stroke-width="2"/>'+
            line(10,42,'近 10','#135d55','end',-6)+line(mean,119,'平均 '+mean.toFixed(2),'#102b2a','middle',8)+
            line(d,42,'远 '+d,'#a54921',d>=27?'end':'start',d>=27?-5:6);
        $('.data',box).innerHTML=stats(['合成灰度','前景中位数','前景平均'],['0.50','10 米',mean.toFixed(2)+' 米']);
        $('.note',box).textContent='只改代表距离，平均值变为 (40 + 3 × '+d+') ÷ 7 ≈ '+mean.toFixed(2)+' 米。颜色的三项完全没动。';
    }
    $$('button',box).forEach(b=>b.onclick=()=>{slider.value=b.dataset.value;update()});
    slider.oninput=update;update();
}
function scoreLesson(){
    const box=$('#lab3');
    box.innerHTML='<h3>同一幅图，换一把评分尺</h3><svg viewBox="0 0 500 235" role="img" aria-label="参照九个零一处负一，甲每格抬高二十厘米，乙全平"></svg>'+
        '<small>三排用同一竖向比例。虚线为每排的零面。第六格是坑底，相邻平地作坑沿。</small>'+
        '<div class="choices" role="group" aria-label="怎样评价地图"></div><div class="data"></div><div class="note" aria-live="polite"></div>';
    let view='';
    for (let i=0;i<3;i++){
        const y=29+78*i,color=['#536864','#056055','#a9481c'][i];
        view+='<text x="6" y="'+(y+6)+'" fill="'+color+'" font-size="18">'+['参考','甲','乙'][i]+'</text>'+
            '<path d="M62 '+y+'H476" stroke="#9eb3ad" stroke-dasharray="4 3"/>';
        for(let j=0;j<10;j++){
            const v=(i===2 ? 0 : (j===5 ? -1 : 0)+(i===1 ? .2 : 0)),x=66+j*41;
            view+='<path d="M'+x+' '+y+' v'+(-v*48)+'" stroke="'+color+'" opacity=".24" stroke-width="27"/>'+
                '<path d="M'+(x-13)+' '+(y-v*48)+'h26" stroke="'+color+'" stroke-width="3.7"/>';
        }
    }
    $('svg',box).innerHTML=view;
    const pairs=[['0.2 米','0.1 米','乙','乙只错一格。把那一格的一米平摊到十格，有坑这件事就被冲淡了。'],
        ['0.2 米','约 0.316 米','甲','先平方再平均，大错要付出更高代价。换个分数，赢家换了。'],
        ['1 米','0 米','甲','用坑沿减坑底。甲的 0.2 米共同偏高正好抵消了。乙根本看不见这个坑。']];
    function update(i){
        $('.data',box).innerHTML=stats([i===2?'甲的坑深':'甲的误差',i===2?'乙的坑深':'乙的误差','更合适'],pairs[i]);
        $('.note',box).textContent=pairs[i][3];
    }
    options($('.choices',box),['平均绝对误差','均方根误差','量坑深'],0,update);update(0);
}
function decisionLesson(){
    const box=$('#lab4');
    box.innerHTML='<h3>翻看三组材料的首例</h3><small>R230　模拟 · 每组第一个初相 · 归档值已舍入</small>'+
        '<div class="choices" role="group" aria-label="材料"></div><div class="gauges"></div><div class="note" aria-live="polite"></div>'+
        '<small>橙条表示真面回代误差占独立次名误差的比例。虚线在一半处。每行分母不同。</small>';
    const names=Object.keys(samples);
    function update(i){
        const [back,second]=samples[names[i]];
        $('.gauges',box).innerHTML=back.map((r,j)=>{
            const ratio=r/second[j]*100;
            // Halving a six-decimal display may require a seventh decimal.
            const half=(Math.round(second[j]*1e6)/2e6).toFixed(7).replace(/0$/,'');
            return '<div class="stat"><span>'+(j?'B':'A')+' 相　'+r.toFixed(6)+' ÷ '+second[j].toFixed(6)+'</span>'+
                '<strong>'+ratio.toFixed(1)+'%</strong></div><div class="scale" aria-hidden="true"><span style="width:'+ratio+
                '%"></span><i></i></div><div class="muted">按表内数值，需 ≤ '+half+'，实得 '+r.toFixed(6)+'</div>';
        }).join('');
        $('.note',box).textContent='真面领先，但两相的比例都超过 50%，未通过。这一例沿轴拟合也到达了 +0.8 米上限。'+
           (i===1?'此外 A 相还超过 0.008 的绝对误差限制。':'');
    }
    options($('.choices',box),names,0,update);update(0);
}
