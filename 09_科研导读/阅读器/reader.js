(function(){
const pages=$$('article'), menu=$('#menu'), main=$('#main'), query=$('#query');
const find=$('#searchDialog'), picture=$('#picture'), toast=$('#toast');
const name='lunar-study.v1.';
const get=k=>{try{return localStorage.getItem(name+k)}catch{return null}};
const set=(k,v)=>{try{if(v===null)localStorage.removeItem(name+k);else localStorage.setItem(name+k,v);return true}catch{return false}};
let active=$('#home'), sections=[], currentSection='', requested=false, timeout=0;
function say(s){
    clearTimeout(timeout);toast.textContent=s;toast.hidden=false;
    timeout=setTimeout(()=>toast.hidden=true,3500);
}
function toggleMenu(open){
    $('#rail').classList.toggle('open',open);$('#shield').hidden=!open;
    menu.setAttribute('aria-expanded',String(open));
    if(open)$('#rail a[aria-current]')?.focus({preventScroll:true});
}
menu.onclick=()=>toggleMenu(!$('#rail').classList.contains('open'));
$('#shield').onclick=()=>toggleMenu(false);
const fontSize=parseInt(getComputedStyle(document.documentElement).getPropertyValue('--font'),10)||18;
function font(value){
    const n=Math.max(15,Math.min(24,value));
    document.documentElement.style.setProperty('--font',n+'px');
    $('#smaller').disabled=n===15;$('#larger').disabled=n===24;
    return n;
}
let size=font(parseInt(get('size'),10)||fontSize);
function resizeText(change){
    const target=visibleBlock(), top=target?.getBoundingClientRect().top;
    size=font(size+change);set('size',String(size));
    if(target)scrollBy(0,target.getBoundingClientRect().top-top);
    progress();
}
$('#smaller').onclick=()=>resizeText(-1);$('#larger').onclick=()=>resizeText(1);
const web=$('#online');
if(web){
    for(const a of $$('[data-web]'))a.dataset.local=a.getAttribute('href');
    web.onchange=()=>{
        for(const a of $$('[data-web]')){
            a.href=web.checked?a.dataset.web:a.dataset.local;
            a.title=web.checked?'在 GitHub 打开':'在新窗口查看原文件';
        }
    };
    web.onchange();
}
// Text fragments double as search results and manual bookmarks. A visit never
// writes a progress record. Only an explicit click stores the selected location.
const index=[];
for(const page of pages){
    let section='';
    const nodes=$$('h1,h2,h3,p,li,tbody tr,.widget',page).filter(n=>!n.closest('.paths')&&!(n.tagName==='P'&&n.closest('li')));
    nodes.forEach((n,i)=>{
        if(n.tagName==='H2')section=n.textContent.trim();
        if(!n.id)n.id=page.id+'-p'+i;
        const content=(n.classList.contains('widget')?'动手试一试　'+section:
            $('img',n)?.alt||n.textContent).replace(/\s+/g,' ').trim();
        if(content)index.push({page,n,section,content,lower:content.toLowerCase()});
    });
    const input=$('.filter input',page);
    if(input){
        const rows=$$('tbody tr',page);
        const groups=$$('h2',page).map(h=>[h,h.nextElementSibling]);
        input.oninput=()=>{
            let count=0;
            const term=input.value.trim().toLowerCase();
            for(const row of rows){
                row.hidden=!row.textContent.toLowerCase().includes(term);
                if(!row.hidden)count++;
            }
            for(const [heading,table] of groups){
                const empty=!$('tbody tr:not([hidden])',table);
                table.hidden=empty;heading.hidden=empty;
            }
            $('.filter output',page).textContent=count+' / '+rows.length+' 项';
            if(active===page){toc();progress()}
        };
        input.oninput();
    }
}
function visibleBlock(){
    const y=$('header').offsetHeight+12;
    return index.find(r=>r.page===active&&r.n.getClientRects().length&&r.n.getBoundingClientRect().bottom>y)?.n||
           $('h1',active);
}
function showBookmark(key){
    const node=key&&document.getElementById(key);
    if(!node||!node.closest('article')){$('#saved').hidden=true;return}
    const item=index.find(r=>r.n===node);
    $('#saved').hidden=false;
    $('#jump').href='#'+node.id;
    $('#jump').textContent=node.closest('article').dataset.name+(item?.section?' · '+item.section:'');
}
showBookmark(get('stop'));
$('#mark').onclick=()=>{
    const id=visibleBlock().id;showBookmark(id);
    say(set('stop',id)?'书签已留在这台设备的当前浏览器。可在目录中续读。':'浏览器禁止保存，书签仅在本次打开时有效。');
};
$('#clearMark').onclick=()=>{
    showBookmark(null);set('stop',null);say('已清除这本导读的书签。');
};
function toc(){
    sections=$$('h2',active).filter(n=>!n.hidden);
    for(const box of [$('#toc'),$('#mobileToc nav')]){
        box.replaceChildren();
        for(const h of sections){
            const a=document.createElement('a');a.href='#'+h.id;a.textContent=h.textContent;box.append(a);
        }
    }
    $('#mobileToc').hidden=sections.length===0;
    $('.top').href='#'+active.id;currentSection='none';
}
function progress(){
    const y=$('header').offsetHeight+75;
    const at=sections.filter(h=>h.getBoundingClientRect().top<=y).at(-1)?.id||'';
    if(at!==currentSection){
        currentSection=at;
        for(const a of $$('#toc a,#mobileToc a')){
            if(a.hash==='#'+at)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current');
        }
        const a=$('#toc a[aria-current]');
        const aside=$('#right');
        if(a&&aside.clientHeight&&(a.getBoundingClientRect().bottom>innerHeight-28||a.getBoundingClientRect().top<y-60)){
            aside.scrollTop=a.offsetTop-78;
        }
        if(!at)aside.scrollTop=0;
    }
    const h=document.documentElement.scrollHeight-innerHeight;
    $('#progress').style.width=(h?Math.min(100,100*scrollY/h):0)+'%';
}
function update(){
    if(requested)return;
    requested=true;requestAnimationFrame(()=>{progress();requested=false});
}
function visit(){
    let target=document.getElementById(location.hash.slice(1));
    if(location.hash==='#main')target=$('h1',active);
    if(!target?.closest('article'))target=$('#home');
    active=target.closest('article');
    for(const page of pages)page.hidden=page!==active;
    toggleMenu(false);
    const filter=$('.filter input',active);
    if(filter&&filter.value){filter.value='';filter.oninput()}
    const reveal=target.closest('details');if(reveal)reveal.open=true;
    $('#mobileToc').open=false;
    $('#crumb').textContent=active.dataset.name;
    document.title=active.dataset.name+' · 月面科研导读';
    for(const a of $$('#rail nav a')){
        if(a.hash==='#'+active.id)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
    }
    const entry=$('#rail nav a[aria-current]'), rail=$('#rail');
    if(entry&&rail.clientHeight&&(entry.offsetTop>rail.scrollTop+rail.clientHeight-35||entry.offsetTop<rail.scrollTop)){
        rail.scrollTop=Math.max(0,entry.offsetTop-rail.clientHeight/2);
    }
    if(active.id==='home')rail.scrollTop=0;
    $$('.located').forEach(r=>r.classList.remove('located'));
    if(target.tagName==='TR')target.classList.add('located');
    toc();
    if(target===active){
        scrollTo(0,0);main.focus({preventScroll:true});
    }else{
        target.scrollIntoView({block:'start'});target.tabIndex=-1;target.focus({preventScroll:true});
    }
    update();
}
function go(hash){
    if(location.hash===hash)visit();
    else location.hash=hash;
}
if('scrollRestoration' in history)history.scrollRestoration='manual';
addEventListener('hashchange',visit);
document.addEventListener('click',e=>{
    const a=e.target.closest('a[href^="#"]');
    if(!a||e.ctrlKey||e.shiftKey||e.altKey||e.metaKey)return;
    e.preventDefault();
    if(find.open)find.close();
    go(a.hash);
});
addEventListener('scroll',update,{passive:true});
addEventListener('resize',()=>{if(innerWidth>860)toggleMenu(false);update()});
document.addEventListener('toggle',update,true);
function search(){
    const text=query.value.trim().toLowerCase(), hits=$('#hits'), message=$('#message');
    hits.replaceChildren();
    if(!text){message.textContent='搜索所有章节和索引。点一行回到原文。';return}
    const rows=index.filter(r=>r.lower.includes(text));
    rows.sort((a,b)=>Number(b.n.id.toLowerCase()===text)-Number(a.n.id.toLowerCase()===text));
    message.textContent=rows.length?'找到 '+rows.length+' 处'+(rows.length>45?'，先显示前 45 处。':'。'):'没有找到。可以换一个词，或只搜编号。';
    for(const r of rows.slice(0,45)){
        const hit=document.createElement('a'), line=document.createElement('small'), match=document.createElement('mark');
        line.textContent=r.page.dataset.name+(r.section?'　/　'+r.section:'');
        const pos=r.lower.indexOf(text),left=Math.max(pos-18,0),right=pos+text.length;
        hit.href='#'+r.n.id;match.textContent=r.content.slice(pos,right);
        hit.append(line,(left?'…':'')+r.content.slice(left,pos),match,r.content.slice(right,right+46)+(right+46<r.content.length?'…':''));
        hits.append(hit);
    }
}
function openFind(){toggleMenu(false);find.showModal();query.focus();query.select();search()}
$('#find').onclick=openFind;query.oninput=search;
query.onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing)$('#hits a')?.click()};
document.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&!e.isComposing){
        if(find.open){e.preventDefault();find.close()}
        else if(!picture.open)toggleMenu(false);
    }
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'&&!picture.open){
        e.preventDefault();if(!find.open)openFind();
    }
});
$$('.dismiss').forEach(b=>b.onclick=()=>b.closest('dialog').close());
const pan=$('#pan'), enlarged=$('#fullsize');
for(const button of $$('.image-open')){
    const image=$('img',button);
    image.addEventListener('load',update);
    button.onclick=()=>{
        enlarged.src=image.src;enlarged.alt=image.alt;$('#caption').textContent=image.alt;
        pan.classList.remove('active');$('#zoom').textContent='原图大小';picture.showModal();
    };
}
picture.onclose=()=>{enlarged.removeAttribute('src')};
$('#zoom').onclick=enlarged.onclick=()=>{
    const on=pan.classList.toggle('active');
    $('#zoom').textContent=on?'适应窗口':'原图大小';
    pan.scrollLeft=on?(pan.scrollWidth-pan.clientWidth)/2:0;pan.scrollTop=0;
};
let collapsed=[];
addEventListener('beforeprint',()=>{
    collapsed=$$('details.answer:not([open])',active);collapsed.forEach(d=>d.open=true);
    $$('img',active).forEach(img=>img.loading='eager');
});
addEventListener('afterprint',()=>collapsed.forEach(d=>d.open=false));
$('#print').onclick=()=>window.print();
rayLesson();layerLesson();scoreLesson();decisionLesson();
visit();
})();
