
/* =========================================================================
   ML NEURAL ATLAS — core engine
   ========================================================================= */
const CATS = [
  {id:'found', name:'Foundations', icon:'◆'},
  {id:'classic', name:'Classic ML', icon:'●'},
  {id:'deep', name:'Deep Networks', icon:'▲'},
  {id:'seq', name:'Sequence & Attention', icon:'≋'},
  {id:'gen', name:'Generative', icon:'✦'},
  {id:'apply', name:'Retrieval & Graphs', icon:'⬡'},
  {id:'align', name:'Alignment', icon:'⟡'},
];
const TOPICS = []; // filled by each module: {id,cat,title,tag,desc,init(el),destroy}
let ACTIVE = null;
let RAF_HANDLES = {};

function reg(t){ TOPICS.push(t); }

function fmt(n){ return (Math.round(n*100)/100).toString(); }
function relu(x){ return Math.max(0,x); }
function sigmoid(x){ return 1/(1+Math.exp(-x)); }
function tanhf(x){ return Math.tanh(x); }
function rnd(a,b){ return Math.random()*(b-a)+a; }
function rint(a,b){ return Math.floor(rnd(a,b+1)); }
function clamp(x,a,b){ return Math.max(a,Math.min(b,x)); }
function dot(a,b){ return a.reduce((s,v,i)=>s+v*b[i],0); }
function matvec(M,v){ return M.map(row=>dot(row,v)); }
function matmat(A,B){
  const r=A.length,k=B.length,c=B[0].length;
  const out=Array.from({length:r},()=>Array(c).fill(0));
  for(let i=0;i<r;i++)for(let j=0;j<c;j++){let s=0;for(let x=0;x<k;x++)s+=A[i][x]*B[x][j];out[i][j]=s;}
  return out;
}
function transpose(A){ return A[0].map((_,c)=>A.map(r=>r[c])); }
function softmaxArr(a){ const m=Math.max(...a); const e=a.map(x=>Math.exp(x-m)); const s=e.reduce((x,y)=>x+y,0); return e.map(x=>x/s); }

/* ---- DOM helpers ---- */
function el(tag, cls, html){ const e=document.createElement(tag); if(cls) e.className=cls; if(html!==undefined) e.innerHTML=html; return e; }
function q(sel, root){ return (root||document).querySelector(sel); }
function qa(sel, root){ return Array.from((root||document).querySelectorAll(sel)); }

/* ---- matrix renderer: builds a small HTML grid representing a matrix, with optional highlight cell-classes ---- */
function renderMatrix(container, label, M, opts){
  opts = opts || {};
  const block = el('div','matblock');
  if(label) block.appendChild(el('div','matlabel', label));
  const rows = M.length, cols = Array.isArray(M[0]) ? M[0].length : 1;
  const grid = el('div','matgrid');
  grid.style.gridTemplateColumns = `repeat(${cols}, 38px)`;
  M.forEach((row,ri)=>{
    const rowArr = Array.isArray(row) ? row : [row];
    rowArr.forEach((val,ci)=>{
      const cell = el('div','matcell', fmt(val));
      if(opts.cellClass) { const c = opts.cellClass(ri,ci,val); if(c) cell.classList.add(c); }
      grid.appendChild(cell);
    });
  });
  block.appendChild(grid);
  container.appendChild(block);
  return block;
}

function opNode(container, symbol){
  container.appendChild(el('div','opsign', symbol));
}

/* ---- canvas helper: returns a resized, DPI-aware 2d context ---- */
function makeCanvas(wrap, hCss){
  wrap.innerHTML='';
  const c = document.createElement('canvas');
  wrap.appendChild(c);
  const w = wrap.clientWidth || 600;
  const dpr = window.devicePixelRatio || 1;
  c.width = w*dpr; c.height = hCss*dpr;
  c.style.height = hCss+'px';
  const ctx = c.getContext('2d');
  ctx.scale(dpr,dpr);
  c._cssW = w; c._cssH = hCss;
  return {canvas:c, ctx, w, h:hCss};
}

/* ---- generic slider control builder ---- */
function makeCtrl(parent, id, labelText, min, max, step, value, onInput){
  const wrap = el('div','ctrl');
  const lab = el('label', null, `${labelText} <span id="${id}_v">${value}</span>`);
  wrap.appendChild(lab);
  const input = el('input');
  input.type='range'; input.id=id; input.min=min; input.max=max; input.step=step; input.value=value;
  input.addEventListener('input', ()=>{ q('#'+id+'_v').textContent = input.value; onInput(parseFloat(input.value)); });
  wrap.appendChild(input);
  parent.appendChild(wrap);
  return input;
}
function makeBtn(parent, label, cls, onClick){
  const b = el('button','btn '+(cls||''), label);
  b.addEventListener('click', onClick);
  parent.appendChild(b);
  return b;
}
function stopRaf(key){ if(RAF_HANDLES[key]){ cancelAnimationFrame(RAF_HANDLES[key]); delete RAF_HANDLES[key]; } if(RAF_HANDLES[key+'_int']){ clearInterval(RAF_HANDLES[key+'_int']); delete RAF_HANDLES[key+'_int']; } }

/* =========================================================================
   ROUTING / SHELL
   ========================================================================= */
function buildNav(){
  const tree = q('#navTree'); tree.innerHTML='';
  CATS.forEach((cat, ci)=>{
    const items = TOPICS.filter(t=>t.cat===cat.id);
    if(!items.length) return;
    const catEl = el('div','navcat');
    catEl.appendChild(el('div','navcat-title', `<span class="num">${cat.icon}</span> ${cat.name}`));
    items.forEach((t)=>{
      const idx = TOPICS.indexOf(t)+1;
      const item = el('div','navitem');
      item.dataset.id = t.id;
      item.innerHTML = `<span class="idx">${String(idx).padStart(2,'0')}</span><span class="dot"></span><span>${t.title}</span>`;
      item.addEventListener('click', ()=>goTo(t.id));
      catEl.appendChild(item);
    });
    tree.appendChild(catEl);
  });
}
function filterNav(){
  const term = q('#searchInput').value.toLowerCase();
  qa('.navitem').forEach(it=>{
    const t = TOPICS.find(x=>x.id===it.dataset.id);
    const match = !term || t.title.toLowerCase().includes(term) || (t.tag||'').toLowerCase().includes(term) || (t.desc||'').toLowerCase().includes(term);
    it.style.display = match ? 'flex' : 'none';
  });
  qa('.navcat').forEach(cat=>{
    const anyVisible = qa('.navitem', cat).some(i=>i.style.display!=='none');
    cat.style.display = anyVisible ? 'block' : 'none';
  });
}
function goTo(id){
  const t = TOPICS.find(x=>x.id===id);
  if(!t) return;
  Object.keys(RAF_HANDLES).forEach(stopRaf);
  if(ACTIVE && ACTIVE.destroy){ try{ ACTIVE.destroy(); }catch(e){console.warn(e);} }
  qa('.navitem').forEach(it=> it.classList.toggle('active', it.dataset.id===id));
  q('#crumbTitle').textContent = t.title;
  const stage = q('#stage');
  stage.innerHTML='';
  const hero = el('div','hero');
  hero.innerHTML = `<div class="eyebrow">${CATS.find(c=>c.id===t.cat).name} · ${t.tag||''}</div><h2>${t.title}</h2><p class="desc">${t.desc||''}</p>`;
  stage.appendChild(hero);
  const body = el('div','topicBody');
  stage.appendChild(body);
  ACTIVE = t;
  t.init(body);
  location.hash = id;
  window.scrollTo(0,0);
  q('#mainPane').scrollTop = 0;
}
function stepTopic(dir){
  const i = TOPICS.findIndex(t=>t.id===ACTIVE.id);
  const next = TOPICS[(i+dir+TOPICS.length)%TOPICS.length];
  goTo(next.id);
}

/* =========================================================================
   FOUNDATIONS
   ========================================================================= */

/* ---- 1. One Node (perceptron) ---- */
reg({
  id:'one-node', cat:'found', title:'One Node', tag:'Perceptron',
  desc:'The atom of every neural network: a weighted sum of inputs, a bias, and a nonlinearity. Drag the weights and watch the neuron fire — or die.',
  init(body){
    const panel = el('div','panel');
    panel.appendChild(el('div','panel-title','LIVE NEURON'));
    const controls = el('div','controls'); panel.appendChild(controls);
    const state = { x:[2,1,3], w:[1,-1,1], b:-5, act:'relu' };
    const actSel = el('div','ctrl');
    actSel.appendChild(el('label',null,'ACTIVATION'));
    const sel = el('select'); ['relu','sigmoid','tanh','linear'].forEach(a=>{ const o=el('option',null,a.toUpperCase()); o.value=a; sel.appendChild(o); });
    sel.addEventListener('change', ()=>{ state.act=sel.value; compute(); });
    actSel.appendChild(sel); controls.appendChild(actSel);
    ['w','x'].forEach(key=>{
      state[key].forEach((v,i)=>{
        makeCtrl(controls, `on_${key}${i}`, `${key}${i+1}`, -5, 5, 1, v, (val)=>{ state[key][i]=val; compute(); });
      });
    });
    makeCtrl(controls, 'on_b', 'bias', -10, 10, 1, state.b, (val)=>{ state.b=val; compute(); });

    const matRow = el('div','matrow'); panel.appendChild(matRow);
    const out = el('div','statrow'); panel.appendChild(out);
    const foot = el('div','footnote'); panel.appendChild(foot);

    function compute(){
      matRow.innerHTML='';
      renderMatrix(matRow, 'w', [state.w]);
      opNode(matRow,'·');
      renderMatrix(matRow, 'x', state.x.map(v=>[v]));
      opNode(matRow,'+');
      renderMatrix(matRow, 'b', [[state.b]]);
      const z = dot(state.w, state.x) + state.b;
      let y;
      if(state.act==='relu') y=relu(z); else if(state.act==='sigmoid') y=sigmoid(z); else if(state.act==='tanh') y=tanhf(z); else y=z;
      opNode(matRow,'=');
      const yBlock = renderMatrix(matRow, `${state.act}(z)`, [[y]], {cellClass:()=> y>0?'hot':'cold'});
      out.innerHTML='';
      const s1=el('div','stat'); s1.innerHTML=`<div class="k">pre-activation z</div><div class="v">${fmt(z)}</div>`; out.appendChild(s1);
      const s2=el('div','stat'); s2.innerHTML=`<div class="k">output y</div><div class="v">${fmt(y)}</div>`; out.appendChild(s2);
      const s3=el('div','stat'); s3.innerHTML=`<div class="k">fires?</div><div class="v">${y>0?'YES':'no'}</div>`; out.appendChild(s3);
      foot.innerHTML = `<b>z = w·x + b</b> = (${state.w.map(fmt).join(', ')})·(${state.x.map(fmt).join(', ')}) + ${fmt(state.b)} = <code>${fmt(z)}</code>, then squashed by <code>${state.act}</code> to get <code>${fmt(y)}</code>.`;
    }
    compute();
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 2. Four Nodes (single dense layer) ---- */
reg({
  id:'four-nodes', cat:'found', title:'Four Nodes', tag:'Dense Layer',
  desc:'Stack four perceptrons side by side and you get a layer: one weight matrix, one bias vector, four simultaneous decisions.',
  init(body){
    const panel = el('div','panel');
    panel.appendChild(el('div','panel-title','DENSE LAYER — 3 INPUTS → 4 OUTPUTS'));
    let W = [[1,-1,1],[1,1,0],[0,1,1],[1,0,1]];
    let b = [-5,0,1,-2];
    let x = [2,1,3];
    const controls = el('div','controls'); panel.appendChild(controls);
    x.forEach((v,i)=> makeCtrl(controls, `fn_x${i}`, `x${i+1}`, -5,5,1,v,(val)=>{ x[i]=val; compute(); }));
    makeBtn(controls,'Randomize Weights','amber', ()=>{ W=W.map(r=>r.map(()=>rint(-2,2))); b=b.map(()=>rint(-5,2)); compute(); });

    const matRow = el('div','matrow'); panel.appendChild(matRow);
    const svgWrap = el('div','canvasWrap'); svgWrap.style.marginTop='18px'; panel.appendChild(svgWrap);
    const foot = el('div','footnote'); panel.appendChild(foot);

    function compute(){
      matRow.innerHTML='';
      renderMatrix(matRow,'W (4×3)', W);
      opNode(matRow,'·');
      renderMatrix(matRow,'x',x.map(v=>[v]));
      opNode(matRow,'+');
      renderMatrix(matRow,'b',b.map(v=>[v]));
      const z = matvec(W,x).map((v,i)=>v+b[i]);
      const y = z.map(relu);
      opNode(matRow,'=');
      renderMatrix(matRow,'ReLU(z)', y.map(v=>[v]), {cellClass:(r,c,v)=> v>0?'hot':'cold'});

      // network diagram
      const NS = 220;
      let svg = `<svg class="svgdiag" viewBox="0 0 640 ${NS}" xmlns="http://www.w3.org/2000/svg">`;
      const xin = x.length, xout = y.length;
      const inX = 90, outX = 520, topPad=30;
      const inYs = Array.from({length:xin},(_,i)=> topPad + i*(NS-2*topPad)/(xin-1||1));
      const outYs = Array.from({length:xout},(_,i)=> topPad-10 + i*(NS-2*(topPad-10))/(xout-1));
      for(let i=0;i<xin;i++) for(let j=0;j<xout;j++){
        const strength = Math.abs(W[j][i]);
        svg += `<line class="edge${strength>0?(y[j]>0?' hot':''):''}" x1="${inX}" y1="${inYs[i]}" x2="${outX}" y2="${outYs[j]}" stroke-opacity="${0.25+0.2*strength}"/>`;
      }
      x.forEach((v,i)=>{ svg += `<circle class="node on" cx="${inX}" cy="${inYs[i]}" r="16"/><text class="lbl b" x="${inX}" y="${inYs[i]+4}" text-anchor="middle">${fmt(v)}</text>`; });
      y.forEach((v,j)=>{ svg += `<circle class="node ${v>0?'on':'off'}" cx="${outX}" cy="${outYs[j]}" r="16"/><text class="lbl b" x="${outX}" y="${outYs[j]+4}" text-anchor="middle">${fmt(v)}</text>`; });
      svg += `<text class="lbl" x="${inX}" y="${NS-6}" text-anchor="middle">INPUT x</text><text class="lbl" x="${outX}" y="${NS-6}" text-anchor="middle">OUTPUT y</text>`;
      svg += `</svg>`;
      svgWrap.innerHTML = svg;
      foot.innerHTML = `Each output <code>y_j = ReLU(W_j · x + b_j)</code>. Bright nodes fired (positive), dim nodes were clipped to zero by ReLU.`;
    }
    compute();
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 3. One Hidden Layer ---- */
reg({
  id:'hidden-layer', cat:'found', title:'One Hidden Layer', tag:'2-Layer MLP',
  desc:'Chain two dense layers together and a network gains its first hidden representation — a learned intermediate feature space between input and output.',
  init(body){
    const panel = el('div','panel');
    panel.appendChild(el('div','panel-title','FORWARD PASS'));
    const W1r=[[1,-1,1],[1,1,0],[0,1,1],[1,0,1]], b1=[-5,0,1,-2];
    const W2=[[1,1,-1,0],[0,0,1,-1]], b2=[-2,3];
    let x=[2,1,3];
    const controls=el('div','controls'); panel.appendChild(controls);
    x.forEach((v,i)=> makeCtrl(controls,`hl_x${i}`,`x${i+1}`,-5,5,1,v,(val)=>{x[i]=val;compute();}));
    const stepsWrap = el('div','gridcols'); panel.appendChild(stepsWrap);
    const left = el('div'); const right=el('div');
    stepsWrap.appendChild(left); stepsWrap.appendChild(right);
    const foot = el('div','footnote'); panel.appendChild(foot);
    function compute(){
      left.innerHTML=''; right.innerHTML='';
      left.appendChild(el('div','matlabel','LAYER 1 → HIDDEN h'));
      const r1=el('div','matrow'); left.appendChild(r1);
      renderMatrix(r1,'W₁',W1r); opNode(r1,'·'); renderMatrix(r1,'x',x.map(v=>[v])); opNode(r1,'+'); renderMatrix(r1,'b₁',b1.map(v=>[v]));
      const h = matvec(W1r,x).map((v,i)=>relu(v+b1[i]));
      opNode(r1,'='); renderMatrix(r1,'h',h.map(v=>[v]),{cellClass:()=>'hot'});

      right.appendChild(el('div','matlabel','LAYER 2 → OUTPUT y'));
      const r2=el('div','matrow'); right.appendChild(r2);
      renderMatrix(r2,'W₂',W2); opNode(r2,'·'); renderMatrix(r2,'h',h.map(v=>[v])); opNode(r2,'+'); renderMatrix(r2,'b₂',b2.map(v=>[v]));
      const y = matvec(W2,h).map((v,i)=>relu(v+b2[i]));
      opNode(r2,'='); renderMatrix(r2,'y',y.map(v=>[v]),{cellClass:()=>'warm'});

      foot.innerHTML = `Input <code>x</code> is transformed into a 4-D hidden code <code>h</code>, which the second layer reads to produce the 2-D output <code>y</code>. The hidden layer is the network's own invented feature space.`;
    }
    compute();
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 4. Matrix Multiplication ---- */
reg({
  id:'matmul', cat:'found', title:'Matrix Multiplication', tag:'The One Op That Runs The Universe',
  desc:'Nearly every step in deep learning reduces to this: rows dotted with columns. Step through it cell by cell.',
  init(body){
    const panel = el('div','panel');
    panel.appendChild(el('div','panel-title','A × B, STEP BY STEP'));
    let A=[[1,1],[-1,1]], B=[[1,5,2],[2,4,2]];
    let step = 0;
    const controls = el('div','controls'); panel.appendChild(controls);
    makeBtn(controls,'⟲ Randomize','amber', ()=>{ A=A.map(r=>r.map(()=>rint(-2,3))); B=B.map(r=>r.map(()=>rint(-2,3))); step=0; compute(); });
    makeBtn(controls,'◂ Prev Cell','', ()=>{ step=Math.max(0,step-1); compute(); });
    makeBtn(controls,'Next Cell ▸','primary', ()=>{ step=Math.min(A.length*B[0].length,step+1); compute(); });

    const matRow = el('div','matrow'); panel.appendChild(matRow);
    const foot = el('div','footnote'); panel.appendChild(foot);
    function compute(){
      const R=A.length, K=B.length, C=B[0].length;
      const out = Array.from({length:R},()=>Array(C).fill(null));
      let idx=0; let hi=null, hj=null;
      for(let i=0;i<R;i++)for(let j=0;j<C;j++){
        if(idx<step){ out[i][j] = dot(A[i], B.map(r=>r[j])); }
        else if(idx===step){ hi=i; hj=j; }
        idx++;
      }
      matRow.innerHTML='';
      renderMatrix(matRow,`A (${R}×${K})`, A, {cellClass:(r,c)=> (hi===null?false:r===hi)?'hot':false});
      opNode(matRow,'×');
      renderMatrix(matRow,`B (${K}×${C})`, B, {cellClass:(r,c)=> (hj===null?false:c===hj)?'warm':false});
      opNode(matRow,'=');
      renderMatrix(matRow,`A×B (${R}×${C})`, out.map(row=>row.map(v=> v===null? '·' : v)), {cellClass:(r,c)=> (hi===r&&hj===c)?'cold':(out[r][c]!==null?'hot':false)});
      if(hi!==null){
        foot.innerHTML = `Cell (${hi+1},${hj+1}) = row ${hi+1} of A · column ${hj+1} of B = (${A[hi].join(', ')})·(${B.map(r=>r[hj]).join(', ')}) = <code>${dot(A[hi], B.map(r=>r[hj]))}</code>. Click <b>Next Cell</b> to continue.`;
      } else {
        foot.innerHTML = `All ${R*C} cells computed. Matrix multiplication is a grid of dot products — attention, embeddings, and every linear layer boil down to this.`;
      }
    }
    compute();
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 5. Seven Layers ---- */
reg({
  id:'seven-layers', cat:'found', title:'Seven Layers', tag:'Deep Forward Pass',
  desc:'Depth is just repetition: chain enough dense layers and information gets compressed, expanded, and re-mixed again and again before it reaches an answer.',
  init(body){
    const panel = el('div','panel');
    panel.appendChild(el('div','panel-title','ANIMATED FORWARD PASS THROUGH 7 LAYERS'));
    const dims = [3,5,2,3,2,2,2,1];
    const Ws = []; const bs=[];
    for(let l=0;l<7;l++){
      Ws.push(Array.from({length:dims[l+1]},()=>Array.from({length:dims[l]},()=>rint(-1,1))));
      bs.push(Array.from({length:dims[l+1]},()=>rint(-2,2)));
    }
    let x0 = [3,4,5];
    const controls=el('div','controls'); panel.appendChild(controls);
    makeBtn(controls,'▶ Run Forward Pass','primary', ()=> animate());
    makeBtn(controls,'⟲ Reshuffle Weights','amber', ()=>{ for(let l=0;l<7;l++){ Ws[l]=Ws[l].map(r=>r.map(()=>rint(-1,1))); bs[l]=bs[l].map(()=>rint(-2,2)); } draw(-1); });
    const wrap = el('div','canvasWrap'); panel.appendChild(wrap);
    const foot = el('div','footnote'); panel.appendChild(foot);

    function forward(){
      let acts=[x0]; let cur=x0;
      for(let l=0;l<7;l++){ cur = matvec(Ws[l],cur).map((v,i)=>relu(v+bs[l][i])); acts.push(cur); }
      return acts;
    }
    let acts = forward();

    function draw(activeLayer){
      const {ctx,w,h} = makeCanvas(wrap, 320);
      ctx.clearRect(0,0,w,h);
      const pad=50; const colW=(w-2*pad)/(dims.length-1);
      const positions = dims.map((d,li)=>{
        const cx = pad+li*colW;
        return Array.from({length:d},(_,i)=> ({x:cx, y: h/2 + (i-(d-1)/2)*28 }));
      });
      // edges
      for(let li=0; li<dims.length-1; li++){
        for(let i=0;i<dims[li];i++) for(let j=0;j<dims[li+1];j++){
          ctx.strokeStyle = (li<activeLayer) ? 'rgba(94,234,212,.55)' : 'rgba(255,255,255,.06)';
          ctx.lineWidth = (li<activeLayer)?1.6:1;
          ctx.beginPath(); ctx.moveTo(positions[li][i].x,positions[li][i].y); ctx.lineTo(positions[li+1][j].x,positions[li+1][j].y); ctx.stroke();
        }
      }
      // nodes
      positions.forEach((col,li)=>{
        col.forEach((p,i)=>{
          const v = acts[li][i];
          const lit = li<=activeLayer;
          ctx.beginPath(); ctx.arc(p.x,p.y,13,0,7);
          ctx.fillStyle = lit ? (v>0?'rgba(94,234,212,.28)':'rgba(255,107,129,.18)') : '#161a23';
          ctx.fill();
          ctx.strokeStyle = lit ? (v>0?'#5eead4':'#ff6b81') : '#242a37';
          ctx.lineWidth=1.5; ctx.stroke();
          if(lit){ ctx.fillStyle='#e9ebf1'; ctx.font='11px JetBrains Mono'; ctx.textAlign='center'; ctx.fillText(fmt(v), p.x, p.y+4); }
        });
        ctx.fillStyle='#8890a4'; ctx.font='10px JetBrains Mono'; ctx.textAlign='center';
        ctx.fillText(li===0?'INPUT':(li===dims.length-1?'OUTPUT':'L'+li), col[0].x, h-14);
      });
    }
    function animate(){
      acts = forward();
      let layer=-1;
      stopRaf('sevenlayers');
      RAF_HANDLES['sevenlayers_int'] = setInterval(()=>{
        layer++; draw(layer);
        foot.innerHTML = layer<dims.length-1 ? `Layer ${layer+1} activated — ${dims[layer+1]} neurons.` : `Forward pass complete. Final output: <code>${acts[7].map(fmt).join(', ')}</code>.`;
        if(layer>=dims.length-1) stopRaf('sevenlayers');
      }, 420);
    }
    draw(dims.length-1);
    foot.innerHTML = `7 layers, widths ${dims.join(' → ')}. Press <b>Run Forward Pass</b> to animate activation flowing through the stack.`;
    body.appendChild(panel);
  },
  destroy(){ stopRaf('sevenlayers'); }
});

/* =========================================================================
   CLASSIC ML
   ========================================================================= */

/* ---- 6. Linear Regression (live gradient descent, TF.js) ---- */
reg({
  id:'linreg', cat:'classic', title:'Linear Regression', tag:'Gradient Descent, Live',
  desc:'The oldest trick in the book: fit a line by nudging its slope and intercept downhill against a loss surface, one gradient step at a time.',
  init(body){
    const panel = el('div','panel');
    panel.appendChild(el('div','panel-title','FITTING y = mx + b'));
    const controls=el('div','controls'); panel.appendChild(controls);
    const wrap=el('div','canvasWrap'); panel.appendChild(wrap);
    const stats = el('div','statrow'); panel.appendChild(stats);
    const foot = el('div','footnote'); panel.appendChild(foot);
    let N=28, trueM=rnd(-1.5,1.5), trueB=rnd(-2,2), noise=1.2;
    let xs=[], ys=[];
    function genData(){
      xs=[]; ys=[];
      for(let i=0;i<N;i++){ const x=rnd(-5,5); xs.push(x); ys.push(trueM*x+trueB+rnd(-noise,noise)); }
    }
    genData();
    let m=0, b=0, lr=0.02, running=false, iter=0;
    const lossHist=[];

    makeCtrl(controls,'lr_ctrl','learning rate',0.001,0.15,0.001,lr,(v)=>{lr=v;});
    makeCtrl(controls,'noise_ctrl','noise',0,4,0.1,noise,(v)=>{noise=v; genData(); reset();});
    makeBtn(controls,'▶ Train','primary', ()=>{ running=!running; runbtn.textContent = running?'❚❚ Pause':'▶ Train'; if(running) loop(); });
    const runbtn = controls.lastChild;
    makeBtn(controls,'⟲ New Data','amber', ()=>{ trueM=rnd(-1.5,1.5); trueB=rnd(-2,2); genData(); reset(); });
    function reset(){ m=0;b=0; iter=0; lossHist.length=0; running=false; runbtn.textContent='▶ Train'; draw(); }

    function step(){
      let gm=0, gb=0, loss=0;
      for(let i=0;i<N;i++){
        const pred=m*xs[i]+b; const err=pred-ys[i];
        gm += err*xs[i]; gb += err; loss += err*err;
      }
      gm/=N; gb/=N; loss/=N;
      m -= lr*gm*2; b -= lr*gb*2;
      iter++;
      lossHist.push(loss);
      if(lossHist.length>150) lossHist.shift();
      return loss;
    }
    function loop(){
      if(!running) return;
      const loss = step();
      draw();
      stats.innerHTML = `<div class="stat"><div class="k">iteration</div><div class="v">${iter}</div></div>
        <div class="stat"><div class="k">loss (mse)</div><div class="v">${fmt(loss)}</div></div>
        <div class="stat"><div class="k">m</div><div class="v">${fmt(m)}</div></div>
        <div class="stat"><div class="k">b</div><div class="v">${fmt(b)}</div></div>`;
      RAF_HANDLES['linreg'] = requestAnimationFrame(loop);
    }
    function draw(){
      const {ctx,w,h} = makeCanvas(wrap,340);
      ctx.clearRect(0,0,w,h);
      const px = x=> (x+6)/12*w; const py = y=> h - (y+8)/16*h;
      ctx.strokeStyle='rgba(255,255,255,.08)'; ctx.beginPath(); ctx.moveTo(0,py(0)); ctx.lineTo(w,py(0)); ctx.moveTo(px(0),0); ctx.lineTo(px(0),h); ctx.stroke();
      xs.forEach((x,i)=>{ ctx.beginPath(); ctx.arc(px(x),py(ys[i]),4,0,7); ctx.fillStyle='rgba(245,166,35,.75)'; ctx.fill(); });
      ctx.beginPath(); ctx.moveTo(px(-6), py(m*-6+b)); ctx.lineTo(px(6), py(m*6+b)); ctx.strokeStyle='#5eead4'; ctx.lineWidth=2.5; ctx.stroke();
      // mini loss curve
      if(lossHist.length>1){
        const lw=180, lh=70, lx=w-lw-16, ly=16;
        ctx.fillStyle='rgba(17,20,27,.85)'; ctx.fillRect(lx-8,ly-8,lw+16,lh+26);
        ctx.strokeStyle='#242a37'; ctx.strokeRect(lx-8,ly-8,lw+16,lh+26);
        ctx.fillStyle='#8890a4'; ctx.font='10px JetBrains Mono'; ctx.fillText('LOSS', lx, ly+lh+14);
        const maxL = Math.max(...lossHist, 0.001);
        ctx.beginPath();
        lossHist.forEach((L,i)=>{ const px2=lx+i/(lossHist.length-1)*lw; const py2=ly+lh-(L/maxL)*lh; if(i===0) ctx.moveTo(px2,py2); else ctx.lineTo(px2,py2); });
        ctx.strokeStyle='#ff6b81'; ctx.lineWidth=1.5; ctx.stroke();
      }
    }
    reset();
    foot.innerHTML = `Gradient descent updates <code>m</code> and <code>b</code> using <code>∂MSE/∂m</code> and <code>∂MSE/∂b</code> every step. Raise the learning rate too high and watch it overshoot.`;
    body.appendChild(panel);
  },
  destroy(){ stopRaf('linreg'); }
});

/* ---- 7. Logistic Regression / Decision Boundary ---- */
reg({
  id:'logreg', cat:'classic', title:'Logistic Regression', tag:'Linear Decision Boundary',
  desc:'Add a sigmoid to linear regression and it stops predicting numbers and starts predicting probabilities — carving the plane in two with a straight line.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','TRAINING A CLASSIFIER'));
    const controls=el('div','controls'); panel.appendChild(controls);
    const wrap=el('div','canvasWrap'); panel.appendChild(wrap);
    const stats=el('div','statrow'); panel.appendChild(stats);
    const foot=el('div','footnote'); panel.appendChild(foot);
    let pts=[];
    function genData(){
      pts=[];
      const cx1=rnd(-3,-1), cy1=rnd(-2,2), cx2=rnd(1,3), cy2=rnd(-2,2);
      for(let i=0;i<25;i++) pts.push({x:cx1+rnd(-1.6,1.6), y:cy1+rnd(-1.6,1.6), c:0});
      for(let i=0;i<25;i++) pts.push({x:cx2+rnd(-1.6,1.6), y:cy2+rnd(-1.6,1.6), c:1});
    }
    genData();
    let w1=0,w2=0,b=0, lr=0.08, running=false, iter=0;
    makeCtrl(controls,'lr2','learning rate',0.001,0.3,0.001,lr,(v)=>lr=v);
    makeBtn(controls,'▶ Train','primary', ()=>{ running=!running; rb.textContent=running?'❚❚ Pause':'▶ Train'; if(running) loop(); });
    const rb = controls.lastChild;
    makeBtn(controls,'⟲ New Data','amber', ()=>{ genData(); reset(); });
    function reset(){ w1=rnd(-.5,.5); w2=rnd(-.5,.5); b=0; iter=0; running=false; rb.textContent='▶ Train'; draw(); }
    function step(){
      let g1=0,g2=0,gb=0, loss=0;
      pts.forEach(p=>{
        const z=w1*p.x+w2*p.y+b; const pred=sigmoid(z); const err=pred-p.c;
        g1+=err*p.x; g2+=err*p.y; gb+=err;
        loss += -(p.c*Math.log(pred+1e-9)+(1-p.c)*Math.log(1-pred+1e-9));
      });
      const n=pts.length; g1/=n; g2/=n; gb/=n; loss/=n;
      w1-=lr*g1; w2-=lr*g2; b-=lr*gb; iter++;
      return loss;
    }
    function loop(){ if(!running) return; const loss=step(); draw();
      stats.innerHTML=`<div class="stat"><div class="k">iter</div><div class="v">${iter}</div></div><div class="stat"><div class="k">loss</div><div class="v">${fmt(loss)}</div></div>`;
      RAF_HANDLES['logreg']=requestAnimationFrame(loop);
    }
    function draw(){
      const {ctx,w,h}=makeCanvas(wrap,340);
      ctx.clearRect(0,0,w,h);
      const px=x=>(x+5)/10*w, py=y=>h-(y+5)/10*h;
      for(let gx=0; gx<w; gx+=6){ for(let gy=0; gy<h; gy+=6){
        const X=(gx/w)*10-5, Y=5-(gy/h)*10;
        const p = sigmoid(w1*X+w2*Y+b);
        ctx.fillStyle = p>0.5 ? `rgba(94,234,212,${0.08+0.1*(p-0.5)})` : `rgba(255,107,129,${0.08+0.1*(0.5-p)})`;
        ctx.fillRect(gx,gy,6,6);
      }}
      pts.forEach(p=>{ ctx.beginPath(); ctx.arc(px(p.x),py(p.y),5,0,7); ctx.fillStyle=p.c?'#5eead4':'#ff6b81'; ctx.fill(); ctx.strokeStyle='#0a0c10'; ctx.stroke(); });
    }
    reset();
    foot.innerHTML = `Decision boundary is where <code>sigmoid(w1·x + w2·y + b) = 0.5</code>. Teal region predicts class 1, rose predicts class 0.`;
    body.appendChild(panel);
  },
  destroy(){ stopRaf('logreg'); }
});

/* ---- 8. K-Means Clustering ---- */
reg({
  id:'kmeans', cat:'classic', title:'K-Means Clustering', tag:'Unsupervised Learning',
  desc:'No labels, just distances: assign every point to its nearest centroid, then drag each centroid to the mean of its points. Repeat until nothing moves.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','CLICK THE CANVAS TO ADD POINTS'));
    const controls=el('div','controls'); panel.appendChild(controls);
    const wrap=el('div','canvasWrap'); panel.appendChild(wrap);
    const foot=el('div','footnote'); panel.appendChild(foot);
    const colors=['#5eead4','#f5a623','#b794f6','#ff6b81','#7fd858'];
    let K=3, pts=[], centroids=[];
    function randPts(n){ pts=[]; for(let i=0;i<n;i++){ const cx=rnd(80,520), cy=rnd(40,280); pts.push({x:cx,y:cy,c:-1}); } }
    randPts(60);
    function initCentroids(){ centroids = Array.from({length:K},()=> ({x:rnd(80,520), y:rnd(40,280)})); }
    initCentroids();
    makeCtrl(controls,'kctrl','k (clusters)',2,5,1,K,(v)=>{K=v|0; initCentroids(); draw();});
    makeBtn(controls,'⟲ New Points','amber', ()=>{ randPts(60); initCentroids(); draw(); });
    makeBtn(controls,'▶ Step','primary', ()=> stepKmeans());
    makeBtn(controls,'▶▶ Run to Convergence','', ()=>{ for(let i=0;i<30;i++) stepKmeans(); });

    function stepKmeans(){
      pts.forEach(p=>{
        let best=0, bd=Infinity;
        centroids.forEach((c,ci)=>{ const d=(p.x-c.x)**2+(p.y-c.y)**2; if(d<bd){bd=d;best=ci;} });
        p.c=best;
      });
      centroids.forEach((c,ci)=>{
        const members = pts.filter(p=>p.c===ci);
        if(members.length){ c.x=members.reduce((s,p)=>s+p.x,0)/members.length; c.y=members.reduce((s,p)=>s+p.y,0)/members.length; }
      });
      draw();
    }
    function draw(){
      const {ctx,w,h}=makeCanvas(wrap,320);
      ctx.clearRect(0,0,w,h);
      pts.forEach(p=>{ ctx.beginPath(); ctx.arc(p.x,p.y,5,0,7); ctx.fillStyle = p.c>=0?colors[p.c%colors.length]:'#555c6d'; ctx.fill(); });
      centroids.forEach((c,ci)=>{
        ctx.beginPath(); ctx.arc(c.x,c.y,10,0,7); ctx.fillStyle=colors[ci%colors.length]; ctx.globalAlpha=.85; ctx.fill(); ctx.globalAlpha=1;
        ctx.strokeStyle='#0a0c10'; ctx.lineWidth=2; ctx.stroke();
        ctx.fillStyle='#0a0c10'; ctx.font='bold 10px JetBrains Mono'; ctx.textAlign='center'; ctx.fillText('★', c.x, c.y+3);
      });
      wrap.querySelector('canvas').onclick = (e)=>{
        const rect = e.target.getBoundingClientRect();
        pts.push({x:e.clientX-rect.left, y:e.clientY-rect.top, c:-1}); draw();
      };
    }
    draw();
    foot.innerHTML = `<b>Assignment step:</b> each point joins its nearest centroid. <b>Update step:</b> each centroid moves to the mean of its members. Click the canvas to drop new points and re-run.`;
    body.appendChild(panel);
  },
  destroy(){}
});

/* =========================================================================
   DEEP NETWORKS
   ========================================================================= */

/* ---- 9. MLP Architecture Builder ---- */
reg({
  id:'mlp-pytorch', cat:'deep', title:'MLP Architecture', tag:'Build-Your-Own Network',
  desc:'Stack Linear and activation layers like PyTorch\'s nn.Sequential and watch the shape of data change at every step.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','nn.Sequential BUILDER'));
    let layers = [ {type:'Linear', out:4}, {type:'ReLU'}, {type:'Linear', out:2}, {type:'Sigmoid'} ];
    let inDim = 3;
    const controls=el('div','controls'); panel.appendChild(controls);
    makeCtrl(controls,'indim','input dim',1,6,1,inDim,(v)=>{inDim=v|0; render();});
    makeBtn(controls,'+ Linear','', ()=>{ layers.push({type:'Linear', out:rint(2,5)}); render(); });
    makeBtn(controls,'+ ReLU','', ()=>{ layers.push({type:'ReLU'}); render(); });
    makeBtn(controls,'+ Sigmoid','', ()=>{ layers.push({type:'Sigmoid'}); render(); });
    makeBtn(controls,'⟲ Reset','amber', ()=>{ layers=[{type:'Linear',out:4},{type:'ReLU'},{type:'Linear',out:2},{type:'Sigmoid'}]; render(); });

    const codeWrap = el('div'); codeWrap.style.cssText='font-family:var(--mono); font-size:12.5px; background:var(--panel-2); border:1px solid var(--line); border-radius:9px; padding:16px; line-height:1.9; margin-top:6px;';
    panel.appendChild(codeWrap);
    const shapeWrap = el('div','canvasWrap'); shapeWrap.style.marginTop='16px'; panel.appendChild(shapeWrap);
    const foot=el('div','footnote'); panel.appendChild(foot);

    function render(){
      let dim = inDim;
      let code = `mlp_model = nn.Sequential(<br>`;
      const shapes = [dim];
      layers.forEach((l,i)=>{
        if(l.type==='Linear'){ code += `&nbsp;&nbsp;nn.Linear(${dim}, ${l.out}),<br>`; dim=l.out; }
        else { code += `&nbsp;&nbsp;nn.${l.type}(),<br>`; }
        shapes.push(dim);
      });
      code += `)`;
      codeWrap.innerHTML = code;
      const {ctx,w,h} = makeCanvas(shapeWrap, 160);
      ctx.clearRect(0,0,w,h);
      const n = shapes.length; const gap=(w-80)/(n-1||1);
      shapes.forEach((d,i)=>{
        const x=40+i*gap;
        ctx.fillStyle='#161a23'; ctx.strokeStyle='#5eead4'; ctx.lineWidth=1.5;
        ctx.beginPath(); ctx.roundRect(x-22,h/2-18,44,36,8); ctx.fill(); ctx.stroke();
        ctx.fillStyle='#e9ebf1'; ctx.font='bold 13px JetBrains Mono'; ctx.textAlign='center'; ctx.fillText(d, x, h/2+5);
        ctx.fillStyle='#8890a4'; ctx.font='10px JetBrains Mono'; ctx.fillText(i===0?'in':(i===n-1?'out':layers[i-1].type), x, h/2+36);
        if(i>0){ ctx.strokeStyle='#242a37'; ctx.beginPath(); ctx.moveTo(x-gap+22,h/2); ctx.lineTo(x-22,h/2); ctx.stroke(); }
      });
      foot.innerHTML = `Each <code>Linear(in,out)</code> changes the feature width; activations like <code>ReLU</code>/<code>Sigmoid</code> keep the shape but reshape the values. Final shape: <b>${dim}</b>.`;
    }
    render();
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 10. Backpropagation ---- */
reg({
  id:'backprop', cat:'deep', title:'Backpropagation', tag:'The Chain Rule at Scale',
  desc:'Forward pass computes the answer. Backward pass computes the blame: how much each weight contributed to the error, layer by layer, right to left.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','FORWARD (▸) THEN BACKWARD (◂)'));
    const controls=el('div','controls'); panel.appendChild(controls);
    let phase='forward', li=0;
    const dims=[3,4,2];
    const W1=[[1,-1,1],[1,1,0],[0,1,1],[1,0,1]], b1=[-5,0,1,-2];
    const W2=[[1,-1,0,0],[0,1,-1,1]], b2=[0,3];
    const x=[2,1,3]; const target=[1,0];
    let z1,a1,z2,a2,p, dz2,dW2,da1,dz1,dW1;
    function forwardPass(){
      z1 = matvec(W1,x).map((v,i)=>v+b1[i]); a1=z1.map(relu);
      z2 = matvec(W2,a1).map((v,i)=>v+b2[i]); a2=softmaxArr(z2);
      p = a2;
    }
    function backwardPass(){
      dz2 = a2.map((v,i)=>v-target[i]);
      dW2 = dz2.map(d=>a1.map(a=>d*a));
      da1 = transpose(W2).map(row=>dot(row,dz2));
      dz1 = da1.map((v,i)=> z1[i]>0? v : 0);
      dW1 = dz1.map(d=>x.map(xx=>d*xx));
    }
    forwardPass(); backwardPass();
    makeBtn(controls,'▶ Forward','primary', ()=>{ phase='forward'; forwardPass(); render(); });
    makeBtn(controls,'◂ Backward','amber', ()=>{ phase='backward'; backwardPass(); render(); });
    makeBtn(controls,'⟲ New Target','', ()=>{ target[0]=target[0]===1?0:1; target[1]=1-target[0]; forwardPass(); backwardPass(); render(); });

    const body1=el('div'); panel.appendChild(body1);
    const foot=el('div','footnote'); panel.appendChild(foot);
    function render(){
      body1.innerHTML='';
      if(phase==='forward'){
        body1.appendChild(el('div','matlabel','LAYER 1: z₁ = W₁x+b₁ → a₁ = ReLU(z₁)'));
        let r=el('div','matrow'); body1.appendChild(r);
        renderMatrix(r,'W₁',W1); opNode(r,'·'); renderMatrix(r,'x',x.map(v=>[v])); opNode(r,'='); renderMatrix(r,'a₁',a1.map(v=>[v]),{cellClass:()=>'hot'});
        body1.appendChild(el('div','matlabel','LAYER 2: z₂ = W₂a₁+b₂ → ŷ = softmax(z₂)'));
        r=el('div','matrow'); body1.appendChild(r);
        renderMatrix(r,'W₂',W2); opNode(r,'·'); renderMatrix(r,'a₁',a1.map(v=>[v])); opNode(r,'='); renderMatrix(r,'ŷ',a2.map(v=>[v]),{cellClass:()=>'warm'});
        foot.innerHTML = `Prediction <code>ŷ = (${a2.map(v=>fmt(v)).join(', ')})</code> vs target <code>(${target.join(', ')})</code>. Now hit <b>Backward</b> to see the blame propagate.`;
      } else {
        body1.appendChild(el('div','matlabel','∂L/∂z₂ = ŷ − target'));
        let r=el('div','matrow'); body1.appendChild(r);
        renderMatrix(r,'ŷ',a2.map(v=>[v])); opNode(r,'−'); renderMatrix(r,'target',target.map(v=>[v])); opNode(r,'='); renderMatrix(r,'∂L/∂z₂',dz2.map(v=>[v]),{cellClass:()=>'cold'});
        body1.appendChild(el('div','matlabel','∂L/∂W₂ = ∂L/∂z₂ ⊗ a₁ᵀ, then propagate to ∂L/∂a₁ = W₂ᵀ·∂L/∂z₂'));
        r=el('div','matrow'); body1.appendChild(r);
        renderMatrix(r,'∂L/∂W₂',dW2,{cellClass:()=>'cold'});
        opNode(r,'  ');
        renderMatrix(r,'∂L/∂a₁',da1.map(v=>[v]),{cellClass:()=>'cold'});
        body1.appendChild(el('div','matlabel','Through ReLU: ∂L/∂z₁ = ∂L/∂a₁ ⊙ 1[z₁>0], then ∂L/∂W₁'));
        r=el('div','matrow'); body1.appendChild(r);
        renderMatrix(r,'∂L/∂z₁',dz1.map(v=>[v]),{cellClass:()=>'cold'});
        opNode(r,'  ');
        renderMatrix(r,'∂L/∂W₁',dW1,{cellClass:()=>'cold'});
        foot.innerHTML = `Gradients flow <b>right to left</b>: each layer's error signal is multiplied by the local derivative, then handed backward. This is the chain rule, applied mechanically.`;
      }
    }
    render();
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 11. Dropout ---- */
reg({
  id:'dropout', cat:'deep', title:'Dropout', tag:'Regularization by Amnesia',
  desc:'During training, randomly silence a fraction of neurons on every pass, forcing the network to stop relying on any single one. At inference, everyone is awake.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','DROPOUT MASK, LIVE'));
    let p=0.4, neurons=16, mode='train';
    const controls=el('div','controls'); panel.appendChild(controls);
    makeCtrl(controls,'pctrl','drop probability p',0,0.8,0.05,p,(v)=>{p=v; regen();});
    makeBtn(controls,'⟲ Resample Mask','primary', ()=> regen());
    const modeSel=el('div','ctrl'); modeSel.appendChild(el('label',null,'MODE'));
    const sel=el('select'); ['train','inference'].forEach(m=>{const o=el('option',null,m.toUpperCase()); o.value=m; sel.appendChild(o);});
    sel.onchange=()=>{mode=sel.value; regen();}; modeSel.appendChild(sel); controls.appendChild(modeSel);

    const wrap=el('div','canvasWrap'); panel.appendChild(wrap);
    const stats=el('div','statrow'); panel.appendChild(stats);
    const foot=el('div','footnote'); panel.appendChild(foot);
    let acts, mask;
    function regen(){
      acts = Array.from({length:neurons},()=>rnd(1,10));
      mask = Array.from({length:neurons},()=> mode==='train' ? (Math.random()>p?1:0) : 1);
      const scale = mode==='train' ? 1/(1-p) : 1;
      draw(scale);
    }
    function draw(scale){
      const {ctx,w,h} = makeCanvas(wrap, 220);
      ctx.clearRect(0,0,w,h);
      const cols=8, rows=2, cw=w/cols, rh=h/rows;
      let kept=0;
      acts.forEach((a,i)=>{
        const cx=(i%cols)*cw+cw/2, cy=Math.floor(i/cols)*rh+rh/2;
        const alive = mask[i]>0;
        if(alive) kept++;
        const val = a*mask[i]*scale;
        ctx.beginPath(); ctx.arc(cx,cy,26,0,7);
        ctx.fillStyle = alive ? 'rgba(94,234,212,.2)' : 'rgba(255,107,129,.08)';
        ctx.fill();
        ctx.strokeStyle = alive ? '#5eead4' : '#ff6b81'; ctx.globalAlpha = alive?1:.4; ctx.lineWidth=1.5; ctx.stroke(); ctx.globalAlpha=1;
        ctx.fillStyle = alive?'#e9ebf1':'#555c6d'; ctx.font='12px JetBrains Mono'; ctx.textAlign='center';
        ctx.fillText(alive?fmt(val):'0', cx, cy+4);
      });
      stats.innerHTML = `<div class="stat"><div class="k">neurons kept</div><div class="v">${kept}/${neurons}</div></div>
        <div class="stat"><div class="k">scale factor</div><div class="v">${fmt(scale)}×</div></div>
        <div class="stat"><div class="k">mode</div><div class="v">${mode}</div></div>`;
    }
    regen();
    foot.innerHTML = `Training mode zeroes each neuron with probability <code>p</code> and rescales survivors by <code>1/(1−p)</code> so the expected sum stays constant. Inference mode uses every neuron, unscaled.`;
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 12. Batch Normalization ---- */
reg({
  id:'batchnorm', cat:'deep', title:'Batch Normalization', tag:'Standardize, Then Learn',
  desc:'Force every layer\'s activations to zero mean and unit variance across the batch, then let two learned parameters — scale and shift — decide how much of that to keep.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','MINI-BATCH NORMALIZATION'));
    let X = [[1,0,3,0],[0,3,1,1],[2,1,0,2]];
    let gamma=[2,3,-1], beta=[0,0,1];
    const controls=el('div','controls'); panel.appendChild(controls);
    makeBtn(controls,'⟲ New Batch','amber', ()=>{ X=X.map(r=>r.map(()=>rint(0,4))); render(); });
    gamma.forEach((g,i)=> makeCtrl(controls,`gam${i}`,`γ${i+1}`,-3,3,0.5,g,(v)=>{gamma[i]=v; render();}));
    beta.forEach((bt,i)=> makeCtrl(controls,`bet${i}`,`β${i+1}`,-3,3,0.5,bt,(v)=>{beta[i]=v; render();}));

    const stepsWrap = el('div'); panel.appendChild(stepsWrap);
    const foot=el('div','footnote'); panel.appendChild(foot);
    function mean(row){ return row.reduce((a,b)=>a+b,0)/row.length; }
    function variance(row,mu){ return row.reduce((a,b)=>a+(b-mu)**2,0)/row.length; }
    function render(){
      stepsWrap.innerHTML='';
      stepsWrap.appendChild(el('div','matlabel','MINI-BATCH X (features × batch)'));
      let r=el('div','matrow'); stepsWrap.appendChild(r);
      renderMatrix(r,'X',X);
      const mu = X.map(mean);
      const varr = X.map((row,i)=>variance(row,mu[i]));
      const std = varr.map(v=>Math.sqrt(v+1e-5));
      opNode(r,'μ,σ →');
      renderMatrix(r,'μ',mu.map(v=>[v]),{cellClass:()=>'warm'});
      renderMatrix(r,'σ',std.map(v=>[v]),{cellClass:()=>'warm'});

      const Xn = X.map((row,i)=> row.map(v=> (v-mu[i])/std[i]));
      stepsWrap.appendChild(el('div','matlabel','NORMALIZE: (X − μ) / σ'));
      r=el('div','matrow'); stepsWrap.appendChild(r);
      renderMatrix(r,'X_norm',Xn,{cellClass:()=>'hot'});

      const Y = Xn.map((row,i)=> row.map(v=> gamma[i]*v+beta[i]));
      stepsWrap.appendChild(el('div','matlabel','SCALE & SHIFT: γ · X_norm + β'));
      r=el('div','matrow'); stepsWrap.appendChild(r);
      renderMatrix(r,'γ',gamma.map(v=>[v])); opNode(r,'·'); renderMatrix(r,'X_norm',Xn); opNode(r,'+'); renderMatrix(r,'β',beta.map(v=>[v])); opNode(r,'='); renderMatrix(r,'Y',Y,{cellClass:()=>'cold'});
      foot.innerHTML = `Each <b>row</b> (feature) is normalized across the batch, then rescaled with trainable <code>γ</code> and shifted by trainable <code>β</code> — letting the network undo normalization if that helps.`;
    }
    render();
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 13. Residual Network ---- */
reg({
  id:'resnet', cat:'deep', title:'Residual Network', tag:'Skip Connections',
  desc:'Instead of learning a full transformation, a residual block learns only the correction — the "residual" — and adds it back onto the untouched input.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','X + F(X)'));
    let X=[2,1,0]; let W1=[[1,1,0],[0,1,-1],[1,0,1]], W2=[[0,0,1],[-1,0,0],[0,-1,0]];
    const controls=el('div','controls'); panel.appendChild(controls);
    X.forEach((v,i)=> makeCtrl(controls,`rn_x${i}`,`x${i+1}`,-3,3,1,v,(val)=>{X[i]=val; render();}));
    makeBtn(controls,'⟲ New Weights','amber', ()=>{ W1=W1.map(r=>r.map(()=>rint(-1,1))); W2=W2.map(r=>r.map(()=>rint(-1,1))); render(); });

    const svgWrap = el('div','canvasWrap'); panel.appendChild(svgWrap);
    const matWrap = el('div'); matWrap.style.marginTop='16px'; panel.appendChild(matWrap);
    const foot=el('div','footnote'); panel.appendChild(foot);
    function render(){
      const h1 = matvec(W1,X).map(relu);
      const h2 = matvec(W2,h1).map(relu);
      const out = h2.map((v,i)=> v+X[i]);
      const outAct = out.map(relu);
      svgWrap.innerHTML = `<svg class="svgdiag" viewBox="0 0 640 220" xmlns="http://www.w3.org/2000/svg">
        <rect class="node on" x="40" y="90" width="70" height="40" rx="8"/><text class="lbl b" x="75" y="114" text-anchor="middle">X</text>
        <path class="edge hot" d="M75,90 C75,30 560,30 560,140" />
        <rect class="node" x="150" y="90" width="90" height="40" rx="8"/><text class="lbl b" x="195" y="114" text-anchor="middle">weight·ReLU</text>
        <rect class="node" x="280" y="90" width="90" height="40" rx="8"/><text class="lbl b" x="325" y="114" text-anchor="middle">weight·ReLU</text>
        <circle class="node on" cx="470" cy="110" r="24"/><text class="lbl b" x="470" y="115" text-anchor="middle">+</text>
        <rect class="node" x="530" y="150" width="90" height="40" rx="8"/><text class="lbl b" x="575" y="174" text-anchor="middle">ReLU</text>
        <line class="edge hot" x1="110" y1="110" x2="150" y2="110"/>
        <line class="edge hot" x1="240" y1="110" x2="280" y2="110"/>
        <line class="edge hot" x1="370" y1="110" x2="446" y2="110"/>
        <line class="edge hot" x1="494" y1="115" x2="530" y2="160"/>
        <text class="lbl" x="75" y="150" text-anchor="middle">skip connection</text>
      </svg>`;
      matWrap.innerHTML='';
      let r=el('div','matrow'); matWrap.appendChild(r);
      renderMatrix(r,'X',X.map(v=>[v])); opNode(r,'→'); renderMatrix(r,'F₁(X)=h₁',h1.map(v=>[v]),{cellClass:()=>'hot'}); opNode(r,'→'); renderMatrix(r,'F₂(h₁)=F(X)',h2.map(v=>[v]),{cellClass:()=>'hot'});
      r=el('div','matrow'); r.style.marginTop='10px'; matWrap.appendChild(r);
      renderMatrix(r,'F(X)',h2.map(v=>[v])); opNode(r,'+'); renderMatrix(r,'X',X.map(v=>[v])); opNode(r,'='); renderMatrix(r,'ReLU(F(X)+X)',outAct.map(v=>[v]),{cellClass:()=>'warm'});
      foot.innerHTML = `The skip connection lets gradients flow straight back to <code>X</code> even if <code>F</code>'s gradient vanishes — this is why residual networks can be trained hundreds of layers deep.`;
    }
    render();
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 14. Autoencoder ---- */
reg({
  id:'autoencoder', cat:'deep', title:'Autoencoder', tag:'Compress, Then Reconstruct',
  desc:'Squeeze input through a narrow bottleneck and ask the network to rebuild it on the other side. Whatever survives the squeeze is the essential signal.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','ENCODE → BOTTLENECK → DECODE'));
    let X=[1,1,2,1];
    const We=[[1,0,1,0],[0,1,0,1]], be=[0,0];
    const Wd=[[1,0],[0,1],[1,1],[1,-1]], bd=[0,0,0,0];
    const controls=el('div','controls'); panel.appendChild(controls);
    X.forEach((v,i)=> makeCtrl(controls,`ae_x${i}`,`x${i+1}`,-2,4,1,v,(val)=>{X[i]=val; render();}));
    const wrap=el('div'); panel.appendChild(wrap);
    const barsWrap=el('div','canvasWrap'); barsWrap.style.marginTop='16px'; panel.appendChild(barsWrap);
    const foot=el('div','footnote'); panel.appendChild(foot);
    function render(){
      wrap.innerHTML='';
      const z = matvec(We,X).map((v,i)=>relu(v+be[i]));
      const xh = matvec(Wd,z).map((v,i)=>relu(v+bd[i]));
      let r=el('div','matrow'); wrap.appendChild(r);
      renderMatrix(r,'X (input)',X.map(v=>[v]));
      opNode(r,'→');
      renderMatrix(r,'z (bottleneck)',z.map(v=>[v]),{cellClass:()=>'hot'});
      opNode(r,'→');
      renderMatrix(r,'X̂ (reconstruction)',xh.map(v=>[v]),{cellClass:()=>'warm'});
      const loss = X.reduce((s,v,i)=>s+(v-xh[i])**2,0)/X.length;
      const {ctx,w,h}=makeCanvas(barsWrap,140);
      ctx.clearRect(0,0,w,h);
      const bw=(w-40)/(X.length*2);
      X.forEach((v,i)=>{
        const x0=20+i*2*bw;
        ctx.fillStyle='#5eead4'; ctx.fillRect(x0, h-20-v*20, bw*0.8, v*20);
        ctx.fillStyle='#f5a623'; ctx.fillRect(x0+bw, h-20-xh[i]*20, bw*0.8, xh[i]*20);
        ctx.fillStyle='#8890a4'; ctx.font='9px JetBrains Mono'; ctx.textAlign='center'; ctx.fillText('x'+(i+1), x0+bw, h-6);
      });
      foot.innerHTML = `Reconstruction MSE loss = <code>${fmt(loss)}</code>. Teal bars are the true input, amber bars are what the decoder rebuilt from just ${z.length} bottleneck numbers instead of ${X.length}.`;
    }
    render();
    body.appendChild(panel);
  },
  destroy(){}
});

/* =========================================================================
   SEQUENCE & ATTENTION
   ========================================================================= */

/* ---- 15. Recurrent Neural Network ---- */
reg({
  id:'rnn', cat:'seq', title:'Recurrent Neural Network', tag:'Memory Through Recurrence',
  desc:'An RNN reads a sequence one token at a time, folding each new input into a running hidden state — a single vector carrying everything seen so far.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','STEP THROUGH THE SEQUENCE'));
    const seq=[3,4,5,6];
    const A=[[1,-1],[1,1]], B=[[1],[2]], C=[[-1,1]];
    let t=-1, H=[0,0];
    const controls=el('div','controls'); panel.appendChild(controls);
    makeBtn(controls,'▶ Step','primary', ()=> step());
    makeBtn(controls,'⟲ Reset','amber', ()=>{ t=-1; H=[0,0]; render(); });
    const wrap=el('div'); panel.appendChild(wrap);
    const timelineWrap = el('div','canvasWrap'); timelineWrap.style.marginTop='16px'; panel.appendChild(timelineWrap);
    const foot=el('div','footnote'); panel.appendChild(foot);
    const outputs=[];
    function step(){
      if(t>=seq.length-1){ t=-1; H=[0,0]; outputs.length=0; render(); return; }
      t++;
      const x = seq[t];
      const Hnew = matvec(A,H).map((v,i)=> v + B[i][0]*x).map(relu);
      H = Hnew;
      const y = dot(C[0], H);
      outputs.push(y);
      render();
    }
    function render(){
      wrap.innerHTML='';
      const r=el('div','matrow'); wrap.appendChild(r);
      renderMatrix(r,'A',A); renderMatrix(r,'B',B); renderMatrix(r,'C',C);
      const r2=el('div','matrow'); r2.style.marginTop='12px'; wrap.appendChild(r2);
      renderMatrix(r2, t>=0?`x_${t+1}`:'x', [[t>=0?seq[t]:'—']]);
      opNode(r2,'→');
      renderMatrix(r2,'H (hidden)', H.map(v=>[v]), {cellClass:()=>'hot'});
      opNode(r2,'→');
      renderMatrix(r2,'y', [[outputs.length? fmt(outputs[outputs.length-1]) : '—']], {cellClass:()=>'warm'});

      const {ctx,w,h} = makeCanvas(timelineWrap, 160);
      ctx.clearRect(0,0,w,h);
      const gap = (w-80)/(seq.length-1);
      seq.forEach((x,i)=>{
        const cx = 40+i*gap;
        ctx.beginPath(); ctx.arc(cx,50,18,0,7); ctx.fillStyle= i<=t?'rgba(94,234,212,.22)':'#161a23'; ctx.fill();
        ctx.strokeStyle = i<=t? '#5eead4':'#242a37'; ctx.lineWidth=1.5; ctx.stroke();
        ctx.fillStyle='#e9ebf1'; ctx.font='12px JetBrains Mono'; ctx.textAlign='center'; ctx.fillText(x, cx,54);
        ctx.fillStyle='#8890a4'; ctx.font='9px JetBrains Mono'; ctx.fillText('x'+(i+1), cx, 24);
        if(i<=t && outputs[i]!==undefined){
          ctx.beginPath(); ctx.arc(cx,110,16,0,7); ctx.fillStyle='rgba(245,166,35,.2)'; ctx.fill(); ctx.strokeStyle='#f5a623'; ctx.stroke();
          ctx.fillStyle='#f5a623'; ctx.font='11px JetBrains Mono'; ctx.fillText(fmt(outputs[i]), cx, 114);
          ctx.fillStyle='#8890a4'; ctx.font='9px JetBrains Mono'; ctx.fillText('y'+(i+1), cx, 140);
        }
        if(i>0){ ctx.strokeStyle= i<=t?'#5eead4':'#242a37'; ctx.beginPath(); ctx.moveTo(cx-gap+18,50); ctx.lineTo(cx-18,50); ctx.stroke(); }
      });
      foot.innerHTML = t<0 ? `Press Step to feed <code>x₁=${seq[0]}</code> into the recurrence <code>H = ReLU(A·H + B·x)</code>.` :
        `Step ${t+1}: hidden state updated from x=${seq[t]}, producing output y=${fmt(outputs[t])}. The same A, B, C are reused at every timestep.`;
    }
    render();
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 16. Mamba S6 (selective scan, simplified) ---- */
reg({
  id:'mamba', cat:'seq', title:"Mamba's S6 Model", tag:'Selective State-Space Scan',
  desc:'Like an RNN, but the transition itself is generated per-token — the model chooses, at each step, how much of the past to keep or forget.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','SELECTIVE SCAN'));
    const seq=[3,4,5,6];
    let t=-1; let state=0;
    const gates = seq.map(()=> rnd(0.2,0.95)); // "selective" forget gate per step, in [0,1]
    const controls=el('div','controls'); panel.appendChild(controls);
    makeBtn(controls,'▶ Step Scan','primary', ()=> step());
    makeBtn(controls,'⟲ Reset','amber', ()=>{ t=-1; state=0; render(); });
    const wrap = el('div','canvasWrap'); panel.appendChild(wrap);
    const foot = el('div','footnote'); panel.appendChild(foot);
    const states=[0];
    function step(){
      if(t>=seq.length-1){ t=-1; state=0; states.length=1; states[0]=0; render(); return; }
      t++;
      const keep = gates[t];
      state = keep*state + (1-keep)*seq[t]*2 - (1-keep); // toy selective update
      states.push(state);
      render();
    }
    function render(){
      const {ctx,w,h}=makeCanvas(wrap, 260);
      ctx.clearRect(0,0,w,h);
      const gap=(w-80)/(seq.length-1);
      seq.forEach((x,i)=>{
        const cx=40+i*gap;
        const active = i<=t;
        ctx.beginPath(); ctx.arc(cx,60,20,0,7); ctx.fillStyle=active?'rgba(183,148,246,.22)':'#161a23'; ctx.fill();
        ctx.strokeStyle=active?'#b794f6':'#242a37'; ctx.lineWidth=1.5; ctx.stroke();
        ctx.fillStyle='#e9ebf1'; ctx.font='12px JetBrains Mono'; ctx.textAlign='center'; ctx.fillText(x, cx,64);
        ctx.fillStyle='#8890a4'; ctx.font='9px JetBrains Mono'; ctx.fillText('token '+(i+1), cx, 30);
        ctx.fillStyle= active? '#f5a623':'#555c6d'; ctx.font='10px JetBrains Mono'; ctx.fillText('gate '+fmt(gates[i]), cx, 100);
        if(i<states.length-1 && i<=t){
          ctx.beginPath(); ctx.arc(cx,170,18,0,7); ctx.fillStyle='rgba(94,234,212,.2)'; ctx.fill(); ctx.strokeStyle='#5eead4'; ctx.stroke();
          ctx.fillStyle='#5eead4'; ctx.font='11px JetBrains Mono'; ctx.fillText(fmt(states[i+1]), cx, 174);
          ctx.fillStyle='#8890a4'; ctx.font='9px JetBrains Mono'; ctx.fillText('state h'+(i+1), cx, 200);
        }
        if(i>0){ const on = i<=t; ctx.strokeStyle= on?'#5eead4':'#242a37'; ctx.beginPath(); ctx.moveTo(cx-gap+18,170); ctx.lineTo(cx-18,170); ctx.stroke(); }
      });
      foot.innerHTML = t<0 ? `Each token gets its own <b>gate</b> (how much of the past state to keep) — computed from the token itself, not fixed like a normal RNN. Press Step to scan.`
        : `At step ${t+1}, gate=${fmt(gates[t])} controls the mix of old state vs. new token → running state h=${fmt(state)}. High gate = remember; low gate = overwrite.`;
    }
    render();
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 17. LLM Sampling ---- */
reg({
  id:'llm-sample', cat:'seq', title:'LLM Sampling', tag:'From Probabilities to Words',
  desc:'A language model never picks a word — it produces a probability over the whole vocabulary. Sampling is the coin-flip that turns that distribution into text.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','TEMPERATURE-CONTROLLED SAMPLING'));
    const vocab=['I','you','they','are','am','how','why','where','who','what'];
    let logits = vocab.map(()=> rnd(-1,3));
    let temp = 1.0;
    const controls=el('div','controls'); panel.appendChild(controls);
    makeCtrl(controls,'temp_ctrl','temperature',0.1,2.5,0.1,temp,(v)=>{temp=v; render();});
    makeBtn(controls,'⟲ New Logits','amber', ()=>{ logits=vocab.map(()=>rnd(-1,3)); render(); });
    makeBtn(controls,'🎲 Sample Token','primary', ()=> sampleOne());
    const wrap=el('div','canvasWrap'); panel.appendChild(wrap);
    const genWrap = el('div'); genWrap.style.cssText='margin-top:14px; font-family:var(--mono); font-size:20px; color:var(--teal); min-height:30px;'; panel.appendChild(genWrap);
    const foot=el('div','footnote'); panel.appendChild(foot);
    let generated=[];
    function probs(){
      const scaled = logits.map(l=> l/temp);
      return softmaxArr(scaled);
    }
    function sampleOne(){
      const p = probs();
      let r = Math.random(), acc=0, chosen=vocab[vocab.length-1];
      for(let i=0;i<p.length;i++){ acc+=p[i]; if(r<=acc){ chosen=vocab[i]; break; } }
      generated.push(chosen);
      if(generated.length>12) generated.shift();
      genWrap.textContent = generated.join(' ');
      logits = vocab.map(()=> rnd(-1,3));
      render();
    }
    function render(){
      const p = probs();
      const {ctx,w,h} = makeCanvas(wrap, 260);
      ctx.clearRect(0,0,w,h);
      const bw = w/vocab.length;
      const maxp = Math.max(...p);
      vocab.forEach((word,i)=>{
        const bh = (p[i]/maxp)*180;
        ctx.fillStyle = `rgba(94,234,212,${0.25+0.55*(p[i]/maxp)})`;
        ctx.fillRect(i*bw+8, h-30-bh, bw-16, bh);
        ctx.fillStyle='#8890a4'; ctx.font='10px JetBrains Mono'; ctx.textAlign='center';
        ctx.fillText(word, i*bw+bw/2, h-14);
        ctx.fillStyle='#e9ebf1'; ctx.font='9px JetBrains Mono'; ctx.fillText((p[i]*100).toFixed(0)+'%', i*bw+bw/2, h-34-bh);
      });
      foot.innerHTML = `Temperature <code>${fmt(temp)}</code> reshapes the softmax: low temperature sharpens toward the top word (greedy-like), high temperature flattens the distribution toward uniform (more random). Click <b>Sample Token</b> to draw one and continue the sentence.`;
    }
    render();
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 18. Self Attention ---- */
reg({
  id:'self-attention', cat:'seq', title:'Self Attention', tag:'Tokens Reading Each Other',
  desc:'Every token asks a Query, every token offers a Key; their dot products become weights that blend everyone\'s Value into a new, context-aware feature.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','Q · Kᵀ → SOFTMAX → WEIGHTED SUM OF V'));
    const X = [[2,0,0,2],[0,1,0,0],[0,2,1,0],[0,0,1,1],[2,0,0,0],[1,0,1,1]]; // 6 features x 4 tokens layout transposed below
    const n=4; // tokens
    const feat = [[2,0,0,2],[0,1,0,0],[0,2,1,0],[0,0,1,1],[2,0,0,0],[1,0,1,1]]; // 6 x 4
    const WQ=[[1,1,0,0,0,0],[0,1,0,1,0,0],[0,0,1,0,1,1]];
    const WK=[[0,0,1,0,0,0],[0,1,0,0,0,0],[1,0,0,0,0,-1]];
    const WV=[[10,0,0,0,0,0],[0,0,0,10,0,0],[0,10,0,0,0,0]];
    const controls=el('div','controls'); panel.appendChild(controls);
    let dk=3;
    makeBtn(controls,'⟲ New Features','amber', ()=>{ feat.forEach(r=>r.forEach((_,i)=> r[i]=rint(0,3))); render(); });
    const wrap=el('div'); panel.appendChild(wrap);
    const heatWrap = el('div','canvasWrap'); heatWrap.style.marginTop='16px'; panel.appendChild(heatWrap);
    const foot=el('div','footnote'); panel.appendChild(foot);
    function render(){
      wrap.innerHTML='';
      const Q = matmat(WQ,feat); // 3 x 4
      const K = matmat(WK,feat);
      const V = matmat(WV,feat);
      let r=el('div','matrow'); wrap.appendChild(r);
      renderMatrix(r,'X (features×tokens)',feat);
      r=el('div','matrow'); r.style.marginTop='10px'; wrap.appendChild(r);
      renderMatrix(r,'Q=WQ·X',Q,{cellClass:()=>'hot'});
      renderMatrix(r,'K=WK·X',K,{cellClass:()=>'warm'});
      renderMatrix(r,'V=WV·X',V,{cellClass:()=>'cold'});

      // scores = K^T Q / sqrt(dk)  -> n x n
      const Kt = transpose(K);
      const scores = matmat(Kt, Q).map(row=>row.map(v=> v/Math.sqrt(dk)));
      const A = scores.map(row=> softmaxArr(row));
      // Z = V * A  (feature dim x n)
      const Z = Array.from({length:V.length},(_,fi)=> Array.from({length:n},(_,tj)=> dot(V[fi], A.map(r=>r[tj]))));

      const {ctx,w,h} = makeCanvas(heatWrap, 220);
      ctx.clearRect(0,0,w,h);
      const cell = Math.min(46, (w-160)/n);
      const ox=140, oy=20;
      ctx.fillStyle='#8890a4'; ctx.font='10px JetBrains Mono'; ctx.textAlign='center';
      ctx.fillText('ATTENTION WEIGHTS A (rows=query token, cols=key token)', w/2, 12);
      for(let i=0;i<n;i++) for(let j=0;j<n;j++){
        const v=A[i][j];
        ctx.fillStyle = `rgba(94,234,212,${0.12+0.75*v})`;
        ctx.fillRect(ox+j*cell, oy+i*cell, cell-3, cell-3);
        ctx.fillStyle='#0a0c10'; ctx.font='10px JetBrains Mono';
        ctx.fillText((v*100).toFixed(0), ox+j*cell+cell/2-1, oy+i*cell+cell/2+4);
      }
      const foot2 = el('div'); foot2.style.marginTop='14px';
      const r2=el('div','matrow'); foot2.appendChild(r2);
      renderMatrix(r2,'Z (attention-weighted output)', Z, {cellClass:()=>'hot'});
      heatWrap.appendChild(foot2);
      foot.innerHTML = `Row <code>i</code> of A shows how much token <code>i</code> attends to every other token. Z blends the Values by those weights — token 3's output is now a mixture informed by the whole sequence.`;
    }
    render();
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 19. Transformer Block ---- */
reg({
  id:'transformer', cat:'seq', title:'Transformer Block', tag:'Attention + Feed-Forward',
  desc:'One block, two sub-layers: attention lets tokens exchange information; a position-wise feed-forward network then processes each token independently.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','ATTENTION → FFN → NEXT BLOCK'));
    const A = [[1,0,0,0,1],[1,1,0,0,0],[0,1,1,0,0],[0,0,1,1,0],[0,0,0,1,1]]; // attention weight matrix (already normalized-ish, 5 tokens)
    const feat=[[5,6,0,7,0],[0,2,4,0,3],[1,0,1,1,0]];
    const Wffn1=[[1,-1,0,1],[1,1,0,0],[0,1,1,1],[-1,1,1,0]];
    const Wffn2=[[1,0,0,-1,0],[0,1,1,0,0],[0,0,1,-1,1]];
    const wrap=el('div'); panel.appendChild(wrap);
    const foot=el('div','footnote'); panel.appendChild(foot);
    function render(){
      wrap.innerHTML='';
      wrap.appendChild(el('div','matlabel','STEP 1 — ATTENTION: Z = X · Aᵀ'));
      let r=el('div','matrow'); wrap.appendChild(r);
      renderMatrix(r,'X',feat); opNode(r,'·'); renderMatrix(r,'Aᵀ (attn weights)',transpose(A)); opNode(r,'=');
      const Zreal = matmat(feat, transpose(A));
      renderMatrix(r,'Z',Zreal,{cellClass:()=>'hot'});

      wrap.appendChild(el('div','matlabel','STEP 2 — FEED-FORWARD (expand): ReLU(W₁·Z)'));
      r=el('div','matrow'); wrap.appendChild(r);
      renderMatrix(r,'W₁',Wffn1); opNode(r,'·'); renderMatrix(r,'Z',Zreal); opNode(r,'=');
      const H = matmat(Wffn1, Zreal).map(row=>row.map(relu));
      renderMatrix(r,'ReLU(W₁Z)',H,{cellClass:()=>'warm'});

      wrap.appendChild(el('div','matlabel','STEP 3 — FEED-FORWARD (project back): W₂·H'));
      r=el('div','matrow'); wrap.appendChild(r);
      renderMatrix(r,'W₂',Wffn2); opNode(r,'·'); renderMatrix(r,'H',H); opNode(r,'=');
      const Out = matmat(Wffn2, H);
      renderMatrix(r,'next block input',Out,{cellClass:()=>'cold'});

      foot.innerHTML = `Attention mixes information <b>across tokens</b> (columns); the feed-forward network then transforms <b>each token's features independently</b> (each column same W₁, W₂). Stack many of these blocks and you have a Transformer.`;
    }
    render();
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 20. Mixture of Experts / Switch Transformer ---- */
reg({
  id:'moe', cat:'seq', title:'Mixture of Experts', tag:'Route, Not Everything',
  desc:'Instead of running every token through one giant feed-forward network, a gate picks a small subset of specialist "experts" per token — more capacity, same compute.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','GATE → ROUTE → EXPERT FFN'));
    const tokens=5;
    const gateW = [[1,-1,0],[1,0,-2],[-1,1,1]]; // 3 experts x 3 feat
    const feat = [[5,6,0,7,0],[0,2,4,0,3],[1,0,1,1,0]];
    const experts = {
      A:[[1,0,-1],[0,1,0],[0,0,-1]],
      B:[[0,0,-1],[1,0,0],[1,1,-1]],
      C:[[1,0,0],[0,1,1],[0,1,0]],
    };
    const expertNames=['A','B','C'];
    const controls=el('div','controls'); panel.appendChild(controls);
    makeBtn(controls,'⟲ New Tokens','amber', ()=>{ feat.forEach(r=>r.forEach((_,i)=> r[i]=rint(0,7))); render(); });
    const wrap=el('div'); panel.appendChild(wrap);
    const routeWrap = el('div','canvasWrap'); routeWrap.style.marginTop='16px'; panel.appendChild(routeWrap);
    const foot=el('div','footnote'); panel.appendChild(foot);
    function render(){
      wrap.innerHTML='';
      const gateLogits = matmat(gateW, feat); // 3 experts x tokens
      const chosen = [];
      for(let t=0;t<tokens;t++){
        let best=0, bv=-Infinity;
        for(let e=0;e<3;e++){ if(gateLogits[e][t]>bv){bv=gateLogits[e][t]; best=e;} }
        chosen.push(best);
      }
      let r=el('div','matrow'); wrap.appendChild(r);
      renderMatrix(r,'X (tokens)',feat);
      opNode(r,'→ gate →');
      renderMatrix(r,'gate logits',gateLogits,{cellClass:(ri,ci)=> chosen[ci]===ri?'hot':false});

      const {ctx,w,h}=makeCanvas(routeWrap, 220);
      ctx.clearRect(0,0,w,h);
      const colors={A:'#5eead4',B:'#f5a623',C:'#b794f6'};
      const tw=(w-80)/tokens;
      for(let t=0;t<tokens;t++){
        const tx=40+t*tw+tw/2;
        ctx.beginPath(); ctx.arc(tx,40,16,0,7); ctx.fillStyle='#161a23'; ctx.fill(); ctx.strokeStyle='#242a37'; ctx.stroke();
        ctx.fillStyle='#e9ebf1'; ctx.font='10px JetBrains Mono'; ctx.textAlign='center'; ctx.fillText('tok'+(t+1), tx, 44);
        const ex = expertNames[chosen[t]];
        const ey = 150 + chosen[t]*0;
        const targetX = 100+chosen[t]*180;
        ctx.strokeStyle = colors[ex]; ctx.lineWidth=1.6;
        ctx.beginPath(); ctx.moveTo(tx,56); ctx.bezierCurveTo(tx,110, targetX,110, targetX,150); ctx.stroke();
      }
      expertNames.forEach((name,i)=>{
        const ex = 100+i*180;
        ctx.beginPath(); ctx.roundRect(ex-50,150,100,40,10); ctx.fillStyle= 'rgba(255,255,255,.03)'; ctx.fill();
        ctx.strokeStyle=colors[name]; ctx.lineWidth=1.5; ctx.stroke();
        ctx.fillStyle=colors[name]; ctx.font='bold 12px JetBrains Mono'; ctx.textAlign='center'; ctx.fillText('Expert '+name, ex, 174);
        const count = chosen.filter(c=>c===i).length;
        ctx.fillStyle='#8890a4'; ctx.font='10px JetBrains Mono'; ctx.fillText(count+' tokens routed', ex, 205);
      });
      foot.innerHTML = `Argmax of the gate logits assigns each token to exactly one expert (top-1 routing, like Switch Transformer). Only the chosen expert's feed-forward network runs for that token — a sparse, cheaper alternative to one giant dense FFN.`;
    }
    render();
    body.appendChild(panel);
  },
  destroy(){}
});

/* =========================================================================
   GENERATIVE
   ========================================================================= */

/* ---- 21. Generative Adversarial Network ---- */
reg({
  id:'gan', cat:'gen', title:'Generative Adversarial Network', tag:'Two Networks, One Fight',
  desc:'A Generator turns noise into fakes; a Discriminator tries to catch them. Train both at once and the fakes get better precisely because the critic does too.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','LIVE 2D GAN — REAL RING vs GENERATED POINTS'));
    const controls=el('div','controls'); panel.appendChild(controls);
    const wrap=el('div','canvasWrap'); panel.appendChild(wrap);
    const stats=el('div','statrow'); panel.appendChild(stats);
    const foot=el('div','footnote'); panel.appendChild(foot);
    let running=false, iter=0;
    // simple hand-rolled 2D GAN: generator maps 2D noise -> 2D point via small MLP; discriminator small MLP classifies.
    function randW(r,c){ return Array.from({length:r},()=>Array.from({length:c},()=>rnd(-.6,.6))); }
    let G1=randW(6,2), G1b=Array(6).fill(0), G2=randW(2,6), G2b=[0,0];
    let D1=randW(6,2), D1b=Array(6).fill(0), D2=randW(1,6), D2b=[0];
    function genPoint(){ const z=[rnd(-1,1),rnd(-1,1)]; const h=matvec(G1,z).map((v,i)=>relu(v+G1b[i])); const o=matvec(G2,h).map((v,i)=>v+G2b[i]); return {pt:o, z, h}; }
    function discOut(p){ const h=matvec(D1,p).map((v,i)=>relu(v+D1b[i])); const o=sigmoid(dot(D2[0],h)+D2b[0]); return {prob:o,h}; }
    function realPoint(){ const a=rnd(0,Math.PI*2); const r=2+rnd(-.15,.15); return [Math.cos(a)*r, Math.sin(a)*r]; }
    const lr=0.05;
    function trainStep(){
      // train discriminator: real=1, fake=0
      for(let i=0;i<8;i++){
        const real = realPoint();
        const {prob:pr, h:hr} = discOut(real);
        const errR = pr-1;
        const gD2r = hr.map(hv=>errR*hv); const gD2br=errR;
        const gh_r = D2[0].map(w=>w*errR).map((v,idx)=> hr[idx]>0? v:0);
        const gD1r = gh_r.map(g=> real.map(x=>g*x));

        const {pt:fake} = genPoint();
        const {prob:pf, h:hf} = discOut(fake);
        const errF = pf-0;
        const gD2f = hf.map(hv=>errF*hv); const gD2bf=errF;
        const gh_f = D2[0].map(w=>w*errF).map((v,idx)=> hf[idx]>0? v:0);
        const gD1f = gh_f.map(g=> fake.map(x=>g*x));

        for(let a=0;a<6;a++){ D2[0][a]-=lr*(gD2r[a]+gD2f[a]); D1b[a]-=lr*(gh_r[a]+gh_f[a]); for(let b2=0;b2<2;b2++) D1[a][b2]-=lr*(gD1r[a][b2]+gD1f[a][b2]); }
        D2b[0]-=lr*(gD2br+gD2bf);
      }
      // train generator: wants discriminator(fake)=1
      for(let i=0;i<8;i++){
        const {pt:fake, z, h:hg} = genPoint();
        const {prob:pf, h:hd} = discOut(fake);
        const err = pf-1; // want pf->1, so gradient of BCE wrt logit = (pf-1)
        const gh = D2[0].map(w=>w*err).map((v,idx)=> hd[idx]>0? v:0);
        const gFake = transpose(D1).map(row=> dot(row,gh)); // d loss / d fake point (2,)
        // backprop through generator G2 (2x6) and G1(6x2)
        const gG2 = gFake.map(g=> hg.map(hv=>g*hv));
        const gG2b = gFake;
        const gh2 = transpose(G2).map(row=> dot(row,gFake)).map((v,idx)=> hg[idx]>0? v:0);
        const gG1 = gh2.map(g=> z.map(zv=>g*zv));
        for(let a=0;a<2;a++){ G2b[a]-=lr*gG2b[a]; for(let b2=0;b2<6;b2++) G2[a][b2]-=lr*gG2[a][b2]; }
        for(let a=0;a<6;a++){ G1b[a]-=lr*gh2[a]; for(let b2=0;b2<2;b2++) G1[a][b2]-=lr*gG1[a][b2]; }
      }
      iter++;
    }
    makeBtn(controls,'▶ Train','primary', ()=>{ running=!running; rb.textContent=running?'❚❚ Pause':'▶ Train'; if(running) loop(); });
    const rb=controls.lastChild;
    makeBtn(controls,'⟲ Reset','amber', ()=>{ G1=randW(6,2);G1b=Array(6).fill(0);G2=randW(2,6);G2b=[0,0]; D1=randW(6,2);D1b=Array(6).fill(0);D2=randW(1,6);D2b=[0]; iter=0; running=false; rb.textContent='▶ Train'; draw(); });
    function loop(){ if(!running) return; for(let k=0;k<3;k++) trainStep(); draw(); RAF_HANDLES['gan']=requestAnimationFrame(loop); }
    function draw(){
      const {ctx,w,h}=makeCanvas(wrap,360);
      ctx.clearRect(0,0,w,h);
      const cx=w/2, cy=h/2, scale=60;
      for(let i=0;i<80;i++){ const p=realPoint(); ctx.beginPath(); ctx.arc(cx+p[0]*scale, cy+p[1]*scale, 3,0,7); ctx.fillStyle='rgba(94,234,212,.35)'; ctx.fill(); }
      for(let i=0;i<80;i++){ const {pt}=genPoint(); ctx.beginPath(); ctx.arc(cx+pt[0]*scale, cy+pt[1]*scale, 3,0,7); ctx.fillStyle='rgba(245,166,35,.85)'; ctx.fill(); }
      stats.innerHTML = `<div class="stat"><div class="k">iterations</div><div class="v">${iter}</div></div>`;
    }
    draw();
    foot.innerHTML = `Teal = real data (a ring). Amber = the generator's fakes, mapped from random noise. Train and watch amber points learn to land on the ring.`;
    body.appendChild(panel);
  },
  destroy(){ stopRaf('gan'); }
});

/* ---- 22. Diffusion Transformer (simplified) ---- */
reg({
  id:'diffusion', cat:'gen', title:"Diffusion Transformer", tag:'Denoising Step by Step',
  desc:"Train a model to remove a little noise at a time, and running it backward from pure static — over enough steps — hallucinates a coherent image, guided by a prompt embedding.",
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','REVERSE DIFFUSION ON AN 8×8 PATCH'));
    const controls=el('div','controls'); panel.appendChild(controls);
    const wrap=el('div','canvasWrap'); panel.appendChild(wrap);
    const foot=el('div','footnote'); panel.appendChild(foot);
    const size=8;
    let target = Array.from({length:size},(_,y)=>Array.from({length:size},(_,x)=> Math.sin(x*.6)*Math.cos(y*.6)));
    let steps=12, t=steps;
    let img;
    function reset(){ img = target.map(row=>row.map(()=> rnd(-1,1))); t=steps; draw(); }
    makeBtn(controls,'▶ Denoise Step','primary', ()=> denoiseStep());
    makeBtn(controls,'⟲ Restart from Noise','amber', ()=> reset());
    makeBtn(controls,'▶▶ Run All Steps','', ()=>{ let n=0; stopRaf('diff'); RAF_HANDLES['diff_int']=setInterval(()=>{ denoiseStep(); n++; if(n>=steps||t<=0) stopRaf('diff'); }, 180); });
    function denoiseStep(){
      if(t<=0) return;
      const alpha = 1/t; // fraction to move toward target this step (toy schedule)
      img = img.map((row,y)=> row.map((v,x)=> v + (target[y][x]-v)*alpha + rnd(-0.03,0.03)));
      t--; draw();
    }
    function draw(){
      const {ctx,w,h}=makeCanvas(wrap,300);
      ctx.clearRect(0,0,w,h);
      const cell = Math.min(30, (Math.min(w,h)-40)/size);
      const ox=(w-cell*size)/2, oy=20;
      for(let y=0;y<size;y++)for(let x=0;x<size;x++){
        const v = clamp((img[y][x]+1)/2,0,1);
        ctx.fillStyle = `rgb(${Math.round(20+v*100)}, ${Math.round(40+v*180)}, ${Math.round(60+v*160)})`;
        ctx.fillRect(ox+x*cell, oy+y*cell, cell-2, cell-2);
      }
      ctx.fillStyle='#8890a4'; ctx.font='11px JetBrains Mono'; ctx.textAlign='center';
      ctx.fillText(`diffusion step t = ${t} / ${steps}`, w/2, oy+cell*size+24);
    }
    reset();
    foot.innerHTML = `At <code>t=${steps}</code> the patch is pure noise. Each denoise step nudges every pixel toward the model's prediction of the clean image, guided implicitly by a "prompt" — until <code>t=0</code> reveals the generated patch.`;
    body.appendChild(panel);
  },
  destroy(){ stopRaf('diff'); }
});

/* =========================================================================
   RETRIEVAL & GRAPHS
   ========================================================================= */

/* ---- 23. CLIP ---- */
reg({
  id:'clip', cat:'apply', title:'CLIP', tag:'Text and Images, Same Space',
  desc:'Train a text encoder and an image encoder together so that matching pairs land close together in one shared embedding space — and mismatches land far apart.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','SHARED EMBEDDING SPACE'));
    const pairs = [
      {label:'"big table"', emb:[1,2], color:'#5eead4'},
      {label:'🖼 big-table.png', emb:[1.3,2.2], color:'#5eead4'},
      {label:'"mini chair"', emb:[-2,-1], color:'#f5a623'},
      {label:'🖼 mini-chair.png', emb:[-1.7,-0.7], color:'#f5a623'},
      {label:'"top hat"', emb:[2,-2], color:'#b794f6'},
      {label:'🖼 top-hat.png', emb:[2.3,-1.6], color:'#b794f6'},
    ];
    const wrap=el('div','canvasWrap'); panel.appendChild(wrap);
    const foot=el('div','footnote'); panel.appendChild(foot);
    const {ctx,w,h}=makeCanvas(wrap,340);
    ctx.clearRect(0,0,w,h);
    const cx=w/2, cy=h/2, scale=55;
    ctx.strokeStyle='rgba(255,255,255,.06)'; ctx.beginPath(); ctx.moveTo(0,cy); ctx.lineTo(w,cy); ctx.moveTo(cx,0); ctx.lineTo(cx,h); ctx.stroke();
    pairs.forEach(p=>{
      const x=cx+p.emb[0]*scale, y=cy-p.emb[1]*scale;
      ctx.beginPath(); ctx.arc(x,y,7,0,7); ctx.fillStyle=p.color; ctx.fill();
      ctx.fillStyle='#e9ebf1'; ctx.font='11px JetBrains Mono'; ctx.textAlign='left'; ctx.fillText(p.label, x+10, y+4);
    });
    // similarity matrix
    const texts = pairs.filter((_,i)=>i%2===0), imgs = pairs.filter((_,i)=>i%2===1);
    function cos(a,b){ const d=dot(a,b); const na=Math.sqrt(dot(a,a)), nb=Math.sqrt(dot(b,b)); return d/(na*nb); }
    const matWrap = el('div'); matWrap.style.marginTop='16px'; panel.appendChild(matWrap);
    matWrap.appendChild(el('div','matlabel','COSINE SIMILARITY: TEXT (rows) × IMAGE (cols)'));
    const M = texts.map(t=> imgs.map(im=> cos(t.emb, im.emb)));
    const r=el('div','matrow'); matWrap.appendChild(r);
    renderMatrix(r,'sim', M.map(row=>row.map(v=>Math.round(v*100)/100)), {cellClass:(ri,ci,v)=> ri===ci? 'hot':(v<0?'cold':false)});
    foot.innerHTML = `CLIP's training objective pulls each caption toward its matching image (diagonal, high similarity) and pushes mismatched pairs apart (off-diagonal, low similarity) — using a contrastive loss over the whole batch.`;
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 24. Vector Database ---- */
reg({
  id:'vectordb', cat:'apply', title:'Vector Database', tag:'Nearest-Neighbor Retrieval',
  desc:'Store every document as an embedding vector, embed the query the same way, then retrieve whichever stored vector has the highest dot product.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','QUERY → EMBED → RETRIEVE'));
    const docs = [
      {text:'how are you', emb:[1.67,0.67,0.33,0.33]},
      {text:'who are you', emb:[1.67,0,0.33,0.33]},
      {text:'who am I', emb:[2.33,0.67,0.33,0.33]},
      {text:'what is up', emb:[0.9,1.2,0.2,1.1]},
    ];
    const query = {text:'am I', emb:[2.67,0.67,0.33,0.33]};
    const wrap=el('div'); panel.appendChild(wrap);
    const foot=el('div','footnote'); panel.appendChild(foot);
    function dotp(a,b){ return dot(a,b); }
    function render(){
      wrap.innerHTML='';
      wrap.appendChild(el('div','matlabel',`QUERY: "${query.text}"`));
      let r=el('div','matrow'); wrap.appendChild(r);
      renderMatrix(r,'query vector', [query.emb]);
      wrap.appendChild(el('div','matlabel','STORED DOCUMENT VECTORS + DOT PRODUCT SCORE'));
      const scores = docs.map(d=> dotp(d.emb, query.emb));
      const maxIdx = scores.indexOf(Math.max(...scores));
      docs.forEach((d,i)=>{
        const rr = el('div','matrow'); rr.style.marginTop='8px'; wrap.appendChild(rr);
        renderMatrix(rr, `"${d.text}"`, [d.emb], {cellClass:()=> i===maxIdx?'hot':false});
        opNode(rr,'· query =');
        renderMatrix(rr,'score', [[Math.round(scores[i]*100)/100]], {cellClass:()=> i===maxIdx?'hot':false});
        if(i===maxIdx) rr.appendChild(el('span','badge','★ nearest neighbor'));
      });
      foot.innerHTML = `The highest dot product (or cosine similarity) wins: <b>"${docs[maxIdx].text}"</b> is retrieved as the closest match to the query "${query.text}" in embedding space.`;
    }
    render();
    body.appendChild(panel);
  },
  destroy(){}
});

/* ---- 25. Graph Convolutional Network ---- */
reg({
  id:'gcn', cat:'apply', title:'Graph Convolutional Network', tag:'Message Passing',
  desc:"Every node updates itself by averaging messages from its neighbors — repeat this a few times and information ripples across the whole graph.",
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','ONE ROUND OF MESSAGE PASSING'));
    const names=['A','B','C','D','E'];
    const adj = [[1,1,0,0,1],[1,1,1,0,0],[0,1,1,1,1],[0,0,1,1,0],[1,0,1,0,1]];
    let X = [[2,0,1,0,1],[1,1,0,0,0],[0,0,-1,1,1],[0,3,0,1,0]]; // 4 features x 5 nodes
    const controls=el('div','controls'); panel.appendChild(controls);
    makeBtn(controls,'⟲ New Features','amber', ()=>{ X=X.map(r=>r.map(()=>rint(-2,3))); render(); });
    const wrap=el('div','canvasWrap'); panel.appendChild(wrap);
    const matWrap=el('div'); matWrap.style.marginTop='16px'; panel.appendChild(matWrap);
    const foot=el('div','footnote'); panel.appendChild(foot);
    const positions = [[300,40],[460,120],[380,240],[220,240],[140,120]];
    function render(){
      // message = X * A (aggregate neighbor features, un-normalized), then average by degree
      const degree = adj.map(row=> row.reduce((a,b)=>a+b,0));
      const agg = X.map(row=> row.map((_,ni)=> {
        let s=0; for(let nj=0;nj<5;nj++) s += adj[ni][nj]*row[nj];
        return s/degree[ni];
      }));
      const Hnew = agg.map(row=>row.map(relu));

      const {ctx,w,h}=makeCanvas(wrap,300);
      ctx.clearRect(0,0,w,h);
      const scaleX=w/560;
      ctx.save(); ctx.scale(scaleX,1);
      for(let i=0;i<5;i++) for(let j=i+1;j<5;j++) if(adj[i][j]){
        ctx.strokeStyle='rgba(255,255,255,.12)'; ctx.lineWidth=1.4;
        ctx.beginPath(); ctx.moveTo(...positions[i]); ctx.lineTo(...positions[j]); ctx.stroke();
      }
      names.forEach((n,i)=>{
        const [x,y]=positions[i];
        ctx.beginPath(); ctx.arc(x,y,22,0,7); ctx.fillStyle='rgba(94,234,212,.15)'; ctx.fill(); ctx.strokeStyle='#5eead4'; ctx.lineWidth=1.5; ctx.stroke();
        ctx.fillStyle='#e9ebf1'; ctx.font='bold 13px JetBrains Mono'; ctx.textAlign='center'; ctx.fillText(n, x, y+5);
        ctx.fillStyle='#8890a4'; ctx.font='9px JetBrains Mono'; ctx.fillText('deg '+degree[i], x, y+38);
      });
      ctx.restore();

      matWrap.innerHTML='';
      let r=el('div','matrow'); matWrap.appendChild(r);
      renderMatrix(r,'X (features×nodes)', X);
      opNode(r,'⊙ Adjacency, mean-aggregate →');
      renderMatrix(r,"H' = ReLU(mean_neighbors)", Hnew, {cellClass:()=>'hot'});
      foot.innerHTML = `Node ${names[0]}'s new feature is the ReLU'd average of its own and its neighbors' old features — nodes ${adj[0].map((v,i)=>v?names[i]:null).filter(Boolean).join(', ')} — the essence of graph convolution.`;
    }
    render();
    body.appendChild(panel);
  },
  destroy(){}
});

/* =========================================================================
   ALIGNMENT
   ========================================================================= */

/* ---- 26. RLHF ---- */
reg({
  id:'rlhf', cat:'align', title:'RLHF', tag:'Reinforcement Learning with Human Feedback',
  desc:'A reward model learns to score outputs the way humans prefer them; the language model is then nudged, via that reward signal, toward outputs people actually like.',
  init(body){
    const panel=el('div','panel');
    panel.appendChild(el('div','panel-title','REWARD MODEL TRAINING FROM A PREFERENCE'));
    let winnerScore=5, loserScore=3;
    const controls=el('div','controls'); panel.appendChild(controls);
    makeCtrl(controls,'win_ctrl','winner reward',0,10,0.5,winnerScore,(v)=>{winnerScore=v; render();});
    makeCtrl(controls,'lose_ctrl','loser reward',0,10,0.5,loserScore,(v)=>{loserScore=v; render();});
    const wrap=el('div'); panel.appendChild(wrap);
    const barsWrap=el('div','canvasWrap'); barsWrap.style.marginTop='16px'; panel.appendChild(barsWrap);
    const foot=el('div','footnote'); panel.appendChild(foot);
    function render(){
      wrap.innerHTML='';
      const r=el('div','matrow'); wrap.appendChild(r);
      renderMatrix(r,'"doc is [him]" reward',[[winnerScore]],{cellClass:()=>'hot'});
      renderMatrix(r,'"doc is [them]" reward',[[loserScore]],{cellClass:()=>'cold'});
      const diff = winnerScore-loserScore;
      const predSig = sigmoid(diff);
      const target = 1;
      const lossGrad = predSig-target;
      const {ctx,w,h} = makeCanvas(barsWrap,180);
      ctx.clearRect(0,0,w,h);
      const bw=90;
      ctx.fillStyle='#5eead4'; ctx.fillRect(w/2-120, h-30-winnerScore*13, bw, winnerScore*13);
      ctx.fillStyle='#ff6b81'; ctx.fillRect(w/2+30, h-30-loserScore*13, bw, loserScore*13);
      ctx.fillStyle='#8890a4'; ctx.font='10px JetBrains Mono'; ctx.textAlign='center';
      ctx.fillText('WINNER (preferred)', w/2-75, h-14); ctx.fillText('LOSER (rejected)', w/2+75, h-14);
      const stats = el('div','statrow');
      stats.innerHTML = `<div class="stat"><div class="k">reward gap</div><div class="v">${fmt(diff)}</div></div>
        <div class="stat"><div class="k">P(winner &gt; loser)</div><div class="v">${fmt(predSig)}</div></div>
        <div class="stat"><div class="k">loss gradient</div><div class="v">${fmt(lossGrad)}</div></div>`;
      wrap.appendChild(stats);
      foot.innerHTML = `The reward model is trained so that <code>sigmoid(reward_winner − reward_loser)</code> approaches 1 — it just needs to rank preferences correctly, not match absolute scores. That learned reward then steers the language model during RL fine-tuning.`;
    }
    render();
    body.appendChild(panel);
  },
  destroy(){}
});

/* =========================================================================
   BOOT
   ========================================================================= */
buildNav();
const startId = (location.hash||'').replace('#','') || TOPICS[0].id;
goTo(TOPICS.find(t=>t.id===startId) ? startId : TOPICS[0].id);
window.addEventListener('resize', ()=>{ if(ACTIVE){ const id=ACTIVE.id; goTo(id); } });
