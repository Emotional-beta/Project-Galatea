// Preparation, external operations and readings for the workshop.
const Bench=(()=>{
 const joint={id:'repair',seed:1994624013,title:'接上更多键，为什么反而更软？',
  description:'两片沿黄线贴合。A 在接缝上下两行各加 4 份热。第 96 步移走剩余热量，再等 32 步测抗剪刚度。选一种右侧试法，比较缝内新键和缝外缺口。',
  action:'沿缝加热',control:'沿缝四倍加热',duration:128};
 const reheat={id:'reheat',seed:323571753,title:'放凉以后，能把这段时间删掉吗？',
  description:'同一片材料急冷后静置 512 步。A 保留颗粒移动，B 略去移动，两片从同一次抽签继续。现在每格再加热 6 份，随后一起缓冷。这里从静置结束开始计时。',
  action:'再加热并缓冷',control:'略去静置时的移动',duration:352};
 const W=Workshop;
 const scenes=[joint,...W.scenes,reheat];
 const intact=0.35148515321551554;
 function rested(seed,omit){
   const run=W.create('sheet',seed,true);
   W.trigger(run);W.step(run,352);
   const before=structuredClone(run);
   W.step(run,512);
   const w=omit?before:run;
   w.rng=run.rng;
   w.reheat=true;w.tick=0;w.triggeredAt=null;w.control=false;
   w.beforeIds=before.ids.slice();
   return w;
 }
 function create(id,seed,control,trial){
   if(id==='reheat')return rested(seed,control);
   if(id!=='repair')return W.create(id,seed,control);
   const w=W.create('sheet',seed,false);
   w.id='repair';w.control=control;
   w.trial=control?(trial||document.getElementById('method').value):'chosen';
   if(w.trial==='mirror'){
     for(let y=8;y<16;y++)for(let x=0;x<8;x++){
       const a=16*y+x, b=16*y+15-x;
       for(const k of ['ids','z']){const v=w[k][a];w[k][a]=w[k][b];w[k][b]=v}
     }
   }
   for(let i=112;i<128;i++){
     w.b[2*i+1]=0;w.deg[i]--;w.deg[i+16]--;
   }
   w.start=-464*4;
   return w;
 }
 function step(w,n){
   if(w.id!=='repair')return W.step(w,n);
   for(let i=0;i<n;i++){
     W.step(w,1);
     if(w.triggeredAt!==null&&w.tick-w.triggeredAt===96){
       for(let j=0;j<w.h.length;j++){w.external-=w.h[j];w.h[j]=0}
     }
   }
 }
 function trigger(w){
   if(w.reheat)return W.trigger(w,6);
   if(w.id!=='repair')return W.trigger(w);
   w.triggeredAt=w.tick;
   if(w.trial==='cold')return;
   const edge=w.trial==='edge';
   for(let i=edge?0:112;i<(edge?16:144);i++){
     const q=edge?8:w.trial==='over'?16:4;
     w.h[i]+=q;w.external+=q;
   }
 }
 function read(w){
   const r=W.read(w);
   if(w.reheat){
     const moved=w.ids.reduce((n,v,i)=>n+(v!==w.beforeIds[i]),0);
     return {...r,metric:moved,metricLabel:'静置前至今移位'};
   }
   if(w.id==='repair'){
     let seam=0;
     for(let i=112;i<128;i++)seam+=w.b[2*i+1];
     return {...r,metric:seam,metricLabel:'接缝键',damage:464-r.links+seam};
   }
   return r;
 }
 function describe(A,B,a,b,visible,end,playing){
   const rows=visible?[a,b]:[a],ws=visible?[A,B]:[A];
   const pair=f=>rows.map((r,i)=>(i?'B ':'A ')+f(r,i)).join('　／　');
   const status=end===null?'':A.tick===end?'本次读数　':'';
   if(rows.some(r=>r.residual!==0))return '能量账存在差额，请查看下方明细。';
   if(A.id==='repair'||A.id==='sheet'){
     const k=(playing&&A.tick%8!==0)?'暂停或到终点时测量刚度':('相对完整片的抗剪刚度　'+pair((r,i)=>(100*testShear(ws[i])/intact).toFixed(1)+'%'));
     if(A.reheat&&visible){
       const diff=(x,y)=>x.reduce((n,v,i)=>n+(v!==y[i]),0);
       return status+k+'　·　两片有 '+diff(A.z,B.z)+' 格种类不同，'+diff(A.b,B.b)+' 处连接不同';
     }
     return status+k;
   }
   if(A.id==='front')return status+'最右四列内的键（最多 80 根）　'+pair(r=>r.metric)+'。左边只加热一次，观察右端能否接上 16 根。';
   if(A.id==='bath'){
     return status+'原片 96 颗中外移至少两列的数量　'+pair(r=>r.metric)+'。沿外缘变色的颗粒来自中间的片材。';
   }
   return status+'远端四列的热量　'+pair(r=>r.metric)+'。右片将原来的上下方向换到左右方向。';
 }
 return {scenes,create,step,trigger,brush:W.brush,read,describe};
})();
if(typeof module!=='undefined')module.exports=Bench;
