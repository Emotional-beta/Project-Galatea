const Workshop = (() => {
  const scenes = [
    {id:'front', title:'热脉冲', seed:32595120, duration:384,
      description:'只给左缘第七行一个格子加热 12。左片保留成键热，右片将它另收，观察最右四列成键。',
      action:'单点加热', control:'另收成键热'},
    {id:'sheet', title:'升降温', seed:968215929, duration:352,
      description:'完整片每格加热 10。第 96 轮右片清零，左片随后每 8 轮每格取走至多 1，第 352 轮清零。',
      action:'加热并冷却', control:'快速冷却'},
    {id:'bath', title:'浸泡', seed:1636365747, duration:512,
      description:'中间八列为完整片。左侧实验用单口负元浸泡，右侧用无口介质。每格加热 6，追踪移出原片至少两列的颗粒。',
      action:'全场加热', control:'无口介质'},
    {id:'prior', title:'旧片加热', seed:271195151, duration:256,
      description:'材料 01 的反相样片 41000，右片转置。固定颗粒和键，两片最左列每格加热 64，比较最右四列得热。',
      action:'左列加热', control:'转置样片'}
  ];
  const old = [
    '++-+-+x+-+x+-+-+', '+-+x+-+x+x+x+-+-', '-+-+x+x+-+-+-+x+', '+-+-+x+-+x+-+-+-',
    '-+-+x+-+x+-+x+-+', '+x+-+-+-+-+-+x+-', 'x+-+x+-+-+x+-+x+', '+x+x+-+x+-+x+-+-',
    '+x+-+x+-+-+-+x+-', 'x+x+x+-+x+-+x+x+', '+x+x+x+x+x+-+x+-', 'x+x+x+-+x+-+x+-+',
    '+-+x+-+x+x+-+-+x', 'x+x+-+x+x+-+x+x+', 'x-+-+-+x+x+-+x+-', '-+x+x+x+x+-+x+x+'
  ];
  const pole=[0,1,-1,-1,-1,1], power=[0,2,2,2,5,5], ports=[0,4,4,4,1,1];
  function create(id, seed, control=false) {
    const wide=id==='front'||id==='bath';
    const width=wide?28:16, height=wide?12:16, size=width*height;
    const z=new Uint8Array(size), deg=new Uint8Array(size), b=new Uint8Array(2*size);
    const w={id,control,width,height,z,deg,b,tick:0,rng:seed>>>0,external:0,start:0,
      h:new Float64Array(size),ids:Int32Array.from(z,(_,i)=>i),counters:new Float64Array(7),triggeredAt:null};
    if (!w.rng) throw new Error('随机种子须非零');
    for(let i=0;i<size;i++){
      const x=i%width,y=Math.floor(i/width);
      if(id==='prior') z[i]=' +-x'.indexOf(control?old[x][y]:old[y][x]);
      else if(id!=='bath'||(x>=10&&x<18)) z[i]=(x+y)%2?1:y%2?2:3;
    }
    if(id!=='front') for(let e=0;e<2*size;e++){
      const i=e>>1,j=i+(e%2?width:1);
      if(j>=size||(!(e%2)&&!(j%width))||pole[z[i]]*pole[z[j]]!==-1) continue;
      b[e]=1; deg[i]++; deg[j]++;
      w.start-=power[z[i]]*power[z[j]];
    }
    if(id==='bath'&&!control) for(let i=0;i<size;i++) if(!z[i]) z[i]=4;
    return w;
  }
  function next(x){
    x^=x<<13; x^=x>>>17;
    return (x^(x<<5))>>>0;
  }
  function swap(a,i,j){ const v=a[i]; a[i]=a[j]; a[j]=v; }
  function evolve(w){
    const {width,z,h,b,deg,ids,counters}=w, size=z.length, scale=1/4294967296;
    const freeze=w.id==='prior', trap=w.id==='front'&&w.control;
    let r=w.rng;
    for(let k=0;k<4*size;k++){
      // Consume the whole proposal before rejecting any edge.
      const e=Math.floor((r=next(r))*scale*(2*size)), op=(r=next(r))>>>30;
      const u=(r=next(r))*scale,v=(r=next(r))*scale,t=(r=next(r))*scale;
      const i=e>>1,j=i+(e%2?width:1);
      if(j>=size||(!(e%2)&&!(j%width))) continue;
      if(op<2){
        if(u < (b[e] ? .94 : .18)){
          const sum=h[i]+h[j];
          h[i]=Math.floor(v*(sum+1)); h[j]=sum-h[i];
        }
      } else if(op===2){
        if(freeze||pole[z[i]]*pole[z[j]]!==-1) continue;
        const a=u<.5?i:j, energy=power[z[i]]*power[z[j]];
        if(b[e]){
          if(h[a]<4+energy) continue;
          b[e]=0; deg[i]--; deg[j]--; h[a]-=energy;
          counters[1]++; counters[4]+=energy;
        } else if(h[a]>=4&&deg[i]<ports[z[i]]&&deg[j]<ports[z[j]]){
          b[e]=1; deg[i]++; deg[j]++;
          counters[0]++; counters[3]+=energy;
          if(trap) counters[2]+=energy;
          else h[a]+=energy;
        }
      } else if(!freeze&&u<.24){
        let a=i,c=j;
        if(deg[i]||deg[j]){
          if(!b[e]||deg[i]!==1||deg[j]!==1) continue;
          const anchor=v<.5?i:j, d=Math.floor(4*t);
          a=v<.5?j:i;
          if((d===0&&anchor%width===0)||(d===1&&(anchor+1)%width===0)) continue;
          c=anchor+(d===0?-1:d===1?1:d===2?-width:width);
          if(c<0||c>=size||deg[c]) continue;
          b[e]=0; b[2*Math.min(anchor,c)+Number(d>=2)]=1;
          deg[a]=0; deg[c]=1; counters[6]++;
        }
        swap(z,a,c); swap(h,a,c); swap(ids,a,c); counters[5]++;
      }
    }
    w.rng=r; w.tick++;
  }
  function apply(w,i,amount){
    const delta=Math.max(-w.h[i],amount);
    w.h[i]+=delta; w.external+=delta;
  }
  function trigger(w,dose=w.id==='sheet'?10:w.id==='bath'?6:64){
    w.triggeredAt=w.tick;
    if(w.id==='front') apply(w,6*w.width,12);
    else for(let i=0;i<w.h.length;i+=w.id==='prior'?w.width:1)
      apply(w,i,dose);
  }
  function brush(w,center,radius,amount){
    const width=w.width;
    for(let i=0;i<w.h.length;i++){
      const dx=i%width-center%width,dy=Math.floor(i/width)-Math.floor(center/width);
      if(dx*dx+dy*dy<=radius*radius) apply(w,i,amount);
    }
  }
  function step(w,n=1){
    for(let k=0;k<n;k++){
      evolve(w);
      if(w.id!=='sheet'||w.triggeredAt===null) continue;
      const age=w.tick-w.triggeredAt;
      if(w.control?age===96:age>96&&age<=352&&age%8===0)
        for(let i=0;i<w.h.length;i++) apply(w,i,w.control||age===352?-w.h[i]:-1);
    }
    return w;
  }
  function spanning({width,b,z},vertical=false){
    const todo=new Set();
    if(vertical){for(let i=0;i<width;i++) todo.add(i)}
    else {for(let i=0;i<z.length;i+=width) todo.add(i)}
    for(const i of todo){
      if(vertical?i>=z.length-width:i%width===width-1) return true;
      if(b[2*i]) todo.add(i+1);
      if(b[2*i-2]) todo.add(i-1);
      if(b[2*i+1]) todo.add(i+width);
      if(b[2*(i-width)+1]) todo.add(i-width);
    }
    return false;
  }
  function read(w){
    const {width,z,h,b,deg,ids,external}=w, removed=w.counters[2];
    let links=0, heat=0, stored=0, free=0, metric=0;
    for(let i=0;i<z.length;i++){
      const x=i%width;
      heat+=h[i]; if(!deg[i]) free++;
      links+=b[2*i]+b[2*i+1];
      if(b[2*i]) stored+=power[z[i]]*power[z[i+1]];
      if(b[2*i+1]) stored+=power[z[i]]*power[z[i+width]];
      if(w.id==='front'&&x>=width-4) metric+=b[2*i]+b[2*i+1];
      if(w.id==='sheet'&&ids[i]!==i) metric++;
      if(w.id==='bath'&&ids[i]%width>=10&&ids[i]%width<18&&(x<=8||x>=19)) metric++;
      if(w.id==='prior'&&x>=width-4) metric+=h[i];
    }
    const metricLabel={front:'远端成键',sheet:'移位颗粒',bath:'外移颗粒',prior:'远端热量'}[w.id];
    return {links,heat,stored,external,residual:heat-stored+removed-w.start-external,
      free,span:spanning(w),vertical:w.id==='sheet'&&spanning(w,true),removed,metric,metricLabel};
  }
  return {scenes,create,step,trigger,brush,read};
})();
if(typeof module!=='undefined') module.exports=Workshop;
