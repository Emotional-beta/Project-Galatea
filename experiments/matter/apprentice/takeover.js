// The resident receives only the current four readings and the remaining budget.
function displayed(c,command){
  const [key,offset,power]=command;
  return [key,Math.max(1,Math.min(12,c.cut+1+offset)),power];
}
function liveFixed(t,index,kind){
  const c=t.cards[index];
  const commands=({original:t.start,retained:t.finish,borrowed:c.donor})[kind];
  return commands.map(command=>displayed(c,command));
}
function liveRead(t,index,steps){
  const c=t.cards[index];
  const card={n:12,cut:c.cut,seed:c.seed,a:t.a,b:t.b,grain:'rows',wiring:t.wiring};
  const views=playButtons(card,steps.map(([k,r,q])=>[k,r-c.cut-1,q]));
  const key=i=>(8-i)+'-'+views[i].join('');
  const done=views.at(-1).slice(1).join('')===t.target;
  let suggest=null,fallback=0;
  if(!done&&steps.length<8){
    let move=t.policy[key(steps.length)];
    if(!move){
      const i=steps.reduce((n,_,j)=>n+Number(!t.policy[key(j)]),0);
      fallback=1;
      move=c.randomPress[i];
    }
    suggest=displayed(c,move);
  }
  return {views,done,suggest,fallback};
}
function shortMove(t,index,view){
  const [turned,warm,light,hand]=view;
  const signals={turned,warm,light,hand};
  let node=t.rule.tree;
  while(node.field){
    if(!(node.field in signals))throw Error('未知读数');
    node=signals[node.field]<=node.threshold?node.low:node.high;
  }
  return displayed(t.cards[index],node.move);
}
if(typeof module!=='undefined') module.exports={liveRead,liveFixed,shortMove};
