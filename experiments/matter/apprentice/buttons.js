// The model has no access to the wiring. Only the physical replay uses it.
function playButtons(card,steps){
  const {n,cut,wiring}=card;
  if([...wiring].sort().join('')!=='0123'||steps.length>8) throw RangeError('接线或次数不合规');
  const w=makePiece(card,0);
  let turn=0;
  function read(){
    const state=Workshop.read(w);
    if(state.residual!==0)throw Error('热量账出现差额');
    const k=testShear(w);
    return [turn,Number(state.heat!==0),Number(state.vertical),
            Number(k>=.06)+Number(k>=.16)+Number(k>=.25)];
  }
  function mirror(){
    for(let x=0;x<n;x++) if(w.b[2*((cut-1)*n+x)+1]) return;
    for(let y=cut;y<n;y++){
      const base=y*n;
      for(const field of [w.z,w.ids,w.h,w.deg]) field.subarray(base,base+n).reverse();
      // Right edges have n-1 useful entries. Downward edges have n.
      for(let slot=0;slot<2;slot++){
        for(let x=0,last=n-2+slot;x<last-x;x++){
          const i=2*(base+x)+slot,j=2*(base+last-x)+slot;
          [w.b[i],w.b[j]]=[w.b[j],w.b[i]];
        }
      }
    }
    turn^=1;
  }
  const states=[read()];
  for(const [button,offset,power] of steps){
    const row=cut+offset;
    if(![button,row,power].every(Number.isInteger)||button<0||button>3||
       row<0||row>=n||power<1||power>24)throw RangeError('检查按键、行号和档位');
    switch(+wiring[button]){
      case 0: mirror();break;
      case 1:
        for(let x=0;x<n;x++)w.h[n*row+x]+=power;
        w.external+=power*n;
        break;
      case 2:
        w.external-=w.h.reduce((s,h)=>s+h,0);
        w.h.fill(0);
        break;
      case 3: break;
    }
    Workshop.step(w,16);
    states.push(read());
  }
  return states;
}
if(typeof module!=='undefined') module.exports=playButtons;
