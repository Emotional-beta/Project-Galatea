// Operators on the same JS particle rules as the kiln, with no recipe table.
function makePiece(card, turn){
  const {n,cut,seed,a,b,grain}=card;
  const size=n*n;
  const w={id:'sheet',width:n,height:n,control:false,tick:0,rng:seed>>>0,
    z:new Uint8Array(size),h:new Float64Array(size),b:new Uint8Array(2*size),
    deg:new Uint8Array(size),ids:Int32Array.from({length:size},(_,i)=>i),
    start:0,external:0,counters:new Float64Array(7),triggeredAt:null};
  function bar(i,j,slot){
    w.b[2*i+slot]=1; w.deg[i]++; w.deg[j]++; w.start-=4;
  }
  for(let y=0;y<n;y++){
    const atLeft=y<cut?a^((cut-1-y)&1):b^((y-cut)&1)^turn;
    const lock=grain==='band'?y<n/2:grain==='shift'?y%2===1:y%2===0;
    for(let x=0;x<n;x++){
      const i=n*y+x;
      w.z[i]=(atLeft^(x&1))?1:(lock?3:2);
      if(x+1<n)bar(i,i+1,0);
      if(y+1<n&&y+1!==cut)bar(i,i+n,1);
    }
  }
  return w;
}
function tryPiece(card, move){
  const {n}=card;
  const {turn,row,row2,power,power2}=move;
  if(![turn,row,row2,power,power2].every(Number.isInteger)||turn<0||turn>1||
     Math.min(row,row2)<0||Math.max(row,row2)>=n||Math.min(power,power2)<0||Math.max(power,power2)>24)
    throw new RangeError('检查行号、火力和翻面开关');
  const w=makePiece(card,turn);
  for(const [r,q,ticks] of [[row,power,24],[row2,power2,72]]){
    for(let x=0;x<n;x++)w.h[n*r+x]+=q;
    w.external+=q*n;
    Workshop.step(w,ticks);
  }
  w.external-=w.h.reduce((s,h)=>s+h,0);
  w.h.fill(0);Workshop.step(w,32);
  const state=Workshop.read(w);
  if(state.residual!==0)throw Error('热量账出现差额');
  const k=testShear(w);
  return {lamp:Number(state.vertical),touch:Number(k>=.06)+Number(k>=.16)+Number(k>=.25),k,links:state.links};
}
if(typeof module!=='undefined'){module.exports=tryPiece;module.exports.makePiece=makePiece;}
