// Static small-displacement shear, same boundary conditions as ../elastic.py.
// Assemble the banded normal equations only when the player requests a reading.
function testShear(w){
  const width=w.width, height=w.height, n=width*height;
  const bars=[], size=2*(n-2*width), half=2*(width+1)+1, stride=half+1;
  const matrix=new Float64Array(size*stride), rhs=new Float64Array(size);
  function bar(i,j){
    const dx=j%width-i%width, dy=Math.floor(j/width)-Math.floor(i/width);
    const len=Math.hypot(dx,dy), a=dx/len,b=dy/len;
    const cols=[2*(i-width),2*(i-width)+1,2*(j-width),2*(j-width)+1];
    const c=[a,b,-a,-b], base=a*(Number(i<width)-Number(j<width));
    bars.push([cols,c,base]);
    for(let p=0;p<4;p++){
      const r=cols[p]; if(r<0||r>=size)continue;
      rhs[r]-=c[p]*base;
      for(let q=0;q<4;q++){
        const s=cols[q]; if(s<0||s>r)continue;
        matrix[r*stride+r-s]+=c[p]*c[q];
      }
    }
  }
  for(let i=0;i<n;i++){
    if(w.b[i*2])bar(i,i+1);
    if(w.b[i*2+1])bar(i,i+width);
    if(w.z[i]!==3)continue;
    const x=i%width, a=[],b=[];
    if(x&&w.b[2*i-2])a.push(i-1);
    if(w.b[2*i])a.push(i+1);
    if(i>=width&&w.b[2*(i-width)+1])b.push(i-width);
    if(w.b[2*i+1])b.push(i+width);
    for(const j of a)for(const k of b)bar(j,k);
  }
  // Lower triangular Cholesky factor. Skip all disjoint bands.
  for(let i=0;i<size;i++){
    const row=i*stride, low=Math.max(0,i-half);
    matrix[row]+=1e-12;
    for(let j=low;j<=i;j++){
      let d=matrix[row+i-j];
      for(let k=low;k<j;k++)d-=matrix[row+i-k]*matrix[j*stride+j-k];
      if(i===j){
        if(!(d>0))throw Error('singular regularized lattice');
        matrix[row]=Math.sqrt(d);
      }else matrix[row+i-j]=d/matrix[j*stride];
    }
    for(let j=low;j<i;j++) rhs[i]-=matrix[row+i-j]*rhs[j];
    rhs[i]/=matrix[row];
  }
  for(let i=size-1;i>=0;i--){
    for(let j=i+1;j<Math.min(size,i+half+1);j++)rhs[i]-=matrix[j*stride+j-i]*rhs[j];
    rhs[i]/=matrix[i*stride];
  }
  let k=0;
  for(const [cols,c,base] of bars){
    let extension=base;
    for(let t=0;t<4;t++)if(cols[t]>=0&&cols[t]<size)extension+=c[t]*rhs[cols[t]];
    k+=extension*extension;
  }
  return k<1e-10?0:k;
}
if(typeof module!=='undefined')module.exports=testShear;
