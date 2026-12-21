"""Validate every offline adaptive decision against its frozen Python policy run."""
from build_first import refinements,read,OUT,HERE
import subprocess
import json

NODE="""
global.Workshop=require('../kiln/workshop.js');
global.testShear=require('../kiln/measure.js');
global.makePiece=require('./table.js').makePiece;
global.playButtons=require('./buttons.js');
const {liveRead,liveFixed,shortMove}=require('./takeover.js');
const trials=JSON.parse(require('fs').readFileSync(0,'utf8'));
const records=[];
for(const t of trials){
 for(const [index,c] of t.cards.entries()){
   let path=[],state=liveRead(t,index,path);
   while(state.suggest){
     path.push(state.suggest);
     state=liveRead(t,index,path);
   }
   if(+state.done!==c.feedback)throw Error('feedback result');
   records.push(path.map(([k,r,q])=>[k,r-1-c.cut,q]));
   for(const label of ['original','retained','borrowed']){
     const result=liveRead(t,index,liveFixed(t,index,label));
     if(+result.done!==c[label])throw Error('fixed: '+label);
     if(label==='borrowed'&&+result.views.some(v=>v.slice(1).join('')===t.target)!==c.ever)
       throw Error('could have stopped early');
   }
 }
 for(const [index,c] of t.independent.entries()){
   const r={...t,cards:t.independent},steps=[];
   let state=liveRead(r,index,steps);
   while(!state.done&&steps.length<8){
     steps.push(shortMove(r,index,state.views.at(-1)));
     state=liveRead(r,index,steps);
   }
   const trace=steps.map(([k,row,q],i)=>[state.views[i],[k,row-1-c.cut,q],state.views[i+1]]);
   if(+state.done!==c.hit||JSON.stringify(trace)!==JSON.stringify(c.expected))
     throw Error('short rule trace '+t.person+'/'+t.pair+'/'+index);
 }
}
process.stdout.write(JSON.stringify(records));
"""


if __name__=='__main__':
    cases=refinements()
    by_pair={(t['person'],t['pair']):t for t in cases}
    for t in cases:
        t['independent']=[]
    for r in read(OUT/'rules/cards.csv'):
        if not r['branch']:
            continue
        t=by_pair[int(r['branch']),r['first']+r['second']]
        assert int(r['rep'])==len(t['independent'])
        t['independent'].append(dict(cut=int(r['cut']),seed=int(r['seed']),hit=int(r['hit']),
                                     randomPress=[[0,0,1]]*8,
                                     expected=[[s[2:],m,v[2:]] for s,m,v in json.loads(r['steps'])]))
    assert all(len(t['independent'])==64 for t in cases)
    expected={(int(r['branch']),r['first']+r['second'],int(r['rep'])):json.loads(r['commands'])
              for r in read(OUT/'refine/response/cards.csv') if r['group']=='life_checks'}
    runs=json.loads(subprocess.check_output(['node','-e',NODE],cwd=HERE,input=json.dumps(cases).encode()))
    ordered=[expected[p['person'],p['pair'],j] for p in cases for j in range(64)]
    assert len(runs)==len(expected)==640
    for i,(found,truth) in enumerate(zip(runs,ordered,strict=True)):
        assert found==truth,(i,found,truth)
    print('Node matched',len(runs),'live paths,',sum(map(len,runs)),'actions,',3*len(runs),
          'fixed paths and',sum(len(t['independent']) for t in cases),'independent short rule traces')
