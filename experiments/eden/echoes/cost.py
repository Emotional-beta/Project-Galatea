"""Compare identical motor histories on one CPU process, charging world updates to every arm."""
from time import process_time, perf_counter

from echo import OUT, RAW, DAY, Echo, initial, source, w, np
from reserve import upgrade


class Body(Echo):
    """World-only control. Keep the two flowering mechanisms but bypass memory."""
    decide=w.Meadow.decide

    def play(self,mask,draw):
        return w.gestures(self.width)(self,mask,draw)

    def step(self):
        slot=self.tick%DAY
        if slot==0:
            # Keep H's world, including weather, garden expansion and rollovers.
            self.dawn()
        self.record_start=self.tick
        self.log=np.full((len(self.ids),1,5),-1,'i1')
        result=w.Meadow.step(self)
        note=self.log[:,0]
        del self.record_start,self.log
        r=np.flatnonzero(note[:,3]>=0)
        if len(r):
            self.shaken[r,note[r,0]] |= self.release[r]==note[r,3]
        if slot==DAY-1:
            self.queue[:,:,:-1]=self.queue[:,:,1:].copy()
            self.queue[:,:,-1]=0
            self.queue[self.y.r,:,self.delay-1]=self.gust|self.shaken
        return result


def setup(label):
    if label=='G':
        p=w.Grove.load(source(12301,'stable'))
        p.expand(85)
        return p
    p=initial(12301,'stable')
    p.coupled[:]=False
    if label=='body':
        p.__class__=Body
    if label=='H20':
        upgrade(p)
    return p


def main():
    with np.load(RAW/'run-stable-12301.npz') as z:
        target=z['mute']
    # Charge two consecutive weeks, reversing order for the second week.
    # Interleave conditions, no rendering, I/O or checkpoint conversion in timer.
    methods=['body','H16','H20','G']
    steps=7*DAY
    batches={k:setup(k) for k in methods}
    for k in methods:
        setup(k).step()
    ledger=[]
    for part,sequence in enumerate((methods,methods[::-1])):
        for k in sequence:
            p=batches[k]
            wall,cpu=perf_counter(),process_time()
            trace=p.run(steps)
            elapsed,spent=perf_counter()-wall,process_time()-cpu
            np.testing.assert_array_equal(trace,target[:,part*steps:(part+1)*steps])
            ledger.append(dict(week=part+1,condition=k,steps=steps,wall_seconds=elapsed,
                               cpu_seconds=spent,ms_per_step=1000*spent/steps))
    w.write_csv(OUT/'cost.csv',ledger)
    for k in methods:
        print(k,round(sum(r['cpu_seconds'] for r in ledger if r['condition']==k),6),flush=True)


if __name__=='__main__':
    main()
