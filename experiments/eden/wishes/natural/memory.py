from simulate import CASES, DAYS, DAY, WEEK, OUT, Days, np, ProcessPoolExecutor


def branch(case):
    arm,seed = case
    key = f'{arm}-{seed}.npz'
    p = Days.load(DAYS/'results'/f'end-bothPause-b0500-{key}')
    with np.load(OUT/f'log-{key}') as z:
        np.testing.assert_array_equal(p.ids,z['ids'])
        np.testing.assert_array_equal(p.run(WEEK),z['trace'][:,:WEEK])
    different = (p.y.memory[:,1]!=p.y.memory[:,2]).any((1,2))
    p.y.memory[:,1:3] = p.y.memory[:,[2,1]]
    np.savez_compressed(OUT/f'memory-{key}',ids=p.ids,changed=different,
                        trace=p.run(WEEK)[:,:,:6].astype(np.int8))
    print(key, flush=True)


if __name__ == '__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(branch, [c for c in CASES if c[1]!=12301]))
