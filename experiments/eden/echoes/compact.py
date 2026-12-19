"""One ZIP member per checkpoint. From echoes/: tiny_load('results/compact/end282-stable-12301-609.npz')."""
from io import BytesIO

from echo import DAY, Echo, OUT, RAW, np, w
from moment import DEST, Moment

COMPACT = OUT / 'compact'
CLASSES = {'Echo': Echo, 'Moment': Moment}


def tiny_save(p, path):
    """Pack the ordinary save schema, including its version and scalar metadata."""
    buf = BytesIO()
    p.save(buf)
    buf.seek(0)
    with np.load(buf, allow_pickle=False) as archive:
        fields = dict(archive)
    dtype = [(k, x.dtype, x.shape) for k, x in fields.items()]
    record = np.empty(1, dtype=dtype)
    for k, x in fields.items():
        record[k][0] = x
    np.savez_compressed(path, **{type(p).__name__: record})


def unpack(path):
    with np.load(path, allow_pickle=False) as archive:
        name, = archive.files
        record = archive[name]
    # Remove only the outer record dimension. Keep 0-D fields as typed arrays.
    return CLASSES[name], {k: record[k].reshape(record[k].shape[1:]) for k in record.dtype.names}


def tiny_load(path):
    """Restore an Echo or Moment directly from a compact checkpoint."""
    cls, fields = unpack(path)
    buf = BytesIO()
    np.savez(buf, **fields)
    buf.seek(0)
    return cls.load(buf)


def convert(src, cls, resume):
    dst = COMPACT/src.name
    p = cls.load(src)
    tiny_save(p, dst)
    kind, fields = unpack(dst)
    with np.load(src, allow_pickle=False) as original:
        assert kind is cls and set(original.files) == fields.keys()
        for k, x in fields.items():
            y = original[k]
            assert x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes(), (src, k)
    if resume:
        q = tiny_load(dst)
        np.testing.assert_array_equal(p.run(DAY), q.run(DAY))
    return dict(source=src.relative_to(OUT).as_posix(), file=dst.relative_to(OUT).as_posix(),
                model=cls.__name__, people=len(p.ids), original_bytes=src.stat().st_size,
                compact_bytes=dst.stat().st_size, identical_fields=len(fields),
                matched_steps=DAY if resume else 0)


def main():
    COMPACT.mkdir(exist_ok=True)
    rows = []
    for folder, glob, cls, count in [(OUT/'people', 'end282-*', Echo, 9),
                                      (RAW, 'end282-*', Echo, 39),
                                      (DEST, 'end296-*', Moment, 39)]:
        files = sorted(folder.glob(glob+'.npz'))
        assert len(files) == count
        group = [convert(f, cls, folder == OUT/'people' or f.name == 'end296-stable-12301.npz')
                 for f in files]
        print(folder.name, len(group), sum(r['original_bytes'] for r in group),
              sum(r['compact_bytes'] for r in group), flush=True)
        rows.extend(group)
    w.write_csv(OUT/'compact.csv', rows)


if __name__ == '__main__':
    main()
