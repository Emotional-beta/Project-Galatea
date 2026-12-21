"""PM02 records. Import common first to set up PM01 and daylife imports.

Replace only the 464-byte m/u/v prefix. Quantized formats store three little-
endian float32 scales, then 58 codes in C order, least significant bit first.
Offset = 2**(bits-1)-1. Ties round to even. A zero field has scale zero.
"""
import numpy as np
if __name__ == "__main__":
    import common
import pack

_COUNTS = (40, 9, 9)
_N = sum(_COUNTS)
_PREFIX = _N * 8
_TAIL = pack.RECORD_BYTES - _PREFIX
_FLOAT = {"full": "<f8", "fp32": "<f4", "fp16": "<f2"}
_BITS = {f"q{b}": b for b in (8, 6, 4, 3)}
_DROP = {"dropu": (320, 392), "dropv": (392, 464), "zero": (0, 464)}
sizes = {
    **{k: _TAIL + _N * np.dtype(v).itemsize for k, v in _FLOAT.items()},
    **{k: _TAIL + 12 + (_N * b + 7) // 8 for k, b in _BITS.items()},
    **{k: pack.RECORD_BYTES - (end - start) for k, (start, end) in _DROP.items()},
}


def pack_record(p, i, method) -> bytes:
    raw = pack.pack(p, i)
    if method in _DROP:
        start, end = _DROP[method]
        return raw[:start] + raw[end:]
    x = np.frombuffer(raw, "<f8", _N)
    if method in _FLOAT:
        return x.astype(_FLOAT[method]).tobytes() + raw[_PREFIX:]
    bits = _BITS[method]
    limit = (1 << (bits - 1)) - 1
    scales = (np.maximum.reduceat(abs(x), [0, 40, 49]) / limit).astype("<f4")
    step = np.repeat(scales, _COUNTS)
    rounded = np.rint(x / np.where(step == 0, 1, step))
    codes = (rounded.clip(-limit, limit) + limit).astype("u1")
    stream = (codes[:, None] >> np.arange(bits)) & 1
    return scales.tobytes() + np.packbits(stream, bitorder="little").tobytes() + raw[_PREFIX:]


def _expand(record, method):
    if method in _DROP:
        start, end = _DROP[method]
        return record[:start] + bytes(end - start) + record[start:]
    if method in _FLOAT:
        x = np.frombuffer(record, _FLOAT[method], _N).astype("<f8")
    else:
        bits = _BITS[method]
        limit = (1 << (bits - 1)) - 1
        scales = np.frombuffer(record, "<f4", 3)
        stream = np.unpackbits(np.frombuffer(record[12:-_TAIL], "u1"), bitorder="little")
        codes = stream[:_N * bits].reshape(_N, bits) @ (1 << np.arange(bits))
        if stream[_N * bits:].any() or (codes > 2 * limit).any():
            raise ValueError("nonzero padding or reserved code")
        x = (codes - limit) * np.repeat(scales.astype("<f8"), _COUNTS)
    return x.tobytes() + record[-_TAIL:]


def restore_records(q, records, method) -> None:
    size = sizes[method]
    if len(q.ids) != len(records) or any(len(r) != size for r in records):
        raise ValueError(f"expected {len(q.ids)} records of {size} bytes")
    pack.restore(q, [_expand(r, method) for r in records])


if __name__ == "__main__":
    p = common.cohort(12908, n=8)
    p.y.u[0] = 0  # exercise the zero-scale case
    rows = range(len(p.ids))
    originals = [pack.pack(p, i) for i in rows]
    for method, size in sizes.items():
        records = [pack_record(p, i, method) for i in rows]
        assert all(len(r) == size and r[-224:] == originals[i][-224:]
                   for i, r in enumerate(records))
        q = p.select(list(rows))
        for field in (q.y.m, q.y.u, q.y.v):
            field.fill(np.nan)
        restore_records(q, records, method)
        for name in "muv":
            x, y = getattr(p.y, name), getattr(q.y, name)
            assert y.dtype == np.float64 and np.isfinite(y).all()
            if method in _BITS:
                limit = (1 << (_BITS[method] - 1)) - 1
                scale = (abs(x).reshape(len(rows), -1).max(1) / limit).astype("f4")
                err = abs(x - y).reshape(len(rows), -1).max(1)
                assert (err <= scale * 0.5).all()
            else:
                ref = x.astype(_FLOAT.get(method, "<f8")).astype("f8")
                np.testing.assert_array_equal(y, 0 if method in ("zero", "drop" + name) else ref)
        assert records == [pack_record(q, i, method) for i in rows]
        print(method, size, "OK")
