"""001-Q 第 44 天末 steady/bothPause 的个人行为记录，按行对应外部世界与身体。

小端序，无头部、无对齐填充。memory 按 C 序，每四个三值占一字节，
从低位起每两位编码 -1、0、1 为 0、1、2。seen 低四位为各方向是否走过。
原计数、日志、ID、共享权重及身体反馈 calories 不随记录传递。
"""
import numpy as np

from daylife import readout


_FORMAT = np.dtype([
    ("yard_m", "<f8", (5, 8)),
    ("yard_u", "<f8", (9,)),
    ("yard_v", "<f8", (9,)),
    ("yard_memory", "u1", (15,)),
    ("routine", "<f8", (3,)),
    ("seen", "u1"),
    ("brain", "<f4", (32,)),
    ("lastbite", "<i8"),
    ("pending", "<i8", (2,)),
    ("expected", "<f8", (2,)),
    ("interval", "<f8", (2,)),
])
RECORD_BYTES = _FORMAT.itemsize
FIELD_BYTES = {key: _FORMAT[key].itemsize for key in _FORMAT.names}
_DIRECTIONS = np.arange(4, dtype=np.uint8)
_SHIFTS = 2 * _DIRECTIONS


def _direct(p):
    return dict(yard_m=p.y.m, yard_u=p.y.u, yard_v=p.y.v, routine=p.routine,
                brain=p.brain, lastbite=p.lastbite, pending=p.pending,
                expected=p.expected, interval=p.interval)


def pack(p, i: int) -> bytes:
    row = np.empty((), dtype=_FORMAT)
    for name, arr in _direct(p).items():
        row[name] = arr[i]
    memory = p.y.memory[i].reshape(15, 4)
    if not np.isin(memory, (-1, 0, 1)).all():
        raise ValueError("invalid ternary yard memory")
    codes = (memory + 1).astype(np.uint8)
    row["yard_memory"] = np.bitwise_or.reduce(codes << _SHIFTS, axis=1)
    row["seen"] = np.bitwise_or.reduce((p.seen[i] > 0) << _DIRECTIONS)
    return row.tobytes()


def restore(p, records: list[bytes]) -> None:
    """覆盖全部个人行为字段。外部提供与各行匹配的时钟、身体、世界和随机流。"""
    if len(records) != len(p.ids) or any(len(r) != RECORD_BYTES for r in records):
        raise ValueError(f"expected {len(p.ids)} records of {RECORD_BYTES} bytes")
    data = np.frombuffer(b"".join(records), dtype=_FORMAT)
    codes = (data["yard_memory"][:, :, None] >> _SHIFTS) & 3
    if (codes == 3).any() or (data["seen"] > 15).any():
        raise ValueError("reserved yard memory or direction bits")
    for name, arr in _direct(p).items():
        arr[...] = data[name]
    p.y.memory[...] = codes.reshape(len(records), 3, 5, 4).astype(np.int8) - 1
    p.seen[...] = (data["seen"][:, None] >> _DIRECTIONS) & 1
    p.belief[...] = readout(p.brain)
    # Touch.step 在 Yard.step 前用当前手部情境的 memory 重填 hist 前五行。
    p.y.hist.fill(0)
    p.count.fill(0)
    p.local.fill(0)
