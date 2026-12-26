"""Server Machine Dataset: 28 production servers, 38 metrics a minute, five weeks, labelled incidents."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np

URL = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"
SERVERS = [f"machine-{g}-{i}" for g, n in ((1, 8), (2, 9), (3, 11)) for i in range(1, n + 1)]
DEV = [s for s in SERVERS if s.startswith("machine-1-")]  # design choices and thresholds
HELD_OUT = [s for s in SERVERS if s not in DEV]  # every reported number

# The release leaves columns unnamed; names and order follow doi.org/10.3390/s23187803.
METRICS = (
    "cpu_r load_1 load_5 load_15 mem_shmem mem_u mem_u_e total_mem disk_q disk_r disk_rb disk_svc "
    "disk_u disk_w disk_wa disk_wb si so eth1_fi eth1_fo eth1_pi eth1_po tcp_tw tcp_use active_opens "
    "curr_estab in_errs in_segs listen_overflows out_rsts out_segs passive_opens retransegs "
    "tcp_timeouts udp_in_dg udp_out_dg udp_rcv_buf_errs udp_snd_buf_errs"
).split()


@dataclass
class Server:
    name: str
    x: np.ndarray  # (minutes, 38), scaled 0-1 by the publishers; training half then test half
    n_train: int
    incidents: list[tuple[int, int, list[int]]]  # start, end (exclusive), metrics engineers blamed


def download(root: Path) -> None:
    """Fetch the dataset (about 480 MB). Files already present are kept."""

    def fetch(rel: str) -> None:
        path = root / rel
        if path.exists():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with urlopen(f"{URL}/{rel}", timeout=120) as r:
            part.write_bytes(r.read())
        part.rename(path)  # so an interrupted download is never mistaken for a whole file

    kinds = ("train", "test", "test_label", "interpretation_label")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, [f"{k}/{s}.txt" for s in SERVERS for k in kinds]))


def spans(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start and exclusive end of every run of True."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def load(root: Path, name: str) -> Server:
    train, test = (np.loadtxt(root / k / f"{name}.txt", delimiter=",") for k in ("train", "test"))
    labels = np.loadtxt(root / "test_label" / f"{name}.txt")
    blamed = []
    for line in (root / "interpretation_label" / f"{name}.txt").read_text().split():
        when, dims = line.split(":")
        a, b = map(int, when.split("-"))
        blamed.append((a, b, [int(d) - 1 for d in dims.split(",")]))
    n = len(train)
    incidents = [
        (n + s, n + e, sorted({d for a, b, ds in blamed if a < e and b >= s for d in ds}))
        for s, e in spans(labels > 0)
    ]
    return Server(name, np.r_[train, test], n, incidents)
