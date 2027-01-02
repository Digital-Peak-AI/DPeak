"""DPeak Native V3 text lab. One local JSON request per line, no HTTP server."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

# Use the exact recipient tokenizer and chat template shipped with the engine.
terminal = Path(__file__).resolve().parents[4] / "terminal"
sys.path[:0] = [str(terminal), str(terminal / "tools")]
from nemochonk_tokenizer import ChatCodec
from dpeak_bridge import Bridge

ADAPTER = "a4b95bbabaaa4d95b4cba3642d9ec34ac1f1c7d3381f53ec331beeb3f335601c"
DONOR = "d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf"


def verify(file, digest):
    if hashlib.file_digest(file, "sha256").hexdigest() != digest:
        raise ValueError(f"Wrong SHA-256 for {file.name}")


class Table:
    def __init__(self, files, pool):
        self.files, self.pool = files, pool
        self.cache = OrderedDict()
        self.reads = self.hits = 0
        file = files[0]
        if any(not os.path.sameopenfile(file.fileno(), f.fileno()) for f in files[1:]):
            raise ValueError("Donor changed while opening readers")
        # Exact pinned safetensors header, weight and scale regions.
        file.seek(0)
        if hashlib.sha256(file.read(664)).hexdigest() != "9055d06658af74f431f6675f6880f187b24a3f648b3f70ae949edc328b7702fc":
            raise ValueError("Unexpected donor layout")

    @staticmethod
    def _read(file, ids):
        # One independent file position per batch. Read each region in order.
        def get(row, size, offset):
            file.seek(664 + offset + row * size)
            data = file.read(size)
            if len(data) != size:
                raise IOError(f"Short donor read at row {row}")
            return data

        weights = [get(i, 256, 0) for i in ids]
        return [(i, w + get(i, 8, 98305579008)) for i, w in zip(ids, weights)]

    def gather(self, lookups):
        ids = sorted({i for heads in lookups if heads for i in heads})
        missing = [i for i in ids if i not in self.cache]
        self.hits += 2 * (len(ids) - len(missing))
        self.reads += 2 * len(missing)
        n = min(len(self.files), len(missing))
        if n:
            groups = (missing[k::n] for k in range(n))
            for rows in self.pool.map(self._read, self.files[:n], groups):
                self.cache.update(rows)
        for i in ids:
            self.cache.move_to_end(i)
        data = b"".join(b"".join(self.cache[i] for i in heads) if heads else bytes(6336)
                        for heads in lookups)
        while len(self.cache) > 65536:
            self.cache.popitem(last=False)
        return data


def send(proc, data):
    proc.stdin.write(data + b"\n")
    proc.stdin.flush()


def generate(proc, codec, bridge, table, request, previous):
    mode = request["mode"]
    count = int(request.get("max_tokens", 128))
    if mode not in ("off", "native", "shuffled") or count < 1:
        raise ValueError("Invalid mode or generation limit")
    if mode != "off" and table is None:
        raise ValueError("--donor is required for memory")
    if bridge:
        bridge.reset()
    ids = codec.encode(codec.render(request["messages"], request.get("tools"), reasoning_effort="low"))
    prompt = len(ids)
    if table:
        hits, reads = table.hits, table.reads
    start = time.monotonic()
    send(proc, f"GEN {count} temperature=0 seed=1 {','.join(map(str, ids))}".encode())
    pos = valid = 0
    active = None
    for line in proc.stdout:
        key, *args = line.split()
        if key == b"DPEAK":
            offset, size = map(int, args)
            if offset != pos or size <= 0 or pos + size > len(ids):
                raise RuntimeError("Lost alignment with the engine")
            if mode == "off":
                send(proc, b"OFF")
            else:
                rows = [bridge.feed(codec._tok.token_bytes(t) if t >= 1000 else b"")
                        for t in ids[pos:pos + size]]
                valid += sum(r is not None for r in rows)
                send(proc, table.gather(rows).hex().encode())
            pos += size
        elif key == b"T":
            ids.append(int(args[0]))
        elif key == b"GATES":
            active = int(args[0]) - previous
        elif key == b"DONE":
            if (active is None or not 0 <= active <= valid or pos != len(ids) - 1
                    or int(args[0]) != len(ids) - prompt or int(args[1]) != prompt
                    or args[4] not in (b"stop", b"length")):
                raise RuntimeError(f"Incomplete generation: {line!r}")
            return dict(mode=mode, tokens=len(ids) - prompt, prompt=prompt, valid=valid, gates=active,
                        cache_hits=table.hits - hits if table else 0,
                        reads=table.reads - reads if table else 0,
                        prefill_ms=float(args[2]), decode_ms=float(args[3]),
                        elapsed_s=round(time.monotonic() - start, 4), finish=args[4].decode(),
                        text=codec.decode(ids[prompt:]))
        elif key != b"PP":
            raise RuntimeError(f"Unexpected reply: {line!r}")
    raise RuntimeError("Engine exited during generation")


def run(args, table):
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    codec = ChatCodec.from_dir(cfg["tokenizer"])
    adapter = args.assets / "nemochonk95b_engram_l1_graft_v3.safetensors"
    with adapter.open("rb") as f:
        verify(f, ADAPTER)
    bridges = {}
    cmd = [args.engine, "--serve", "--model", cfg["model"], "--kv", "bf16",
           "--ctx", str(cfg["ctx"]), "--dpeak-lab", adapter]
    for flag in ("--tmax", "--vram-reserve-mib", "--ram-gib", "--vram-gib"):
        if flag in cfg["user_args"]:
            cmd.extend((flag, cfg["user_args"][cfg["user_args"].index(flag) + 1]))
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env={**os.environ, **cfg["env"]}) as proc:
        try:
            lab = False
            for line in proc.stdout:
                if line.strip() == b"DPEAK-LAB 1":
                    lab = True
                if line.startswith(b"READY "):
                    break
            else:
                raise RuntimeError("Engine failed to start")
            if not lab:
                raise RuntimeError("Wrong engine build")
            print("DPeak ready", file=sys.stderr, flush=True)
            previous = 0
            for line in sys.stdin:
                request = json.loads(line)
                mode = request["mode"]
                if mode in ("native", "shuffled") and mode not in bridges:
                    bridges[mode] = Bridge(args.assets / "tokenizer.json", shuffled=mode == "shuffled")
                result = generate(proc, codec, bridges.get(mode), table, request, previous)
                previous += result["gates"]
                print(json.dumps(result), flush=True)
            send(proc, b"QUIT")
            if proc.wait(timeout=30):
                raise RuntimeError("Engine failed at shutdown")
        finally:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "config", "assets", "donor"):
        parser.add_argument("--" + name, type=Path, required=name != "donor")
    args = parser.parse_args()
    if args.donor:
        with ExitStack() as stack, ThreadPoolExecutor(max_workers=8) as pool:
            files = [stack.enter_context(args.donor.open("rb", buffering=0)) for _ in range(8)]
            verify(files[0], DONOR)
            run(args, Table(files, pool))
    else:
        run(args, None)
