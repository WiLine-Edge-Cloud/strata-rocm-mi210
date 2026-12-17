#!/usr/bin/env python3
"""Keep the model's per-layer embedding table in RAM, shared by all server containers.

The image carries this as strata-lock-embeddings. The entrypoint starts it in the
background beside the server; it also runs on its own in a second container.

Strata runs with `--ple-io mmap`, so it reads rows of the 28.8 GB
`per_layer_token_embd.weight` tensor from the file on demand instead of each server
holding a private copy. That is only fast while those file pages are in the Linux page
cache, which is empty after a reboot and is the first thing Linux shrinks when memory
gets tight. With llama.cpp reading the same file the same way on an MI210, generation
ran at 46.8 tok/s with the table in RAM and 31.7 tok/s without. The figure has not been
measured again with Strata.

This script finds that tensor in the GGUF shards, maps it and mlock()s it, so the
pages are loaded once, cannot be evicted, and are shared by every container that
maps the same file. It then sleeps until stopped; stopping it releases the RAM.

Usage: strata-lock-embeddings /models/UD-IQ3_XXS [tensor-name]
Needs "docker run --ulimit memlock=-1" or CAP_IPC_LOCK. Standard library only.
"""
import ctypes
import glob
import mmap
import os
import signal
import struct
import sys
import time

TENSOR = "per_layer_token_embd.weight"
READY_FILE = "/tmp/locked"
CHUNK = 1 << 30  # lock 1 GiB at a time so progress can be logged

# GGUF metadata value types that have a fixed size.
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def log(msg):
    print(f"lock-embeddings: {msg}", flush=True)


def _unpack(fh, fmt):
    return struct.unpack(fmt, fh.read(struct.calcsize(fmt)))


def _string(fh):
    (n,) = _unpack(fh, "<Q")
    return fh.read(n).decode("utf-8", "replace")


def _skip_value(fh, vtype):
    """Reads one metadata value and returns it for scalars, None otherwise."""
    if vtype in SCALAR:
        return _unpack(fh, SCALAR[vtype])[0]
    if vtype == 8:  # string
        _string(fh)
        return None
    if vtype == 9:  # array
        (etype,) = _unpack(fh, "<I")
        (count,) = _unpack(fh, "<Q")
        if etype in SCALAR:
            fh.seek(struct.calcsize(SCALAR[etype]) * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(fh, etype)
        return None
    raise ValueError(f"unknown GGUF value type {vtype}")


def find_tensor(path, name):
    """Returns (file offset, size in bytes) of the tensor in this GGUF file, or None."""
    with open(path, "rb") as fh:
        if fh.read(4) != b"GGUF":
            return None
        _unpack(fh, "<I")  # version
        (n_tensors,) = _unpack(fh, "<Q")
        (n_kv,) = _unpack(fh, "<Q")
        alignment = 32
        for _ in range(n_kv):
            key = _string(fh)
            (vtype,) = _unpack(fh, "<I")
            value = _skip_value(fh, vtype)
            if key == "general.alignment" and value:
                alignment = value
        infos = []
        for _ in range(n_tensors):
            tname = _string(fh)
            (n_dims,) = _unpack(fh, "<I")
            fh.seek(8 * n_dims, os.SEEK_CUR)
            _unpack(fh, "<I")  # tensor type
            (offset,) = _unpack(fh, "<Q")
            infos.append((offset, tname))
        data_start = (fh.tell() + alignment - 1) // alignment * alignment
    data_size = os.path.getsize(path) - data_start
    infos.sort()
    for i, (offset, tname) in enumerate(infos):
        if tname == name:
            end = infos[i + 1][0] if i + 1 < len(infos) else data_size
            return data_start + offset, end - offset
    return None


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    model_dir = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else TENSOR
    if os.path.exists(READY_FILE):
        os.remove(READY_FILE)

    target = None
    for path in sorted(glob.glob(os.path.join(model_dir, "*.gguf"))):
        found = find_tensor(path, name)
        if found:
            target = (path, *found)
            break
    if not target:
        sys.exit(f"lock-embeddings: tensor {name} not found in {model_dir}/*.gguf")
    path, offset, size = target
    log(f"{name}: {size / 2**30:.1f} GiB at offset {offset} in {os.path.basename(path)}")

    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
    libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

    page = mmap.PAGESIZE
    map_offset = offset // page * page
    map_len = offset + size - map_offset
    fd = os.open(path, os.O_RDONLY)
    addr = libc.mmap(None, map_len, mmap.PROT_READ, mmap.MAP_SHARED, fd, map_offset)
    if addr in (None, ctypes.c_void_p(-1).value):
        sys.exit(f"lock-embeddings: mmap failed: {os.strerror(ctypes.get_errno())}")

    started = time.time()
    done = 0
    while done < map_len:
        n = min(CHUNK, map_len - done)
        if libc.mlock(addr + done, n) != 0:
            err = ctypes.get_errno()
            sys.exit(f"lock-embeddings: mlock failed after {done / 2**30:.1f} GiB: {os.strerror(err)} "
                     "(needs \"docker run --ulimit memlock=-1\" and enough free RAM); the server runs on without the lock")
        done += n
        if done % (4 * CHUNK) == 0 or done == map_len:
            log(f"locked {done / 2**30:.1f} of {map_len / 2**30:.1f} GiB")
    log(f"ready after {time.time() - started:.0f}s")
    with open(READY_FILE, "w") as fh:
        fh.write("ok\n")

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    while True:
        signal.pause()


if __name__ == "__main__":
    main()
