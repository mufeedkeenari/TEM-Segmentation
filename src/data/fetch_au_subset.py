"""Fetch the selected camera arrays from the MDF Au collection by HTTP byte range."""

import argparse
import io
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import requests

from src.data.prepare_au import SESSIONS, SOURCE, selected_cameras


class RangeReader(io.RawIOBase):
    """Serve HDF5 metadata reads from small cached blocks in a remote object."""

    block_size = 16384

    def __init__(self, url):
        self.url = url
        response = requests.head(url, timeout=30)
        response.raise_for_status()
        self.size = int(response.headers["Content-Length"])
        self.position = 0

    def seek(self, offset, whence=0):
        self.position = {0: 0, 1: self.position, 2: self.size}[whence] + offset
        if self.position < 0:
            raise ValueError("Negative seek")
        return self.position

    def tell(self):
        return self.position

    def readable(self):
        return True

    def seekable(self):
        return True

    def range(self, start, length):
        end = start + length - 1
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        with requests.get(
            self.url, headers=headers, stream=True, timeout=(15, 120)
        ) as r:
            r.raise_for_status()
            found, _, total = r.headers.get("Content-Range", "").partition("/")
            if (
                r.status_code != 206
                or found != f"bytes {start}-{end}"
                or total not in ("*", str(self.size))
            ):
                raise ValueError("MDF response does not match requested byte range")
            data = r.content
        if len(data) != length:
            raise ValueError("Truncated MDF byte range")
        return data

    @lru_cache(maxsize=128)
    def block(self, offset):
        return self.range(offset, min(self.block_size, self.size - offset))

    def readinto(self, buffer):
        target = memoryview(buffer)
        count = 0
        while count < len(target) and self.position < self.size:
            block_pos = self.position % self.block_size
            data = self.block(self.position - block_pos)
            take = min(len(target) - count, len(data) - block_pos)
            target[count : count + take] = data[block_pos : block_pos + take]
            count += take
            self.position += take
        return count


def fetch(destination, workers=4, session="august-transfer"):
    """Copy all acquisition metadata and the selected complete image/mask pairs into local HDF5."""
    if destination.exists():
        raise FileExistsError(destination)
    if not 1 <= workers <= 12:
        raise ValueError("Select 1 to 12 download workers")
    reader = RangeReader(SOURCE)
    requests_list = []
    with h5py.File(reader, "r") as remote:
        table = remote["metadata/table"]
        cameras = selected_cameras(table, session)
        metadata = table[:]
        columns = {
            f"values_block_{i}_kind": table.attrs[f"values_block_{i}_kind"]
            for i in range(3)
        }
        for camera in cameras:
            for key in ("image", "label"):
                path = f"{key}/{camera['camera_key']}"
                array = remote[path]
                offset = array.id.get_offset()
                if (
                    array.shape != (4096, 4096)
                    or offset is None
                    or array.chunks is not None
                    or array.id.get_storage_size() != array.size * array.dtype.itemsize
                ):
                    raise ValueError(f"Unsupported remote array layout at {path}")
                requests_list.append(
                    (path, offset, array.id.get_storage_size(), array.dtype)
                )
    reader.block.cache_clear()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "subset.h5"
        with (
            h5py.File(stage, "w") as out,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            table = out.create_dataset("metadata/table", data=metadata)
            for k, v in columns.items():
                table.attrs[k] = v
            # Fetch in bounded groups so a slow camera cannot accumulate many arrays in memory.
            for i in range(0, len(requests_list), workers):
                batch = requests_list[i : i + workers]
                futures = [
                    pool.submit(reader.range, offset, size)
                    for _, offset, size, _ in batch
                ]
                for (path, _, _, dtype), future in zip(batch, futures):
                    data = np.frombuffer(future.result(), dtype=dtype).reshape(
                        4096, 4096
                    )
                    out.create_dataset(path, data=data)
        os.rename(stage, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--session", choices=SESSIONS, default=SESSIONS[0])
    args = parser.parse_args()
    fetch(**vars(args))
