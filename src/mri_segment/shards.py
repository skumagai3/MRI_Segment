'''Large tar files for moving many files between Google Drive and a Colab runtime.

Drive is slow at handing over many files one after another: copying nnU-Net's
preprocessed BraTS files to a Colab runtime took about 4 s per file on
average, so a dataset of a few thousand files took hours. Stored as a few
large tar files instead, the same data copied at about 28 MB/s. The data are
therefore packed once, on a CPU runtime (:func:`pack`), and each GPU session
copies the tar files and unpacks them on its own disk (:func:`unpack`).

The tar files are not compressed. The files they hold are either compressed
already (nnU-Net's) or read as memory maps after unpacking (ours), and
compressing would only move time from the copy to the unpacking.
'''

from __future__ import annotations

import json
import shutil
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .msd import _eta


def copy_files(pairs: list[tuple[Path, Path]], workers: int = 16) -> None:
    '''Copy each (source, destination) pair, ``workers`` files at a time, so that
    the wait for each file on Drive overlaps with the others.'''
    for dst in {Path(d).parent for _, d in pairs}:
        dst.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max(1, workers)) as pool:
        list(pool.map(lambda sd: shutil.copyfile(*sd), pairs))


def write_tar(root: Path, names: list[str], out: Path, staging: Path, workers: int = 16) -> int:
    '''Copy ``names`` (relative to ``root``) to ``staging``, ``workers`` at a time, tar
    them there and copy the tar to ``out``. Returns the tar's size in bytes.

    The tar is written under a temporary name and renamed when complete, so a
    tar at ``out`` is never a partial one.
    '''
    root, out, staging = Path(root), Path(out), Path(staging)
    shutil.rmtree(staging, ignore_errors=True)
    copy_files([(root / n, staging / 'files' / n) for n in names], workers)
    local = staging / out.name
    with tarfile.open(local, 'w') as tar:
        for n in names:
            tar.add(staging / 'files' / n, arcname=n)
    size = local.stat().st_size
    shutil.copyfile(local, out.with_suffix('.part'))
    out.with_suffix('.part').rename(out)
    shutil.rmtree(staging, ignore_errors=True)
    return size


def pack(root: str | Path, plan: dict[str, list[str]], out: str | Path, staging: str | Path,
         cases: dict[str, list[str]] | None = None, workers: int = 16) -> dict:
    '''Write one tar file in ``out`` for each entry of ``plan`` (tar name -> file
    names relative to ``root``). Tar files already there are kept, so an
    interrupted run continues. Writes and returns ``shards.json``, which lists
    each tar's size and, if given, its ``cases``. Prints progress with the
    time left.
    '''
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cases = cases or {}
    todo = [name for name in plan if not (out / name).exists()]
    print(f'{len(plan) - len(todo)} of {len(plan)} tar files already written; {len(todo)} to write')
    total = sum(len(plan[n]) for n in todo)
    start, done = time.time(), 0
    for name in todo:
        size = write_tar(root, plan[name], out / name, Path(staging), workers)
        done += len(plan[name])
        print(f'{name}: {len(plan[name])} files, {size / 1e9:.2f} GB; {_eta(done, total, start)}', flush=True)
    manifest = {'files': {name: {'cases': cases.get(name, []), 'bytes': (out / name).stat().st_size}
                          for name in plan}}
    (out / 'shards.json').write_text(json.dumps(manifest, indent=1))
    return manifest


def unpack(src: str | Path, names: list[str], dest: str | Path, workers: int = 4) -> float:
    '''Copy the tar files ``names`` from ``src`` (``workers`` at a time), unpack them
    into ``dest`` and delete the copies. Prints the time taken and the copy
    speed; returns the speed in GB/s.'''
    src, dest = Path(src), Path(dest)
    tmp = dest.parent / f'_tars_{dest.name}'
    start = time.time()
    copy_files([(src / n, tmp / n) for n in names], workers)
    copy_s = time.time() - start
    size = sum((tmp / n).stat().st_size for n in names)
    dest.mkdir(parents=True, exist_ok=True)
    for n in names:
        with tarfile.open(tmp / n) as tar:
            tar.extractall(dest, filter='data')
        (tmp / n).unlink()
    shutil.rmtree(tmp, ignore_errors=True)
    rate = size / 1e9 / max(copy_s, 1e-3)
    print(f'copied {len(names)} tar files ({size / 1e9:.2f} GB) in {copy_s / 60:.1f} min ({rate * 1000:.0f} MB/s), '
          f'unpacked in {(time.time() - start - copy_s) / 60:.1f} min')
    return rate


def arrays_from_cache(cache: str | Path, arrays: str | Path, local_cache: str | Path,
                      cases: list[str], chunk: int = 100) -> None:
    '''``msd.to_local`` for these cases, copying their cached files from Drive first.

    The cached files (``<cache>/<case>.npz``) are copied to ``local_cache`` a
    chunk at a time, 16 at once, unpacked into ``arrays`` and deleted. Cases
    already unpacked in ``arrays`` are skipped.
    '''
    from . import msd

    cache, arrays, local_cache = Path(cache), Path(arrays), Path(local_cache)
    stats_path = arrays / 'stats.json'
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    todo = [c for c in cases if c not in stats or not (arrays / f'{c}_tumor.npz').exists()]
    start = time.time()
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        copy_files([(cache / f'{c}.npz', local_cache / f'{c}.npz') for c in part])
        msd.to_local(local_cache, arrays, part)
        shutil.rmtree(local_cache, ignore_errors=True)
        print(f'{i + len(part)} of {len(todo)} cases; {_eta(i + len(part), len(todo), start)}', flush=True)
