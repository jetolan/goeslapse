"""Low-bandwidth GOES full-disk timelapse (sized for a Raspberry Pi).

rgb_frame.py downloads ~600 MB of L1b per frame and round-trips it through
GeoTIFFs. This instead uses the 2 km multi-band product (ABI-L2-MCMIPF) and
HTTP range requests to fetch only C01/C02/C03: ~80 MB per frame, processed in
memory. Full disk at 2 km is 5424x5424, the same size rgb_frame.py outputs.

    python timelapse.py --start '2026-12-12 00:00' --end '2026-12-13 00:00'

Finished frames are kept as JPGs, so an interrupted run can be restarted.

Colors use the legacy goes17_lut.json (bluish, no Rayleigh correction). For
satpy's corrected true color from the same product, use
`make_year.py --source mcmip`; it is ~10x slower per frame on a Pi 5.
"""
import argparse
import json
import os
import re
import subprocess
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import fsspec
import h5py
import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
PRODUCT = "ABI-L2-MCMIPF"
# Band solar irradiance (W m-2 um-1), from GOES-18 L1b files. Converts reflectance
# back to the radiance that goes17_lut.json was built on.
ESUN = {1: 2042.55, 2: 1624.77, 3: 954.01}
# nctogtiff.py stores radiance * 64 as uint16; the LUT is indexed by that / 257
LUT_SCALE = 64 * 255 / 65535
FULL = 5424


def list_files(sat, start, end):
    """{scan start time: url} for every full-disk scan in [start, end)."""
    bucket = f"https://noaa-{sat}.s3.amazonaws.com"
    out = {}
    for hour in pd.date_range(start.floor("h"), end, freq="h"):
        prefix = f"{PRODUCT}/{hour:%Y/%j/%H}/"
        r = requests.get(bucket, params={"list-type": 2, "prefix": prefix}, timeout=30)
        r.raise_for_status()
        for key in re.findall(r"<Key>([^<]+\.nc)</Key>", r.text):
            t = pd.to_datetime(re.search(r"_s(\d{13})", key)[1], format="%Y%j%H%M%S")
            if start <= t < end:
                out[t] = f"{bucket}/{key}"
    return dict(sorted(out.items()))


def get_range(url, lo, hi):
    r = requests.get(url, headers={"Range": f"bytes={lo}-{hi - 1}"}, timeout=120)
    r.raise_for_status()
    if len(r.content) != hi - lo:
        raise IOError(f"short read from {url}")
    return r.content


def read_band(url, info):
    """Fetch one band's chunks with a single request and decode them."""
    chunks, (ch, cw), fill = info["chunks"], info["shape"], info["fill"]
    out = np.full((FULL, FULL), fill, np.int16)
    lo = min(c[1] for c in chunks)
    hi = max(c[1] + c[2] for c in chunks)
    buf = memoryview(get_range(url, lo, hi))
    for (y, x), off, size in chunks:
        raw = np.frombuffer(zlib.decompress(buf[off - lo:off - lo + size]), np.uint8)
        # undo the HDF5 byte shuffle
        raw = raw.reshape(2, -1).T.copy().view("<i2").reshape(ch, cw)
        out[y:y + ch, x:x + cw] = raw
    return out


def read_bands(url, bands=(1, 2, 3)):
    fs = fsspec.filesystem("http", skip_instance_cache=True)
    info = {}
    with fs.open(url, block_size=2**20, cache_type="blockcache") as fh, \
            h5py.File(fh, "r") as f:
        for b in bands:
            d = f[f"CMI_C{b:02d}"]
            if not (d.shuffle and d.compression == "gzip"):
                raise ValueError(f"unexpected HDF5 filters on band {b}")
            st = [d.id.get_chunk_info(i) for i in range(d.id.get_num_chunks())]
            info[b] = dict(
                chunks=[(s.chunk_offset, s.byte_offset, s.size) for s in st],
                shape=d.chunks, fill=int(d.attrs["_FillValue"][0]),
                scale=float(d.attrs["scale_factor"][0]),
                offset=float(d.attrs["add_offset"][0]))
    with ThreadPoolExecutor(len(bands)) as ex:
        raw = dict(zip(bands, ex.map(lambda b: read_band(url, info[b]), bands)))
    return raw, info


def load_lut():
    """goes17_lut.json, interpolated to 1/64 steps and faded to true black.

    Interpolating avoids banding in dark ocean. The stored LUT maps 0 to dark
    grey (29, 29, 31); daytime ocean sits around 9, so ramping entries below 4
    only affects twilight, night and space.
    """
    with open(f"{HERE}/goes17_lut.json") as src:
        lut = np.asarray(json.load(src)["lut"], np.float32)[0]
    x = np.arange(256 * 64) / 64
    fade = np.clip(x / 4, 0, 1)
    fade = fade * fade * (3 - 2 * fade)
    return [np.round(np.interp(x, np.arange(256), lut[:, i]) * fade).astype(np.uint8)
            for i in range(3)]


def render(raw, info, t, size, label=False):
    def band(b):
        r = raw.pop(b).astype(np.float32)
        np.maximum(r, 0, out=r)  # fill value is negative
        if size != FULL:
            r = cv2.resize(r, (size, size), interpolation=cv2.INTER_AREA)
        r *= info[b]["scale"] * ESUN[b] / np.pi * LUT_SCALE
        return r

    blue, red, nir = band(1), band(2), band(3)
    # same green synthesis as rgb_frame.weight_bands
    green = (nir + 3 * red + 8 * blue) / 12
    del nir
    rgb = np.empty((size, size, 3), np.uint8)
    for i, (c, table) in enumerate(zip((red, green, blue), load_lut())):
        rgb[..., i] = table[np.clip(c * 64, 0, len(table) - 1).astype(np.uint16)]
    if label:
        cv2.putText(rgb, f"{t:%Y-%m-%d %H:%M} UTC", (size // 72, size - size // 72),
                    cv2.FONT_HERSHEY_SIMPLEX, size / 2160, (150, 150, 150),
                    max(1, size // 1080), cv2.LINE_AA)
    return rgb


def missing_mask(raw, info, size):
    """Pixels lost to downlink dropouts, or None if the disk is complete."""
    # the disk is a slight ellipse; stay just inside it, as space is also "fill"
    a = (np.arange(FULL, dtype=np.float32) + 0.5) / FULL * 2 - 1
    disk = (a[None, :] / 0.990)**2 + (a[:, None] / 0.987)**2 < 1
    bad = np.zeros((FULL, FULL), bool)
    for b in raw:
        bad |= raw[b] == info[b]["fill"]
    if not (bad & disk).any():
        return None
    bad = cv2.dilate(bad.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    return cv2.resize(bad, (size, size), interpolation=cv2.INTER_NEAREST)


def repair(frames):
    """Fill dropouts from the nearest complete frame on each side."""
    broken = [os.path.exists(f + ".missing.png") for f in frames]
    for i, f in enumerate(frames):
        if not broken[i]:
            continue
        near = [next((j for j in r if not broken[j]), None)
                for r in (range(i - 1, -1, -1), range(i + 1, len(frames)))]
        near = [j for j in near if j is not None and abs(j - i) <= 3]
        if not near:
            print(f"WARNING: {f} has gaps and no complete frame nearby")
            continue
        w = np.array([1 / abs(j - i) for j in near])
        fill = sum(cv2.imread(frames[j]).astype(np.float32) * float(k)
                   for j, k in zip(near, w / w.sum()))
        bad = cv2.imread(f + ".missing.png", cv2.IMREAD_GRAYSCALE) > 127
        im = cv2.imread(f)
        im[bad] = np.round(fill[bad]).astype(np.uint8)
        tmp = f + ".tmp.jpg"
        cv2.imwrite(tmp, im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        os.replace(tmp, f)
        # the mask is kept, so repaired frames are never used as a source
        print(f"repaired {os.path.basename(f)} from "
              f"{[os.path.basename(frames[j]) for j in near]}", flush=True)


def make_frame(t, url, out, size, label):
    if os.path.exists(out):
        return t, "cached"
    for attempt in range(3):
        try:
            t0 = time.time()
            data = read_bands(url)
            t1 = time.time()
            bad = missing_mask(*data, size)
            if bad is not None:
                cv2.imwrite(out + ".missing.png", bad)
            rgb = render(*data, t, size, label)
            tmp = out + ".tmp.jpg"
            cv2.imwrite(tmp, rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            os.replace(tmp, out)
            return t, f"fetch {t1 - t0:.1f}s render {time.time() - t1:.1f}s"
        except Exception as e:
            err = e
            time.sleep(5 * (attempt + 1))
    return t, f"FAILED {err!r}"


def encode(frames, movie, fps):
    lst = movie + ".txt"
    with open(lst, "w") as f:
        for p in frames:
            f.write(f"file '{os.path.abspath(p)}'\nduration {1 / fps}\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", lst, "-r", str(fps), "-c:v", "libx265", "-crf", "22",
                    "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-tag:v", "hvc1", "-x265-params", "log-level=error",
                    "-movflags", "+faststart", movie], check=True)
    os.remove(lst)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--start", required=True, help="UTC")
    p.add_argument("--end", required=True, help="UTC, exclusive")
    p.add_argument("--sat", default="goes18", help="goes18 (west) or goes19 (east)")
    p.add_argument("--step", type=int, default=10, help="minutes; scans are every 10")
    p.add_argument("--size", type=int, default=FULL)
    p.add_argument("--fps", type=int, default=18)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", default=os.path.expanduser("~/data/goes"))
    p.add_argument("--label", action="store_true", help="burn in a UTC timestamp")
    a = p.parse_args()

    start, end = pd.to_datetime(a.start), pd.to_datetime(a.end)
    files = {t: u for t, u in list_files(a.sat, start, end).items()
             if (t.hour * 60 + t.minute) % a.step == 0}
    fdir = f"{a.out}/frames_{a.sat}_{a.size}"
    os.makedirs(fdir, exist_ok=True)
    outs = {t: f"{fdir}/{t:%Y%m%d_%H%M}.jpg" for t in files}
    print(f"{len(files)} scans", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = [ex.submit(make_frame, t, u, outs[t], a.size, a.label) for t, u in files.items()]
        for i, j in enumerate(jobs, 1):
            t, msg = j.result()
            print(f"[{i}/{len(jobs)} {time.time() - t0:.0f}s] {t} {msg}", flush=True)
    frames = [o for o in outs.values() if os.path.exists(o)]
    if len(frames) < len(files):
        print(f"WARNING: {len(files) - len(frames)} frames missing")
    repair(frames)
    movie = f"{a.out}/{a.sat}_{start:%Y%m%d%H%M}_{end:%Y%m%d%H%M}.mp4"
    t0 = time.time()
    encode(frames, movie, a.fps)
    print(f"{movie}: {len(frames)} frames, {os.path.getsize(movie) / 1e6:.0f} MB, "
          f"encoded in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
