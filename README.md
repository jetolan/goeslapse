# goeslapse

Full-disk, true-color time-lapses of Earth from the GOES geostationary weather
satellites, built from NOAA's raw ABI Level-1b data on AWS.

The current target is a **solar year**: spring equinox 2025-03-20 09:01 UTC to
spring equinox 2026-03-20 14:46 UTC, from **GOES-18 (GOES-West, 137.2°W)**, one
frame every 10 minutes (~52,600 frames).

## Data

NOAA publishes every ABI scan in public S3 buckets (`us-east-1`, no AWS account
or credentials needed):

| Bucket | Satellite | Status |
|---|---|---|
| `s3://noaa-goes19` | GOES-19 | GOES-East (75.2°W) since 2025-04-07 |
| `s3://noaa-goes18` | GOES-18 | GOES-West (137.2°W) since 2023-01 |
| `s3://noaa-goes16` | GOES-16 | GOES-East until 2025-04; archive |
| `s3://noaa-goes17` | GOES-17 | Retired 2023; archive (2018–2023) |

Full-disk product `ABI-L1b-RadF`, scan mode 6: one scan every 10 minutes. True
color uses channels C01 (blue, 1 km), C02 (red, 0.5 km, 21696×21696 px) and C03
(near-IR "veggie", 1 km); the night-side IR blend adds C13 (10.3 µm, 2 km).
GDAL needs its separate netCDF driver (`libgdal-netcdf`, included in the
environment) for the legacy pipeline.

One full-disk scan of C01–C03 is ~590 MB of NetCDF, so a year at 10-minute
cadence is **~31 TB** of downloads. Raw files are therefore never kept: each
frame is downloaded, rendered and deleted.

## Setup

```sh
conda env create -f environment.yml
conda activate goes
```

The first satpy run downloads pyspectral's Rayleigh-correction tables (~100 MB).

## Usage

**1. Compare rendering methods** on a handful of dates (equinox/solstice noon,
midnight, terminator):

```sh
python compare_frames.py               # writes compare/*_montage.jpg + summary.csv
```

Methods:
- `legacy`: the original 2022 pipeline (`rgb_frame.py`): 1 km bands, simple
  weighted synthetic green, 8-bit LUT fitted to a GOES-17 reference image.
- `satpy_true_color`: satpy `true_color` at full 0.5 km, with pyspectral
  Rayleigh correction and satpy's synthetic green.
- `satpy_soft` / `satpy_soft_wide`: satpy's corrected `true_color` on the lit
  disk, cross-faded by sun zenith angle (70→90° / 50→90°) into the uncorrected
  `true_color_nocorr`, so brightness falls off gradually to a dark night side.
  This avoids `true_color`'s hard terminator edge and saturated twilight crescent
  (composites `true_color_soft`, `true_color_soft_wide` in `satpy_config/`).
- `satpy_night_ir`: as above, with the night side filled with C13 infrared
  cloud tops (`true_color_with_night_ir_nobg`, defined in
  `satpy_config/`; satpy's stock `true_color_with_night_ir` currently fails
  because its Black Marble background download no longer matches its checksum).

All satpy true-color methods except `satpy_night_ir` fade to black between 89°
and 95° sun zenith (`satpy_frame.NIGHT_FADE`). In eclipse season (weeks either
side of each equinox), around local midnight, sunlight leaks into the ABI
optics. The night side then reads 5–10% reflectance, up to ~50%, as a glow
broken into blocks along the scan swaths. On 2025-09-23 it ran from about 08:20
to 09:40 UTC. Real light at those angles is negligible, so the fade removes
only the stray light. `legacy` and `timelapse.py` don't apply the fade.

**2. Render frames** (resumable, so re-running skips frames that already exist):

```sh
# one test day
python make_year.py --start "2025-06-21 00:00" --end "2025-06-21 23:50" \
    --out ~/data/goes/day --size 5424
# the whole solar year (defaults), frames straight to S3
python make_year.py --out s3://<bucket>/goeslapse/frames --size 10848 \
    --work-dir /mnt/scratch --workers 8
```

Each run appends to `manifest.csv` in the output. Missing or corrupt scans are
logged there and retried on the next run.

**2 km fast path (5424² movie, no frames kept).** For a 5424² movie, `--source
mcmip` reads NOAA's L2 multi-band product `ABI-L2-MCMIPF`, which already has
every band on the 2 km grid in one ~300 MB file. Only C01–C03 are fetched
(byte ranges of their HDF5 chunks, ~30–60 MB per frame) into memory, so
nothing raw touches the disk. It renders in ~20 s and ~1.7 GB per frame
instead of ~8 min and ~11 GB, and matches the 0.5 km render averaged down to
5424² (mean difference <1/255; only fine texture differs).
`--segments` renders one UTC day at a time, encodes it to
`<out>/master/goes18_YYYYmmdd.mp4` and `<out>/playback/goes18_YYYYmmdd.mp4`,
deletes the frames, and skips finished days on restart; join the days at the
end:

```sh
python make_year.py --source mcmip --size 5424 --segments --workers 2 \
    --out ~/data/goes/year2km
python movie.py --concat ~/data/goes/year2km/playback goes18_year.mp4
python movie.py --concat ~/data/goes/year2km/master goes18_year_master.mp4
```

Each day is encoded twice, one after the other, before its frames are deleted:

| Folder | Size | Encode | Year on disk |
|---|---|---|---|
| `master/` | `--size` (5424²) | HEVC 10-bit, CRF 18, uncapped | ~125 GB |
| `playback/` | 2160² | HEVC 8-bit, CRF 22, peak capped at 40 Mbit/s | ~8 GB |

`--movies playback` (or `master`) writes only one. A day counts as done once
every requested folder has its segment. The settings live in `movie.PROFILES`;
all segments in a folder must share them, or `--concat` can't join them.

**3. Encode the movie** (gaps are filled by repeating the previous frame):

```sh
python movie.py ~/data/goes/frames goes18_2025.mp4 --fps 30
```

This writes the 2160² playback copy; add `--profile master` for the
full-size 10-bit master. `--size`, `--crf`, `--maxrate` and `--pix-fmt`
override either profile.

At 30 fps the full year is ~29 minutes. Keep the frames as the master copy to
re-encode at other sizes, frame rates or crops.

Resolution and playback: libx265, libx264 and libaom will all encode a 10848²
(1 km) frame, but that exceeds every standard codec level. Hardware decoders
(QuickTime/VideoToolbox, GPUs, TVs) stop at about 8K, and YouTube at 7680×4320.
The largest square frame within HEVC's top level is ~5900 px, but 5424² still
needs a recent machine: on a 2016 dual-core i5 MacBook (no hardware 10-bit
HEVC, decoder max 4096×2304) a 5424² 10-bit CRF 18 day (~580 Mbit/s) decoded at
only 2.6 fps. A Raspberry Pi 5's HEVC decoder stops at 4096×2160. The 2160²
8-bit default fits both (the same day: 22 MB, ~37 Mbit/s, decodes at ~30 fps on
that laptop; H.264 at 2160² decodes faster there, but the Pi 5 has no hardware
H.264). Larger files need a software player such as mpv or VLC (AV1 via dav1d
decodes fastest). SVT-AV1 rejects 10848² frames.

## Storage and compute

| Item | Size |
|---|---|
| Raw download (streamed, not stored) | ~31 TB |
| Frames, 5424² JPEG q95 (2 km/px) | ~250–350 GB |
| Frames, 10848² JPEG q95 (1 km/px) | ~1–1.3 TB |
| Frames, 21696² (native 0.5 km/px) | ~4–5 TB |
| Final videos | 5–40 GB |
| 2 km path: MCMIP C01–C03 download (in memory, not stored) | ~2–3 TB (~30–60 MB/frame) |
| 2 km path: 5424² x265 10-bit, CRF 18 / 22 / 26 | ~2.3 / 1.4 / 0.9 MB per frame (measured on a morning crescent; fully lit frames are larger) |

**Recommended: run on AWS EC2 in `us-east-1`**, next to the NOAA buckets.
Reading the public data there is free and fast (GB/s). Use a large instance (e.g.
32–64 vCPU, 128–256 GB RAM, spot pricing; satpy at 0.5 km uses ~8–12 GB per
worker), write frames to S3, encode the video on the instance, and download only
the videos (internet egress is ~$0.09/GB).

**Local alternative:** stream the 31 TB over a home connection (days at best,
realistically weeks) and write frames to an external drive of at least 2 TB.
Rendering at 0.5 km on a laptop takes minutes per frame, so the full year is
only practical in the cloud. Locally, use a lower `--size` or a shorter period.

**2 km path locally:** on a 2016 dual-core i5 laptop over Wi-Fi it ran at ~40 s
per frame with `--workers 2`, including fetch and encoding, so ~24 days for
the full year, with ~1–2 GB of scratch disk. Per frame: ~11 s reading the
HDF5 index (sequential small requests), ~10–20 s fetching C01–C03, ~20 s
render, ~8 s encode, with fetch and render overlapping across workers.

## Planned test: Raspberry Pi 5

Goal: decide whether a Pi 5 can run the full 2 km year unattended (~10 W for
about a month instead of tying up a laptop). First run 2026-12-16; see
**Pi 5 result** below.

**Hardware:** Pi 5 with 8 GB (4 GB allows only `--workers 1`), active cooler
(it will run at full load for weeks), USB 3 or NVMe SSD for the output (~135 GB
for the default master + playback segments, ~8 GB for `--movies playback`
alone; daily ~1 GB frame churn is too much for an SD card), wired Ethernet if possible. 64-bit Raspberry Pi OS.

**Setup:** install Miniforge (aarch64), then `conda env create -f
environment.yml`. Untested on aarch64; every package should exist on
conda-forge for linux-aarch64. Check that ffmpeg has x265:
`ffmpeg -hide_banner -encoders | grep libx265`.

**Test:** the same 18 frames used as the laptop baseline:

```sh
python make_year.py --source mcmip --size 5424 --segments --workers 2 \
    --start "2025-09-22 13:00" --end "2025-09-22 15:50" --out /mnt/ssd/seg3h
```

Record: total wall time, the per-frame `Fetched ... metadata blocks in Xs,
... chunk ranges in Ys` lines, per-frame seconds in `manifest.csv`, the
`segment ... encoded in Ns` line, and peak memory (`free -h` or `htop` during
the run). Optionally repeat with `--workers 1` and `--workers 3`.

**Laptop baseline** (2016 dual-core i5, 16 GB, Wi-Fi): 725 s total (~40
s/frame); index ~11 s, band fetch 10–22 s, render ~20 s per frame; segment
encode 144 s for 18 frames (~8 s/frame); output `goes18_20250922.mp4`,
42,344,791 bytes at CRF 18.

**Expectations:** render similar to the laptop (~20–30 s). Encoding is the
main risk: x265 is less optimised on ARM and the Pi 5 has no hardware HEVC
encoder, so expect ~15–25 s/frame. Full year roughly 25–40 days.

**Decision:** full year time ≈ 52,600 × (wall time / 18). If encoding
dominates, try `--preset medium` and compare the segment's size and look
against the laptop's.

**Pi 5 result** (2026-12-16; Pi 5 8 GB, active cooler, USB 3 drive, Wi-Fi;
`--preset fast`, otherwise the command above): 888 s total for 18 frames
(~49 s/frame); ~72 s per frame per worker with 2 workers, of which ~15 s
reading the HDF5 index; segment encode 205 s (~11 s/frame at `fast`); output
33.5 MB at CRF 18. Peak memory 7.3 of 7.9 GB (during the encode), so keep
`--workers 2`. Max 75 °C, no throttling. Full year ≈ 30 days.

Setup on the Pi used a venv (`pip install satpy pyresample pyspectral dask
h5netcdf s3fs psutil` plus the other packages above) instead of conda. Download
pyspectral's Rayleigh tables once before the first run, or parallel workers race
to fetch them and the first frames fail:

```sh
python -c "from pyspectral.utils import download_luts; download_luts(aerosol_types=['rayleigh_only'])"
```

## Running unattended

`--segments` runs are built to survive a crash, power cut or reboot: rerun the
same command and it carries on. Finished frames and segments are flushed to
disk before they take their final name; on restart, damaged frames and
segments that ffprobe can't read (or that have the wrong frame count) are
redone. If more than `--max-errors` (default 3) frames of a day still fail
after a retry, e.g. because the network is down, the run stops with exit code
75 and keeps what it has, so a day is never sealed with a long gap. Days sealed
with a few failed frames are listed in `manifest.csv`; redo them with
`--redo-errors`.

`systemd/goeslapse.service` runs the full year as a service on the Pi that
restarts 10 minutes after any failure or reboot, waiting for the USB drive to
be mounted; install steps are in the file.

## Files

| File | Purpose |
|---|---|
| `get_nc.py` | Find/download the scan nearest a time (anonymous S3) |
| `satpy_frame.py` | satpy true-color renderer |
| `satpy_config/` | Local satpy composite + enhancement (night IR blend) |
| `rgb_frame.py` | Original pipeline: `nctogtiff.py` → resample → `weight.py` → stack → `adjust_image.py` |
| `compare_frames.py` | Side-by-side method comparison |
| `make_year.py` | Resumable batch renderer (local dir or S3); `--segments` encodes per-day movies |
| `movie.py` | ffmpeg encoder; `--concat` joins segments without re-encoding |
| `systemd/goeslapse.service` | Runs `make_year.py` unattended on the Pi, restarting after failures |
| `goes17_lut.json`, `GOES17_color_template.png` | Color LUT and the reference image it was fitted to (legacy method) |
