"""Render every frame of a time-lapse, streaming raw data (download -> render -> delete).

Resumable: frames that already exist in --out are skipped, so the job can be
stopped and restarted (e.g. on a spot instance). Results are appended to
<out>/manifest.csv (time, status, file, seconds).

--segments keeps no frames: each UTC day is rendered into a scratch folder,
encoded into one movie segment (<out>/<sat>_YYYYmmdd.mp4), and the frames are
deleted. Finished days are skipped on restart. Join the segments afterwards
with `python movie.py --concat <out> movie.mp4`. Scratch use is ~1 day of
frames (~1 GB at 5424 px).

Default period is the 2025 -> 2026 spring equinox solar year for GOES-18:
2025-03-20 09:01 UTC -> 2026-03-20 14:46 UTC at a 10-minute cadence.

Examples
  # one test day locally
  python make_year.py --start "2025-06-21 00:00" --end "2025-06-21 23:50" --out ~/data/goes/day
  # whole year on an EC2 box, frames straight to S3
  python make_year.py --out s3://my-bucket/goeslapse/frames --work-dir /mnt/scratch --workers 8
  # whole year at 2 km (5424 px) from the MCMIP product, as day segments
  python make_year.py --source mcmip --size 5424 --segments --out ~/data/goes/year2km --workers 2
"""
import argparse
import concurrent.futures as cf
import csv
import os
import shutil
import time

import pandas as pd

METHODS = ('legacy', 'true_color', 'true_color_with_night_ir_nobg',
           'true_color_soft', 'true_color_soft_wide')
SOURCES = ('l1b', 'mcmip')


def frame_name(sat, date):
    return f"{sat}_{pd.to_datetime(date):%Y%m%dT%H%M}.jpg"


def segment_name(sat, day):
    return f"{sat}_{pd.to_datetime(day):%Y%m%d}.mp4"


def _fs(out):
    if out.startswith('s3://'):
        import s3fs
        return s3fs.S3FileSystem()
    return None


def existing_files(out):
    fs = _fs(out)
    try:
        names = fs.ls(out) if fs else os.listdir(out)
    except FileNotFoundError:
        return set()
    return {os.path.basename(n) for n in names}


def put(local, out, name):
    """Move a finished local file into `out` (local dir or s3:// prefix)."""
    fs = _fs(out)
    if fs:
        fs.put(local, f"{out.rstrip('/')}/{name}")
        os.remove(local)
    else:
        shutil.move(local, os.path.join(out, name))


def render_one(date, sat, method, resolution, size, out, work_root, source='l1b'):
    """Worker: returns (time, status, file, seconds)."""
    t0 = time.time()
    date = pd.to_datetime(date)
    name = frame_name(sat, date)
    work = os.path.join(work_root, f'{date:%Y%m%dT%H%M}')
    local = os.path.join(work, name)
    try:
        if method == 'legacy':
            import rgb_frame
            rgb_frame.main(date, sat, 'F', work, work_dir=os.path.join(work, 'raw'),
                           clean=False, size=size or 5424)
        else:
            import satpy_frame
            files = satpy_frame.download(date, sat, 'F',
                                         satpy_frame.COMPOSITES[method],
                                         os.path.join(work, 'raw'), source)
            satpy_frame.render(files, local, method, resolution, size, source)
        put(local, out, name)
        status = 'ok'
    except FileNotFoundError as e:   # no scan near this time (data gap)
        status, name = f'missing: {e}', ''
    except Exception as e:           # corrupt file etc. - logged, retried on rerun
        status, name = f'error: {type(e).__name__}: {e}', ''
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if source == 'mcmip':
            import satpy_frame
            satpy_frame.release()
    return f'{date:%Y-%m-%d %H:%M}', status, name, round(time.time() - t0, 1)


def render_dates(ex, dates, args, out, work_root, log):
    """Render `dates` into `out` in parallel; returns the manifest rows."""
    futs = [ex.submit(render_one, d, args.sat, args.method, args.resolution,
                      args.size, out, work_root, args.source) for d in dates]
    rows = []
    for i, f in enumerate(cf.as_completed(futs), 1):
        row = f.result()
        log(row)
        rows.append(row)
        print(f'[{i}/{len(dates)}] {row[0]} {row[1]} {row[3]}s', flush=True)
    return rows


def black_frame(path, size):
    from PIL import Image
    Image.new('RGB', (size, size)).save(path, quality=95)
    return path


def encode_day(day, grid, frame_dir, args, seg_dir):
    """Encode one day's frames into a segment, move it to --out, delete frames."""
    import movie
    frames = movie.frame_list(frame_dir, args.freq, grid=grid)
    if not frames:   # whole day missing: keep time uniform with black frames
        print(f'{day:%Y-%m-%d}: no frames, writing black segment')
        frames = [black_frame(os.path.join(frame_dir, 'black.jpg'), args.size)] * len(grid)
    name = segment_name(args.sat, day)
    local = os.path.join(seg_dir, name)
    t0 = time.time()
    movie.encode(frames, local, args.size, args.fps, args.crf, args.codec, args.preset)
    put(local, args.out, name)
    shutil.rmtree(frame_dir, ignore_errors=True)
    print(f'{day:%Y-%m-%d}: segment {name} encoded in {time.time() - t0:.0f}s',
          flush=True)


def run_segments(ex, dates, args, work_root, log):
    have = existing_files(args.out)
    days = [(day, grid) for day, grid in
            pd.Series(dates, index=dates).groupby(dates.floor('D'))]
    todo = [(day, pd.DatetimeIndex(g)) for day, g in days
            if segment_name(args.sat, day) not in have]
    print(f'{len(days)} days in period, {len(days) - len(todo)} done, '
          f'{len(todo)} to render', flush=True)
    seg_dir = os.path.join(work_root, 'segments')
    os.makedirs(seg_dir, exist_ok=True)
    # encode day N in a background thread while day N+1 renders
    with cf.ThreadPoolExecutor(max_workers=1) as enc:
        pending = None
        for day, grid in todo:
            frame_dir = os.path.join(work_root, 'frames', f'{day:%Y%m%d}')
            os.makedirs(frame_dir, exist_ok=True)
            done = existing_files(frame_dir)   # frames left by an interrupted run
            need = [d for d in grid if frame_name(args.sat, d) not in done]
            rows = render_dates(ex, need, args, frame_dir, work_root, log)
            retry = [pd.to_datetime(r[0]) for r in rows if r[1].startswith('error')]
            if retry:   # transient failures: one more try before the day is sealed
                print(f'{day:%Y-%m-%d}: retrying {len(retry)} failed frames')
                render_dates(ex, retry, args, frame_dir, work_root, log)
            if pending:
                pending.result()   # surface encode errors
            pending = enc.submit(encode_day, day, grid, frame_dir, args, seg_dir)
        if pending:
            pending.result()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sat', default='goes18')
    ap.add_argument('--start', default='2025-03-20 09:00')
    ap.add_argument('--end', default='2026-03-20 14:50')
    ap.add_argument('--freq', default='10min')
    ap.add_argument('--method', default='true_color_soft_wide', choices=METHODS)
    ap.add_argument('--source', default='l1b', choices=SOURCES,
                    help='l1b: native-resolution bands (0.5 km); '
                         'mcmip: L2 multi-band product on the 2 km grid (5424 px)')
    ap.add_argument('--resolution', default='finest', choices=('finest', 'coarsest'),
                    help='satpy grid for l1b: finest = 0.5 km (21696 px)')
    ap.add_argument('--size', type=int, default=None,
                    help='output frame size in px (must divide the grid, e.g. 5424, 10848)')
    ap.add_argument('--out', required=True, help='local dir or s3:// prefix')
    ap.add_argument('--work-dir', default=None, help='scratch for raw files')
    ap.add_argument('--workers', type=int, default=1,
                    help='parallel frames; satpy needs ~8-12 GB RAM each for '
                         'l1b at 0.5 km, ~2 GB for mcmip')
    seg = ap.add_argument_group('--segments: encode per-day movies, keep no frames')
    seg.add_argument('--segments', action='store_true')
    seg.add_argument('--fps', type=int, default=30)
    seg.add_argument('--crf', type=int, default=18)
    seg.add_argument('--preset', default='slow')
    seg.add_argument('--codec', default='libx265')
    args = ap.parse_args()
    if args.method == 'legacy' and args.source != 'l1b':
        ap.error('--method legacy only supports --source l1b')
    if args.segments and not args.size:
        ap.error('--segments needs --size (the movie frame size, e.g. 5424)')

    if not args.out.startswith('s3://'):
        args.out = os.path.expanduser(args.out)
        os.makedirs(args.out, exist_ok=True)
    work_root = os.path.expanduser(args.work_dir or os.path.join(
        args.out if not args.out.startswith('s3://') else '/tmp', '_work'))
    os.makedirs(work_root, exist_ok=True)

    dates = pd.date_range(args.start, args.end, freq=args.freq)
    manifest = os.path.join(args.out if not args.out.startswith('s3://')
                            else work_root, 'manifest.csv')
    new = not os.path.exists(manifest)
    # l1b at 0.5 km: a fresh process per frame so memory is fully returned.
    # mcmip (~2 GB): reuse workers to skip re-importing satpy every frame,
    # recycling every 50 frames in case memory creeps over a long run.
    per_child = 1 if args.source == 'l1b' else 50
    with open(manifest, 'a', newline='') as fh, \
            cf.ProcessPoolExecutor(max_workers=args.workers,
                                   max_tasks_per_child=per_child) as ex:
        w = csv.writer(fh)
        if new:
            w.writerow(['time', 'status', 'file', 'seconds'])

        def log(row):
            w.writerow(row)
            fh.flush()

        if args.segments:
            run_segments(ex, dates, args, work_root, log)
        else:
            have = existing_files(args.out)
            todo = [d for d in dates if frame_name(args.sat, d) not in have]
            print(f'{len(dates)} frames in period, {len(dates) - len(todo)} done, '
                  f'{len(todo)} to render')
            render_dates(ex, todo, args, args.out, work_root, log)
    if args.out.startswith('s3://'):
        _fs(args.out).put(manifest, f"{args.out.rstrip('/')}/manifest.csv")


if __name__ == '__main__':
    main()
