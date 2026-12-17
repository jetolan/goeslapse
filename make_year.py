"""Render every frame of a time-lapse, streaming raw data (download -> render -> delete).

Resumable: frames that already exist in --out are skipped, so the job can be
stopped and restarted (e.g. on a spot instance). Results are appended to
<out>/manifest.csv (time, status, file, seconds).

--segments keeps no frames: each UTC day is rendered into a scratch folder,
encoded into one movie segment per --movies profile (see movie.PROFILES), and
the frames are deleted. By default that is two segments per day, encoded one
after the other:
  <out>/master/<sat>_YYYYmmdd.mp4    frames' own size (--size), 10-bit, CRF 18
  <out>/playback/<sat>_YYYYmmdd.mp4  2160x2160 8-bit, CRF 22, 40 Mbit/s cap
A day is finished once every profile's segment exists; on restart finished
days are skipped, and a segment that ffprobe can't read (or with the wrong
frame count) is redone. Join each folder afterwards with
`python movie.py --concat <out>/playback movie.mp4`. Scratch use is ~1 day of
frames (~1 GB at 5424 px).

Failures: a frame that errors is retried once. If more than --max-errors
frames of a day still fail (e.g. the network is down), the run stops with exit
code 75 instead of sealing the day with gaps; frames rendered so far are kept,
so rerunning (or systemd, see systemd/goeslapse.service) carries on. Days that
were sealed with a few failed frames can be redone later with --redo-errors.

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
import subprocess
import sys
import time

import pandas as pd

METHODS = ('legacy', 'true_color', 'true_color_with_night_ir_nobg',
           'true_color_soft', 'true_color_soft_wide')
SOURCES = ('l1b', 'mcmip')
TEMPFAIL = 75   # exit code: stopped on errors, try again later


class TooManyErrors(RuntimeError):
    """The run should stop and be retried later rather than seal a day with gaps."""


def frame_name(sat, date):
    return f"{sat}_{pd.to_datetime(date):%Y%m%dT%H%M}.jpg"


def segment_name(sat, day):
    return f"{sat}_{pd.to_datetime(day):%Y%m%d}.mp4"


def movie_dir(out, profile):
    """Where segments of one encode profile go: <out>/<profile>."""
    return f"{out.rstrip('/')}/{profile}" if out.startswith('s3://') \
        else os.path.join(out, profile)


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
        # Flush to disk before the file takes its final name: exFAT has no
        # journal, and after a power cut a renamed-but-unflushed file would
        # come back empty yet count as done.
        dest = os.path.join(out, name)
        tmp = dest + '.part'
        shutil.move(local, tmp)   # a copy if the work dir is on another filesystem
        _fsync(tmp)
        os.replace(tmp, dest)
        try:
            _fsync(out)
        except OSError:          # not every filesystem syncs directories
            pass


def _fsync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def valid_jpeg(path):
    """Cheap check that a frame was written completely (SOI ... EOI markers)."""
    try:
        if os.path.getsize(path) < 1024:
            return False
        with open(path, 'rb') as f:
            head = f.read(2)
            f.seek(-2, os.SEEK_END)
            return head == b'\xff\xd8' and f.read(2) == b'\xff\xd9'
    except OSError:
        return False


def segment_frames(path):
    """Frame count of a segment movie, or None if ffprobe can't read it."""
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                        '-show_entries', 'stream=nb_frames', '-of', 'csv=p=0', path],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip())
    except ValueError:
        return None


def failed_days(manifest):
    """Days with a frame whose latest manifest status is an error."""
    if not os.path.exists(manifest):
        return set()
    last = {}
    with open(manifest, newline='') as fh:
        for row in csv.DictReader(fh):
            last[row['time']] = row['status']
    return {pd.to_datetime(t).floor('D') for t, s in last.items() if s.startswith('error')}


def check_connection(sat):
    """Stop early (to retry later) if the NOAA bucket can't be reached."""
    import get_nc
    try:
        get_nc.s3_client().list_objects_v2(Bucket=f'noaa-{sat}', MaxKeys=1)
    except Exception as e:
        raise TooManyErrors(f'cannot reach s3://noaa-{sat}: {e}') from e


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


def frames_per_worker(args):
    """Frames a worker process renders before it is replaced.

    l1b at 0.5 km: one, so memory is fully returned. mcmip (~2 GB): reuse
    workers to skip re-importing satpy every frame, but replace them every 50
    frames in case memory creeps over a long run.
    """
    return 1 if args.source == 'l1b' else 50


def render_dates(dates, args, out, work_root, log):
    """Render `dates` into `out` in parallel; returns the manifest rows.

    Workers are recycled by running each batch of workers x frames_per_worker
    frames in a fresh pool. ProcessPoolExecutor(max_tasks_per_child=...) is not
    used: on Python 3.11 it hangs for good once its workers retire (seen here
    on the Pi after exactly 2 x 50 frames).
    """
    dates = list(dates)
    batch = args.workers * frames_per_worker(args)
    rows = []
    for b in range(0, len(dates), batch):
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(render_one, d, args.sat, args.method, args.resolution,
                              args.size, out, work_root, args.source)
                    for d in dates[b:b + batch]]
            for f in cf.as_completed(futs):
                row = f.result()
                log(row)
                rows.append(row)
                print(f'[{len(rows)}/{len(dates)}] {row[0]} {row[1]} {row[3]}s',
                      flush=True)
    return rows


def black_frame(path, size):
    from PIL import Image
    Image.new('RGB', (size, size)).save(path, quality=95)
    return path


def encode_day(day, grid, frame_dir, args, seg_dir, profiles):
    """Encode one day's frames into a segment per profile, move them to
    <out>/<profile>, then delete the frames.

    Profiles run one after the other (an encode at 5424 px nearly fills a
    Pi 5's 8 GB). Frames are deleted only after every segment is in place, so
    a crash in between leaves them for the rerun.
    """
    import movie
    frames = movie.frame_list(frame_dir, args.freq, grid=grid)
    if not frames:   # whole day missing: keep time uniform with black frames
        print(f'{day:%Y-%m-%d}: no frames, writing black segment')
        frames = [black_frame(os.path.join(frame_dir, 'black.jpg'), args.size)] * len(grid)
    name = segment_name(args.sat, day)
    for profile in profiles:
        p = dict(movie.PROFILES[profile])
        if p['size'] and p['size'] > args.size:
            p['size'] = None          # never upscale
        local = os.path.join(seg_dir, f'{profile}_{name}')
        t0 = time.time()
        movie.encode(frames, local, fps=args.fps, codec=args.codec,
                     preset=args.preset, **p)
        put(local, movie_dir(args.out, profile), name)
        print(f'{day:%Y-%m-%d}: {profile} segment {name} encoded in '
              f'{time.time() - t0:.0f}s', flush=True)
    shutil.rmtree(frame_dir, ignore_errors=True)


def run_segments(dates, args, work_root, log, redo=frozenset()):
    have = {p: existing_files(movie_dir(args.out, p)) for p in args.movies}
    local_out = not args.out.startswith('s3://')
    days = [(day, pd.DatetimeIndex(g)) for day, g in
            pd.Series(dates, index=dates).groupby(dates.floor('D'))]
    todo = []
    for day, grid in days:
        name = segment_name(args.sat, day)
        if day in redo and any(name in have[p] for p in args.movies):
            print(f'{day:%Y-%m-%d}: redoing, some frames had failed')
            todo.append((day, grid, list(args.movies)))
            continue
        need = []
        for p in args.movies:
            if name not in have[p]:
                need.append(p)
            elif local_out:
                n = segment_frames(os.path.join(movie_dir(args.out, p), name))
                if n != len(grid):
                    print(f'{day:%Y-%m-%d}: {p}/{name} is unreadable or incomplete '
                          f'({n} of {len(grid)} frames), redoing')
                    need.append(p)
        if need:
            todo.append((day, grid, need))
    print(f'{len(days)} days in period, {len(days) - len(todo)} done, '
          f'{len(todo)} to render', flush=True)
    seg_dir = os.path.join(work_root, 'segments')
    os.makedirs(seg_dir, exist_ok=True)
    # encode day N in a background thread while day N+1 renders
    with cf.ThreadPoolExecutor(max_workers=1) as enc:
        pending = None
        for day, grid, profiles in todo:
            frame_dir = os.path.join(work_root, 'frames', f'{day:%Y%m%d}')
            os.makedirs(frame_dir, exist_ok=True)
            done = set()   # frames left by an interrupted run
            for n in existing_files(frame_dir):
                if valid_jpeg(os.path.join(frame_dir, n)):
                    done.add(n)
                elif n.endswith('.jpg'):
                    print(f'{day:%Y-%m-%d}: discarding damaged frame {n}')
                    os.remove(os.path.join(frame_dir, n))
            need = [d for d in grid if frame_name(args.sat, d) not in done]
            if need:
                check_connection(args.sat)
            rows = render_dates(need, args, frame_dir, work_root, log)
            retry = [pd.to_datetime(r[0]) for r in rows if r[1].startswith('error')]
            if retry:   # transient failures: one more try before the day is sealed
                print(f'{day:%Y-%m-%d}: retrying {len(retry)} failed frames')
                rows += render_dates(retry, args, frame_dir, work_root, log)
            status = {r[0]: r[1] for r in rows}   # the retry's result wins
            failed = sorted(t for t, s in status.items() if s.startswith('error'))
            if len(failed) > args.max_errors:
                if pending:
                    pending.result()
                raise TooManyErrors(
                    f'{day:%Y-%m-%d}: {len(failed)} frames failed (more than '
                    f'--max-errors {args.max_errors}), not sealing the day; '
                    f'frames rendered so far are kept, rerun to carry on')
            if failed:
                print(f'{day:%Y-%m-%d}: sealing with {len(failed)} failed frames '
                      f'(redo later with --redo-errors): {", ".join(failed)}')
            if pending:
                pending.result()   # surface encode errors
            pending = enc.submit(encode_day, day, grid, frame_dir, args, seg_dir,
                                 profiles)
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
    seg.add_argument('--movies', default='master,playback',
                     type=lambda s: [p for p in s.split(',') if p],
                     help='comma-separated encode profiles (movie.PROFILES), each '
                          'written to <out>/<profile>/: master = --size, 10-bit, '
                          'CRF 18; playback = 2160 px, 8-bit, CRF 22, 40 Mbit/s cap')
    seg.add_argument('--preset', default='slow')
    seg.add_argument('--codec', default='libx265')
    seg.add_argument('--max-errors', type=int, default=3,
                     help='failed frames allowed per day before the run stops '
                          f'(exit {TEMPFAIL}) instead of sealing the day')
    seg.add_argument('--redo-errors', action='store_true',
                     help='re-render days that were sealed with failed frames')
    args = ap.parse_args()
    if args.method == 'legacy' and args.source != 'l1b':
        ap.error('--method legacy only supports --source l1b')
    if args.segments and not args.size:
        ap.error('--segments needs --size (the render frame size, e.g. 5424)')
    import movie
    bad = [p for p in args.movies if p not in movie.PROFILES]
    if bad or not args.movies:
        ap.error(f'--movies: unknown profile {",".join(bad)!r}; '
                 f'choose from {",".join(movie.PROFILES)}')

    if not args.out.startswith('s3://'):
        args.out = os.path.expanduser(args.out)
        os.makedirs(args.out, exist_ok=True)
        if args.segments:
            for p in args.movies:
                os.makedirs(movie_dir(args.out, p), exist_ok=True)
    work_root = os.path.expanduser(args.work_dir or os.path.join(
        args.out if not args.out.startswith('s3://') else '/tmp', '_work'))
    os.makedirs(work_root, exist_ok=True)

    dates = pd.date_range(args.start, args.end, freq=args.freq)
    manifest = os.path.join(args.out if not args.out.startswith('s3://')
                            else work_root, 'manifest.csv')
    new = not os.path.exists(manifest)
    redo = failed_days(manifest) if args.segments and args.redo_errors else set()
    with open(manifest, 'a', newline='') as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(['time', 'status', 'file', 'seconds'])

        def log(row):
            w.writerow(row)
            fh.flush()

        if args.segments:
            try:
                run_segments(dates, args, work_root, log, redo)
            except TooManyErrors as e:
                print(f'Stopping: {e}', flush=True)
                fh.flush()
                sys.exit(TEMPFAIL)
        else:
            have = existing_files(args.out)
            todo = [d for d in dates if frame_name(args.sat, d) not in have]
            print(f'{len(dates)} frames in period, {len(dates) - len(todo)} done, '
                  f'{len(todo)} to render')
            render_dates(todo, args, args.out, work_root, log)
    if args.out.startswith('s3://'):
        _fs(args.out).put(manifest, f"{args.out.rstrip('/')}/manifest.csv")


if __name__ == '__main__':
    main()
