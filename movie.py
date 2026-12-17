"""Encode a directory of timestamped frames into a time-lapse with ffmpeg.

Frames are expected to be named <sat>_YYYYmmddTHHMM.jpg (as written by
make_year.py). The full time grid is rebuilt from the first/last frame and
--freq; any missing timestamp repeats the previous frame so time stays uniform.

With --concat, the input is instead a directory of segment movies (e.g. the
per-day segments written by make_year.py --segments), joined in name order
without re-encoding.

Two encode profiles (PROFILES; --profile picks one, other flags override it):
  playback  2160x2160 8-bit HEVC, CRF 22, peak bitrate capped at 40 Mbit/s
            (level 5.1): within the hardware decoders of a Raspberry Pi 5
            (4096x2160 max) and older Macs (no 10-bit HEVC). The default.
  master    frames at their own size, 10-bit, CRF 18, uncapped: the archive.

Examples
  python movie.py ~/data/goes/frames goes18_year.mp4
  python movie.py ~/data/goes/frames goes18_year_master.mp4 --profile master
  python movie.py --concat ~/data/goes/year2km/playback goes18_year.mp4
"""
import argparse
import glob
import os
import subprocess
import tempfile

import pandas as pd

FRAME_GLOB = '*_????????T????.jpg'

# size None = keep the frames' own size; maxrate in Mbit/s, 0 = uncapped
PROFILES = {
    'master': dict(size=None, crf=18, maxrate=0, pix_fmt='yuv420p10le'),
    'playback': dict(size=2160, crf=22, maxrate=40, pix_fmt='yuv420p'),
}


def frame_time(path):
    return pd.to_datetime(os.path.basename(path)[-17:-4], format='%Y%m%dT%H%M')


def frame_list(frame_dir, freq='10min', grid=None):
    """One frame path per timestamp of `grid` (default: first..last frame).

    Missing timestamps repeat the previous frame; missing timestamps at the
    start of the grid use the first available frame. Returns [] if the
    directory has no frames.
    """
    files = sorted(glob.glob(os.path.join(frame_dir, FRAME_GLOB)))
    if not files:
        return []
    by_time = {frame_time(f): f for f in files}
    if grid is None:
        grid = pd.date_range(min(by_time), max(by_time), freq=freq)
    prev = by_time[min(by_time)]
    out, missing = [], 0
    for t in grid:
        if t in by_time:
            prev = by_time[t]
        else:
            missing += 1
        out.append(prev)
    print(f'{len(grid)} timestamps, {len(files)} frames, {missing} filled by repeat')
    return out


def encode(frames, movie_name, size=2160, fps=30, crf=22, codec='libx265',
           preset='slow', maxrate=40, pix_fmt='yuv420p'):
    """Encode a list of frame paths (repeats allowed) into `movie_name`.

    size: output square size in px; None keeps the frames' size.
    maxrate: peak bitrate cap in Mbit/s (VBV, 2 s buffer); 0/None = uncapped.
    Segments that will be joined with concat() must use identical settings.
    """
    scale = f'scale={size}:{size}:flags=lanczos:' if size else 'scale='
    with tempfile.TemporaryDirectory() as tmp:
        # numbered symlinks -> ffmpeg image2 demuxer, streamed one at a time
        for i, f in enumerate(frames):
            os.symlink(os.path.abspath(f), os.path.join(tmp, f'{i:06d}.jpg'))
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps),
               '-i', os.path.join(tmp, '%06d.jpg'),
               # JPEGs are full range; convert to the limited (tv) range that
               # players and hardware decoders assume, or blacks/whites shift
               '-vf', f'{scale}out_range=tv',
               '-color_range', 'tv',
               '-c:v', codec, '-crf', str(crf), '-preset', preset,
               '-pix_fmt', pix_fmt]
        if maxrate:
            cmd += ['-maxrate', f'{maxrate}M', '-bufsize', f'{2 * maxrate}M']
        if codec == 'libx265':
            cmd += ['-tag:v', 'hvc1', '-x265-params', 'log-level=error']
        cmd += [movie_name]
        print(' '.join(cmd))
        subprocess.run(cmd, check=True)
    return movie_name


def concat(segments, movie_name, codec='libx265'):
    """Join segment movies (same codec settings) without re-encoding."""
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as fh:
        for s in segments:
            fh.write(f"file '{os.path.abspath(s)}'\n")
        listfile = fh.name
    try:
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0',
               '-i', listfile, '-c', 'copy']
        if codec == 'libx265':
            cmd += ['-tag:v', 'hvc1']
        cmd += ['-movflags', '+faststart', movie_name]
        print(' '.join(cmd))
        subprocess.run(cmd, check=True)
    finally:
        os.remove(listfile)
    return movie_name


def main(frame_dir, movie_name, fps=30, freq='10min', codec='libx265',
         profile='playback', **overrides):
    """Encode frame_dir with `profile`; non-None `overrides` replace its settings."""
    frames = frame_list(frame_dir, freq)
    if not frames:
        raise FileNotFoundError(f'no frames in {frame_dir}')
    p = dict(PROFILES[profile])
    p.update({k: v for k, v in overrides.items() if v is not None})
    return encode(frames, movie_name, fps=fps, codec=codec, **p)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('frame_dir', help='frames, or segment movies with --concat')
    ap.add_argument('movie_name')
    ap.add_argument('--concat', action='store_true',
                    help='join the *.mp4 segments in frame_dir (no re-encode)')
    ap.add_argument('--profile', default='playback', choices=PROFILES)
    ap.add_argument('--size', type=int, help='override the profile')
    ap.add_argument('--crf', type=int, help='override the profile')
    ap.add_argument('--maxrate', type=float,
                    help='override the profile: peak Mbit/s, 0 = uncapped')
    ap.add_argument('--pix-fmt', help='override the profile: yuv420p (8-bit) '
                                      'or yuv420p10le (10-bit)')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--freq', default='10min')
    ap.add_argument('--codec', default='libx265')
    a = ap.parse_args()
    if a.concat:
        segs = sorted(glob.glob(os.path.join(a.frame_dir, '*.mp4')))
        if not segs:
            raise SystemExit(f'no *.mp4 segments in {a.frame_dir}')
        print(f'joining {len(segs)} segments')
        concat(segs, a.movie_name, a.codec)
    else:
        main(a.frame_dir, a.movie_name, a.fps, a.freq, a.codec, a.profile,
             size=a.size, crf=a.crf, maxrate=a.maxrate, pix_fmt=a.pix_fmt)
