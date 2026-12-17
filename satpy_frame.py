"""True-colour full-disk frame using satpy.

Synthetic green and Rayleigh (atmospheric haze) correction are done by
satpy/pyspectral. Optionally blends a C13 infrared image into the night side.

Two data sources:
  l1b   - per-band L1b radiances at native resolution (C02 0.5 km, 21696 px).
          Best detail; ~8-12 GB RAM and several minutes per frame.
  mcmip - the L2 multi-band CMI product: every band already on the 2 km grid
          (5424 px) in one ~300 MB file, of which only the needed bands
          (~30 MB) are fetched, into memory. ~20 s and ~1.7 GB per frame, and
          visually matches l1b rendered at 0.5 km then averaged down to 5424.
"""
import os
import shutil

import pandas as pd

import get_nc

# make our local composites (satpy_config/composites/abi.yaml) visible to satpy
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('SATPY_CONFIG_PATH', os.path.join(HERE, 'satpy_config'))

# composite name -> ABI channels it needs
COMPOSITES = {
    'true_color': (1, 2, 3),
    'true_color_with_night_ir_nobg': (1, 2, 3, 13),
    'true_color_soft': (1, 2, 3),
    'true_color_soft_wide': (1, 2, 3),
}

# Composites whose night side should be black. Around local midnight in
# eclipse season (weeks either side of each equinox) sunlight leaks into the
# ABI optics and the visible bands read 5-10% (up to ~50%) reflectance on the
# unlit disk, as a glow cut into blocks along the scan swaths. Nothing real is
# visible there, so these fade to black between NIGHT_FADE[0] and [1] degrees
# solar zenith (true night). The IR composite keeps its night side.
NIGHT_FADE = (89.0, 95.0)
FADE_COMPOSITES = {'true_color', 'true_color_soft', 'true_color_soft_wide'}


SOURCES = ('l1b', 'mcmip')
READERS = {'l1b': 'abi_l1b', 'mcmip': 'abi_l2_nc'}


MEM_DIR = '/goes'   # in-memory (fsspec 'memory') files for the mcmip source


def download(date, sat, frame, bands, work_dir, source='l1b'):
    """Fetch the scan nearest `date`; returns what render() takes as `files`.

    l1b: one local NetCDF per band in `work_dir`.
    mcmip: only `bands` of the multi-band file (~30 MB of ~300 MB), held in
        memory as a satpy FSFile; nothing is written to disk. Call release()
        when done with it.
    """
    if source == 'mcmip':
        import fsspec
        from satpy.readers import FSFile
        key = get_nc.find_key(sat, None, frame, date, product=get_nc.MCMIP)
        if key is None:
            raise FileNotFoundError(f'No {sat} {get_nc.MCMIP}{frame} scan near {date}')
        print(f'Found {sat} scan {get_nc.parse_nc_fname(key)} for {date}')
        fs = fsspec.filesystem('memory')
        path = f'{MEM_DIR}/{os.path.basename(key)}'
        fs.pipe(path, get_nc.mcmip_subset(f'noaa-{sat}', key, bands))
        return [FSFile(path, fs)]
    return [get_nc.main(sat, b, frame, date, local_dir=work_dir) for b in bands]


def release():
    """Free in-memory mcmip files (worker processes are reused between frames)."""
    import fsspec
    fs = fsspec.filesystem('memory')
    if fs.exists(MEM_DIR):
        fs.rm(MEM_DIR, recursive=True)


def fade_night(data, lims=NIGHT_FADE, max_px=5424):
    """Scale an RGB composite to 0 from sun zenith lims[0] to lims[1] degrees.

    Sun zenith is computed at the scan's midpoint on a grid of at most
    `max_px` and repeated up to the data's size, so a 21696 px frame doesn't
    need full-resolution angle arrays.
    """
    import dask.array as da
    import numpy as np
    from pyorbital.astronomy import sun_zenith_angle

    area = data.attrs['area']
    f = max(1, area.width // max_px)
    coarse = area.aggregate(x=f, y=f) if f > 1 else area
    lons, lats = coarse.get_lonlats()
    t = data.attrs['start_time'] + (data.attrs['end_time'] - data.attrs['start_time']) / 2
    with np.errstate(invalid='ignore'):
        sunz = sun_zenith_angle(t, lons, lats)       # NaN off the disk
        w = np.clip((lims[1] - sunz) / (lims[1] - lims[0]), 0, 1)
    w = np.nan_to_num(w, nan=0.0).astype(data.dtype)
    w = da.from_array(w, chunks=-1)
    if f > 1:
        w = w.repeat(f, axis=0).repeat(f, axis=1)
    w = w.rechunk(data.data.chunks[-2:])
    out = data.copy()
    rgb = [i for i, b in enumerate(data['bands'].values) if b in ('R', 'G', 'B')]
    out.data = da.stack([data.data[i] * w if i in rgb else data.data[i]
                         for i in range(data.shape[0])])
    return out


def render(files, out_file, composite='true_color', resolution='finest',
           size=None, source='l1b'):
    """Render `composite` from local ABI files and write `out_file`.

    resolution: 'finest' (0.5 km, 21696 px) or 'coarsest' (1 km/2 km);
        irrelevant for mcmip, which is a single 2 km grid.
    size: optional final square pixel size (area-averaged downscale).
    """
    from satpy import Scene
    from satpy.enhancements.enhancer import get_enhanced_image

    scn = Scene(reader=READERS[source], filenames=files)
    scn.load([composite])
    area = scn.finest_area() if resolution == 'finest' else scn.coarsest_area()
    lcl = scn.resample(area, resampler='native')
    if size is not None and size != area.width:
        if area.width % size:
            raise ValueError(f'size {size} must divide grid width {area.width}')
        factor = area.width // size
        lcl = lcl.aggregate(x=factor, y=factor)
    data = lcl[composite]
    if composite in FADE_COMPOSITES:
        data = fade_night(data)
    img = get_enhanced_image(data)
    os.makedirs(os.path.dirname(out_file) or '.', exist_ok=True)
    save_kwargs = {'quality': 95} if out_file.endswith('.jpg') else {}
    img.save(out_file, fill_value=0, **save_kwargs)
    return out_file


def main(date, sat, frame, out_dir, composite='true_color',
         resolution='finest', size=None, work_dir=None, clean=True,
         source='l1b'):
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(
        out_dir, f"{sat}_{pd.to_datetime(date):%Y%m%dT%H%M}.jpg")
    if os.path.exists(out_file):
        return out_file
    if work_dir is None:
        work_dir = os.path.join(out_dir, 'tmp')
    files = download(date, sat, frame, COMPOSITES[composite], work_dir, source)
    try:
        render(files, out_file, composite, resolution, size, source)
    finally:
        release()
        if clean:
            shutil.rmtree(work_dir, ignore_errors=True)
    return out_file
