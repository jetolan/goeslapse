"""Find and download GOES ABI L1b / L2 MCMIP NetCDF files from NOAA's public S3 buckets.

Buckets: s3://noaa-goes16 .. noaa-goes19 (public, us-east-1, anonymous access).
GOES-17 was retired in 2023; GOES-18 is GOES-West and GOES-19 is GOES-East.
"""
import io
import os
from functools import lru_cache

import boto3
import numpy as np
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config

SAT_SHORT = {'goes16': 'G16', 'goes17': 'G17', 'goes18': 'G18', 'goes19': 'G19'}


@lru_cache(maxsize=None)
def s3_client():
    """Anonymous client: the NOAA buckets are public, no AWS credentials needed."""
    return boto3.client('s3', region_name='us-east-1',
                        config=Config(signature_version=UNSIGNED,
                                      max_pool_connections=32))


def convert_date(date_str):
    pddate = pd.to_datetime(date_str)
    doy = pddate.timetuple().tm_yday
    return pddate.year, doy, pddate.hour, pddate.minute


# Product families: per-band L1b radiances (native resolution, one file per
# band), or the L2 multi-band CMI product (all 16 bands already on the 2 km
# grid, in one file).
L1B = 'ABI-L1b-Rad'
MCMIP = 'ABI-L2-MCMIP'


def hour_prefix(frame, year, doy, hour, product=L1B):
    """S3 key prefix for one hour of a product, e.g. ABI-L1b-RadF/2025/079/21/"""
    return f"{product}{frame}/{year}/{doy:03d}/{hour:02d}/"


def band_tag(band):
    """Filename tag for a channel, e.g. 'C02_' (trailing _ so C01 != C010)."""
    return f"C{int(band):02d}_"


def aws_ls(bucket, prefix):
    """List all keys under prefix (paginated; returns [] if none)."""
    paginator = s3_client().get_paginator('list_objects_v2')
    keys = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        keys.extend(c['Key'] for c in page.get('Contents', []))
    return keys


def parse_nc_fname(fname):
    """Scan start time from an ABI filename (..._sYYYYJJJHHMMSSs_...)."""
    ind = fname.find('_s')
    date = fname[ind + 2:ind + 15]
    return pd.to_datetime(date, format='%Y%j%H%M%S')


def find_key(sat, band, frame, date, max_offset_s=300, product=L1B):
    """S3 key of the scan of `band` whose start is closest to `date`.

    band=None for multi-band products (MCMIP), whose filenames have no band tag.

    Searches the hour of `date` and the neighbouring hours so that dates near
    an hour boundary still find the right scan. Returns None if nothing is
    within max_offset_s seconds.
    """
    date = pd.to_datetime(date)
    if date.tzinfo is not None:
        date = date.tz_convert('UTC').tz_localize(None)
    bucket = f'noaa-{sat}'
    tag = band_tag(band) if band is not None else ''
    candidates = []
    for hh in (date - pd.Timedelta(hours=1), date, date + pd.Timedelta(hours=1)):
        year, doy, hour, _ = convert_date(hh)
        candidates += [k for k in aws_ls(bucket, hour_prefix(frame, year, doy, hour, product))
                       if tag in k and f'_{SAT_SHORT[sat]}_' in k]
    if not candidates:
        return None
    diffs = np.array([abs((date - parse_nc_fname(k)).total_seconds())
                      for k in candidates])
    ind = int(np.argmin(diffs))
    if diffs[ind] > max_offset_s:
        return None
    return candidates[ind]


def aws_get(bucket, key, local_dir='/tmp', replace=False, outfile=None):
    if outfile is None:
        outfile = os.path.join(local_dir, os.path.basename(key))
    os.makedirs(os.path.dirname(outfile) or '.', exist_ok=True)
    if os.path.exists(outfile) and not replace:
        print(f'{outfile} exists and replace = False, skipping download')
        return outfile
    print(f'Downloading s3://{bucket}/{key} ...')
    tmp = outfile + '.part'
    s3_client().download_file(bucket, key, tmp)
    os.replace(tmp, outfile)
    return outfile


def _get_range(bucket, key, start, end):
    """Bytes [start, end) of an S3 object."""
    r = s3_client().get_object(Bucket=bucket, Key=key, Range=f'bytes={start}-{end - 1}')
    return r['Body'].read()


class _S3BlockFile(io.RawIOBase):
    """Read-only, seekable view of an S3 object for h5py, fetched in blocks.

    Every block read is kept in `blocks` so it can be written out again.
    """

    def __init__(self, bucket, key, block=64 << 10):
        self.bucket, self.key, self.block = bucket, key, block
        self.size = s3_client().head_object(Bucket=bucket, Key=key)['ContentLength']
        self.pos, self.blocks = 0, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, pos, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + pos
        return self.pos

    def _block(self, i):
        if i not in self.blocks:
            start = i * self.block
            self.blocks[i] = _get_range(self.bucket, self.key, start,
                                        min(start + self.block, self.size))
        return self.blocks[i]

    def readinto(self, buf):
        n = max(0, min(len(buf), self.size - self.pos))
        out, done = memoryview(buf), 0
        while done < n:
            i, off = divmod(self.pos + done, self.block)
            part = self._block(i)[off:off + n - done]
            out[done:done + len(part)] = part
            done += len(part)
        self.pos += n
        return n


def mcmip_subset(bucket, key, bands, gap=32 << 10, threads=32):
    """Fetch only `bands` of an MCMIP file; returns the file as a bytearray.

    The full file holds all 16 bands (~300 MB); C01-C03 are ~10% of it. Reads
    the HDF5 metadata through a block cache, finds the byte ranges of the
    wanted bands' chunks (CMI_Cxx, DQF_Cxx), fetches those in parallel, and
    places everything read at its original offset in a zero-filled buffer of
    the original size. Readers see an identical file as long as they only
    touch the wanted bands. (Kept in memory: APFS does not keep such a file
    sparse on disk, so writing it would cost the full ~300 MB per frame.)
    """
    import concurrent.futures as cf
    import time
    import h5py
    import xarray as xr

    t0 = time.time()
    src = _S3BlockFile(bucket, key)
    # Open the file the way satpy's abi_l2_nc reader does, so every metadata
    # block it reads lands in the cache. h5netcdf calls H5Oget_info on each
    # dimension scale (x, y, ...), which walks structures that reading their
    # attributes and values does not; when one of those blocks fell outside
    # what the loop below touched, satpy failed with "incorrect metadata
    # checksum" on the zero-filled gap (e.g. G18 2025-09-22 13:50).
    xr.open_dataset(src, engine='h5netcdf', decode_cf=True,
                    mask_and_scale=False).close()
    src.seek(0)
    ranges = []
    with h5py.File(src, 'r') as h:
        # touch what netCDF readers open: global/variable attributes and all
        # small variables (coordinates, projection, band metadata)
        dict(h.attrs)
        for name, obj in h.items():
            dict(obj.attrs)
            if isinstance(obj, h5py.Dataset) and obj.size < 100_000:
                obj[()]
        for b in bands:
            for var in (f'CMI_C{b:02d}', f'DQF_C{b:02d}'):
                d = h[var].id
                for i in range(d.get_num_chunks()):
                    c = d.get_chunk_info(i)
                    ranges.append((c.byte_offset, c.byte_offset + c.size))
    t_meta = time.time() - t0
    # merge chunk ranges separated by less than `gap` into one request
    ranges.sort()
    merged = [list(ranges[0])]
    for s, e in ranges[1:]:
        if s - merged[-1][1] < gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    with cf.ThreadPoolExecutor(threads) as ex:
        data = list(ex.map(lambda r: _get_range(bucket, key, *r), merged))
    buf = bytearray(src.size)
    for i, blk in src.blocks.items():
        buf[i * src.block:i * src.block + len(blk)] = blk
    for (s, _), blk in zip(merged, data):
        buf[s:s + len(blk)] = blk
    fetched = sum(map(len, src.blocks.values())) + sum(map(len, data))
    print(f'Fetched {fetched / 1e6:.1f} of {src.size / 1e6:.1f} MB: '
          f'{len(src.blocks)} metadata blocks in {t_meta:.1f}s, '
          f'{len(merged)} chunk ranges in {time.time() - t0 - t_meta:.1f}s')
    return buf


def main(sat, band, frame, date, local_dir='/tmp', dryrun=False, replace=False,
         product=L1B, bands=None):
    """Download the scan of `band` nearest `date`; return the local path.

    product: L1B (one file per band) or MCMIP (band=None; all bands at 2 km).
    bands: MCMIP only - fetch just these bands (e.g. (1, 2, 3)) instead of
        all 16. The local file is full-size with the other bands zeroed; for
        no disk writes at all use mcmip_subset() directly (satpy_frame does).

    dryrun: return the would-be local path without downloading.
    Raises FileNotFoundError if no scan is within 5 minutes of `date`.
    """
    key = find_key(sat, band, frame, date, product=product)
    if key is None:
        what = f'C{band:02d}' if band is not None else product
        raise FileNotFoundError(f'No {sat} {what} {frame} scan near {date}')
    print(f'Found {sat} scan {parse_nc_fname(key)} for {date}')
    outfile = os.path.join(local_dir, os.path.basename(key))
    if dryrun:
        return outfile
    if bands is not None and product == MCMIP:
        if os.path.exists(outfile) and not replace:
            return outfile
        os.makedirs(local_dir, exist_ok=True)
        print(f'Fetching bands {tuple(bands)} of s3://noaa-{sat}/{key} ...')
        buf = mcmip_subset(f'noaa-{sat}', key, bands)
        with open(outfile + '.part', 'wb') as fh:
            fh.write(buf)
        os.replace(outfile + '.part', outfile)
        return outfile
    return aws_get(f'noaa-{sat}', key, outfile=outfile, replace=replace)


if __name__ == "__main__":
    outfile = main('goes18', 1, 'F', '2025-03-20 21:10', local_dir='/tmp/goes')
    print(outfile)
