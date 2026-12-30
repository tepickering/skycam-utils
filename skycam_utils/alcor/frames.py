"""
Raw frame files: finding them, naming their products, and reading them.

Frames are ``.fits.bz2`` up to the night of 2026-12-31 and Rice-compressed
``.fits.fz`` from 2027-01-01. Everything that differs between the two is here:

* the suffix. Product names (``<frame>_phot.csv``) come from stripping it, and
  resuming a night depends on those names, so there is one list of suffixes.
* the HDU. A ``.fits.fz`` file holds its image and header in the first extension
  behind an empty primary, where a missing keyword silently reads as a default.
"""

import bz2
from pathlib import Path

from astropy.io import fits

#: Suffixes a frame can have, longest first so ``.fits`` never matches early.
ALCOR_FRAME_SUFFIXES = (".fits.bz2", ".fits.fz", ".fits.gz", ".fits")

#: What a night directory is searched for by default. The uncompressed and gzip
#: forms are left out because the products written beside the frames use them.
ALCOR_FRAME_PATTERNS = ("*.fits.fz", "*.fits.bz2")


def _alcor_frame_stem(filename):
    """Path string of a frame with its (possibly compressed) FITS suffix removed."""
    stem = str(filename)
    for ext in ALCOR_FRAME_SUFFIXES:
        if stem.endswith(ext):
            return stem[: -len(ext)]
    return stem


def find_alcor_frames(night_dir, pattern=None):
    """
    Sorted frame paths in ``night_dir``.

    Parameters
    ----------
    night_dir : str or `~pathlib.Path`
        Directory holding the frames.
    pattern : str or None (default=None)
        Glob to use instead of :data:`ALCOR_FRAME_PATTERNS`. None finds both
        formats, and takes the ``.fits.fz`` of a frame present in both, since
        the two would write the same products.

    Returns
    -------
    list of `~pathlib.Path`
    """
    night_dir = Path(night_dir)
    if pattern is not None:
        return sorted(night_dir.glob(pattern))
    found = {}
    for default in ALCOR_FRAME_PATTERNS:
        for path in night_dir.glob(default):
            found.setdefault(_alcor_frame_stem(path), path)
    return [found[stem] for stem in sorted(found)]


def _image_hdu(hdul):
    """The first HDU with an image: the primary, or a ``.fz`` file's extension."""
    for hdu in hdul:
        if hdu.is_image and hdu.header.get("NAXIS", 0) > 0:
            return hdu
    raise OSError(f"no image in {hdul.filename()}")


def read_alcor_frame(filename):
    """Return a frame's ``(data, header)``, whichever HDU they are in."""
    with fits.open(filename) as hdul:
        hdu = _image_hdu(hdul)
        return hdu.data, hdu.header


def _read_bz2_header(filename, chunk=262144):
    """
    The primary header of a ``.bz2`` file from its first compressed block, or
    None if it does not parse. astropy decompresses the whole file for this.
    """
    end = b"END" + b" " * 77
    unzip = bz2.BZ2Decompressor()
    text = b""
    try:
        with open(filename, "rb") as f:
            while data := f.read(chunk):
                text += unzip.decompress(data)
                for i in range(0, len(text) - 79, 80):
                    if text[i:i + 80] == end:
                        return fits.Header.fromstring(text[:i + 80].decode("ascii"))
                    if i > 2880 * 100:
                        return None
    except (EOFError, ValueError):
        pass
    return None


def read_alcor_header(filename):
    """Return the header that describes a frame's image, without reading pixels."""
    if str(filename).endswith(".bz2"):
        header = _read_bz2_header(filename)
        if header is not None and header.get("NAXIS", 0) > 0:
            return header
    with fits.open(filename) as hdul:
        return _image_hdu(hdul).header
