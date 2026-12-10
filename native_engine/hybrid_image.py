"""Bounded image decoding and foreground extraction for the CPU hybrid engine."""

from dataclasses import dataclass
import struct
import zlib

import numpy as np

from texture_engine.material import _PngEncoder
from texture_engine.validation import validate_png

IMAGE_LIMIT = 512
VIEW_SIZE = 128


@dataclass(frozen=True)
class Reference:
    rgb: np.ndarray
    mask: np.ndarray
    aspect: float


class UnsupportedForeground(ValueError):
    """Decoded image whose foreground cannot be segmented reliably."""


def decode(data, checkpoint=lambda: None):
    if len(data) < 33:
        raise ValueError("Expected a complete RGB or RGBA PNG.")
    width, height = struct.unpack_from(">II", data, 16)
    if not (1 <= width <= IMAGE_LIMIT and 1 <= height <= IMAGE_LIMIT):
        raise ValueError("PNG dimensions must fit within 512 x 512.")
    validate_png(data)
    channels = 4 if data[25] == 6 else 3
    compressed = bytearray()
    cursor = 8
    while cursor < len(data):
        length, kind = struct.unpack_from(">I4s", data, cursor)
        if kind == b"IDAT":
            compressed.extend(data[cursor+8:cursor+8+length])
        cursor += 12 + length
    stride = width * channels
    encoded = np.frombuffer(zlib.decompress(compressed), dtype=np.uint8).reshape(height, stride + 1)
    output = np.zeros((height + 1, stride), dtype=np.uint8)
    for y, scanline in enumerate(encoded, 1):
        if y % 16 == 1:
            checkpoint()
        filter_id, source = int(scanline[0]), scanline[1:]
        previous = output[y-1]
        if filter_id == 0:
            output[y] = source
        elif filter_id == 1:
            output[y] = np.cumsum(source.reshape(-1, channels), axis=0, dtype=np.uint8).ravel()
        elif filter_id == 2:
            output[y] = source + previous
        else:
            row = bytearray(stride)
            for x, value in enumerate(source):
                a = row[x-channels] if x >= channels else 0
                b = int(previous[x])
                c = int(previous[x-channels]) if x >= channels else 0
                if filter_id == 3:
                    weight = (a + b) // 2
                else:
                    error = a + b - c
                    da, db, dc = abs(error-a), abs(error-b), abs(error-c)
                    weight = a if da <= db and da <= dc else b if db <= dc else c
                row[x] = (int(value) + weight) & 255
            output[y] = np.frombuffer(row, dtype=np.uint8)
    return output[1:].reshape(height, width, channels)


def encode(rgb):
    height, width, channels = rgb.shape
    if channels == 3:
        encoder = _PngEncoder(width, height, srgb=True)
        encoder.write(np.ascontiguousarray(rgb))
        return encoder.finish()
    # Preserve RGBA texels on imported atlases.
    from texture_engine.material import _chunk
    from texture_engine.validation import PNG_SIGNATURE
    data = b"".join(b"\0" + row.tobytes() for row in rgb)
    return (PNG_SIGNATURE + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
            + _chunk(b"IDAT", zlib.compress(data, 3)) + _chunk(b"IEND", b""))


def _largest_component(mask, checkpoint):
    from collections import deque

    remaining = mask.copy()
    largest = []
    for y, x in zip(*np.nonzero(mask), strict=True):
        if not remaining[y, x]:
            continue
        remaining[y, x] = False
        pending = deque([(int(y), int(x))])
        component = []
        while pending:
            j, i = pending.popleft()
            component.append((j, i))
            if len(component) % 1024 == 0:
                checkpoint()
            for v, u in ((j-1,i), (j+1,i), (j,i-1), (j,i+1)):
                if 0 <= v < mask.shape[0] and 0 <= u < mask.shape[1] and remaining[v,u]:
                    remaining[v,u] = False
                    pending.append((v,u))
        if len(component) > len(largest):
            largest = component
    if len(largest) < max(64, .96 * mask.sum()):
        raise UnsupportedForeground("Expected one dominant foreground object.")
    output = np.zeros_like(mask)
    y, x = np.asarray(largest).T
    output[y,x] = True
    return output


def _background_mask(rgb):
    height,width = rgb.shape[:2]
    xy = np.array([(y,x) for y in (0,height-1) for x in range(width)]
                  + [(y,x) for x in (0,width-1) for y in range(1,height-1)])
    y,x = xy.T
    border = rgb[y,x].astype(np.float64)
    background = np.median(border,axis=0)
    if (np.max(np.abs(border-background),axis=1)>22).mean() <= .06:
        return np.max(np.abs(rgb-background),axis=2)>27
    # Border-only planar illumination model. The foreground and fit
    # thresholds stay unchanged. Reject borders with textured residuals.
    design = np.column_stack((np.ones(len(x)),x/max(1,width-1),y/max(1,height-1)))
    plane = np.linalg.lstsq(design,border,rcond=None)[0]
    residual = np.max(np.abs(border-design@plane),axis=1)
    inliers = residual <= 18
    if inliers.mean() < .90:
        raise UnsupportedForeground("Use transparency or a smooth background around the entire object.")
    plane = np.linalg.lstsq(design[inliers],border[inliers],rcond=None)[0]
    if (np.max(np.abs(border-design@plane),axis=1)>22).mean() > .06:
        raise UnsupportedForeground("Use transparency or a smooth background around the entire object.")
    gradient = (plane[0] + np.linspace(0,1,width)[None,:,None]*plane[1] +
                np.linspace(0,1,height)[:,None,None]*plane[2])
    return np.max(np.abs(rgb-np.clip(gradient,0,255)),axis=2)>27


def extract(data, checkpoint=lambda: None):
    image = decode(data, checkpoint)
    rgb = image[..., :3]
    if image.shape[2] == 4 and image[..., 3].min() < 24:
        mask = image[..., 3] >= 128
    else:
        mask = _background_mask(rgb)
    if (mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any()
            or not .015 <= mask.mean() <= .87):
        raise UnsupportedForeground("Foreground must be complete and separated from the image border.")
    # Downsample before connected-component traversal to bound Python work.
    height, width = mask.shape
    first_y, last_y = np.flatnonzero(mask.any(axis=1))[[0,-1]]
    first_x, last_x = np.flatnonzero(mask.any(axis=0))[[0,-1]]
    extent_x, extent_y = last_x-first_x+1, last_y-first_y+1
    if min(extent_x, extent_y) < 8:
        raise UnsupportedForeground("Foreground is too small for a reliable fit.")
    aspect = float(extent_x / extent_y)
    if not .15 <= aspect <= 6:
        raise UnsupportedForeground("Foreground proportions exceed the supported range.")
    view_w = round((VIEW_SIZE-12)*min(1, aspect))
    view_h = round((VIEW_SIZE-12)*min(1, 1/aspect))
    x = first_x + np.minimum((np.arange(view_w)+.5)*extent_x/view_w, extent_x-1).astype(int)
    y = first_y + np.minimum((np.arange(view_h)+.5)*extent_y/view_h, extent_y-1).astype(int)
    preview = np.full((VIEW_SIZE, VIEW_SIZE, 3), 128, dtype=np.uint8)
    result_mask = np.zeros((VIEW_SIZE, VIEW_SIZE), dtype=bool)
    start_y, start_x = (VIEW_SIZE-view_h)//2, (VIEW_SIZE-view_w)//2
    area = np.s_[start_y:start_y+view_h, start_x:start_x+view_w]
    result_mask[area] = mask[np.ix_(y, x)]
    preview[area] = rgb[np.ix_(y, x)]
    result_mask = _largest_component(result_mask, checkpoint)
    preview[~result_mask] = 128
    return Reference(preview, result_mask, aspect)
