"""Shaded orthographic renderings of shell states (z-buffer in rendercolor.cpp, adapted from the draft's package)."""
import ctypes as ct
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shellmodel import here
lib = ct.CDLL(str(here / 'librender.dylib'))


def paint(X, F, view, up=(0, 1, 0), size=300, scale=None, center=None, color=(225, 200, 175)):
    view = np.asarray(view, float); view /= np.linalg.norm(view)
    right = np.cross(up, view); right /= np.linalg.norm(right); upv = np.cross(view, right)
    c = X.mean(0) if center is None else center
    v = np.ascontiguousarray((X - c) @ np.column_stack([right, upv, view]))
    s = scale or 0.42 * size / np.abs(v[:, :2]).max()
    tri = v[F]; n = np.zeros_like(v)
    for j in F.T:
        np.add.at(n, j, np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)
    L = np.array([-0.35, 0.45, 0.82]); L /= np.linalg.norm(L)
    shade = 0.28 + 0.68 * np.maximum(0, n @ L)
    rgb = np.ascontiguousarray(shade[:, None] * np.array(color, float))
    v[:, 0] = size / 2 + s * v[:, 0]; v[:, 1] = size / 2 - s * v[:, 1]
    img = np.full((size, size, 3), 255, np.uint8); f32 = np.ascontiguousarray(F, np.int32)
    p = lambda a: ct.c_void_p(a.ctypes.data)
    lib.draw(p(img), size, size, p(v), p(rgb), p(f32), len(F))
    return Image.fromarray(img)


def strip(images, labels, size=300, font_size=16):
    W = Image.new('RGB', (size * len(images), size + 28), 'white'); d = ImageDraw.Draw(W)
    try:
        font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', font_size)
    except OSError:
        font = ImageFont.load_default()
    for k, (im, lab) in enumerate(zip(images, labels)):
        W.paste(im, (size * k, 28)); d.text((size * k + 8, 5), lab, fill='black', font=font)
    return W
