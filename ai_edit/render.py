#!/usr/bin/env python3
"""Render a monochrome "AI" fan edit from a single portrait photo and a music track.

The edit mirrors the cut list of a TikTok chess edit (eye zoom, globe, glyph
mosaic, spinning clocks, sticker cutouts, collage, gold frame, checker floor,
glitch end card), re-themed around artificial intelligence.

    python render.py PHOTO MUSIC OUT.mp4            # full render
    python render.py PHOTO MUSIC OUT --stills 2,7.5  # PNG frames for review

PHOTO is cut out with rembg; MUSIC is any media file with an audio stream.
Requires: pillow, numpy, rembg, ffmpeg.
"""
import argparse
import math
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

W = H = 1080
FPS = 30
DUR = 22.9
FONTS = '/usr/share/fonts/'
SUB = FONTS + 'truetype/tomsontalks/TomsonTalks.ttf'
BEBAS = FONTS + 'opentype/bebas-neue/BebasNeue-Regular.otf'
MONO = FONTS + 'opentype/league-mono/LeagueMono-CondensedBold.otf'
SERIF = FONTS + 'truetype/dejavu/DejaVuSerif-Bold.ttf'
SANS = FONTS + 'truetype/dejavu/DejaVuSans-Bold.ttf'
GOLD = (214, 172, 64)
CYAN, PINK = (37, 244, 238), (254, 44, 85)
ROMAN = 'XII I II III IV V VI VII VIII IX X XI'.split()

# Source-photo landmarks, in the 2x-upscaled photo.
EYE = (390, 436)
FACE = (470, 520)

rng = np.random.default_rng(7)
font = lambda path, size: ImageFont.truetype(path, size)
ease = lambda x: 1 - (1 - min(max(x, 0), 1)) ** 3
lerp = lambda a, b, x: a + (b - a) * x
zoom = lambda a, b, x: a * (b / a) ** x


# ---------------------------------------------------------------- primitives

def black():
    return Image.new('RGBA', (W, H), (0, 0, 0, 255))


def put(canvas, src, cx, cy, scale, deg=0.0, sx=None, sy=None):
    """Composite src onto canvas so that src point (sx, sy) lands on (cx, cy)."""
    sx = src.width / 2 if sx is None else sx
    sy = src.height / 2 if sy is None else sy
    th = math.radians(deg)
    a, b = math.cos(th) / scale, math.sin(th) / scale
    d, e = -b, a
    m = (a, b, sx - a * cx - b * cy, d, e, sy - d * cx - e * cy)
    canvas.alpha_composite(src.transform(canvas.size, Image.AFFINE, m, Image.BICUBIC))
    return canvas


def view(src, sx, sy, scale, deg=0.0):
    return put(black(), src, W / 2, H / 2, scale, deg, sx, sy)


def gray(img):
    return np.asarray(img.convert('L'), np.float32) / 255


def from_gray(g, tint=(255, 255, 255)):
    rgb = np.clip(g[..., None] * np.array(tint, np.float32), 0, 255).astype(np.uint8)
    return Image.fromarray(rgb).convert('RGBA')


def text_tile(text, path, size, fill=(255, 255, 255, 255)):
    f = font(path, size)
    l, t, r, b = f.getbbox(text)
    im = Image.new('RGBA', (r - l + 4, b - t + 4), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((2 - l, 2 - t), text, font=f, fill=fill)
    return im


def glyph_atlas(chars, b):
    f = font(MONO, int(b * 1.05))
    tiles = []
    for ch in chars:
        im = Image.new('L', (b, b), 0)
        dr = ImageDraw.Draw(im)
        l, t, r, bt = dr.textbbox((0, 0), ch, font=f)
        dr.text(((b - r + l) / 2 - l, (b - bt + t) / 2 - t), ch, font=f, fill=255)
        tiles.append(np.asarray(im, np.float32) / 255)
    return np.stack(tiles)


def glyph_mosaic(g, b, atlas, seed=None):
    """Rebuild a grayscale image out of glyph tiles of size b."""
    rows, cols = g.shape[0] // b, g.shape[1] // b
    small = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((cols, rows), Image.BOX),
                       np.float32) / 255
    if seed is None:  # brightness ramp (ASCII art)
        idx = np.rint(small * (len(atlas) - 1)).astype(int)
        cells = atlas[idx] * (0.35 + 0.65 * small)[..., None, None]
    else:  # random 0/1 photomosaic
        idx = np.random.default_rng(seed).integers(0, len(atlas), (rows, cols))
        cells = small[..., None, None] * (0.4 + 0.6 * atlas[idx])
    return cells.transpose(0, 2, 1, 3).reshape(rows * b, cols * b)


def zoom_blur(img, amount, n=8):
    acc = np.zeros((H, W, 3), np.float32)
    for k in range(n):
        s = 1 + amount * k / n
        w = int(W * s)
        big = img.convert('RGB').resize((w, w), Image.BILINEAR)
        o = (w - W) // 2
        acc += np.asarray(big.crop((o, o, o + W, o + H)), np.float32)
    return Image.fromarray((acc / n).astype(np.uint8)).convert('RGBA')


# ------------------------------------------------------------------- assets

def sticker(cut, border=16, fade=False):
    """White-outlined paper-cutout of an RGBA image; flat (un-outlined) bottom edge."""
    pad = border * 2
    im = ImageOps.expand(cut, pad, fill=(0, 0, 0, 0))
    a = im.getchannel('A').point(lambda v: 255 if v > 128 else 0)
    halo = a.filter(ImageFilter.GaussianBlur(border / 2)).point(lambda v: 255 if v > 12 else 0)
    out = Image.new('RGBA', im.size, (255, 255, 255, 0))
    out.putalpha(halo)
    out.alpha_composite(im)
    out = out.crop((0, 0, out.width, out.height - pad))
    if fade:
        ramp = np.clip((out.height - np.arange(out.height)) / (out.height * 0.35), 0, 1)
        alpha = np.asarray(out.getchannel('A'), np.float32) * ramp[:, None]
        out.putalpha(Image.fromarray(alpha.astype(np.uint8)))
    return out


def make_clock(R=800):
    S = 2 * R
    im = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    ring = lambda r, w, fill=None: d.ellipse([R - r * R, R - r * R, R + r * R, R + r * R],
                                            outline=(230, 230, 230, 255), width=w, fill=fill)
    ring(0.995, 16, (16, 16, 16, 255))
    for r, w in [(0.97, 3), (0.69, 6), (0.57, 3), (0.19, 5)]:
        ring(r, w)
    for i in range(60):
        a = math.radians(i * 6)
        r0 = 0.88 if i % 5 == 0 else 0.92
        d.line([(R + r0 * R * math.sin(a), R - r0 * R * math.cos(a)),
                (R + 0.97 * R * math.sin(a), R - 0.97 * R * math.cos(a))],
               fill=(230, 230, 230, 255), width=8 if i % 5 == 0 else 3)
    for i, n in enumerate(ROMAN):
        a = i * 30
        tile = text_tile(n, SERIF, 120, (235, 235, 235, 255)).rotate(-a, Image.BICUBIC, expand=True)
        x, y = R + 0.785 * R * math.sin(math.radians(a)), R - 0.785 * R * math.cos(math.radians(a))
        im.alpha_composite(tile, (int(x - tile.width / 2), int(y - tile.height / 2)))
    # model-name ring
    f = font(SANS, 52)
    text = 'GPT-1 • GPT-2 • GPT-3 • GPT-4 • GPT-5 • AGI • ' * 2
    widths = [f.getlength(c) for c in text]
    circ = 2 * math.pi * 0.63 * R
    scale = circ / sum(widths)
    acc = 0.0
    for c, w in zip(text, widths):
        a = (acc + w / 2) * scale / circ * 360
        acc += w
        if c == ' ':
            continue
        tile = text_tile(c, SANS, 52, (200, 200, 200, 255)).rotate(-a, Image.BICUBIC, expand=True)
        x, y = R + 0.63 * R * math.sin(math.radians(a)), R - 0.63 * R * math.cos(math.radians(a))
        im.alpha_composite(tile, (int(x - tile.width / 2), int(y - tile.height / 2)))
    # circuit traces
    for _ in range(90):
        a = rng.uniform(0, 2 * math.pi)
        r0, r1 = 0.2 * R, rng.uniform(0.3, 0.54) * R
        da = rng.uniform(-0.25, 0.25)
        pts = [(R + r0 * math.sin(a), R - r0 * math.cos(a)),
               (R + r1 * math.sin(a), R - r1 * math.cos(a)),
               (R + r1 * math.sin(a + da), R - r1 * math.cos(a + da))]
        d.line(pts, fill=(150, 150, 150, 255), width=4, joint='curve')
        x, y = pts[-1]
        d.ellipse([x - 9, y - 9, x + 9, y + 9], outline=(200, 200, 200, 255), width=4)
    s = 0.13 * R
    d.rectangle([R - s, R - s, R + s, R + s], fill=(30, 30, 30, 255), outline=(230, 230, 230, 255), width=6)
    for k in range(-3, 4):
        o = k * s / 3.5
        for p in [((R - s - 22, R + o), (R - s, R + o)), ((R + s, R + o), (R + s + 22, R + o)),
                  ((R + o, R - s - 22), (R + o, R - s)), ((R + o, R + s), (R + o, R + s + 22))]:
            d.line(p, fill=(200, 200, 200, 255), width=5)
    chip = text_tile('AI', BEBAS, int(s * 1.3))
    im.alpha_composite(chip, (int(R - chip.width / 2), int(R - chip.height / 2)))
    return im


def make_iris(S=1400):
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    x, y = (xx - S / 2) / (S * 0.36), (yy - S / 2) / (S * 0.36)
    r, th = np.hypot(x, y), np.arctan2(y, x)
    fib = np.zeros_like(r)
    for _ in range(60):
        k = rng.integers(20, 260)
        fib += np.sin(k * th + rng.uniform(0, 6.3) + r * rng.uniform(-6, 6)) / 60 * rng.uniform(0.5, 1.5)
    fib = (fib - fib.min()) / (fib.max() - fib.min())
    iris = (0.25 + 0.6 * fib) * (0.55 + 0.45 * np.exp(-((r - 0.55) / 0.3) ** 2))
    iris *= np.clip((1.0 - r) / 0.12, 0, 1) * 0.85 + 0.15  # dark limbal ring
    g = np.where(r < 1, iris, 0.78 - 0.25 * np.clip(r - 1, 0, 1))
    g = np.where(r < 0.3, 0.02, g)
    img = from_gray(g)
    ai = text_tile('AI', BEBAS, int(S * 0.22))
    glow = Image.new('RGBA', img.size, (0, 0, 0, 0))
    glow.alpha_composite(ai, (int(S / 2 - ai.width / 2), int(S / 2 - ai.height / 2)))
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(18)))
    img.alpha_composite(glow)
    spec = Image.new('RGBA', img.size, (0, 0, 0, 0))
    ImageDraw.Draw(spec).ellipse([S * 0.37, S * 0.34, S * 0.42, S * 0.39], fill=(255, 255, 255, 200))
    img.alpha_composite(spec.filter(ImageFilter.GaussianBlur(10)))
    return img


def make_stars():
    im = Image.new('RGBA', (W, H), (0, 0, 0, 255))
    d = ImageDraw.Draw(im)
    for _ in range(420):
        x, y, s = rng.uniform(0, W), rng.uniform(0, H), rng.choice([1, 1, 1, 2, 3])
        v = int(rng.uniform(90, 255))
        d.ellipse([x - s / 2, y - s / 2, x + s / 2, y + s / 2], fill=(v, v, v, 255))
    for _ in range(10):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        d.line([(x - 9, y), (x + 9, y)], fill='white', width=2)
        d.line([(x, y - 9), (x, y + 9)], fill='white', width=2)
    return im


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.cos(phi), np.sin(th) * np.sin(phi)], 1)


NODES = fib_sphere(240)
EDGES = [(i, j) for i in range(len(NODES)) for j in range(i + 1, len(NODES))
         if NODES[i] @ NODES[j] > math.cos(0.29)]


def globe(t, R):
    """Rotating neural-network sphere, the AI stand-in for the Earth."""
    ry, rx = t * 0.9, 0.4
    m = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    m = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]]) @ m
    p = NODES @ m.T
    S = int(R * 2.8)
    c = S / 2
    im = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for k in range(12, 0, -1):
        r = R * k / 12
        d.ellipse([c - r, c - r, c + r, c + r], fill=(10, 30 + 4 * (12 - k), 70 + 8 * (12 - k), 255))
    xy = np.stack([c + p[:, 0] * R, c + p[:, 1] * R], 1)
    for i, j in sorted(EDGES, key=lambda e: p[e[0], 2] + p[e[1], 2]):
        z = (p[i, 2] + p[j, 2]) / 4 + 0.5
        d.line([tuple(xy[i]), tuple(xy[j])], fill=(70, 160, 255, int(60 + 195 * z)), width=2)
    for k in np.argsort(p[:, 2]):
        z = p[k, 2] / 2 + 0.5
        s = 1.5 + 3.5 * z
        v = int(120 + 135 * z)
        d.ellipse([xy[k, 0] - s, xy[k, 1] - s, xy[k, 0] + s, xy[k, 1] + s], fill=(v, min(255, v + 40), 255, 255))
    glow = im.filter(ImageFilter.GaussianBlur(R * 0.08))
    out = Image.new('RGBA', im.size, (0, 0, 0, 0))
    out.alpha_composite(glow)
    out.alpha_composite(glow)
    out.alpha_composite(im)
    return out


def make_columns(word='CHATGPT'):
    f = font(MONO, 74)
    im = Image.new('RGBA', (360, 74 * 40), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i in range(40):
        d.text((0, i * 74), word, font=f, fill=(255, 255, 255, 60))
    return im


def make_collage(photo):
    """Collage background; returns (rgb float array, panel-index map)."""
    panels = [(0, 0, 420, 520), (430, 0, 690, 300), (700, 0, 1080, 620),
              (0, 530, 330, 1080), (340, 620, 740, 1080), (750, 630, 1080, 1080), (430, 310, 690, 610)]
    bg = Image.new('RGBA', (W, H), (8, 8, 8, 255))
    d = ImageDraw.Draw(bg)
    idx = np.full((H, W), len(panels), np.int32)
    for k, (x0, y0, x1, y1) in enumerate(panels):
        idx[y0:y1, x0:x1] = k
    # 0: dark face
    face = view(photo, 360, 520, 1.3).crop((300, 0, 720, 520))
    bg.paste(ImageEnhance.Contrast(face).enhance(1.6).point(lambda v: v * 0.7), (0, 0))
    # 1: neural-net diagram
    layers = [4, 6, 6, 3]
    pts = [[(450 + 220 * i / 3, 30 + 240 * (j + 0.5) / n) for j in range(n)] for i, n in enumerate(layers)]
    for a, b in zip(pts, pts[1:]):
        for p in a:
            for q in b:
                d.line([p, q], fill=(110, 110, 110, 255), width=1)
    for layer in pts:
        for x, y in layer:
            d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(230, 230, 230, 255))
    # 2: quote block
    lines = ['PEOPLE', 'THINK THE', 'MACHINE IS', 'THINKING.', "IT'S ONLY", 'PREDICTING', 'THE NEXT', 'TOKEN.']
    y = 14
    for ln in lines:
        tile = text_tile(ln, BEBAS, 72, (235, 235, 235, 255))
        bg.alpha_composite(tile, (1070 - tile.width, y))
        y += 74
    # 3: code
    code = ['import torch', '', 'q, k, v = x @ Wq, x @ Wk, x @ Wv', 'a = softmax(q @ k.T / d**.5)',
            'y = a @ v', '', 'for step in range(10**9):', '    loss = model(batch)', '    loss.backward()',
            '    opt.step()', '', '>>> model.generate(', '...   "hello, world")', '', '# scale is all you need']
    fm = font(MONO, 22)
    for i, ln in enumerate(code):
        d.text((14, 550 + i * 34), ln, font=fm, fill=(190, 190, 190, 255))
    # 4: binary
    fb = font(MONO, 26)
    for i in range(16):
        d.text((350, 628 + i * 28), ''.join(rng.choice(['0', '1'], 24)), font=fb, fill=(140, 140, 140, 255))
    # 5: spaced letters
    tile = text_tile('A   I', SERIF, 120, (235, 235, 235, 255))
    bg.alpha_composite(tile, (915 - tile.width // 2, 680))
    for i, ln in enumerate(['ATTENTION', 'IS ALL', 'YOU NEED']):
        tile = text_tile(ln, BEBAS, 64, (200, 200, 200, 255))
        bg.alpha_composite(tile, (915 - tile.width // 2, 860 + i * 66))
    # 6: GPU chip
    d.rectangle([480, 360, 640, 560], outline=(220, 220, 220, 255), width=5)
    for k in range(8):
        y = 375 + k * 23
        d.line([(455, y), (480, y)], fill=(200, 200, 200, 255), width=4)
        d.line([(640, y), (665, y)], fill=(200, 200, 200, 255), width=4)
    tile = text_tile('GPU', BEBAS, 80)
    bg.alpha_composite(tile, (560 - tile.width // 2, 460 - tile.height // 2))
    return np.asarray(bg.convert('RGB'), np.float32), idx, len(panels)


def gold_frame(photo, w):
    h = int(w * 1.15)
    inner = view(photo, 470, 470, 1.5).crop((540 - 360, 540 - 414, 540 + 360, 540 + 414))
    inner = ImageEnhance.Brightness(inner).enhance(0.85).resize((w, h), Image.LANCZOS)
    pad = max(6, w // 18)
    out = Image.new('RGBA', (w + 2 * pad, h + 2 * pad), (0, 0, 0, 255))
    out.paste(inner, (pad, pad))
    ImageDraw.Draw(out).rectangle([1, 1, out.width - 2, out.height - 2], outline=GOLD + (255,),
                                  width=max(3, w // 90))
    return out


# -------------------------------------------------------------------- scenes

class Edit:
    def __init__(self, photo_path):
        from rembg import new_session, remove

        src = Image.open(photo_path).convert('RGB')
        cut = remove(src, session=new_session('isnet-general-use'))
        a = np.asarray(cut.getchannel('A')).copy()
        a[: int(a.shape[0] * 0.025)] = 0  # rembg leaves specks above the hair
        cut.putalpha(Image.fromarray(a))
        up = lambda im: im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
        bw = ImageEnhance.Contrast(ImageOps.autocontrast(ImageOps.grayscale(src), cutoff=1)).enhance(1.25)
        self.photo = up(bw.convert('RGBA'))
        cut_bw = bw.convert('RGBA')
        cut_bw.putalpha(cut.getchannel('A'))
        self.cut = up(cut_bw)
        self.stick = sticker(self.cut)
        self.stick_fade = sticker(self.cut, fade=True)
        self.clock = make_clock()
        self.iris = make_iris()
        self.stars = make_stars()
        self.columns = make_columns()
        self.collage, self.panel_idx, self.n_panels = make_collage(self.photo)
        self.bin_atlas = {b: glyph_atlas('01', b) for b in (72, 54, 36, 27, 18, 12)}
        self.ramp_atlas = glyph_atlas(' .:-=+*#%@', 12)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.hz = 600
        dy = np.maximum(yy - self.hz, 1)
        self.floor_z = 260 / dy
        self.floor_u = np.floor((xx - W / 2) * self.floor_z / 80)
        self.floor_fade = np.clip((yy - self.hz) / 480, 0, 1) ** 1.2 * (yy > self.hz)
        r = np.hypot(xx - W / 2, yy - H / 2) / (W * 0.72)
        self.vignette = (1 - 0.6 * r ** 2.2)[..., None]
        self.grain = [rng.normal(0, 10, (H, W, 1)).astype(np.float32) for _ in range(6)]

    # helpers
    def clock_bg(self, t, tilt=0.0, scale=1.0, center=(W / 2, H / 2)):
        c = black()
        for sc, spin in [(1.0, 14), (0.5, -30), (0.24, 55)]:
            put(c, self.clock, center[0], center[1], 0.8 * scale * sc, tilt + spin * t)
        d = ImageDraw.Draw(c)
        for length, speed, width in [(0.5, 160, 14), (0.7, 900, 8)]:
            a = math.radians(tilt + speed * t)
            r = 640 * scale * length
            d.line([center, (center[0] + r * math.sin(a), center[1] - r * math.cos(a))],
                   fill=(240, 240, 240, 255), width=width)
        return ImageEnhance.Brightness(c).enhance(0.8)

    def floor(self, t):
        chk = (self.floor_u + np.floor(self.floor_z * 3 + t * 0.8)) % 2
        g = (0.1 + 0.8 * chk) * self.floor_fade
        return from_gray(g)

    def framed(self, c, w, x, y):
        f = gold_frame(self.photo, int(w))
        c.alpha_composite(f, (int(x - f.width / 2), int(y - f.height / 2)))

    # scenes: (canvas) = scene(t_local, duration, t_global)
    def intro(self, t, d, T):
        c = view(self.photo, 500, 600, zoom(1.12, 1.25, t / d))
        return ImageEnhance.Brightness(c).enhance(0.25 + 0.4 * ease(t / 0.4))

    def face(self, t, d, T):
        c = view(self.photo, FACE[0] - 40, FACE[1] - 30, zoom(1.9, 2.15, t / d))
        tile = text_tile('MADE BY AI', BEBAS, 110, (255, 255, 255, 120))
        c.alpha_composite(tile, (int(lerp(620, 700, t / d)), 420))
        return c

    def eye(self, t, d, T):
        c = view(self.photo, *EYE, zoom(3.2, 6.0, ease(t / d)))
        return c.filter(ImageFilter.UnsharpMask(4, 120))

    def iris_scene(self, t, d, T):
        return view(self.iris, 700, 700, zoom(0.8, 1.3, t / d), 8 * t)

    def globe_scene(self, t, d, T):
        c = put(self.stars.copy(), self.stars, W / 2, H / 2, 1 + 0.05 * t / d)
        g = globe(T, 220)
        return put(c, g, W / 2, 520, lerp(0.55, 1.0, ease(t / d)))

    def hold(self, t, d, T):
        c = self.stars.copy()
        for k, x in enumerate((60, 450, 860)):
            off = (T * 90 * (1 if k % 2 else -1)) % 74
            c.alpha_composite(self.columns, (x, int(-300 + off)))
        put(c, self.cut, W / 2, 470, zoom(1.0, 1.08, t / d), 0, 500, 560)
        c = ImageEnhance.Brightness(c).enhance(0.75)
        return put(c, globe(T, 210), W / 2, 790, 1.0)

    def mosaic(self, t, d, T):
        g = gray(view(self.photo, *FACE, 2.0))
        sizes = [72, 54, 36, 27, 18, 12]
        step = min(int(t / d * 7), 6)
        if step < 6:
            g = glyph_mosaic(g, sizes[step], self.bin_atlas[sizes[step]], seed=int(T * 30))
        c = from_gray(g)
        r = np.random.default_rng(int(T * 15))
        arr = np.asarray(c).copy()
        for _ in range(5):
            y0 = r.integers(0, H - 80)
            arr[y0:y0 + r.integers(10, 80)] = np.roll(arr[y0:y0 + 1], r.integers(-90, 90), 1)
        return Image.fromarray(arr)

    def clock_cut(self, T, scale=1.0):
        c = self.clock_bg(T, scale=scale)
        return put(c, self.stick, W / 2, H - 40, 0.6, 0, self.stick.width / 2, self.stick.height)

    def whoosh(self, t, d, T):
        return zoom_blur(self.clock_cut(T), 0.5 * (1 - ease(t / d)))

    def nice(self, t, d, T):
        return self.clock_cut(T, 1 + 0.15 * t / d)

    def thresh(self, t, d, T):
        g = gray(view(self.photo, *FACE, 2.6, 12 * math.sin(T * 40)))
        g = (g > 0.42).astype(np.float32)
        if int(t * FPS) // 2 % 2:
            g = 1 - g
        return from_gray(g)

    def fly(self, t, d, T):
        c = self.clock_bg(T, tilt=25, scale=1.25, center=(560, 560))
        x = lerp(300, 820, ease(t / d))
        y = 540 + 30 * math.sin(T * 5)
        return put(c, self.stick_fade, x, y, 0.62, lerp(-70, -35, t / d))

    def touch(self, t, d, T):
        yy, xx = np.mgrid[0:H, 0:W]
        spot = np.clip(1 - np.hypot(xx - 540, (yy - 420) * 0.8) / 620, 0, 1) ** 1.6 * 0.32
        c = from_gray(spot.astype(np.float32))
        s = zoom(0.66, 0.74, t / d)
        return put(c, self.stick, W / 2, H, s, 0, self.stick.width / 2, self.stick.height)

    def twin(self, t, d, T):
        g = gray(view(self.photo, FACE[0] - 140, FACE[1], zoom(1.85, 1.95, t / d)))
        a = glyph_mosaic(g ** 0.7, 12, self.ramp_atlas) * 1.4
        ramp = np.clip((np.arange(W) - 200) / 360, 0, 1)[None, :]
        c = from_gray(a * ramp, (205, 235, 255))
        return put(c, self.stick, 210, 960, 0.36, 0, self.stick.width / 2, self.stick.height)

    def part(self, t, d, T):
        return put(black(), self.stick, W / 2, H - 30, 0.64, lerp(0, 9, ease(t / d)),
                   self.stick.width / 2, self.stick.height)

    def collage_scene(self, t, d, T):
        r = np.random.default_rng(int(T * 7))
        gain = np.full(self.n_panels + 1, 0.4, np.float32)
        gain[r.integers(0, self.n_panels, 2)] = 1.0
        bg = self.collage * gain[self.panel_idx][..., None]
        c = Image.fromarray(bg.astype(np.uint8)).convert('RGBA')
        c = put(black(), c, W / 2, H / 2, 1 + 0.06 * t / d)
        return put(c, self.stick, W / 2, H - 30, 0.64, 9, self.stick.width / 2, self.stick.height)

    def frame_scene(self, t, d, T):
        c = black()
        e = 3 * (t / d) ** 2 - 2 * (t / d) ** 3
        self.framed(c, lerp(560, 230, e), lerp(540, 290, e), lerp(520, 250, e))
        return c

    def guide(self, t, d, T):
        c = self.floor(T) if t > d * 0.5 else black()
        if t > d * 0.5:
            c = ImageEnhance.Brightness(c).enhance(ease((t - d * 0.5) / (d * 0.5)))
        self.framed(c, 230, 290, 250)
        y = lerp(H + 700, H + 40, ease(t / (d * 0.8)))
        return put(c, self.cut, 760, y, 0.82, -6, 500, self.cut.height)

    def floor_scene(self, t, d, T):
        c = self.floor(T)
        self.framed(c, 230, 290, 250)
        s = zoom(0.82, 0.92, t / d)
        return put(c, self.cut, 760, H + 40, s, lerp(-6, -2, t / d), 500, self.cut.height)

    def end(self, t, d, T):
        c = Image.new('RGBA', (W, H), (13, 14, 24, 255))
        logo = text_tile('OpenAI', SANS, 128)
        x, y = W / 2 - logo.width / 2, 380
        for col, (dx, dy) in [(CYAN, (-5, -4)), (PINK, (5, 4))]:
            tint = Image.new('RGBA', logo.size, col + (255,))
            tint.putalpha(logo.getchannel('A'))
            c.alpha_composite(tint, (int(x + dx), int(y + dy)))
        c.alpha_composite(logo, (int(x), int(y)))
        if t > 0.35:
            d_ = ImageDraw.Draw(c)
            bx, by, bw, bh = 250, 640, 580, 78
            for col, o in [(CYAN, -6), (PINK, 6)]:
                d_.rounded_rectangle([bx + o, by, bx + bw + o, by + bh], 14, fill=col)
            d_.rounded_rectangle([bx, by, bx + bw, by + bh], 14, fill=(255, 255, 255))
            d_.rounded_rectangle([bx + 8, by + 8, bx + bw - 8, by + bh - 8], 10, fill=(13, 14, 24))
            d_.ellipse([bx + 30, by + 24, bx + 54, by + 48], outline='white', width=4)
            d_.line([(bx + 51, by + 45), (bx + 62, by + 56)], fill='white', width=5)
            query = 'artificial intelligence'
            typed = query[: int((t - 0.35) * 14)]
            cursor = '|' if int(t * 3) % 2 else ''
            d_.text((bx + 82, by + 20), typed + cursor, font=font(SANS, 30), fill='white')
        if t < 0.45:  # entry glitch
            arr = np.asarray(c).copy()
            r = np.random.default_rng(int(T * 30))
            for _ in range(8):
                y0 = r.integers(0, H - 60)
                arr[y0:y0 + r.integers(8, 60)] = np.roll(arr[y0:y0 + 1], r.integers(-120, 120), 1)
            c = Image.fromarray(arr)
        return c


SCENES = [(0.00, 'intro'), (0.63, 'face'), (1.27, 'eye'), (1.85, 'iris_scene'), (2.50, 'globe_scene'),
          (3.50, 'hold'), (4.90, 'mosaic'), (6.10, 'whoosh'), (6.70, 'nice'), (7.00, 'thresh'),
          (7.30, 'fly'), (9.40, 'touch'), (10.67, 'twin'), (11.90, 'part'), (12.60, 'collage_scene'),
          (14.20, 'frame_scene'), (15.40, 'guide'), (17.00, 'floor_scene'), (18.90, 'end'), (DUR, None)]

SUBS = [(0.55, 1.40, 'STAND STILL'), (1.40, 2.50, 'EYES CLOSED'), (2.60, 3.50, 'LET THE WORLD JUST'),
        (3.55, 4.90, 'PASS ME BY'), (4.95, 6.10, 'PAIN PILLS'), (6.40, 7.00, 'NICE CLOTHES'),
        (7.30, 8.00, 'IF I FALL'), (8.00, 9.35, 'I THINK I FLY'), (9.40, 10.60, 'TOUCH ME...'),
        (10.67, 11.85, 'ALTMAN', 'gold'), (11.90, 12.60, 'MAKE ME PART'), (12.60, 14.20, 'OF YOUR DESIGN'),
        (14.20, 15.40, 'NONE TO'), (15.40, 16.40, 'GUIDE US'),
        (16.40, 18.90, 'I FEEL FEAR FOR THE VERY LAST TIME')]

CUTS = [s for s, _ in SCENES[3:-1]]
BEATS = [1.18, 3.04, 8.50, 9.47, 11.84, 14.23, 15.42, 17.07]
SUB_FONT = font(SUB, 48)


def subtitle(c, text, style=None):
    d = ImageDraw.Draw(c)
    l, t, r, b = d.textbbox((0, 0), text, font=SUB_FONT)
    w, h = r - l, b - t
    x, y = (W - w) / 2, 1010 - h
    box, ink = (((245, 200, 40, 255), (0, 0, 0)) if style == 'gold' else ((0, 0, 0, 175), (255, 255, 255)))
    overlay = Image.new('RGBA', c.size, (0, 0, 0, 0))
    ImageDraw.Draw(overlay).rectangle([x - 14, y - 10, x + w + 14, y + h + 12], fill=box)
    c.alpha_composite(overlay)
    ImageDraw.Draw(c).text((x - l, y - t), text, font=SUB_FONT, fill=ink)


def frame(edit, i):
    T = i / FPS
    k = max(j for j, (s, _) in enumerate(SCENES) if s <= T)
    start, name = SCENES[k]
    c = getattr(edit, name)(T - start, SCENES[k + 1][0] - start, T)
    if name != 'end':
        for s0, s1, text, *style in SUBS:
            if s0 <= T < s1:
                subtitle(c, text, *style)
    arr = np.asarray(c.convert('RGB'), np.float32)
    flash = sum(math.exp(-(T - s) / 0.07) for s in CUTS if 0 <= T - s < 0.3)
    shake = sum(math.exp(-(T - s) / 0.12) for s in BEATS if 0 <= T - s < 0.5)
    if shake > 0.05:
        r = np.random.default_rng(i)
        arr = np.roll(arr, (int(r.normal() * 18 * shake), int(r.normal() * 18 * shake)), (0, 1))
    if name != 'end':
        arr = arr * edit.vignette + edit.grain[i % len(edit.grain)]
    arr = arr + 255 * 0.45 * min(flash, 1)
    return np.clip(arr, 0, 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('photo')
    p.add_argument('music')
    p.add_argument('out')
    p.add_argument('--stills', help='comma-separated timestamps; write PNGs to OUT_<t>.png instead')
    a = p.parse_args()
    edit = Edit(a.photo)
    if a.stills:
        for t in map(float, a.stills.split(',')):
            Image.fromarray(frame(edit, round(t * FPS))).save(f'{a.out}_{t:05.2f}.png')
        return
    ff = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-i', a.music, '-map', '0:v',
                           '-map', '1:a', '-c:v', 'libx264', '-preset', 'medium', '-crf', '22', '-maxrate', '6M', '-bufsize', '12M',
                           '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '160k', '-shortest',
                           '-movflags', '+faststart', a.out], stdin=subprocess.PIPE)
    for i in range(int(DUR * FPS)):
        ff.stdin.write(frame(edit, i).tobytes())
    ff.stdin.close()
    ff.wait()


if __name__ == '__main__':
    main()
