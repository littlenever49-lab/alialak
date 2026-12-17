# Run from a work dir with models/RealESRGAN_x4plus.pth.
"""4x Real-ESRGAN upscale (tiled, CPU): upscale.py SRC DST [SRC DST ...]"""
import sys, time, numpy as np, torch, spandrel
from PIL import Image
torch.set_num_threads(18)
m = spandrel.ModelLoader().load_from_file('models/RealESRGAN_x4plus.pth').eval()

def up(img, tile=192, pad=16):
    x = torch.from_numpy(np.asarray(img, np.float32) / 255).permute(2, 0, 1)[None]
    _, _, h, w = x.shape
    out = torch.zeros(1, 3, h * 4, w * 4)
    with torch.inference_mode():
        for y0 in range(0, h, tile):
            for x0 in range(0, w, tile):
                ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
                yb, xb = min(y0 + tile + pad, h), min(x0 + tile + pad, w)
                r = m(x[:, :, ya:yb, xa:xb])
                oy, ox = (y0 - ya) * 4, (x0 - xa) * 4
                th, tw = min(tile, h - y0) * 4, min(tile, w - x0) * 4
                out[:, :, y0 * 4:y0 * 4 + th, x0 * 4:x0 * 4 + tw] = r[:, :, oy:oy + th, ox:ox + tw]
    return Image.fromarray((out[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype(np.uint8))

for src, dst in zip(sys.argv[1::2], sys.argv[2::2]):
    t = time.time()
    up(Image.open(src).convert('RGB')).save(dst)
    print(dst, f'{time.time() - t:.0f}s', flush=True)
