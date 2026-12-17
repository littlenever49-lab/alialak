# Lions Grill — «Все твои вкусы»

Offline vertical animation for reviewing a 55-second shawarma concept. `scene.mjs` uses Three.js to bake the curved food planes, tapered sleeves, camera projections and choreography. `render.py` draws them via ModernGL/EGL with `studio.frag`. This is a new composition, not a frame-for-frame replacement. No footage, audio, or customer artwork is committed.

Use Linux with Node 18+, Python 3.11, EGL (Mesa software rendering works) and FFmpeg with libx264. From this directory:

```sh
npm ci
python3 -m pip install moderngl==5.13.0 Pillow numpy
mkdir -p assets
cp /path/to/supplied-640px-logo.png assets/logo.png
bash export.sh /path/to/supplied-55s-reference.mp4
```

`prepare.py` caches food cutouts and the Lobster font on first use. `build/proof.jpg` is the contact sheet. `Lions-Grill.mp4` uses the supplied soundtrack without re-encoding. To iterate on poses alone, run `node scene.mjs && python3 render.py` after the first build.

## Demo sources

Food artwork by [Pngimg.com](https://pngimg.com/license), CC BY-NC 4.0: shawarma 2/35/27/37/44, basil 117950/23, chili pepper 42, tomatoes 117876/117863. Cutouts are cropped, rotated, graded and composited. Typeface: [Lobster](https://github.com/google/fonts/tree/main/ofl/lobster). The uploaded reference credits KRUSHLUV – SKWLKR. For advertising, replace the demo food assets with cleared photography, use licensed music and confirm brand permissions.
