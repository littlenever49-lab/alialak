# Lions Grill — «Все твои вкусы»

Offline vertical animation for reviewing a 55-second shawarma concept. `model.mjs` builds indexed Three.js meshes for the wrap, filling, sleeve and orbiting ingredients. `scene.mjs` exports them and the choreography. `ambient.py` bakes shadows from 48 directions. The film and interactive viewer share surface shaders and geometry. No footage, audio, or customer artwork is committed.

Use Linux with Node 18+, Python 3.11, EGL (Mesa software rendering works) and FFmpeg with libx264. From this directory:

```sh
npm ci
python3 -m pip install moderngl==5.13.0 Pillow numpy
mkdir -p assets
cp /path/to/supplied-640px-logo.png assets/logo.png
bash export.sh /path/to/supplied-55s-reference.mp4
python3 viewer.py
```

`prepare.py` caches the Lobster font on first use. `build/proof.jpg` is the contact sheet. `Lions-Grill-3D.mp4` uses the supplied soundtrack without re-encoding. Open `build/Lions-Grill.html` in a WebGL 2 browser to rotate the product. To iterate on poses alone, run `node scene.mjs && python3 render.py` after the first build.

## Demo sources

The food is procedural, with no stock cutouts. Typeface: [Lobster](https://github.com/google/fonts/tree/main/ofl/lobster). The uploaded reference credits KRUSHLUV – SKWLKR. Confirm music and brand permissions before publication.
