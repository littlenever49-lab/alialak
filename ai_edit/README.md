# AI edit

`render.py` renders a 22.9 s, 1080×1080 monochrome fan edit about AI from one
portrait photo and a music track. It follows the cut list of a TikTok chess edit
and gives each shot an AI theme:

| Time | Original | AI version |
|---|---|---|
| 0–0.6 s | man at a desk | doll at a desk with a laptop |
| 0.6–1.3 s | face, "MADE BY ICON" | face, "MADE BY AI" |
| 1.3–2.5 s | eye zoom, `!!` in the pupil | eye zoom, `AI` in the pupil |
| 2.5–4.9 s | Earth held in hands, "CHECKMATE" columns | Earth in a neural-net shell held by the doll, "CHATGPT" columns |
| 4.9–6.1 s | photomosaic glitch | 0/1 glyph mosaic with slice glitch |
| 6.1–9.4 s | zoom blur, spiral clock tunnel, threshold strobe, figure falling | same; clocks carry a GPT-1…AGI ring and a circuit core, flying doll |
| 9.4–12.6 s | full-body sticker pointing, then bowing; small figure next to Magnus | same poses as dolls; small figure next to an ASCII "digital twin" |
| 12.6–14.2 s | chess collage | code, attention formula, neural net and GPU collage |
| 14.2–18.9 s | gold-framed portrait, checker floor, hand reaching at the camera | same, with the desk doll in the frame |
| 18.9–22.9 s | TikTok end card | OpenAI glitch card with a typed search |

Full-body shots use "dolls": the photo's real head on bodies generated in the
reference poses. `dolls/` holds that pipeline:

1. `skel.py`: hand-authored OpenPose skeletons copied from the reference shots
   (point, bow, fly, desk, globe, reach).
2. `gen.py POSE SEEDS`: Realistic Vision 5.1 with the OpenPose ControlNet
   (diffusers, bf16) on CPU, about 55 s per image.
3. `upscale.py SRC DST…`: Real-ESRGAN 4× for the photo and the chosen bodies.
4. `headswap.py POSE_SEED…`: cuts out each body, erases its generated head and
   pastes the real one, aligned on OpenPose eye keypoints. Writes
   `doll_<pose>.png`, the skeleton `doll_<pose>.json`, and `scene_<pose>.png`,
   a full frame with the background inpainted.

`render.py` rigs every doll as a paper puppet (`Doll`): it splits the doll into
parts along the skeleton (head, arm, forearm, legs, upper body) and turns them
about their joints each frame. That drives the arm rising into the point, the
hand pushing at the camera, the bow, legs kicking in flight, and the hands
bobbing with the Earth. Audio onsets drive zoom punches, and cuts use ink-splash,
whip-spin, zoom and flash transitions.

Everything else is drawn in code with Pillow and numpy. The Earth texture is
NASA's public-domain Blue Marble.

## Run

```sh
pip install pillow numpy "rembg[cpu]"   # dolls/ also needs torch diffusers controlnet_aux opencv-python-headless scikit-image
sudo apt-get install ffmpeg fonts-tomsontalks fonts-bebas-neue fonts-league-mono fonts-dejavu
python render.py photo_x4.png music.mp4 out.mp4 --dolls gen --earth earth.jpg
python render.py photo_x4.png music.mp4 still --dolls gen --earth earth.jpg --stills 2.2,8.3
```

`photo.jpg` should be a head-and-shoulders portrait. The renderer cuts it out
with rembg, and the face and eye landmarks (`FACE`, `EYE`) are tuned for the
photo it was made with. `music.mp4` can be any file that has an audio stream.
