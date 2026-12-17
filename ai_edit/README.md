# AI edit

`render.py` renders a 22.9 s, 1080×1080 monochrome fan edit about AI from one
portrait photo and a music track. It follows the cut list of a TikTok chess edit
and gives each shot an AI theme:

| Time | Original | AI version |
|---|---|---|
| 0–1.3 s | face, "MADE BY ICON" | face, "MADE BY AI" |
| 1.3–2.5 s | eye zoom, `!!` in the pupil | eye zoom, `AI` in the pupil |
| 2.5–4.9 s | Earth, "CHECKMATE" columns | neural-network globe, "CHATGPT" columns |
| 4.9–6.1 s | photomosaic glitch | 0/1 glyph mosaic with slice glitch |
| 6.1–9.4 s | zoom blur, spinning clocks, threshold strobe | same; clocks carry a GPT-1…AGI ring and a circuit core |
| 9.4–12.6 s | sticker cutout, small figure next to Magnus | sticker cutout, small figure next to an ASCII "digital twin" |
| 12.6–14.2 s | chess collage | code, attention formula, neural net and GPU collage |
| 14.2–18.9 s | gold frame, checker floor | same |
| 18.9–22.9 s | TikTok end card | OpenAI glitch card with a typed search |

Each shot is drawn in code with Pillow and numpy. There is no stock footage.

## Run

```sh
pip install pillow numpy "rembg[cpu]"   # also needs ffmpeg and the fonts below
sudo apt-get install ffmpeg fonts-tomsontalks fonts-bebas-neue fonts-league-mono fonts-dejavu
python render.py photo.jpg music.mp4 out.mp4
python render.py photo.jpg music.mp4 still --stills 2.2,8.3   # writes still_02.20.png …
```

`photo.jpg` should be a head-and-shoulders portrait. The renderer cuts it out
with rembg, and the face and eye landmarks (`FACE`, `EYE`) are tuned for the
photo it was made with. `music.mp4` can be any file that has an audio stream.
