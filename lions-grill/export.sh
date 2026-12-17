#!/usr/bin/env bash
set -euo pipefail
audio=${1:?Supply the source MP4 with the 55-second soundtrack}
python3 prepare.py
node scene.mjs
OPENBLAS_NUM_THREADS=1 python3 ambient.py
python3 render.py
python3 render.py 0 3300 | ffmpeg -hide_banner -loglevel error -stats -y \
  -f rawvideo -pixel_format rgb24 -video_size 720x1280 -framerate 60 -i - -i "$audio" \
  -map 0:v -map 1:a:0 -vf 'vflip,scale=out_color_matrix=bt709,format=yuv420p' \
  -colorspace bt709 -color_trc bt709 -color_primaries bt709 -c:v libx264 \
  -preset fast -crf 17 -threads 6 -c:a copy -t 55 -movflags +faststart \
  -metadata title='Lions Grill | Все твои вкусы' \
  -metadata comment='3D concept. Music from the supplied video: KRUSHLUV - SKWLKR.' \
  Lions-Grill-3D.mp4
