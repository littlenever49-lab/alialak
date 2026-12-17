# Run from a work dir: writes poses/skel_<pose>.png.
"""Hand-authored OpenPose skeletons (COCO-18) for each reference shot."""
import math
from PIL import Image, ImageDraw

LIMBS = [(1,2),(1,5),(2,3),(3,4),(5,6),(6,7),(1,8),(8,9),(9,10),(1,11),(11,12),(12,13),(1,0),(0,14),(14,16),(0,15),(15,17)]
COLORS = [(255,0,0),(255,85,0),(255,170,0),(255,255,0),(170,255,0),(85,255,0),(0,255,0),(0,255,85),(0,255,170),
          (0,255,255),(0,170,255),(0,85,255),(0,0,255),(85,0,255),(170,0,255),(255,0,255),(255,0,170),(255,0,85)]
NAMES = 'nose neck rsho relb rwri lsho lelb lwri rhip rkne rank lhip lkne lank reye leye rear lear'.split()

POSES = {
  # name: (size, {kp: (x, y)})
  'point': ((512, 768), dict(nose=(262,118), neck=(240,172), rsho=(196,182), relb=(186,282), rwri=(192,372),
            lsho=(286,178), lelb=(362,196), lwri=(440,186), rhip=(214,380), rkne=(214,530), rank=(214,690),
            lhip=(268,380), lkne=(272,530), lank=(278,690), reye=(250,104), leye=(272,106), rear=(228,112))),
  'bow': ((512, 768), dict(nose=(256,186), neck=(256,214), rsho=(204,226), relb=(196,322), rwri=(276,292),
          lsho=(308,226), lelb=(326,330), lwri=(330,424), rhip=(226,424), rkne=(228,566), rank=(230,712),
          lhip=(286,424), lkne=(284,566), lank=(282,712), reye=(243,170), leye=(269,170), rear=(224,166), lear=(288,166))),
  'fly': ((768, 512), dict(nose=(600,118), neck=(566,160), rsho=(540,134), relb=(560,66), rwri=(610,26),
          lsho=(592,186), lelb=(600,262), lwri=(566,330), rhip=(402,236), rkne=(276,292), rank=(146,340),
          lhip=(424,276), lkne=(298,340), lank=(170,392), reye=(596,100), leye=(618,112), rear=(572,98))),
  'desk': ((768, 512), dict(nose=(384,150), neck=(384,214), rsho=(318,226), relb=(296,330), rwri=(340,404),
           lsho=(450,226), lelb=(472,330), lwri=(428,404), rhip=(346,470), lhip=(422,470),
           reye=(370,134), leye=(398,134), rear=(350,140), lear=(418,140))),
  'globe': ((512, 768), dict(nose=(256,150), neck=(256,232), rsho=(176,250), relb=(150,400), rwri=(206,470),
            lsho=(336,250), lelb=(362,400), lwri=(306,470), rhip=(208,600), lhip=(304,600),
            reye=(238,128), leye=(274,128), rear=(210,136), lear=(302,136))),
  'reach': ((512, 768), dict(nose=(190,250), neck=(214,350), rsho=(130,380), relb=(110,560), rwri=(150,700),
            lsho=(300,370), lelb=(380,330), lwri=(430,260), rhip=(170,760), lhip=(290,760),
            reye=(170,226), leye=(214,224), rear=(142,236), lear=(244,232))),
}

def draw(size, kp, sw=4):
    im = Image.new('RGB', size, 'black')
    over = Image.new('RGB', size, 'black')
    d = ImageDraw.Draw(over)
    for k, (a, b) in enumerate(LIMBS):
        na, nb = NAMES[a], NAMES[b]
        if na in kp and nb in kp:
            (x1, y1), (x2, y2) = kp[na], kp[nb]
            L = math.hypot(x2 - x1, y2 - y1); ang = math.atan2(y2 - y1, x2 - x1)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            pts = [(cx + L / 2 * math.cos(ang) * c - sw * math.sin(ang) * s, cy + L / 2 * math.sin(ang) * c + sw * math.cos(ang) * s)
                   for c, s in [(math.cos(t), math.sin(t)) for t in [i * math.pi / 18 for i in range(36)]]]
            d.polygon(pts, fill=tuple(int(v * 0.6) for v in COLORS[k]))
    im = Image.blend(im, over, 1.0)
    d = ImageDraw.Draw(im)
    for i, n in enumerate(NAMES):
        if n in kp:
            x, y = kp[n]; d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=COLORS[i])
    return im

if __name__ == '__main__':
    for name, (size, kp) in POSES.items():
        draw(size, kp).save(f'poses/skel_{name}.png')
