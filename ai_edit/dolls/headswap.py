# Run from a work dir with assets/altman_x4.png and gen/up/ (see upscale.py): writes gen/doll_<pose>.{png,json}, gen/scene_<pose>.png.
"""Cut out generated bodies and replace their heads with the real one from the photo."""
import json, sys, math, cv2, numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from controlnet_aux import OpenposeDetector
from rembg import remove, new_session
from skimage.measure import label

det = OpenposeDetector.from_pretrained('lllyasviel/Annotators')
sess = new_session('isnet-general-use')
UP = 4                                              # gen/up and the photo are 4x upscaled
PH_EYES = np.array([(195., 218.), (285., 218.)]) * UP   # right, left eye in the photo
NECK_CUT = 400 * UP                                     # photo row where the head layer ends
NAMES = 'nose neck rsho relb rwri lsho lelb lwri rhip rkne rank lhip lkne lank reye leye rear lear'.split()

photo = Image.open('assets/altman_x4.png').convert('RGB')
pc = remove(photo, session=sess)
a = np.asarray(pc.getchannel('A'), np.float32)
yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
a *= np.clip((NECK_CUT - yy) / (18 * UP), 0, 1)                # soft cut under the chin
a *= np.clip(1 - (np.abs(xx - 240 * UP) - 115 * UP) / (12 * UP), 0, 1)  # drop the shoulders
a[:15 * UP] = 0
pc.putalpha(Image.fromarray(a.astype(np.uint8)))
head = pc

def keypoints(img):
    """Body keypoints of the generated figure, in UP-scaled pixels."""
    p = det.detect_poses(np.asarray(img))
    b = max(p, key=lambda r: sum(k is not None for k in r.body.keypoints)).body.keypoints
    W, H = img.size
    return [None if k is None else np.array([k.x * W, k.y * H]) * UP for k in b]

def swap(name, rot_extra=0.0, scale_extra=0.93):
    kp = keypoints(Image.open(f'gen/{name}.png').convert('RGB'))
    img = Image.open(f'gen/up/{name}.png').convert('RGB')
    re, le, nose = kp[14], kp[15], kp[0]
    if re is None or le is None:  # profile: estimate the missing eye from the nose
        known = re if re is not None else le
        re, le = (known, known + (nose - known) * 2) if re is not None else (nose * 2 - known, known)
    d = np.linalg.norm(le - re)
    ang = math.degrees(math.atan2(le[1] - re[1], le[0] - re[0])) + rot_extra
    s = d / (90 * UP) * scale_extra
    mid = (re + le) / 2
    body = remove(img, session=sess)
    # erase generated head: ellipse around it, above its chin
    m = Image.new('L', img.size, 0)
    cx, cy = mid[0], mid[1] - 0.2 * d
    ImageDraw.Draw(m).ellipse([cx - 1.6 * d, cy - 2.6 * d, cx + 1.6 * d, cy + 1.65 * d], fill=255)
    m = m.rotate(-ang, center=tuple(mid))
    ba = np.asarray(body.getchannel('A'), np.float32) * (1 - np.asarray(m, np.float32) / 255)
    body.putalpha(Image.fromarray(ba.astype(np.uint8)))
    # paste real head
    th = math.radians(ang)
    co, si = math.cos(th) / s, math.sin(th) / s
    src_mid = PH_EYES.mean(0)
    mtx = (co, si, src_mid[0] - co * mid[0] - si * mid[1], -si, co, src_mid[1] + si * mid[0] - co * mid[1])
    layer = head.transform(img.size, Image.AFFINE, mtx, Image.BICUBIC)
    hole = (np.asarray(m) > 0).astype(np.uint8) * 255
    full = Image.fromarray(cv2.inpaint(np.asarray(img), cv2.dilate(hole, np.ones((25, 25), np.uint8)), 25, cv2.INPAINT_TELEA)).convert('RGBA')
    full.alpha_composite(layer)
    full.convert('RGB').save(f'gen/scene_{name.split("_")[0]}.png')
    body.alpha_composite(layer)
    lab = label(np.asarray(body.getchannel('A')) > 40)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    keep = sizes >= sizes.max() * 0.02
    ba = np.asarray(body.getchannel('A')) * keep[lab]
    body.putalpha(Image.fromarray(ba.astype(np.uint8)))

    pose = name.split('_')[0]
    body.save(f'gen/doll_{pose}.png')
    rig = {n: None if k is None else [round(float(v), 1) for v in k] for n, k in zip(NAMES, kp)}
    rig['eyes'] = [round(float(v), 1) for v in mid]
    json.dump(rig, open(f'gen/doll_{pose}.json', 'w'))
    print(name, 'eye-dist', round(d, 1), 'angle', round(ang, 1))

if __name__ == '__main__':
    for arg in sys.argv[1:]:
        n, *opt = arg.split(':')
        swap(n, *(float(o) for o in opt))
