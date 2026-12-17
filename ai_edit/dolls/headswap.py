# Run from a work dir with assets/altman.jpg: writes gen/doll_<pose>.png and gen/scene_<pose>.png.
"""Cut out generated bodies and replace their heads with the real one from the photo."""
import sys, math, cv2, numpy as np
from PIL import Image, ImageDraw
from controlnet_aux import OpenposeDetector
from rembg import remove, new_session
from skimage.measure import label

det = OpenposeDetector.from_pretrained('lllyasviel/Annotators')
sess = new_session('isnet-general-use')
PH_EYES = np.array([(195., 218.), (285., 218.)])   # right, left eye in the 500x599 photo
NECK_CUT = 400                                      # photo row where the head layer ends

photo = Image.open('assets/altman.jpg').convert('RGB')
pc = remove(photo, session=sess)
a = np.asarray(pc.getchannel('A'), np.float32)
yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
a *= np.clip((NECK_CUT - yy) / 18, 0, 1)                       # soft cut under the chin
a *= np.clip(1 - (np.abs(xx - 240) - 115) / 12, 0, 1)          # drop the shoulders
a[:15] = 0
pc.putalpha(Image.fromarray(a.astype(np.uint8)))
head = pc

def eyes(img):
    p = det.detect_poses(np.asarray(img))
    b = max(p, key=lambda r: sum(k is not None for k in r.body.keypoints)).body.keypoints
    W, H = img.size
    pt = lambda i: None if b[i] is None else np.array([b[i].x * W, b[i].y * H])
    return pt(14), pt(15), pt(0)

def swap(name, rot_extra=0.0, scale_extra=0.93):
    img = Image.open(f'gen/{name}.png').convert('RGB')
    re, le, nose = eyes(img)
    if re is None or le is None:  # profile: estimate the missing eye from the nose
        known = re if re is not None else le
        re, le = (known, known + (nose - known) * 2) if re is not None else (nose * 2 - known, known)
    d = np.linalg.norm(le - re)
    ang = math.degrees(math.atan2(le[1] - re[1], le[0] - re[0])) + rot_extra
    s = d / 90 * scale_extra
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
    full = Image.fromarray(cv2.inpaint(np.asarray(img), cv2.dilate(hole, np.ones((9, 9), np.uint8)), 9, cv2.INPAINT_TELEA)).convert('RGBA')
    full.alpha_composite(layer)
    full.convert('RGB').save(f'gen/scene_{name.split("_")[0]}.png')
    body.alpha_composite(layer)
    lab = label(np.asarray(body.getchannel('A')) > 40)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    keep = sizes >= sizes.max() * 0.02
    ba = np.asarray(body.getchannel('A')) * keep[lab]
    body.putalpha(Image.fromarray(ba.astype(np.uint8)))

    body.save(f'gen/doll_{name.split("_")[0]}.png')
    print(name, 'eye-dist', round(d, 1), 'angle', round(ang, 1))

if __name__ == '__main__':
    for arg in sys.argv[1:]:
        n, *opt = arg.split(':')
        swap(n, *(float(o) for o in opt))
