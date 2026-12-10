#!/usr/bin/env python3
"""Build the Leah Cubism-Web model: atlas.png + model.json + previews.

Follows SPEC.md exactly: model space 1000x1000, figure art (feature-inpainted)
at atlas (0,0), feature sprites in the atlas margin, grid ArtMeshes with
per-vertex keyforms, warp + rotation deformers.
"""
import json, math, os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = '/home/hatch/workspace/imagine_media/media-generation-leah-live2d-bust-source-0-0e27c65b-acd6-4a38-8793-aed584c46259.webp'
PORTRAIT = '/home/hatch/workspace/leah-live2d/corrections/media-generation-leah-turn-correction-right-0-ca6f85e0-adae-4a1a-b8f6-05a95c191409.webp'
S = 1000
ATLAS_W, ATLAS_H = 2048, 1920

orig = Image.open(SRC).convert('RGB').resize((S, S))
arr = np.array(orig)

# ----------------------------------------------------------------------------
# 1. Inpaint the figure: eyes, mouth, forehead under bangs -> skin fill
# ----------------------------------------------------------------------------
def skin_sample(cx, cy=0.345):
    x0, x1 = int((cx - 0.035) * S), int((cx + 0.035) * S)
    y0, y1 = int((cy - 0.015) * S), int((cy + 0.015) * S)
    return np.median(arr[y0:y1, x0:x1].reshape(-1, 3), axis=0)

mask = np.zeros((S, S), np.uint8)
# Eye mask boxes start/end just inside the eye whites: the dark strands that
# overlap the outer eye corners stay original art (the eye sprites tuck under
# them, as in the source) instead of being Telea-smeared into the skin fill.
FEATURE_BOXES = [(0.438, (402, 272, 486, 334), 342),
                 (0.570, (520, 272, 606, 334), 342),
                 (0.500, (458, 350, 544, 396), 404)]
box_masks = []
for cx, box, _sy in FEATURE_BOXES:
    skin = skin_sample(cx)
    x0, y0, x1, y1 = box
    region = arr[y0:y1, x0:x1].astype(int)
    dist = np.abs(region - skin).sum(axis=2)
    m = (dist > 55).astype(np.uint8) * 255
    core = np.zeros_like(m)
    cv2.ellipse(core, ((x1 - x0) // 2, (y1 - y0) // 2),
                (int((x1 - x0) * 0.32), int((y1 - y0) * 0.30)), 0, 0, 360, 255, -1)
    m = np.maximum(m, core)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], m)
    full = np.zeros((S, S), np.uint8)
    full[y0:y1, x0:x1] = m
    box_masks.append(full)

# Forehead under the bangs: only a band inside the fringe outline needs skin
# fill (that is what a ±14px bangs swing can uncover). Inpainting the whole
# fringe would smear the top hair and the strands beside the eyes.
FRINGE_POLY = [(312, 252), (306, 180), (312, 118), (352, 86), (432, 70),
               (568, 70), (648, 86), (690, 118), (694, 180), (692, 255),
               (655, 232), (645, 288), (605, 248), (578, 278), (545, 238),
               (508, 265), (472, 232), (442, 285), (408, 242), (372, 265),
               (342, 228)]
fringe_img = Image.new('L', (S, S), 0)
ImageDraw.Draw(fringe_img).polygon(FRINGE_POLY, fill=255)
fringe_full = np.array(fringe_img)
fringe_inner = cv2.erode(fringe_full, np.ones((53, 53), np.uint8))
band = np.where((fringe_full > 0) & (fringe_inner == 0), 255, 0).astype(np.uint8)
band[:150, :] = 0                       # leave the top hair mass alone
for (bx0, by0, bx1, by1) in [(384, 260, 492, 342), (514, 260, 622, 342),
                             (318, 230, 408, 358), (592, 230, 682, 358)]:
    band[by0:by1, bx0:bx1] = 0          # protect eyes + strands beside the face
mask = np.maximum(mask, band)

# Brows: the thin strokes above each eye are baked into the face texture, so
# they could never move. Locate them here (darkness against a locally blurred
# background, restricted to the stroke rows of each brow box) so they can be
# (a) erased from the figure by the inpaint below -- the mask is the
# thresholded stroke alpha, dilated 2px -- and (b) re-registered in section 2
# as BrowL/BrowR sprite drawables carrying the standard Cubism brow params.
# The strokes sit at y ~260-274 in both boxes (measured from the art); the
# top rows of each box are fringe strand edges, faded out by the row window.
BROW_BOXES = {'browL': (396, 250, 486, 282), 'browR': (512, 250, 602, 282)}
def brow_alpha(box):
    x0, y0, x1, y1 = box
    crop = arr[y0:y1, x0:x1].astype(np.float32)
    bg = cv2.GaussianBlur(crop, (0, 0), 5)
    dark = np.clip((bg - crop).sum(axis=2) / 3.0, 0, None)
    a = np.clip((dark - 20.0) / 65.0, 0, 1)
    h, w = a.shape
    row_w = np.clip((np.arange(h) - 4) / 6.0, 0, 1)
    col_w = np.clip(np.minimum(np.arange(w), w - 1 - np.arange(w)) / 8.0, 0, 1)
    a = a * row_w[:, None] * col_w[None, :]
    return (a * 255).astype(np.uint8)
for _name, _box in BROW_BOXES.items():
    _a = brow_alpha(_box)
    _m = cv2.dilate((_a > 70).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    _full = np.zeros((S, S), np.uint8)
    _full[_box[1]:_box[3], _box[0]:_box[2]] = _m
    mask = np.maximum(mask, _full)

figure_bgr = cv2.inpaint(cv2.cvtColor(np.array(orig), cv2.COLOR_RGB2BGR),
                         mask, 5, cv2.INPAINT_TELEA)
figure = Image.fromarray(cv2.cvtColor(figure_bgr, cv2.COLOR_BGR2RGB))

# ----------------------------------------------------------------------------
# 1b. Collar crop (taken from the PRE-strip figure) + synthesized neck strip
# ----------------------------------------------------------------------------
# The source bust has only ~25px of genuine neck: below the under-jaw shadow
# (y ~462 at centre) the figure is already dress collar. The old Neck mesh
# sampled that collar art, so any head/neck relative motion doubled the trim.
# Fix: crop the collar art into the atlas margin FIRST (the Collar drawable
# renders it from there), then paint a plausible neck strip into the figure
# under the jaw for the rebuilt Neck mesh to sample.
COLLAR_BOX = (410, 385, 590, 560)
collar_crop = figure.crop(COLLAR_BOX)

figa = np.array(figure).astype(np.float32)
arrf = arr.astype(np.float32)
SX0, SX1, SY0, SY1 = 448, 552, 430, 545
# Genuine neck colour per column: median of the under-jaw rows (original art).
base = np.median(arrf[446:465, SX0:SX1], axis=0)          # (w, 3)
skin_light = skin_sample(0.5, cy=0.405) * 1.03            # lighter skin target
# NOTE: keep the per-column median at full strength -- it carries the trim/V
# detail that stays visible through the collar opening. (An earlier 65%-skin
# rebalance smeared that zone into a blur; the pale trim-median core at the
# strip's bottom is fully covered by the Collar drawable, extended to y 552.)
strip = np.zeros((SY1 - SY0, SX1 - SX0, 3), np.float32)
for j, y in enumerate(range(SY0, SY1)):
    t = min(1.0, max(0.0, (y - 462) / (SY1 - 462)))       # 0 at 462 -> 1 at 545
    col = base * (1 - 0.55 * t) + skin_light * (0.55 * t)
    shadow = 1.0 - 0.16 * np.exp(-(y - 462) / 20.0) if y >= 462 else 1.0
    strip[j] = col * shadow
xs = np.linspace(-1, 1, SX1 - SX0)
strip *= (1.0 - 0.10 * (xs ** 2))[None, :, None]          # cylindrical shading
alpha = np.zeros((SY1 - SY0, SX1 - SX0), np.float32)
for j, y in enumerate(range(SY0, SY1)):
    alpha[j] = min(1.0, max(0.0, (y - 450) / 22.0))       # ramp in under jaw
side = np.clip(np.minimum(np.arange(SX1 - SX0) / 10.0,
                          (SX1 - SX0 - 1 - np.arange(SX1 - SX0)) / 10.0), 0, 1)
alpha *= side[None, :]
region = figa[SY0:SY1, SX0:SX1]
figa[SY0:SY1, SX0:SX1] = region * (1 - alpha[:, :, None]) + strip * alpha[:, :, None]
figure = Image.fromarray(np.clip(figa, 0, 255).astype(np.uint8))

# ----------------------------------------------------------------------------
# 2. Atlas + feature sprites (cut from ORIGINAL art)
# ----------------------------------------------------------------------------
atlas = Image.new('RGBA', (ATLAS_W, ATLAS_H), (0, 0, 0, 0))
atlas.paste(figure.convert('RGBA'), (0, 0))

def ellipse_masked_crop(box, feather=2):
    crop = orig.crop(box).convert('RGBA')
    m = Image.new('L', crop.size, 0)
    ImageDraw.Draw(m).ellipse([0, 0, crop.size[0], crop.size[1]], fill=255)
    crop.putalpha(m.filter(ImageFilter.GaussianBlur(feather)))
    return crop

def place(sprite, atlas_xy):
    atlas.alpha_composite(sprite, atlas_xy)
    return atlas_xy

# sprite registry: name -> (atlas_xy, on_face_box)
SPRITES = {}
def feather_alpha(sprite, erode_px=2, blur=2.5):
    """Soften a margin sprite's alpha so its patch edge blends into the art
    beneath instead of showing a hard rectangle: erode the mask a couple of
    px, then Gaussian-blur the alpha. RGB, size and placement are untouched,
    so sprite boxes/UVs stay identical."""
    a = np.array(sprite)
    alpha = a[:, :, 3]
    if erode_px > 0:
        kern = np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)
        alpha = cv2.erode(alpha, kern)
    a[:, :, 3] = cv2.GaussianBlur(alpha, (0, 0), blur)
    return Image.fromarray(a)

def register(name, sprite, atlas_xy, on_face_box, feather=(2, 2.5)):
    if feather:
        sprite = feather_alpha(sprite, *feather)
    place(sprite, atlas_xy)
    SPRITES[name] = (atlas_xy, sprite.size, on_face_box)

# Eyes (white + lash base)
register('eyeL', ellipse_masked_crop((394, 276, 482, 332)), (1020, 16),  (394, 276, 482, 332))
register('eyeR', ellipse_masked_crop((522, 276, 610, 332)), (1020, 88),  (522, 276, 610, 332))
# Irises (central ellipse of each eye)
register('irisL', ellipse_masked_crop((416, 274, 458, 318)), (1020, 160), (416, 274, 458, 318))
register('irisR', ellipse_masked_crop((544, 274, 586, 318)), (1086, 160), (544, 274, 586, 318))

# Eyelids: skin strip above each eye (contains fringe tips + lash tops at its
# bottom edge, so sliding it down reads as a closing lid).
def lid_sprite(box):
    crop = orig.crop(box).convert('RGBA')
    m = Image.new('L', crop.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, crop.size[0], crop.size[1]], radius=12, fill=255)
    crop.putalpha(m.filter(ImageFilter.GaussianBlur(2)))
    return crop
register('lidL', lid_sprite((394, 242, 482, 286)), (1020, 232), (394, 242, 482, 286))
register('lidR', lid_sprite((522, 242, 610, 286)), (1020, 292), (522, 242, 610, 286))

# Mouth inside: drawn dark red-brown ellipse
mi = Image.new('RGBA', (64, 34), (0, 0, 0, 0))
md = ImageDraw.Draw(mi)
md.ellipse([2, 2, 62, 32], fill=(96, 32, 30, 255))
md.ellipse([10, 14, 54, 30], fill=(140, 52, 44, 255))
mi = mi.filter(ImageFilter.GaussianBlur(1))
register('mouthInside', mi, (1020, 352), (468, 356, 532, 390))

# Mouth line: crop, alpha from distance-to-skin (line opaque, skin transparent)
def mouth_sprite(box=(462, 350, 542, 394)):
    crop = orig.crop(box)
    ca = np.array(crop).astype(int)
    skin = skin_sample(0.5, cy=0.405)
    dist = np.abs(ca - skin).sum(axis=2)
    alpha = np.clip((dist - 28) / 55.0, 0, 1) * 255
    m = Image.new('L', crop.size, 0)
    ImageDraw.Draw(m).ellipse([0, 0, crop.size[0], crop.size[1]], fill=255)
    alpha = np.minimum(alpha, np.array(m.filter(ImageFilter.GaussianBlur(2))))
    out = crop.convert('RGBA')
    out.putalpha(Image.fromarray(alpha.astype(np.uint8)))
    return out
# The mouth line is a thin stroke (~5px): ANY erosion/blur feather dissolves
# it (verified by zoomed renders -- the smile all but vanished with even a
# 1px erode + sigma-2.0 blur). It keeps its ORIGINAL un-eroded alpha: the
# sprite's box is mostly transparent anyway (alpha comes from distance-to-
# skin), so it never had the hard-rectangle problem the feathering fixed.
register('mouth', mouth_sprite(), (1020, 404), (462, 350, 542, 394), feather=None)

# Bangs: full fringe region, polygon alpha mask. The sprite polygon's TOP
# edge is extended up 30px past the fringe outline (hidden overlap, Cubism
# style: parts are drawn bigger than visible). The bottom edge is NOT
# extended -- it would cover the eyes. FRINGE_POLY itself is unchanged so
# the forehead inpaint band in the figure texture is unaffected.
BANGS_BOX = (300, 40, 705, 310)
BANGS_POLY = [(x, y - 30 if y <= 90 else y) for (x, y) in FRINGE_POLY]
def bangs_sprite():
    crop = orig.crop(BANGS_BOX).convert('RGBA')
    m = Image.new('L', crop.size, 0)
    poly = [(x - BANGS_BOX[0], y - BANGS_BOX[1]) for (x, y) in BANGS_POLY]
    ImageDraw.Draw(m).polygon(poly, fill=255)
    crop.putalpha(m.filter(ImageFilter.GaussianBlur(1.5)))
    return crop
register('bangs', bangs_sprite(), (1020, 470), BANGS_BOX)

# Collar: original collar/lacing art (cropped pre-strip in section 1b), kept
# opaque and unfeathered -- the Collar mesh clips it to the collar polygon.
place(collar_crop.convert('RGBA'), (1020, 770))
SPRITES['collar'] = ((1020, 770), collar_crop.size, COLLAR_BOX)

# Turn shading: one procedural soft radial shadow sprite (warm brown, peak
# alpha 90/255), shared by ShadeFarL / ShadeFarR.
def shade_sprite(size=160):
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.sqrt((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (size / 2)
    a = np.clip(1.0 - r, 0, 1) ** 1.6 * 90
    out = np.zeros((size, size, 4), np.uint8)
    out[:, :, 0] = 122; out[:, :, 1] = 88; out[:, :, 2] = 62
    out[:, :, 3] = a.astype(np.uint8)
    return Image.fromarray(out)
place(shade_sprite(), (1220, 770))
SPRITES['shade'] = ((1220, 770), (160, 160), (0, 0, 160, 160))

# Brows: strokes extracted from the original art with the brow_alpha field
# computed in section 1, registered at their EXACT original coordinates (the
# sprite box IS the on-face box, so registration is by construction). No
# erode/blur feather -- like the mouth line, these are thin strokes and any
# erosion would dissolve them; the alpha is already soft from the darkness
# ramp. The figure underneath has had the same strokes inpainted away, so at
# zero brow params the composite reproduces the original face.
def brow_sprite(box):
    crop = orig.crop(box).convert('RGBA')
    crop.putalpha(Image.fromarray(brow_alpha(box)))
    return crop
register('browL', brow_sprite(BROW_BOXES['browL']), (1020, 958),
         BROW_BOXES['browL'], feather=None)
register('browR', brow_sprite(BROW_BOXES['browR']), (1130, 958),
         BROW_BOXES['browR'], feather=None)

# Cheek blush: one procedural soft radial sprite (warm pink, peak alpha
# 70/255), shared by CheekL / CheekR and driven by ParamCheek (opacityParam).
def blush_sprite(size=(100, 60)):
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    a = np.clip(1.0 - r, 0, 1) ** 1.7 * 70
    out = np.zeros((h, w, 4), np.uint8)
    out[:, :, 0] = 236; out[:, :, 1] = 138; out[:, :, 2] = 128
    out[:, :, 3] = a.astype(np.uint8)
    return Image.fromarray(out)
place(blush_sprite(), (1240, 960))
SPRITES['blush'] = ((1240, 960), (100, 60), (0, 0, 100, 60))

# ----------------------------------------------------------------------------
# 2b. Turn-art patches (deep-turn crossfade to the drawn 3/4 portrait)
# ----------------------------------------------------------------------------
# At |AngleX| > ~0.55 the warped frontal rig can no longer fake a turned
# head (silhouette/occlusions don't exist in the frontal texture), so the
# page crossfades in a patch cut from the approved 3/4 correction portrait:
# horns + hair + face down to just below the jaw. The patch alpha is keyed
# from the portrait's flat near-white background (warm-chroma key: the bg
# is cool/flat, figure pixels are warm or dark), clipped to a loose head
# polygon with a 20px distance feather, plus a 45px fade along the bottom
# edge so the rig's neck/collar take over below the jaw.
TURN_CROP = (250, 35, 1135, 690)              # portrait px: x0, y0, x1, y1
TURN_BG = np.array([239.3, 243.3, 246.3])     # measured corner mean/std<1
# Portrait landmarks (px, measured by HSV segmentation of the irises and
# the jaw silhouette): near iris (purple), far iris (red), chin point.
PT_PURPLE = (801.1, 387.3); PT_RED = (930.5, 393.0); PT_CHIN = (820.0, 620.0)
PT_PURPLE_BBOX = (783, 368, 821, 409); PT_RED_BBOX = (918, 377, 949, 407)
# Rig landmarks at full/half turn, dumped from the REAL engine (_work):
# IrisL = purple (near at +X), IrisR = red, Chin = HeadBase jaw centroid.
RIG_TURN = {1.0:  [(462.88, 296.00), (568.79, 296.00), (528.14, 480.90)],
            0.55: [(451.35, 296.00), (566.98, 296.00), (515.00, 480.90)],
            -0.55: [(431.60, 296.00), (554.01, 296.00), (482.99, 480.90)],
            -1.0: [(427.37, 296.00), (545.05, 296.00), (469.94, 480.90)]}
# At full turn the landmark set translates by (0, +/-9.1) for AngleY +/-1
# (measured) -- the patches carry that as a uniform ParamAngleY keyform.
TURN_Y_DY = 9.1

def _fit_similarity(src, dst, weights=(2, 2, 1)):
    """Weighted least-squares scale+translation (no rotation)."""
    src = np.array(src, float); dst = np.array(dst, float)
    w = np.array(weights, float); sw = w.sum()
    cs = (src * w[:, None]).sum(axis=0) / sw
    cd = (dst * w[:, None]).sum(axis=0) / sw
    ds, dd = src - cs, dst - cd
    s = (w[:, None] * ds * dd).sum() / (w[:, None] * ds * ds).sum()
    return s, cd - s * cs

def _turn_patch_rgba():
    pimg = np.array(Image.open(PORTRAIT).convert('RGB')).astype(np.float32)
    x0, y0, x1, y1 = TURN_CROP
    crop = pimg[y0:y1, x0:x1]
    chh, cww = crop.shape[:2]
    maxdiff = np.abs(crop - TURN_BG).max(axis=2)
    warm = (crop[:, :, 0] - crop[:, :, 2]) - (TURN_BG[0] - TURN_BG[2])
    keyval = maxdiff + 2.0 * np.clip(warm, 0, None)
    alpha = np.clip((keyval - 9.0) / 30.0, 0, 1)
    poly = [(255, 320), (330, 95), (560, 45), (900, 50), (1090, 150),
            (1120, 300), (1030, 430), (985, 690), (520, 690), (455, 470),
            (430, 360)]
    pmask = np.zeros((chh, cww), np.uint8)
    cv2.fillPoly(pmask, [np.array([(px - x0, py - y0) for (px, py) in poly],
                                  np.int32)], 1)
    dist = cv2.distanceTransform(pmask, cv2.DIST_L2, 5)
    alpha = alpha * np.clip(dist / 20.0, 0, 1)
    yy = np.arange(chh)[:, None]
    alpha = alpha * np.clip((chh - yy) / 45.0, 0, 1)      # bottom fade
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.0)
    return np.dstack([crop, alpha * 255]).astype(np.uint8)

def _turn_patch_left(patchR):
    """Mirror the right patch and swap the iris colours: after mirroring,
    the near iris (frame-right, larger) is purple but must be RED (for a
    left turn the near eye is her left), the far iris red but must be
    PURPLE. HSV hue rotation (+/-39 in OpenCV 0..179 hue) restricted to
    saturated pixels inside each iris ellipse; highlights (low S) and
    lashes/skin are untouched."""
    x0, y0, x1, y1 = TURN_CROP
    cww = x1 - x0; chh = y1 - y0
    out = patchR[:, ::-1].copy()
    hsv = cv2.cvtColor(out[:, :, :3], cv2.COLOR_RGB2HSV).astype(int)
    def swap(bbox, hue_test, shift):
        bx0, by0, bx1, by1 = bbox
        cxp, cyp = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
        mx = x0 + (cww - 1 - (cxp - x0)) - x0     # mirrored centre, crop px
        my = cyp - y0
        rx, ry = (bx1 - bx0) / 2.0 + 3, (by1 - by0) / 2.0 + 3
        yy2, xx2 = np.mgrid[0:chh, 0:cww]
        ell = (((xx2 - mx) / rx) ** 2 + ((yy2 - my) / ry) ** 2) <= 1.0
        Hh, Ss, Vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        sel = ell & hue_test(Hh) & (Ss >= 85) & (Vv >= 35)
        sel_f = cv2.GaussianBlur(sel.astype(np.float32), (0, 0), 1.2)
        full = sel_f >= 0.98
        part = (sel_f > 0.02) & ~full
        hsv[:, :, 0] = np.where(full, (hsv[:, :, 0] + shift) % 180, hsv[:, :, 0])
        hsv[:, :, 0] = np.where(part, (hsv[:, :, 0]
                                       + np.round(shift * sel_f).astype(int)) % 180,
                                hsv[:, :, 0])
    swap(PT_PURPLE_BBOX, lambda Hh: (Hh >= 122) & (Hh <= 162), +39)  # purple->red
    swap(PT_RED_BBOX, lambda Hh: (Hh <= 14) | (Hh >= 166), -39)     # red->purple
    out[:, :, :3] = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return out

_turnR = _turn_patch_rgba()
_turnL = _turn_patch_left(_turnR)
place(Image.fromarray(_turnR), (20, 1240))
place(Image.fromarray(_turnL), (940, 1240))
SPRITES['turnR'] = ((20, 1240), _turnR.shape[1::-1], TURN_CROP)
SPRITES['turnL'] = ((940, 1240), _turnL.shape[1::-1], TURN_CROP)

# Similarity transforms: portrait landmarks -> rig landmarks at |X| = 1
# (rest placement) and |X| = 0.55 (blend-zone entry placement). The left
# side fits the MIRRORED portrait landmarks (same crop frame, x flipped)
# onto the rig's -X landmarks with near/far swapped (near = IrisR there).
def _mirror_x(px):
    x0, y0, x1, y1 = TURN_CROP
    return x0 + ((x1 - x0) - 1 - (px - x0))
_PT3 = [PT_PURPLE, PT_RED, PT_CHIN]
_PT3_L = [(_mirror_x(PT_PURPLE[0]), PT_PURPLE[1]),
          (_mirror_x(PT_RED[0]), PT_RED[1]),
          (_mirror_x(PT_CHIN[0]), PT_CHIN[1])]
TURN_T = {
    'R1': _fit_similarity(_PT3, RIG_TURN[1.0]),
    'R055': _fit_similarity(_PT3, RIG_TURN[0.55]),
    'L1': _fit_similarity(_PT3_L, [RIG_TURN[-1.0][1], RIG_TURN[-1.0][0],
                                   RIG_TURN[-1.0][2]]),
    'L055': _fit_similarity(_PT3_L, [RIG_TURN[-0.55][1], RIG_TURN[-0.55][0],
                                     RIG_TURN[-0.55][2]]),
}
for _k, (_s, _t) in TURN_T.items():
    print(f"turn fit {_k}: scale={_s:.4f} t=({_t[0]:.1f}, {_t[1]:.1f})")

atlas.save(os.path.join(HERE, 'atlas.png'))

# ----------------------------------------------------------------------------
# 3. Mesh helpers
# ----------------------------------------------------------------------------
def grid_mesh_region(bbox, cell, polygon):
    """Regular grid over bbox; keep triangles whose centroid is in polygon."""
    x0, y0, x1, y1 = bbox
    nx = max(1, round((x1 - x0) / cell)); ny = max(1, round((y1 - y0) / cell))
    xs = [x0 + (x1 - x0) * i / nx for i in range(nx + 1)]
    ys = [y0 + (y1 - y0) * j / ny for j in range(ny + 1)]
    pmask = Image.new('L', (S, S), 0)
    ImageDraw.Draw(pmask).polygon(polygon, fill=255)
    pm = np.array(pmask)
    def inside(x, y):
        return pm[min(S - 1, max(0, int(round(y)))), min(S - 1, max(0, int(round(x))))] > 0
    tris = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i; b = a + 1; c = a + nx + 1; d = c + 1
            for tri in [(a, b, d), (a, d, c)]:
                cx = sum(xs[v % (nx + 1)] for v in tri) / 3
                cy = sum(ys[v // (nx + 1)] for v in tri) / 3
                if inside(cx, cy):
                    tris.append(tri)
    used = sorted({v for t in tris for v in t})
    remap = {v: i for i, v in enumerate(used)}
    positions = [[round(xs[v % (nx + 1)], 1), round(ys[v // (nx + 1)], 1)] for v in used]
    indices = [remap[v] for t in tris for v in t]
    return positions, indices

def artfit_mesh_region(polygon, contour_step=8.0, pitch=24.0):
    """Dense art-fitted mesh for a region polygon.

    The polygon-clipped regular grids used before had ~35-55px cells whose
    edges cut across the art, so at combined AngleX+AngleZ tilts the
    silhouette (worst: the thin horn spikes) broke into rectangular steps.
    Here the mesh follows the art: boundary vertices are sampled along the
    rasterized polygon contour every ~contour_step px, interior vertices
    sit on a ~pitch grid tested against the mask eroded ~1px (so no vertex
    lands outside the art), and the point set is Delaunay-triangulated
    (cv2.Subdiv2D). Triangles are kept when their centroid lies inside the
    mask dilated ~2px: the silhouette is fully covered while background
    texel spill stays within a couple of px.
    """
    pmask = np.zeros((S, S), np.uint8)
    cv2.fillPoly(pmask, [np.array(polygon, np.int32)], 255)

    # --- boundary points: largest contour, resampled by arc length ---
    contours, _ = cv2.findContours(pmask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    ring = np.vstack([cnt, cnt[:1]])
    seglen = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    total = cum[-1]
    bpts = []
    for t in np.arange(0.0, total, contour_step):
        i = min(int(np.searchsorted(cum, t, side='right')) - 1, len(seglen) - 1)
        f = 0.0 if seglen[i] == 0 else (t - cum[i]) / seglen[i]
        bpts.append(ring[i] + f * (ring[i + 1] - ring[i]))

    # --- interior points: grid tested against the ~1px-eroded mask ---
    eroded = cv2.erode(pmask, np.ones((3, 3), np.uint8))
    xs = [p[0] for p in polygon]; ys = [p[1] for p in polygon]
    gx0 = math.floor(min(xs) / pitch) * pitch + pitch * 0.5
    gy0 = math.floor(min(ys) / pitch) * pitch + pitch * 0.5
    ipts = []
    y = gy0
    while y < max(ys):
        x = gx0
        while x < max(xs):
            if eroded[int(round(y)), int(round(x))] > 0:
                ipts.append((x, y))
            x += pitch
        y += pitch

    # --- dedupe (contour and grid points can coincide) ---
    seen = set()
    for p in list(bpts) + list(ipts):
        seen.add((round(float(p[0]), 1), round(float(p[1]), 1)))
    pts = sorted(seen)
    index = {p: i for i, p in enumerate(pts)}

    # --- Delaunay; keep triangles by centroid in the ~2px-dilated mask ---
    subdiv = cv2.Subdiv2D((-100, -100, S + 200, S + 200))
    for (x, y) in pts:
        subdiv.insert((float(x), float(y)))
    dil = cv2.dilate(pmask, np.ones((5, 5), np.uint8))
    kept, used = [], set()
    for t in subdiv.getTriangleList():
        v = [(round(float(t[0]), 1), round(float(t[1]), 1)),
             (round(float(t[2]), 1), round(float(t[3]), 1)),
             (round(float(t[4]), 1), round(float(t[5]), 1))]
        if any(k not in index for k in v):
            continue            # triangle uses a virtual frame point
        cx = sum(p[0] for p in v) / 3; cy = sum(p[1] for p in v) / 3
        if dil[min(S - 1, max(0, int(round(cy)))),
               min(S - 1, max(0, int(round(cx))))] > 0:
            tri = tuple(index[k] for k in v)
            kept.append(tri); used.update(tri)
    remap = {old: i for i, old in enumerate(sorted(used))}
    positions = [[round(pts[o][0], 1), round(pts[o][1], 1)] for o in sorted(used)]
    indices = [remap[v] for tri in kept for v in tri]
    return positions, indices

def grid_mesh_sprite(on_face_box, atlas_xy, size, cols=4, rows=3):
    x0, y0, x1, y1 = on_face_box
    ax, ay = atlas_xy; aw, ah = size
    positions, uvs, indices = [], [], []
    for j in range(rows + 1):
        for i in range(cols + 1):
            fx, fy = i / cols, j / rows
            positions.append([round(x0 + (x1 - x0) * fx, 1), round(y0 + (y1 - y0) * fy, 1)])
            uvs.append([round(ax + aw * fx, 1), round(ay + ah * fy, 1)])
    for j in range(rows):
        for i in range(cols):
            a = j * (cols + 1) + i; b = a + 1; c = a + cols + 1; d = c + 1
            indices += [a, b, d, a, d, c]
    return positions, uvs, indices

def zeros(positions):
    return [[0.0, 0.0] for _ in positions]

def kf(positions, fn, keys):
    """fn(x, y, key_value) -> (dx, dy). Returns {str(key): offsets}."""
    return {str(k): [[round(dx, 1), round(dy, 1)]
                     for (dx, dy) in (fn(x, y, k) for (x, y) in positions)]
            for k in keys}

# ----------------------------------------------------------------------------
# 4. Region polygons (from the art, model space)
# ----------------------------------------------------------------------------
# Overlap design (Cubism authoring practice): every region polygon below is
# the VISIBLE outline plus a hidden skirt extending under its neighbours, so
# differential deformer movement cannot open a background gap at a shared
# edge. Extensions sample the same figure texture (uv == position) and are
# covered at rest by the drawable that draws after them:
#   HairBack top +40 up behind the head (covered by Body/HeadBase)
#   Body collar/upper-chest edge +~35 up under Neck/HeadBase/SideHair
#   Neck +40 up into the head, +40 down into the torso
#   HeadBase bottom edge (all verts y>=400) +50 down under the dress collar
#   SideHair top ends +40 up under head/bangs, inner edges +18 toward face --
#   EXCEPT in the eye band (y ~250..350), where the inner edge is notched
#   back to the eye's outer corner: the lock draws AFTER the eyes, and at
#   strong turns its extension otherwise slides over the far eye and hides
#   it. HeadBase (drawn before the eyes) still covers the notched area, so
#   no background gap opens.
HAIRBACK_POLY = [(292, 65), (708, 65), (728, 330), (722, 1000),
                 (282, 1000), (276, 330)]
# Body no longer carries the collar band: its top edge dips below the band
# (428,518)->(500,532)->(572,518) and the split-out Collar drawable (same
# BodyWarp chain, drawn later) covers the band, so Body and Collar move
# together and the Neck can tuck between them.
BODY_POLY = [(428, 518), (398, 424), (338, 470), (262, 512), (228, 556),
             (212, 748), (204, 1000), (806, 1000), (796, 748), (782, 556),
             (748, 512), (664, 470), (602, 424), (572, 518), (500, 532)]
# Collar band + silver trim + top lacing/first gem, traced over the art:
# top edge follows the trim V ~10px above the trim line, bottom edge below
# the first diamond. Samples the margin collar crop (uv = pos - box origin
# + atlas offset), NOT the figure (whose band is now neck strip).
COLLAR_POLY = [(428, 404), (500, 458), (572, 404), (584, 446), (576, 512),
               (554, 552), (446, 552), (424, 512), (416, 446)]
# Neck rebuilt: taller (samples the synthesized strip down to y=545),
# slightly flared, dense art-fitted mesh; gradient keyforms make it bend.
NECK_POLY = [(456, 346), (546, 346), (554, 545), (448, 545)]
HEAD_POLY = [(500, 72), (560, 76), (640, 58), (705, 66), (752, 100),
             (768, 168), (862, 206), (768, 230), (750, 272), (706, 264),
             (700, 340), (694, 480), (676, 570), (664, 610), (636, 520),
             (620, 490), (575, 478), (500, 486), (425, 478), (380, 490),
             (364, 520), (336, 610), (324, 570), (306, 480), (300, 340),
             (294, 264), (250, 272), (232, 230), (138, 206), (232, 168),
             (248, 100), (295, 66), (360, 58), (440, 76)]
SIDEHAIR_L_POLY = [(352, 255), (386, 252), (384, 348), (448, 420),
                   (433, 560), (395, 628), (368, 620), (355, 480), (348, 380)]
SIDEHAIR_R_POLY = [(614, 252), (650, 258), (655, 400), (648, 540),
                   (628, 665), (598, 655), (562, 520), (550, 400), (616, 348)]

HEAD_CHAIN = ["HeadWarp", "NeckRotation"]

def feature_angle_kf(positions):
    """Features plane shifts a bit more than the head warp on ParamAngleX."""
    return kf(positions, lambda x, y, k: (k * 8 - k * (x - 500) * 0.05, 0.0), (-1, 0, 1))

def eye_angle_kf(positions, cx, side):
    """ParamAngleX for the eye assembly (white / iris / lid share it, so the
    three stay registered while the eye deforms).

    On top of the shared feature-plane shift, the FAR eye is foreshortened
    like a real Cubism eye ArtMesh: squashed toward its own centre to ~55%
    width at |AngleX| = 1 and slid ~8px toward the face centre; the NEAR
    eye stretches slightly (~110% width) and slides ~3px outward. At
    AngleX = +1 the RIGHT eye is far, at -1 the LEFT eye is far; keyforms
    are stored per key value, so the -1 key is the mirror of the +1 key."""
    def fn(x, y, k):
        if k == 0:
            return (0.0, 0.0)
        base = k * 8 - k * (x - 500) * 0.05
        if (k > 0) == (side == 'R'):       # this eye is the far one
            # 0.38 (was 0.45): the re-sculpted HeadWarp now does more of
            # the far-side foreshortening; combined they land on the
            # correction portrait's far/near eye width ratio (~0.51).
            s = (cx - x) * 0.38 + (-8.0 if side == 'R' else 8.0)
        else:                              # near eye
            s = (x - cx) * 0.10 + (-3.0 if side == 'L' else 3.0)
        return (base + s * abs(k), 0.0)
    return kf(positions, fn, (-1, 0, 1))

drawables = []
def add_region(id_, order, chain, bbox, cell, polygon, keyform_fn=None):
    positions, indices = grid_mesh_region(bbox, cell, polygon)
    d = {"id": id_, "drawOrder": order, "parentDeformer": chain,
         "positions": positions,
         "uvs": [[p[0], p[1]] for p in positions],
         "indices": indices, "opacity": 1}
    if keyform_fn:
        d["keyforms"] = keyform_fn(positions)
    drawables.append(d)
    return d

def add_region_artfit(id_, order, chain, polygon, contour_step=8.0,
                      pitch=24.0, keyform_fn=None):
    positions, indices = artfit_mesh_region(polygon, contour_step, pitch)
    d = {"id": id_, "drawOrder": order, "parentDeformer": chain,
         "positions": positions,
         "uvs": [[p[0], p[1]] for p in positions],
         "indices": indices, "opacity": 1}
    if keyform_fn:
        d["keyforms"] = keyform_fn(positions)
    drawables.append(d)
    return d

def add_sprite(id_, order, sprite_name, extra_keyforms=None, opacity_param=None,
               angle_kf_fn=None, grid=None):
    (axy, size, box) = SPRITES[sprite_name]
    if grid:
        positions, uvs, indices = grid_mesh_sprite(box, axy, size,
                                                   cols=grid[0], rows=grid[1])
    else:
        positions, uvs, indices = grid_mesh_sprite(box, axy, size)
    kfs = {"ParamAngleX": angle_kf_fn(positions) if angle_kf_fn
           else feature_angle_kf(positions)}
    if extra_keyforms:
        kfs.update(extra_keyforms)
    d = {"id": id_, "drawOrder": order, "parentDeformer": HEAD_CHAIN,
         "positions": positions, "uvs": uvs, "indices": indices, "opacity": 1,
         "keyforms": kfs}
    if opacity_param:
        d["opacityParam"] = opacity_param
    drawables.append(d)
    return d

# HairBack (HeadWarp + NeckRotation, like every other head drawable).
# It used to ride BodyWarp alone: its upward overlap extension samples horn
# texels, and on turns the head's horn band moved ~46px while HairBack's
# moved ~12px, exposing a horn-textured island of back hair -- the
# "detached horn shard". In the head chain the whole hair mass tracks the
# head; Body (drawn after it) still covers its lower half.
add_region_artfit("HairBack", 5, HEAD_CHAIN, HAIRBACK_POLY, pitch=26.0)
def breath_fn(x, y, k):
    if k == 0:
        return (0.0, 0.0)
    fy = max(0.0, 1 - abs(y - 560) / 170)
    fx = max(0.0, 1 - abs(x - 500) / 230)
    return (0.0, -4.0 * fy * fx)
add_region("Body", 10, ["BodyWarp"], (204, 360, 806, 1000), 46, BODY_POLY,
           keyform_fn=lambda pos: {"ParamBreath": kf(pos, breath_fn, (0, 1))})

# Collar (BodyWarp, order 17): art-fitted mesh over COLLAR_POLY sampling the
# margin collar crop, drawn AFTER the Neck so the neck tucks behind it. It
# carries Body's breath keyform so the split edge with Body stays registered.
(axy, _csize, _cbox) = SPRITES['collar']
cpos, cidx = artfit_mesh_region(COLLAR_POLY, contour_step=7.0, pitch=20.0)
cuvs = [[round(p[0] - _cbox[0] + axy[0], 1), round(p[1] - _cbox[1] + axy[1], 1)]
        for p in cpos]
drawables.append({"id": "Collar", "drawOrder": 17, "parentDeformer": ["BodyWarp"],
                  "positions": cpos, "uvs": cuvs, "indices": cidx, "opacity": 1,
                  "keyforms": {"ParamBreath": kf(cpos, breath_fn, (0, 1))}})

# Neck (order 12, after Body, before Collar/HeadBase): dense art-fitted mesh
# over the synthesized neck strip, chain [NeckRotation] PLUS its own gradient
# keyforms -- the Cubism bending setup. Top rows (down to the jaw line
# y~470) follow ~90% of the head's jaw displacement; the factor tapers
# linearly to 0 at the base (y=545), so the neck BENDS instead of stamping.
# JAW_DX / JAW_DY are the HeadBase jaw-band displacements at AngleX/AngleY
# = +1, measured from the engine (see verify notes); first-pass values are
# calibrated after the first build.
JAW_DX = 28.0
JAW_DY = 5.7
def neck_kfs(positions):
    def taper(y):
        return min(1.0, max(0.0, (545.0 - y) / (545.0 - 470.0)))
    return {
        "ParamAngleX": kf(positions, lambda x, y, k: (0.9 * JAW_DX * k * taper(y), 0.0), (-1, 0, 1)),
        "ParamAngleY": kf(positions, lambda x, y, k: (0.0, 0.9 * JAW_DY * k * taper(y)), (-1, 0, 1)),
    }
add_region_artfit("Neck", 12, ["NeckRotation"], NECK_POLY, contour_step=7.0,
                  pitch=16.0, keyform_fn=neck_kfs)

# HeadBase (HeadWarp + NeckRotation) -- dense art-fitted mesh so the horn
# spikes and hair silhouette survive combined AngleX+AngleZ tilts.
add_region_artfit("HeadBase", 20, HEAD_CHAIN, HEAD_POLY, pitch=24.0)

# Eyes / iris / lids / mouth. The eye assembly (white / iris / lid) uses a
# densified 8x6 grid (was 5x4) so the ParamEyeSmile arc bends smoothly.
EYE_GRID = (7, 5)
EYE_BOX = {'L': (394, 276, 482, 332), 'R': (522, 276, 610, 332)}
def eyesmile_kfs(positions, side):
    """ParamEyeSmile: arc the whole eye assembly into the happy crescent
    traced from the character sheet's HAPPY face. ONE shared displacement
    field per side (a function of position within the eye box, not of the
    individual sprite box) is applied to white, iris and lid alike, so the
    three stay registered while they bend: bottom rows rise up to 7.5px at
    the centre, top rows rise 2.5px, corners stay put."""
    ex0, ey0, ex1, ey1 = EYE_BOX[side]
    def fn(x, y, k):
        if k == 0:
            return (0.0, 0.0)
        fx = min(1.0, max(0.0, (x - ex0) / (ex1 - ex0)))
        fy = min(1.0, max(0.0, (y - ey0) / (ey1 - ey0)))
        arc = math.sin(math.pi * fx)
        return (0.0, -k * arc * (2.5 * (1 - fy) + 7.5 * fy))
    return {"ParamEyeSmile": kf(positions, fn, (0, 1))}
for id_, spr, side, ecx in [("EyeWhiteL", 'eyeL', 'L', 438),
                            ("EyeWhiteR", 'eyeR', 'R', 566)]:
    (axy, size, box) = SPRITES[spr]
    positions, uvs, indices = grid_mesh_sprite(box, axy, size,
                                               cols=EYE_GRID[0], rows=EYE_GRID[1])
    kfs = {"ParamAngleX": eye_angle_kf(positions, ecx, side)}
    kfs.update(eyesmile_kfs(positions, side))
    drawables.append({"id": id_, "drawOrder": 22, "parentDeformer": HEAD_CHAIN,
                      "positions": positions, "uvs": uvs, "indices": indices,
                      "opacity": 1, "keyforms": kfs})
def eyeball_kfs(positions):
    return {
        "ParamEyeBallX": kf(positions, lambda x, y, k: (6.0 * k, 0.0), (-1, 0, 1)),
        "ParamEyeBallY": kf(positions, lambda x, y, k: (0.0, 4.0 * k), (-1, 0, 1)),
    }
for id_, spr, side in [("IrisL", 'irisL', 'L'), ("IrisR", 'irisR', 'R')]:
    (axy, size, box) = SPRITES[spr]
    positions, uvs, indices = grid_mesh_sprite(box, axy, size,
                                               cols=EYE_GRID[0], rows=EYE_GRID[1])
    kfs = {"ParamAngleX": eye_angle_kf(positions, (box[0] + box[2]) / 2, side)}
    kfs.update(eyeball_kfs(positions))
    kfs.update(eyesmile_kfs(positions, side))
    drawables.append({"id": id_, "drawOrder": 23, "parentDeformer": HEAD_CHAIN,
                      "positions": positions, "uvs": uvs, "indices": indices,
                      "opacity": 1, "keyforms": kfs})

def lid_kfs(positions, param):
    y0 = min(p[1] for p in positions); y1 = max(p[1] for p in positions)
    def fn(x, y, k):
        if k == 1:
            return (0.0, 0.0)
        frac = (y - y0) / max(1.0, (y1 - y0))
        return (0.0, 30.0 + 8.0 * frac)   # key 0: lid slides down over the eye
    return {param: kf(positions, fn, (0, 1))}
for id_, spr, param, side in [("LidL", 'lidL', "ParamEyeLOpen", 'L'),
                              ("LidR", 'lidR', "ParamEyeROpen", 'R')]:
    (axy, size, box) = SPRITES[spr]
    positions, uvs, indices = grid_mesh_sprite(box, axy, size,
                                               cols=EYE_GRID[0], rows=EYE_GRID[1])
    kfs = {"ParamAngleX": eye_angle_kf(positions, (box[0] + box[2]) / 2, side)}
    kfs.update(lid_kfs(positions, param))
    kfs.update(eyesmile_kfs(positions, side))
    drawables.append({"id": id_, "drawOrder": 24, "parentDeformer": HEAD_CHAIN,
                      "positions": positions, "uvs": uvs, "indices": indices,
                      "opacity": 1, "keyforms": kfs})

add_sprite("MouthInside", 25, 'mouthInside', opacity_param="ParamMouthOpenY")

# Mouth with MouthOpenY + MouthForm keyforms (7x4 grid so the form arc
# bends smoothly instead of kinking at the old 5-wide grid's centre column)
(axy, size, box) = SPRITES['mouth']
mpos, muvs, midx = grid_mesh_sprite(box, axy, size, cols=6, rows=3)
mx0, my0, mx1, my1 = box
def mouth_open_fn(x, y, k):
    if k == 0:
        return (0.0, 0.0)
    rf = (y - my0) / (my1 - my0)
    cf = (x - mx0) / (mx1 - mx0)
    dx = 0.0
    if cf == 0.0: dx = 3.0 * (0.4 + 0.6 * rf)
    if cf == 1.0: dx = -3.0 * (0.4 + 0.6 * rf)
    return (dx, (rf ** 1.5) * 10.0 + (1.0 if rf == 0.0 else 0.0))
def mouth_form_fn(x, y, k):
    """Traced from the character sheet's expression faces (the old keyform
    was +/-4px vertical, dx = 0 -- Happy moved the face by 2.4px total).
    +1 (sheet HAPPY/AMUSED): corners lift ~13px AND spread ~8px outward,
    centre dips ~2px, so the line becomes a real smile arc.
    -1: corners drop ~6px and the whole line narrows ~15% toward its
    centre -- the flat/focused read (the sheet's FOCUSED mouth) comes from
    small negative values of this shape."""
    if k == 0:
        return (0.0, 0.0)
    cf = (x - mx0) / (mx1 - mx0)
    cw = abs(cf * 2 - 1) ** 1.5         # 1 at corners, 0 at centre
    rf = (y - my0) / (my1 - my0)
    w_row = 0.30 + 0.70 * rf            # the line lives in the lower rows
    if k > 0:
        dx = (cf * 2 - 1) * 8.0 * cw * k
        dy = (-13.0 * cw + 2.0 * (1 - cw)) * w_row * k
        return (dx, dy)
    dx = -(x - (mx0 + mx1) / 2.0) * 0.15 * (-k)
    dy = 6.0 * cw * w_row * (-k)
    return (dx, dy)
mouth_kfs = {"ParamAngleX": feature_angle_kf(mpos),
             "ParamMouthOpenY": kf(mpos, mouth_open_fn, (0, 1)),
             "ParamMouthForm": kf(mpos, mouth_form_fn, (-1, 0, 1))}
drawables.append({"id": "Mouth", "drawOrder": 26, "parentDeformer": HEAD_CHAIN,
                  "positions": mpos, "uvs": muvs, "indices": midx,
                  "opacity": 1, "keyforms": mouth_kfs})

# Turn shading (order 27): soft warm shadow patches over the far cheek and
# far horn base, placed from the correction portrait's shadow layout. Each
# patch is a small grid sampling the shared radial-gradient shade sprite
# (peak alpha 90/255, so even at opacityParam = 1 the shading stays subtle).
# Opacity is driven entirely by ParamTurnShadeL/R (0 at rest).
def add_shade(id_, patches, param):
    (sxy, ssize, _sbox) = SPRITES['shade']
    positions, uvs, indices = [], [], []
    for (cx, cy, rx, ry) in patches:
        cols, rows = 6, 6
        base_i = len(positions)
        for j in range(rows + 1):
            for i in range(cols + 1):
                fx, fy = i / cols, j / rows
                positions.append([round(cx + (fx * 2 - 1) * rx, 1),
                                  round(cy + (fy * 2 - 1) * ry, 1)])
                uvs.append([round(sxy[0] + ssize[0] * fx, 1),
                            round(sxy[1] + ssize[1] * fy, 1)])
        for j in range(rows):
            for i in range(cols):
                a = base_i + j * (cols + 1) + i; b = a + 1; c = a + cols + 1; d = c + 1
                indices += [a, b, d, a, d, c]
    drawables.append({"id": id_, "drawOrder": 27, "parentDeformer": HEAD_CHAIN,
                      "positions": positions, "uvs": uvs, "indices": indices,
                      "opacity": 1, "opacityParam": param})
add_shade("ShadeFarR", [(640, 360, 48, 85), (668, 168, 95, 62)], "ParamTurnShadeR")
add_shade("ShadeFarL", [(360, 360, 48, 85), (332, 168, 95, 62)], "ParamTurnShadeL")

# Brows (order 28: above HeadBase/eyes/shading, below Bangs -- the fringe
# still falls in front of them, as in the source art). Standard Cubism brow
# parameter set, per side: Y (raise/lower), Angle (slant), Form (furrow /
# inner-lift). All offsets are per-vertex; at all-zero brow params the
# drawables sit at the strokes' original coordinates with zero offsets, so
# the rest face is unchanged.
def brow_kfs(positions, box, side):
    x0, y0, x1, y1 = box
    cx = (x0 + x1) / 2.0; hw = max(1.0, (x1 - x0) / 2.0)
    sgn = 1.0 if side == 'L' else -1.0    # +x direction toward the face centre
    def y_fn(x, y, k):
        if k == 0:
            return (0.0, 0.0)
        fx = (x - x0) / (x1 - x0)
        g = 0.85 + 0.15 * math.sin(math.pi * fx)   # slight gradient across the brow
        return (0.0, -(9.0 if k > 0 else 7.0) * k * g)
    def ang_fn(x, y, k):
        if k == 0:
            return (0.0, 0.0)
        # rotation about the brow centre: at +1 the inner end drops ~5px
        # and the outer end rises ~5px (focus/anger slant), mirrored per side
        return (0.0, sgn * ((x - cx) / hw) * 5.0 * k)
    def form_fn(x, y, k):
        if k == 0:
            return (0.0, 0.0)
        fx = (x - x0) / (x1 - x0)
        w = fx if side == 'L' else (1.0 - fx)      # 1 at the inner end
        if k < 0:   # furrow: inner end pulls down and toward the centre
            return (sgn * 5.0 * w * (-k), 4.0 * w * (-k))
        # +1: inner end lifts (surprise / sad)
        return (-sgn * 2.0 * w * k, -5.0 * w * k)
    p = side
    return {f"ParamBrow{p}Y": kf(positions, y_fn, (-1, 0, 1)),
            f"ParamBrow{p}Angle": kf(positions, ang_fn, (-1, 0, 1)),
            f"ParamBrow{p}Form": kf(positions, form_fn, (-1, 0, 1))}
for id_, spr, side in [("BrowL", 'browL', 'L'), ("BrowR", 'browR', 'R')]:
    (axy, size, box) = SPRITES[spr]
    positions, uvs, indices = grid_mesh_sprite(box, axy, size, cols=8, rows=3)
    kfs = {"ParamAngleX": feature_angle_kf(positions)}
    kfs.update(brow_kfs(positions, box, side))
    drawables.append({"id": id_, "drawOrder": 28, "parentDeformer": HEAD_CHAIN,
                      "positions": positions, "uvs": uvs, "indices": indices,
                      "opacity": 1, "keyforms": kfs})

# Cheeks (order 21: on the skin, above HeadBase, below the eye assembly).
# Ellipse patches sampling the shared blush sprite; visibility is entirely
# ParamCheek (opacityParam), and they ride the feature plane on turns.
def add_cheek(id_, cx, cy, rx, ry):
    (bxy, bsize, _bbox) = SPRITES['blush']
    positions, uvs, indices = [], [], []
    cols, rows = 6, 6
    for j in range(rows + 1):
        for i in range(cols + 1):
            fx, fy = i / cols, j / rows
            positions.append([round(cx + (fx * 2 - 1) * rx, 1),
                              round(cy + (fy * 2 - 1) * ry, 1)])
            uvs.append([round(bxy[0] + bsize[0] * fx, 1),
                        round(bxy[1] + bsize[1] * fy, 1)])
    for j in range(rows):
        for i in range(cols):
            a = j * (cols + 1) + i; b = a + 1; c = a + cols + 1; d = c + 1
            indices += [a, b, d, a, d, c]
    drawables.append({"id": id_, "drawOrder": 21, "parentDeformer": HEAD_CHAIN,
                      "positions": positions, "uvs": uvs, "indices": indices,
                      "opacity": 1, "opacityParam": "ParamCheek",
                      "keyforms": {"ParamAngleX": feature_angle_kf(positions)}})
add_cheek("CheekL", 406, 358, 46, 25)
add_cheek("CheekR", 594, 358, 46, 25)

# Bangs with ParamHairFront swing
(axy, size, box) = SPRITES['bangs']
bpos, buvs, bidx = grid_mesh_sprite(box, axy, size, cols=6, rows=4)
bx0, by0, bx1, by1 = box
def hair_front_fn(x, y, k):
    prog = (y - by0) / (by1 - by0)
    return (14.0 * k * prog ** 2, -2.0 * k * prog)
drawables.append({"id": "Bangs", "drawOrder": 30, "parentDeformer": HEAD_CHAIN,
                  "positions": bpos, "uvs": buvs, "indices": bidx, "opacity": 1,
                  "keyforms": {"ParamHairFront": kf(bpos, hair_front_fn, (-1, 0, 1))}})

# Side hair locks (region meshes, swing by row)
def sidehair_kfs(positions, param, outward_sign):
    y0 = min(p[1] for p in positions); y1 = max(p[1] for p in positions)
    def fn(x, y, k):
        prog = (y - y0) / max(1.0, (y1 - y0))
        return (outward_sign * 16.0 * k * prog ** 1.5, 0.0)
    return {param: kf(positions, fn, (-1, 0, 1))}
add_region_artfit("SideHairL", 35, HEAD_CHAIN, SIDEHAIR_L_POLY, pitch=20.0,
                  keyform_fn=lambda pos: sidehair_kfs(pos, "ParamHairSideL", -1))
add_region_artfit("SideHairR", 36, HEAD_CHAIN, SIDEHAIR_R_POLY, pitch=20.0,
                  keyform_fn=lambda pos: sidehair_kfs(pos, "ParamHairSideR", +1))

# Turn-art patches (order 40: above Bangs/SideHair -- the patch depicts the
# whole turned head, hair included). Grid meshes over the placement rect;
# REST positions are the full-turn placement (similarity fit T1), UVs map
# each vertex back through the inverse fit into the atlas sprite. Chain is
# [NeckRotation] only (head tilts still apply rigidly; the patch must NOT
# be HeadWarped -- it is already a drawn turn). The ParamAngleX keyform
# parks the patch at the |X| = 0.55 placement (offset = T055(p) - T1(p)
# per vertex, identical at keys 0 and +/-0.55) so through the blend zone
# it tracks the head's average position and lands exactly on the fit at
# |X| = 1 (zero offset). Visibility is entirely ParamTurnArtL/R
# (opacityParam), driven by main.js's smoothstep ramps. The ParamAngleY
# keyform is the measured uniform nod translation at full turn.
def add_turn_art(id_, sprite_name, t1_key, t055_key, key_sign, opacity_param):
    (axy, _size, _crop) = SPRITES[sprite_name]
    x0, y0, x1, y1 = TURN_CROP
    s1, t1 = TURN_T[t1_key]; s55, t55 = TURN_T[t055_key]
    cols, rows = 12, 10
    positions, uvs, indices, off0 = [], [], [], []
    for j in range(rows + 1):
        for i in range(cols + 1):
            px = x0 + (x1 - x0) * i / cols
            py = y0 + (y1 - y0) * j / rows
            rx, ry = s1 * px + t1[0], s1 * py + t1[1]
            positions.append([round(rx, 1), round(ry, 1)])
            uvs.append([round(axy[0] + (px - x0), 1), round(axy[1] + (py - y0), 1)])
            off0.append([round((s55 - s1) * px + (t55[0] - t1[0]), 1),
                         round((s55 - s1) * py + (t55[1] - t1[1]), 1)])
    for j in range(rows):
        for i in range(cols):
            a = j * (cols + 1) + i; b = a + 1; c = a + cols + 1; d = c + 1
            indices += [a, b, d, a, d, c]
    n = len(positions)
    kfs = {"ParamAngleX": {str(0.55 * key_sign): off0,
                           str(1.0 * key_sign): zeros(positions),
                           "0": off0},
           "ParamAngleY": kf(positions, lambda x, y, k: (0.0, TURN_Y_DY * k), (-1, 0, 1))}
    drawables.append({"id": id_, "drawOrder": 40, "parentDeformer": ["NeckRotation"],
                      "positions": positions, "uvs": uvs, "indices": indices,
                      "opacity": 1, "opacityParam": opacity_param, "keyforms": kfs})
    return n
add_turn_art("TurnArtR", 'turnR', 'R1', 'R055', +1, "ParamTurnArtR")
add_turn_art("TurnArtL", 'turnL', 'L1', 'L055', -1, "ParamTurnArtL")

drawables.sort(key=lambda d: d["drawOrder"])

# ----------------------------------------------------------------------------
# 5. Deformers
# ----------------------------------------------------------------------------
def warp_rest(x0, y0, x1, y1, cols, rows):
    return [[round(x0 + (x1 - x0) * i / cols, 1), round(y0 + (y1 - y0) * j / rows, 1)]
            for j in range(rows + 1) for i in range(cols + 1)]

head_rest = warp_rest(90, 40, 910, 540, 6, 6)
def _turn_profile(x, y):
    """HeadWarp AngleX displacement at key +1, sculpted against the approved
    turn-correction portrait (face angled ~40 deg to frame-right).

    The old profile compressed the NEAR half 25% and stretched the far half
    8% -- backwards vs the portrait, where the near side stays wide (the
    near eye ended at 0.79x width while the art implies ~1.0x) and the far
    side foreshortens. New profile: uniform +14 shift, near half compresses
    only 6%, far half compresses 12% (the eye keyforms add the rest of the
    far-eye squash, landing the far/near eye width ratio on the art's
    ~0.51). The far horn now tucks IN (-29px at the spike) instead of
    sweeping outward. A jaw-band term adds up to +22px toward the turn
    side at the grid's bottom rows: in the portrait the chin/feature
    cluster migrates toward the far cheek, which a uniform shift cannot
    express (the chin previously lagged the eye midpoint by ~33px vs art).
    """
    dx = 14.0 + (0.06 * (500 - x) if x < 500 else -0.12 * (x - 500))
    t = min(1.0, max(0.0, (y - 360) / 180.0))
    dx += 22.0 * (t * t * (3 - 2 * t))
    return dx
def head_angle_x(x, y, k):
    if k == 0:
        return (0.0, 0.0)
    if k > 0:
        return (_turn_profile(x, y) * k, 0.0)
    return (-_turn_profile(1000 - x, y) * abs(k), 0.0)
def head_angle_y(x, y, k):
    if k == 0:
        return (0.0, 0.0)
    return (0.0, k * (4 + (540 - y) * 0.028))
head_warp = {"id": "HeadWarp", "type": "warp", "parent": None, "grid": [6, 6],
             "rest": head_rest,
             "keyforms": {"ParamAngleX": kf(head_rest, head_angle_x, (-1, 0, 1)),
                          "ParamAngleY": kf(head_rest, head_angle_y, (-1, 0, 1))}}
neck_rot = {"id": "NeckRotation", "type": "rotation", "parent": None,
            "pivot": [500, 470],
            "keyforms": {"ParamAngleZ": {"-1": -0.06, "0": 0, "1": 0.06}}}
body_rest = warp_rest(120, 420, 880, 1000, 3, 3)
def body_angle_x(x, y, k):
    return (k * 12.0 * (y - 420) / 580.0, 0.0)
def body_breath(x, y, k):
    if k == 0:
        return (0.0, 0.0)
    return (0.0, -1.5 * (y - 420) / 580.0)
# ParamAngleX follow: the torso leans into a head turn so the neck junction
# stays closed. Shift per warp row, as a fraction of the HeadWarp's 14px
# uniform shift: top row 45%, then ~20%, ~8%, bottom row 0.
_FOLLOW_KNOTS = [(420.0, 0.45), (613.3, 0.20), (806.7, 0.08), (1000.0, 0.0)]
def _follow_factor(y):
    if y <= _FOLLOW_KNOTS[0][0]:
        return _FOLLOW_KNOTS[0][1]
    for (y0, f0), (y1, f1) in zip(_FOLLOW_KNOTS, _FOLLOW_KNOTS[1:]):
        if y <= y1:
            return f0 + (f1 - f0) * (y - y0) / (y1 - y0)
    return 0.0
def body_follow_angle_x(x, y, k):
    return (14.0 * _follow_factor(y) * k, 0.0)
body_warp = {"id": "BodyWarp", "type": "warp", "parent": None, "grid": [3, 3],
             "rest": body_rest,
             "keyforms": {"ParamBodyAngleX": kf(body_rest, body_angle_x, (-1, 0, 1)),
                          "ParamBreath": kf(body_rest, body_breath, (0, 1)),
                          "ParamAngleX": kf(body_rest, body_follow_angle_x, (-1, 0, 1))}}

parameters = [
    {"id": "ParamAngleX", "min": -1, "max": 1, "default": 0},
    {"id": "ParamAngleY", "min": -1, "max": 1, "default": 0},
    {"id": "ParamAngleZ", "min": -1, "max": 1, "default": 0},
    {"id": "ParamEyeLOpen", "min": 0, "max": 1, "default": 1},
    {"id": "ParamEyeROpen", "min": 0, "max": 1, "default": 1},
    {"id": "ParamEyeBallX", "min": -1, "max": 1, "default": 0},
    {"id": "ParamEyeBallY", "min": -1, "max": 1, "default": 0},
    {"id": "ParamMouthOpenY", "min": 0, "max": 1, "default": 0},
    {"id": "ParamMouthForm", "min": -1, "max": 1, "default": 0},
    {"id": "ParamBreath", "min": 0, "max": 1, "default": 0},
    {"id": "ParamBodyAngleX", "min": -1, "max": 1, "default": 0},
    {"id": "ParamHairFront", "min": -1, "max": 1, "default": 0},
    {"id": "ParamHairSideL", "min": -1, "max": 1, "default": 0},
    {"id": "ParamHairSideR", "min": -1, "max": 1, "default": 0},
    {"id": "ParamTurnShadeL", "min": 0, "max": 1, "default": 0},
    {"id": "ParamTurnShadeR", "min": 0, "max": 1, "default": 0},
    {"id": "ParamBrowLY", "min": -1, "max": 1, "default": 0},
    {"id": "ParamBrowRY", "min": -1, "max": 1, "default": 0},
    {"id": "ParamBrowLAngle", "min": -1, "max": 1, "default": 0},
    {"id": "ParamBrowRAngle", "min": -1, "max": 1, "default": 0},
    {"id": "ParamBrowLForm", "min": -1, "max": 1, "default": 0},
    {"id": "ParamBrowRForm", "min": -1, "max": 1, "default": 0},
    {"id": "ParamEyeSmile", "min": 0, "max": 1, "default": 0},
    {"id": "ParamCheek", "min": 0, "max": 1, "default": 0},
    {"id": "ParamTurnArtL", "min": 0, "max": 1, "default": 0},
    {"id": "ParamTurnArtR", "min": 0, "max": 1, "default": 0},
]

model = {"atlas": {"file": "atlas.png", "width": ATLAS_W, "height": ATLAS_H},
         "parameters": parameters,
         "deformers": [head_warp, neck_rot, body_warp],
         "drawables": drawables}

# ----------------------------------------------------------------------------
# 5b. Structural validation + deformer-chain lint
# ----------------------------------------------------------------------------
param_ids = {p["id"] for p in parameters}
def _validate():
    errs = []
    for d in drawables:
        n = len(d["positions"])
        if len(d["uvs"]) != n:
            errs.append(f'{d["id"]}: uv count != vert count')
        if any(i < 0 or i >= n for i in d["indices"]):
            errs.append(f'{d["id"]}: index out of range')
        for pid, keys in d.get("keyforms", {}).items():
            if pid not in param_ids:
                errs.append(f'{d["id"]}: keyform for unknown param {pid}')
            for kv, offs in keys.items():
                if len(offs) != n:
                    errs.append(f'{d["id"]}: keyform {pid}@{kv} has {len(offs)} offsets, want {n}')
        if d.get("opacityParam") and d["opacityParam"] not in param_ids:
            errs.append(f'{d["id"]}: opacityParam {d["opacityParam"]} unknown')
    for dfn in model["deformers"]:
        if dfn["type"] == "warp":
            npts = (dfn["grid"][0] + 1) * (dfn["grid"][1] + 1)
            if len(dfn["rest"]) != npts:
                errs.append(f'{dfn["id"]}: rest has {len(dfn["rest"])} points, want {npts}')
            for pid, keys in dfn.get("keyforms", {}).items():
                for kv, offs in keys.items():
                    if len(offs) != npts:
                        errs.append(f'{dfn["id"]}: keyform {pid}@{kv} length mismatch')
    return errs
errs = _validate()
print("== structural validation ==")
print("  OK: all keyform lengths, indices, params consistent" if not errs
      else "  ERRORS:\n" + "\n".join("    " + e for e in errs))
assert not errs

def _bbox(d):
    xs = [p[0] for p in d["positions"]]; ys = [p[1] for p in d["positions"]]
    return min(xs), min(ys), max(xs), max(ys)
def _chain(d):
    c = d["parentDeformer"]
    return list(c) if isinstance(c, list) else [c]
print("== deformer chain lint ==")
for d in drawables:
    print(f"  {d['id']:12s} order={d['drawOrder']:3d} chain={_chain(d)}")
HEAD_REGION = (200, 0, 800, 560)   # x0, y0, x1, y1
_deformers_by_id = {dfn["id"]: dfn for dfn in model["deformers"]}
for d in drawables:
    x0, y0, x1, y1 = _bbox(d)
    if x0 < HEAD_REGION[2] and x1 > HEAD_REGION[0] and y0 < HEAD_REGION[3] and y1 > HEAD_REGION[1]:
        if "HeadWarp" not in _chain(d):
            kf = d.get("keyforms", {})
            warp_follow = any("ParamAngleX" in _deformers_by_id[c].get("keyforms", {})
                              for c in _chain(d) if c in _deformers_by_id
                              and _deformers_by_id[c]["type"] == "warp")
            if "ParamAngleX" in kf and "ParamAngleY" in kf:
                print(f"  NOTE {d['id']}: head-region drawable without HeadWarp, "
                      f"compensated by its own ParamAngleX/ParamAngleY keyforms (by design)")
            elif warp_follow:
                print(f"  NOTE {d['id']}: torso drawable reaching into the head-region box; "
                      f"its warp carries a ParamAngleX follow keyform (by design)")
            else:
                print(f"  !! WARN {d['id']}: head-region drawable lacks HeadWarp "
                      f"and has no compensating AngleX/AngleY keyforms")
for i, a in enumerate(drawables):
    for b in drawables[i + 1:]:
        ax0, ay0, ax1, ay1 = _bbox(a); bx0, by0, bx1, by1 = _bbox(b)
        ox = max(0.0, min(ax1, bx1) - max(ax0, bx0))
        oy = max(0.0, min(ay1, by1) - max(ay0, by0))
        inter = ox * oy
        smaller = min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0))
        if smaller > 0 and inter / smaller > 0.30 and _chain(a) != _chain(b):
            print(f"  .. chain-boundary pair: {a['id']} {_chain(a)} vs {b['id']} {_chain(b)} "
                  f"(bbox overlap {100 * inter / smaller:.0f}% of smaller)")

with open(os.path.join(HERE, 'model.json'), 'w') as f:
    json.dump(model, f)

# ----------------------------------------------------------------------------
# 6. Verification previews
# ----------------------------------------------------------------------------
atlas_img = Image.open(os.path.join(HERE, 'atlas.png')).convert('RGBA')
canvas = Image.new('RGBA', (S, S), (230, 236, 245, 255))
for d in drawables:
    pos, uvs, idx = d["positions"], d["uvs"], d["indices"]
    # source layer in model space: sample atlas through uv mapping.
    # Region drawables: uv == position over the figure -> source is atlas(0..1000).
    # Sprites: build from the sprite rect resized onto its on-face box.
    layer = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    us = [u[0] for u in uvs]; vs = [u[1] for u in uvs]
    xs = [p[0] for p in pos]; ys = [p[1] for p in pos]
    if max(us) <= 1000 and max(vs) <= 1000 and min(us) >= 0 and min(vs) >= 0 and \
       all(abs(u[0] - p[0]) < 0.2 and abs(u[1] - p[1]) < 0.2 for u, p in zip(uvs, pos)):
        src = atlas_img.crop((0, 0, 1000, 1000))
        layer = src.copy()
    else:
        rect = atlas_img.crop((int(min(us)), int(min(vs)), int(max(us)) + 1, int(max(vs)) + 1))
        rect = rect.resize((int(max(xs) - min(xs)) or 1, int(max(ys) - min(ys)) or 1))
        layer.alpha_composite(rect, (int(min(xs)), int(min(ys))))
    # mask = rasterized triangles (opacityParam drawables are invisible at rest)
    if d.get("opacityParam"):
        continue
    m = Image.new('L', (S, S), 0)
    md2 = ImageDraw.Draw(m)
    for t in range(0, len(idx), 3):
        md2.polygon([tuple(pos[idx[t]]), tuple(pos[idx[t + 1]]), tuple(pos[idx[t + 2]])], fill=255)
    la = np.array(layer)
    la[:, :, 3] = (la[:, :, 3].astype(int) * (np.array(m).astype(int) / 255)).astype(np.uint8)
    canvas.alpha_composite(Image.fromarray(la))
canvas.convert('RGB').save(os.path.join(HERE, 'preview_rest.png'))

wf = orig.convert('RGB').copy()
wd = ImageDraw.Draw(wf)
palette = [(255, 60, 60), (60, 200, 60), (60, 120, 255), (255, 170, 0), (200, 60, 255)]
for n, d in enumerate(drawables):
    col = palette[n % len(palette)]
    pos, idx = d["positions"], d["indices"]
    for t in range(0, len(idx), 3):
        pts = [tuple(pos[idx[t]]), tuple(pos[idx[t + 1]]), tuple(pos[idx[t + 2]])]
        wd.line([pts[0], pts[1], pts[2], pts[0]], fill=col, width=1)
wf.save(os.path.join(HERE, 'preview_wireframe.png'))

total_v = sum(len(d["positions"]) for d in drawables)
total_t = sum(len(d["indices"]) // 3 for d in drawables)
print(f"drawables: {len(drawables)}")
for d in drawables:
    print(f"  {d['id']:12s} order={d['drawOrder']:3d} verts={len(d['positions']):4d} tris={len(d['indices'])//3:4d}")
print(f"total verts={total_v} tris={total_t}")
print(f"atlas: {ATLAS_W}x{ATLAS_H}")
