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
S = 1000
ATLAS_W, ATLAS_H = 1600, 1200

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

figure_bgr = cv2.inpaint(cv2.cvtColor(np.array(orig), cv2.COLOR_RGB2BGR),
                         mask, 5, cv2.INPAINT_TELEA)
figure = Image.fromarray(cv2.cvtColor(figure_bgr, cv2.COLOR_BGR2RGB))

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
BODY_POLY = [(458, 363), (398, 424), (338, 470), (262, 512), (228, 556),
             (212, 748), (204, 1000), (806, 1000), (796, 748), (782, 556),
             (748, 512), (664, 470), (602, 424), (542, 363)]
NECK_POLY = [(460, 350), (542, 350), (550, 492), (452, 492)]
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
            s = (cx - x) * 0.45 + (-8.0 if side == 'R' else 8.0)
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
               angle_kf_fn=None):
    (axy, size, box) = SPRITES[sprite_name]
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

# HairBack + Body (BodyWarp)
add_region_artfit("HairBack", 5, ["BodyWarp"], HAIRBACK_POLY, pitch=26.0)
def breath_fn(x, y, k):
    if k == 0:
        return (0.0, 0.0)
    fy = max(0.0, 1 - abs(y - 560) / 170)
    fx = max(0.0, 1 - abs(x - 500) / 230)
    return (0.0, -4.0 * fy * fx)
add_region("Body", 10, ["BodyWarp"], (204, 360, 806, 1000), 46, BODY_POLY,
           keyform_fn=lambda pos: {"ParamBreath": kf(pos, breath_fn, (0, 1))})

# Neck (NeckRotation only)
add_region("Neck", 15, ["NeckRotation"], (452, 350, 550, 492), 22, NECK_POLY)

# HeadBase (HeadWarp + NeckRotation) -- dense art-fitted mesh so the horn
# spikes and hair silhouette survive combined AngleX+AngleZ tilts.
add_region_artfit("HeadBase", 20, HEAD_CHAIN, HEAD_POLY, pitch=24.0)

# Eyes / iris / lids / mouth
add_sprite("EyeWhiteL", 22, 'eyeL',
           angle_kf_fn=lambda pos: eye_angle_kf(pos, 438, 'L'))
add_sprite("EyeWhiteR", 22, 'eyeR',
           angle_kf_fn=lambda pos: eye_angle_kf(pos, 566, 'R'))
def eyeball_kfs(positions):
    return {
        "ParamEyeBallX": kf(positions, lambda x, y, k: (6.0 * k, 0.0), (-1, 0, 1)),
        "ParamEyeBallY": kf(positions, lambda x, y, k: (0.0, 4.0 * k), (-1, 0, 1)),
    }
for id_, spr, side in [("IrisL", 'irisL', 'L'), ("IrisR", 'irisR', 'R')]:
    (axy, size, box) = SPRITES[spr]
    positions, uvs, indices = grid_mesh_sprite(box, axy, size)
    kfs = {"ParamAngleX": eye_angle_kf(positions, (box[0] + box[2]) / 2, side)}
    kfs.update(eyeball_kfs(positions))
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
    positions, uvs, indices = grid_mesh_sprite(box, axy, size)
    kfs = {"ParamAngleX": eye_angle_kf(positions, (box[0] + box[2]) / 2, side)}
    kfs.update(lid_kfs(positions, param))
    drawables.append({"id": id_, "drawOrder": 24, "parentDeformer": HEAD_CHAIN,
                      "positions": positions, "uvs": uvs, "indices": indices,
                      "opacity": 1, "keyforms": kfs})

add_sprite("MouthInside", 25, 'mouthInside', opacity_param="ParamMouthOpenY")

# Mouth with MouthOpenY + MouthForm keyforms
(axy, size, box) = SPRITES['mouth']
mpos, muvs, midx = grid_mesh_sprite(box, axy, size)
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
    cf = (x - mx0) / (mx1 - mx0)
    cw = abs(cf * 2 - 1) ** 2          # 1 at corners, 0 at centre
    rf = (y - my0) / (my1 - my0)
    return (0.0, -4.0 * k * cw * (0.35 + 0.65 * rf))
mouth_kfs = {"ParamAngleX": feature_angle_kf(mpos),
             "ParamMouthOpenY": kf(mpos, mouth_open_fn, (0, 1)),
             "ParamMouthForm": kf(mpos, mouth_form_fn, (-1, 0, 1))}
drawables.append({"id": "Mouth", "drawOrder": 26, "parentDeformer": HEAD_CHAIN,
                  "positions": mpos, "uvs": muvs, "indices": midx,
                  "opacity": 1, "keyforms": mouth_kfs})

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

drawables.sort(key=lambda d: d["drawOrder"])

# ----------------------------------------------------------------------------
# 5. Deformers
# ----------------------------------------------------------------------------
def warp_rest(x0, y0, x1, y1, cols, rows):
    return [[round(x0 + (x1 - x0) * i / cols, 1), round(y0 + (y1 - y0) * j / rows, 1)]
            for j in range(rows + 1) for i in range(cols + 1)]

head_rest = warp_rest(90, 40, 910, 540, 6, 6)
def head_angle_x(x, y, k):
    # Gentler turn than the original 4x4 rig: +14px shift (was +18), far-side
    # compression 25% (was 35%), near-side stretch 8% (was 10%). The denser
    # 6x6-cell grid also distributes the deformation over more control points.
    if k == 0:
        return (0.0, 0.0)
    if k > 0:
        dx = 14 + (0.08 * (x - 500) if x >= 500 else -0.25 * (x - 500))
    else:
        # mirror of +1 about x=500
        mx = 1000 - x
        dx = -(14 + (0.08 * (mx - 500) if mx >= 500 else -0.25 * (mx - 500)))
    return (dx * abs(k), 0.0)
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
]

model = {"atlas": {"file": "atlas.png", "width": ATLAS_W, "height": ATLAS_H},
         "parameters": parameters,
         "deformers": [head_warp, neck_rot, body_warp],
         "drawables": drawables}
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
