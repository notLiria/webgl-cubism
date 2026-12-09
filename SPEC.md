# Leah Cubism-Web — SPEC (v1)

Goal: a real miniature Live2D Cubism-style runtime in WebGL2: textured triangle
meshes (ArtMeshes), parameters with per-vertex keyform blending, warp +
rotation deformers, pendulum physics for hair, idle/tracking motion.
NOT a layer compositor. One shared texture atlas.

## Coordinates
- Model space: 1000 x 1000, origin top-left, y down. The figure art occupies
  model space directly.
- Atlas: PNG, size reported in model.json (`atlas.width/height`). Figure art
  (feature-inpainted) sits at atlas (0,0) at 1000x1000 scale. Feature sprites
  (eyes, iris, mouth, lids, bangs) live in atlas margin areas; each drawable's
  UVs point at its sprite or at its figure region.
- WebGL: clip = (x/500 - 1, 1 - y/500). Texture v = atlas_y / atlas_height
  (flip handled in shader by using uv directly with UNPACK_FLIP_Y off and
  v = 1 - uv.y — engine author: pick one convention and be consistent;
  document it in engine.js header).

## model.json schema
{
  "atlas": {"file": "atlas.png", "width": W, "height": H},
  "parameters": [
    {"id":"ParamAngleX","min":-1,"max":1,"default":0},
    ... full list below
  ],
  "deformers": [
    {"id":"HeadWarp","type":"warp","parent":null,
     "grid":[cols,rows],                      // control points, (cols+1)x(rows+1)
     "rest":[[x,y],...],                      // model-space control points
     "keyforms":{"ParamAngleX":{-1:[[dx,dy],...], 0:[[0,0],...], 1:[[dx,dy],...]},
                 "ParamAngleY":{...}}},
    {"id":"NeckRotation","type":"rotation","parent":null,"pivot":[500,470],
     "keyforms":{"ParamAngleZ":{-1:-0.06, 0:0, 1:0.06}}}   // radians
  ],
  "drawables": [
    {"id":"Body","drawOrder":10,"parentDeformer":"BodyWarp"|null,
     "positions":[[x,y],...],                 // rest model-space verts
     "uvs":[[u,v],...],                       // atlas px coords (engine normalizes)
     "indices":[...],
     "opacity":1,
     "keyforms":{"ParamBreath":{0:[[dx,dy],...],1:[[dx,dy],...]}, ...}}
  ]
}
Keyform semantics (Cubism-like): for each parameter, keyforms are defined at
sorted key values; runtime linearly interpolates the per-vertex offsets
between the two surrounding keys and ADDS contributions of all parameters.
Missing keyform for a param = zero offset. Warp deformer: drawable verts are
mapped through the warp grid (bilinear interpolation over the grid cells)
AFTER the drawable's own keyform offsets; the warp's control points are
themselves keyformed by parameters the same way. Rotation deformer rotates
verts around pivot by the interpolated angle, applied after warp if both
(keep parent chains simple: at most one warp + one rotation per drawable,
warp first).

## Parameters (id, range)
ParamAngleX [-1,1], ParamAngleY [-1,1], ParamAngleZ [-1,1],
ParamEyeLOpen [0,1] default 1, ParamEyeROpen [0,1] default 1,
ParamEyeBallX [-1,1], ParamEyeBallY [-1,1],
ParamMouthOpenY [0,1], ParamMouthForm [-1,1] default 0,
ParamBreath [0,1], ParamBodyAngleX [-1,1],
ParamHairFront [ -1,1] (physics out), ParamHairSideL [-1,1] (physics out),
ParamHairSideR [-1,1] (physics out), ParamBustY [0,1] optional skip.

## Drawables (id, drawOrder, deformer parent, notes)
 5 HairBack        parent BodyWarp — long hair behind torso, grid mesh over its polygon
10 Body            parent BodyWarp — torso/dress/arms; ParamBreath keyform (chest rise)
15 Neck            parent HeadWarp? no — parent NeckRotation
20 HeadBase        parent HeadWarp — face+ears+horns+side hair mass; texture = inpainted face (no eyes/mouth), forehead inpainted under bangs
22 EyeWhiteL/R     parent HeadWarp — eye base (white+lash) sprites
23 IrisL/R         parent HeadWarp — iris sprites, offset by ParamEyeBallX/Y (small, ±6px), clipped not required
24 LidL/R          parent HeadWarp — eyelid sprites; keyform: EyeOpen param moves lid verts (open: lid up/hidden; closed: lid covers eye) — implement as vertex offsets at keys 0 and 1
25 MouthInside     parent HeadWarp — dark mouth interior sprite, opacity = ParamMouthOpenY (model.json: "opacityParam")
26 Mouth           parent HeadWarp — mouth line sprite; keyforms for MouthOpenY (verts stretch down) and MouthForm (corners up/down)
30 Bangs           parent HeadWarp — fringe sprite (cut from original); keyform ParamHairFront: rotate-ish offsets (bottom row swings)
35 SideHairL       parent HeadWarp — front lock over shoulder; keyform ParamHairSideL (bottom verts swing)
36 SideHairR       parent HeadWarp — mirror
40 BraceletL/R     parent BodyWarp — optional, may fold into Body
Deformers: HeadWarp (grid 4x4 over x 90..910, y 40..540), NeckRotation
(pivot 500,470, carries HeadWarp children? — simplify: drawables list both:
apply HeadWarp then NeckRotation when parentDeformer chain = ["HeadWarp","NeckRotation"]),
BodyWarp (grid 3x3 over x 120..880, y 420..1000, keyformed by ParamBodyAngleX and ParamBreath slight).

## Physics (engine or main)
Pendulum chains: input = ParamAngleX velocity + head rotation; each chain:
angle state with spring k, damping c, gravity return; outputs ParamHairFront
(1 segment), ParamHairSideL/R (driven by 2-segment chain, output = tip angle).
Cubism-physics style: normalize input, integrate at fixed dt, clamp output.

## Engine API (engine.js, plain script, global `CubismWeb`)
CubismWeb.load(gl, modelJson, atlasImage) -> model
model.setParam(id, value), model.getParam(id)
model.update(dtSeconds)   // evaluates keyforms, deformers, writes vertex buffers
model.draw()              // draws all drawables in drawOrder with blending
Engine must use WebGL2, one program (pos+uv, uniform opacity), dynamic buffers.

## Page (index.html + main.js)
Canvas 1000x1000 responsive; loads model.json + atlas.png from same folder.
Pointer tracking -> target AngleX/Y (±1), smoothed (Cubism-style damping);
idle: Breath = (sin(t*1.3)+1)/2, blink state machine (close 80ms, open 120ms,
every 2.4–4.5s) driving EyeOpen params; Talk button -> MouthOpenY oscillation
+ slight head bob; expression buttons set target param sets (Happy: MouthForm
0.6; Amused: MouthForm 1, EyeOpen cap 0.7; Sleepy: EyeOpen cap 0.35,
AngleY 0.15); physics drives Hair params from AngleX motion.
Fallback message if WebGL2 unavailable.
