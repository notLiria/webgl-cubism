# webgl-cubism

A miniature Live2D Cubism-style runtime in WebGL2, written from scratch —
ArtMeshes, parameters with per-vertex keyform blending, warp and rotation
deformers, and pendulum physics — plus a rigged model of Leah (from
*EXP Is Golden / Ougon no Keikenchi*) built from a single illustration.

![Rest pose](preview_rest.jpg)
![Mesh wireframe](preview_wireframe.jpg)

## Run it

Serve the folder statically and open `index.html`:

```bash
python3 -m http.server 8000
# http://localhost:8000
```

Move the pointer over her: the head turns through the warp deformer, the neck
rotation deformer keeps head and body connected, irises track, hair swings on
pendulum physics. She blinks and breathes on her own. Buttons: Talk
(ParamMouthOpenY), expressions (Happy / Amused / Sleepy / Focused), Physics
toggle.

## How it works

- `engine.js` — the runtime. `CubismWeb.load(gl, modelJson, atlasImage)`,
  `model.setParam(id, value)`, `model.update(dt)`, `model.draw()`, and
  `CubismWeb.makePendulum({stiffness, damping, mass})`. Keyform offsets are
  interpolated between keys and added per vertex; deformers apply after
  (warp first, then rotation), like Cubism.
- `model.json` — the model: 15 drawables, 1055 vertices, 14 parameters
  (ParamAngleX/Y/Z, ParamEyeLOpen/ROpen, ParamEyeBallX/Y, ParamMouthOpenY,
  ParamMouthForm, ParamBreath, ParamBodyAngleX, ParamHairFront,
  ParamHairSideL/R), 3 deformers (HeadWarp 4×4, NeckRotation, BodyWarp).
- `atlas.webp` — texture atlas: the feature-inpainted figure plus feature
  sprites (eye bases, irises, lids, mouth, bangs) in the margins, Cubism-style.
- `build_model.py` — regenerates `model.json` + the atlas from the source
  illustration (region polygon meshes, inpainting, keyform authoring).
- `SPEC.md` — the model format and engine contract the parts were built to.
- `main.js` — tracking, idle motion, blink state machine, talk, expressions,
  physics wiring.

## Honest limitations

This is an auto-generated rig, not a hand-tuned commercial Cubism model:
deformation is clean at rest and at moderate angles, but extreme poses
(full ±1 head turn) show artifacts at the neck/collar junction and around
the horns, where the coarse 4×4 warp grid and silhouette triangles stretch.
A production model would use denser, art-fitted meshes and hand-drawn
keyforms.

## Legacy

`legacy/leah-webgl-v2.html` — the earlier flat-layer Canvas version, kept for
reference. (The even earlier parts-catalog version was scrapped; assembling a
face from a parts catalog does not work, which is why this repo exists.)
