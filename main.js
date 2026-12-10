'use strict';
/*
 * Leah Cubism-Web — page / interaction driver (see SPEC.md).
 *
 * Loads model.json + the atlas, creates the model through the engine
 * (CubismWeb.load), then runs the animation loop: pointer tracking,
 * idle motion, blink state machine, talk, expressions and pendulum
 * hair physics, writing everything into model parameters each frame.
 */

(function () {
  var canvas = document.getElementById('stage');
  var statusEl = document.getElementById('status');
  var fallbackEl = document.getElementById('fallback');
  var talkBtn = document.getElementById('talkBtn');
  var physicsBtn = document.getElementById('physicsBtn');
  var exprBtns = Array.prototype.slice.call(document.querySelectorAll('.expr'));

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }
  function smoothstep(v) { v = clamp(v, 0, 1); return v * v * (3 - 2 * v); }
  // Exponential damping: value approaches target with rate k per second.
  function damp(cur, target, k, dt) { return cur + (target - cur) * (1 - Math.exp(-k * dt)); }

  var gl = canvas.getContext('webgl2');
  if (!gl) {
    fallbackEl.style.display = 'block';
    canvas.style.display = 'none';
    statusEl.textContent = '';
    talkBtn.disabled = true;
    physicsBtn.disabled = true;
    exprBtns.forEach(function (b) { b.disabled = true; });
    return;
  }

  // ---------------------------------------------------------------- state
  var pointer = { x: 0, y: 0 };          // target AngleX / AngleY, [-1, 1]
  var lastPointerMove = -10;             // seconds (anim clock)
  var angle = { x: 0, y: 0 };            // smoothed AngleX / AngleY
  var prevAngleX = 0;
  var angleXVel = 0;                     // smoothed AngleX velocity /s

  var talking = false;
  var mouthOpen = 0;

  // Expression presets. The first group of fields are damped model
  // parameters (see exprCur below); eyeCap / angleYDroop / blinkScale act
  // on the blink machine and head targets directly, as before.
  var EXPRESSIONS = {
    neutral: { mouthForm: 0.0,  eyeSmile: 0.0, cheek: 0.0,
               browLY: 0.0,   browRY: 0.0,
               browLAngle: 0.0, browRAngle: 0.0,
               browLForm: 0.0,  browRForm: 0.0,
               eyeCap: 1.0,  angleYDroop: 0.0,  blinkScale: 1.0 },
    happy:   { mouthForm: 0.85, eyeSmile: 0.7, cheek: 0.55,
               browLY: 0.45,  browRY: 0.45,
               browLAngle: 0.0, browRAngle: 0.0,
               browLForm: 0.0,  browRForm: 0.0,
               eyeCap: 1.0,  angleYDroop: 0.0,  blinkScale: 1.0 },
    amused:  { mouthForm: 0.9,  eyeSmile: 0.3, cheek: 0.25,
               browLY: 0.0,   browRY: 0.0,
               browLAngle: 0.3, browRAngle: -0.15,
               browLForm: 0.0,  browRForm: 0.0,
               eyeCap: 0.8,  angleYDroop: 0.0,  blinkScale: 1.0 },
    sleepy:  { mouthForm: -0.15, eyeSmile: 0.0, cheek: 0.1,
               browLY: -0.3,  browRY: -0.3,
               browLAngle: 0.0, browRAngle: 0.0,
               browLForm: 0.0,  browRForm: 0.0,
               eyeCap: 0.35, angleYDroop: 0.15, blinkScale: 1.35 },
    focused: { mouthForm: -0.3, eyeSmile: 0.0, cheek: 0.0,
               browLY: -0.55, browRY: -0.55,
               browLAngle: 0.0, browRAngle: 0.0,
               browLForm: -0.7, browRForm: -0.7,
               eyeCap: 0.93, angleYDroop: 0.0,  blinkScale: 1.45 }
  };
  var expression = EXPRESSIONS.neutral;   // power-on default: Neutral
  // Damped expression channels -> model parameters of the same shape.
  var exprCur = { mouthForm: 0, eyeSmile: 0, cheek: 0,
                  browLY: 0, browRY: 0, browLAngle: 0, browRAngle: 0,
                  browLForm: 0, browRForm: 0 };
  var EXPR_CHANNELS = Object.keys(exprCur);
  var EXPR_PARAM = { mouthForm: 'ParamMouthForm', eyeSmile: 'ParamEyeSmile',
                     cheek: 'ParamCheek',
                     browLY: 'ParamBrowLY', browRY: 'ParamBrowRY',
                     browLAngle: 'ParamBrowLAngle', browRAngle: 'ParamBrowRAngle',
                     browLForm: 'ParamBrowLForm', browRForm: 'ParamBrowRForm' };

  var physicsOn = true;
  var physicsGain = 1;                   // eased 0..1 by the toggle

  // Blink state machine: wait -> closing -> hold -> opening -> wait ...
  var blink = { phase: 'wait', t: 0, next: 2.8, open: 1 };

  // ------------------------------------------------------------- controls
  canvas.addEventListener('pointermove', function (e) {
    var r = canvas.getBoundingClientRect();
    pointer.x = clamp(((e.clientX - r.left) / r.width) * 2 - 1, -1, 1);
    pointer.y = clamp(((e.clientY - r.top) / r.height) * 2 - 1, -1, 1);
    lastPointerMove = animTime;
  });
  canvas.addEventListener('pointerleave', function () {
    pointer.x = 0;
    pointer.y = 0;
  });

  talkBtn.addEventListener('click', function () {
    talking = !talking;
    talkBtn.classList.toggle('on', talking);
  });

  physicsBtn.addEventListener('click', function () {
    physicsOn = !physicsOn;
    physicsBtn.classList.toggle('on', physicsOn);
  });

  // Power-on state is Neutral, which has no button: clear any preset
  // highlight baked into the markup.
  exprBtns.forEach(function (b) { b.classList.remove('on'); });
  exprBtns.forEach(function (btn) {
    btn.addEventListener('click', function () {
      exprBtns.forEach(function (b) { b.classList.toggle('on', b === btn); });
      expression = EXPRESSIONS[btn.getAttribute('data-expr')] || EXPRESSIONS.neutral;
    });
  });

  // ---------------------------------------------------------------- load
  var model = null;
  var pendFront = null, pendSideL = null, pendSideR = null;

  function loadImage(src) {
    return new Promise(function (resolve, reject) {
      var img = new Image();
      img.onload = function () { resolve(img); };
      img.onerror = function () { reject(new Error('failed to load ' + src)); };
      img.src = src;
    });
  }

  fetch('model.json')
    .then(function (res) {
      if (!res.ok) throw new Error('model.json: HTTP ' + res.status);
      return res.json();
    })
    .then(function (modelJson) {
      var atlasFile = window.ATLAS_DATA_URL || (modelJson.atlas && modelJson.atlas.file) || 'atlas.png';
      return loadImage(atlasFile).then(function (atlasImage) {
        return { modelJson: modelJson, atlasImage: atlasImage };
      });
    })
    .then(function (assets) {
      model = CubismWeb.load(gl, assets.modelJson, assets.atlasImage);
      pendFront = CubismWeb.makePendulum({ stiffness: 30, damping: 0.6, mass: 1 });
      pendSideL = CubismWeb.makePendulum({ stiffness: 22, damping: 0.5, mass: 1 });
      pendSideR = CubismWeb.makePendulum({ stiffness: 22, damping: 0.5, mass: 1 });
      statusEl.textContent = '';
      requestAnimationFrame(loop);
    })
    .catch(function (err) {
      statusEl.textContent = 'Could not load the model: ' + err.message;
    });

  // ---------------------------------------------------------------- loop
  var animTime = 0;
  var lastStamp = null;

  function loop(stamp) {
    requestAnimationFrame(loop);
    if (lastStamp === null) lastStamp = stamp;
    var dt = (stamp - lastStamp) / 1000;
    lastStamp = stamp;
    if (dt <= 0) dt = 0.0001;
    if (dt > 0.05) dt = 0.05;            // fixed timestep clamp
    animTime += dt;
    var t = animTime;

    // --- head angles: pointer target + idle sway + expression droop
    var idleFor = t - lastPointerMove;
    var targetX = pointer.x;
    var targetY = pointer.y;
    if (idleFor > 3) targetX += Math.sin(t * 0.8) * 0.05;
    targetY = clamp(targetY + expression.angleYDroop, -1, 1);

    angle.x = damp(angle.x, targetX, 6, dt);
    angle.y = damp(angle.y, targetY, 6, dt);

    // AngleX velocity (for physics), lightly smoothed
    var rawVel = (angle.x - prevAngleX) / dt;
    prevAngleX = angle.x;
    angleXVel = damp(angleXVel, rawVel, 10, dt);

    // --- talk: mouth oscillation + tiny head bob
    var mouthTarget = 0;
    if (talking) {
      mouthTarget = Math.abs(Math.sin(t * 11));
      angle.y = clamp(angle.y + Math.sin(t * 11) * 0.02, -1, 1);
    }
    mouthOpen = damp(mouthOpen, mouthTarget, talking ? 18 : 8, dt);

    // --- blink state machine
    blink.t += dt;
    if (blink.phase === 'wait') {
      blink.open = 1;
      if (blink.t >= blink.next) { blink.phase = 'closing'; blink.t = 0; }
    } else if (blink.phase === 'closing') {
      blink.open = clamp(1 - blink.t / 0.08, 0, 1);
      if (blink.t >= 0.08) { blink.phase = 'hold'; blink.t = 0; }
    } else if (blink.phase === 'hold') {
      blink.open = 0;
      if (blink.t >= 0.04) { blink.phase = 'opening'; blink.t = 0; }
    } else { // opening
      blink.open = clamp(blink.t / 0.14, 0, 1);
      if (blink.t >= 0.14) {
        blink.phase = 'wait';
        blink.t = 0;
        blink.next = (2.4 + Math.random() * 2.1) * expression.blinkScale;
      }
    }
    var eyeOpen = blink.open * expression.eyeCap;

    // --- expression channels, smoothed (Talk drives MouthOpenY only and
    // leaves these alone, so it never fights the current MouthForm)
    EXPR_CHANNELS.forEach(function (ch) {
      exprCur[ch] = damp(exprCur[ch], expression[ch], 5, dt);
    });

    // --- hair physics: pendulums fed by head velocity + gentle idle wind
    physicsGain = damp(physicsGain, physicsOn ? 1 : 0, 4, dt);
    var wind = Math.sin(t * 1.7) * 0.12 + Math.sin(t * 0.9 + 1.3) * 0.06;
    var drive = angleXVel * 0.6 + wind;
    pendFront.update(dt, drive);
    pendSideR.update(dt, drive);
    pendSideL.update(dt, -drive);        // mirrored input for the left lock
    var hairFront = clamp(pendFront.value, -1, 1) * physicsGain;
    var hairSideR = clamp(pendSideR.value, -1, 1) * physicsGain;
    var hairSideL = clamp(pendSideL.value, -1, 1) * physicsGain;

    // --- write parameters
    model.setParam('ParamAngleX', clamp(angle.x, -1, 1));
    model.setParam('ParamAngleY', clamp(angle.y, -1, 1));
    model.setParam('ParamAngleZ', clamp(-angle.x * 0.25, -1, 1));
    model.setParam('ParamEyeLOpen', eyeOpen);
    model.setParam('ParamEyeROpen', eyeOpen);
    model.setParam('ParamEyeBallX', clamp(angle.x * 0.8, -1, 1));
    model.setParam('ParamEyeBallY', clamp(angle.y * 0.6, -1, 1));
    model.setParam('ParamMouthOpenY', clamp(mouthOpen, 0, 1));
    EXPR_CHANNELS.forEach(function (ch) {
      var p = EXPR_PARAM[ch];
      var lo = (p === 'ParamEyeSmile' || p === 'ParamCheek') ? 0 : -1;
      model.setParam(p, clamp(exprCur[ch], lo, 1));
    });
    // Turn shading: ramp the far-side shade patches with the turn amount.
    model.setParam('ParamTurnShadeR', Math.pow(Math.max(0, angle.x), 1.3));
    model.setParam('ParamTurnShadeL', Math.pow(Math.max(0, -angle.x), 1.3));
    // Turn art: crossfade to the drawn 3/4 head across the deep-turn zone.
    model.setParam('ParamTurnArtR', smoothstep((angle.x - 0.55) / 0.4));
    model.setParam('ParamTurnArtL', smoothstep((-angle.x - 0.55) / 0.4));
    model.setParam('ParamBreath', (Math.sin(t * 1.25) + 1) / 2);
    model.setParam('ParamBodyAngleX', clamp(Math.sin(t * 0.5) * 0.15 + angle.x * 0.3, -1, 1));
    model.setParam('ParamHairFront', hairFront);
    model.setParam('ParamHairSideL', hairSideL);
    model.setParam('ParamHairSideR', hairSideR);

    model.update(dt);
    model.draw();
  }
})();
