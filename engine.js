/*
 * CubismWeb — a miniature Live2D Cubism-style runtime for WebGL2.
 * Plain script, no modules. Exposes the global `CubismWeb`.
 * Implements SPEC.md v1: ArtMesh drawables with per-vertex keyform blending,
 * warp (bilinear grid) + rotation deformers, draw-order rendering with
 * normal alpha blending, and a Cubism-physics-style pendulum helper.
 *
 * TEXTURE / UV CONVENTION (chosen once, used consistently):
 *   - The atlas PNG rows are top-down (row 0 = top of image).
 *   - The texture is uploaded exactly as-is with
 *     gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false).
 *   - Drawable UVs in model.json are atlas PIXEL coordinates with (0,0) at
 *     the TOP-LEFT of the atlas. The engine normalizes them at load time:
 *         uv_norm = (u / atlas.width, v / atlas.height)
 *     so uv_norm.y = 0 is the TOP of the atlas.
 *   - WebGL samples textures bottom-up, so the vertex shader flips the
 *     normalized v used as-is: vUv = uv_norm (image top row is at v=0).
 *   Net effect: uv (0,0) samples the atlas top-left texel. Do not flip
 *   anywhere else.
 *
 * MODEL SPACE: 1000x1000, origin top-left, y down.
 *   clip = (x/500 - 1, 1 - y/500)   (done in the vertex shader)
 */
(function (global) {
  'use strict';

  // ---------------------------------------------------------------- utils

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

  // Parse a keyform table { "<key>": data, ... } into a sorted array
  // [{ k: Number, data: <raw json data> }, ...]. Keys arrive as strings.
  function parseKeyTable(table) {
    if (!table) return null;
    var out = [];
    for (var ks in table) {
      if (!Object.prototype.hasOwnProperty.call(table, ks)) continue;
      var k = parseFloat(ks);
      if (!isFinite(k)) continue;
      out.push({ k: k, data: table[ks] });
    }
    out.sort(function (a, b) { return a.k - b.k; });
    return out.length ? out : null;
  }

  // Find surrounding keys for value v in sorted entries.
  // Returns [entryA, entryB, t] with t in [0,1]; entryA === entryB at ends.
  function surround(entries, v) {
    var n = entries.length;
    if (v <= entries[0].k) return [entries[0], entries[0], 0];
    if (v >= entries[n - 1].k) return [entries[n - 1], entries[n - 1], 0];
    for (var i = 0; i < n - 1; i++) {
      var a = entries[i], b = entries[i + 1];
      if (v >= a.k && v <= b.k) {
        var span = b.k - a.k;
        return [a, b, span > 0 ? (v - a.k) / span : 0];
      }
    }
    return [entries[n - 1], entries[n - 1], 0];
  }

  // Flatten [[x,y],...] json into a Float32Array [x,y,x,y,...].
  function flattenPairs(list) {
    var out = new Float32Array(list.length * 2);
    for (var i = 0; i < list.length; i++) {
      out[i * 2] = list[i][0];
      out[i * 2 + 1] = list[i][1];
    }
    return out;
  }

  // ------------------------------------------------------------ keyforms

  // A per-vertex-offset keyform set for one target (drawable or warp):
  // { paramId: [ {k, offsets:Float32Array}, ... ] } with count = vertCount.
  function parseOffsetKeyforms(keyformsJson, vertCount) {
    var out = [];
    if (!keyformsJson) return out;
    for (var pid in keyformsJson) {
      if (!Object.prototype.hasOwnProperty.call(keyformsJson, pid)) continue;
      var entries = parseKeyTable(keyformsJson[pid]);
      if (!entries) continue;
      var parsed = [];
      for (var i = 0; i < entries.length; i++) {
        var flat = flattenPairs(entries[i].data);
        // Tolerate short/missing data: pad with zeros to vertCount*2.
        if (flat.length < vertCount * 2) {
          var padded = new Float32Array(vertCount * 2);
          padded.set(flat);
          flat = padded;
        }
        parsed.push({ k: entries[i].k, offsets: flat });
      }
      out.push({ param: pid, entries: parsed });
    }
    return out;
  }

  // Add the interpolated offsets of one offset-keyform set into acc[]
  // (length vertCount*2), weighted by the current parameter values.
  function accumulateOffsets(set, params, acc, vertCount) {
    for (var s = 0; s < set.length; s++) {
      var item = set[s];
      var p = params[item.param];
      if (!p) continue; // unknown param -> zero contribution
      var sur = surround(item.entries, p.value);
      var a = sur[0].offsets, b = sur[1].offsets, t = sur[2];
      var n = vertCount * 2;
      if (a === b || t === 0) {
        for (var i = 0; i < n; i++) acc[i] += a[i];
      } else {
        for (var j = 0; j < n; j++) acc[j] += a[j] + (b[j] - a[j]) * t;
      }
    }
  }

  // ------------------------------------------------------------ deformers

  // Inverse bilinear: find (u,v) such that bilinear(quad, u, v) ~= (px,py).
  // Newton iteration from the cell centre; robust for the near-regular,
  // convex grids this runtime uses.
  function inverseBilinear(px, py, p00, p10, p01, p11) {
    var u = 0.5, v = 0.5;
    for (var i = 0; i < 10; i++) {
      var iu = 1 - u, iv = 1 - v;
      var x = iu * iv * p00[0] + u * iv * p10[0] + iu * v * p01[0] + u * v * p11[0];
      var y = iu * iv * p00[1] + u * iv * p10[1] + iu * v * p01[1] + u * v * p11[1];
      var dx = x - px, dy = y - py;
      if (dx * dx + dy * dy < 1e-10) break;
      // Jacobian
      var dudx = iv * (p10[0] - p00[0]) + v * (p11[0] - p01[0]);
      var dudy = iv * (p10[1] - p00[1]) + v * (p11[1] - p01[1]);
      var dvdx = iu * (p01[0] - p00[0]) + u * (p11[0] - p10[0]);
      var dvdy = iu * (p01[1] - p00[1]) + u * (p11[1] - p10[1]);
      var det = dudx * dvdy - dudy * dvdx;
      if (Math.abs(det) < 1e-12) break;
      u -= (dx * dvdy - dy * dvdx) / det;
      v -= (dudx * dy - dudy * dx) / det;
    }
    return [u, v];
  }

  function bilinear(pts, i00, i10, i01, i11, u, v) {
    var iu = 1 - u, iv = 1 - v;
    var x = iu * iv * pts[i00 * 2] + u * iv * pts[i10 * 2] +
            iu * v * pts[i01 * 2] + u * v * pts[i11 * 2];
    var y = iu * iv * pts[i00 * 2 + 1] + u * iv * pts[i10 * 2 + 1] +
            iu * v * pts[i01 * 2 + 1] + u * v * pts[i11 * 2 + 1];
    return [x, y];
  }

  // Build a runtime warp deformer from its json definition.
  function buildWarp(json) {
    var cols = json.grid[0], rows = json.grid[1];
    var count = (cols + 1) * (rows + 1);
    var rest = flattenPairs(json.rest);
    return {
      id: json.id,
      type: 'warp',
      cols: cols,
      rows: rows,
      count: count,
      rest: rest,
      keyforms: parseOffsetKeyforms(json.keyforms, count),
      _points: new Float32Array(rest), // keyformed control points, per frame
      // Map one model-space point through the warp. Returns [x, y].
      apply: function (px, py) {
        var rest = this.rest, pts = this._points;
        var best = null, bestScore = Infinity, bestUV = null;
        for (var r = 0; r < this.rows; r++) {
          for (var c = 0; c < this.cols; c++) {
            var i00 = r * (this.cols + 1) + c;
            var i10 = i00 + 1;
            var i01 = i00 + (this.cols + 1);
            var i11 = i01 + 1;
            var uv = inverseBilinear(px, py,
              [rest[i00 * 2], rest[i00 * 2 + 1]],
              [rest[i10 * 2], rest[i10 * 2 + 1]],
              [rest[i01 * 2], rest[i01 * 2 + 1]],
              [rest[i11 * 2], rest[i11 * 2 + 1]]);
            // Score = how far (u,v) lies outside [0,1]^2 (0 when inside).
            var su = uv[0] < 0 ? -uv[0] : (uv[0] > 1 ? uv[0] - 1 : 0);
            var sv = uv[1] < 0 ? -uv[1] : (uv[1] > 1 ? uv[1] - 1 : 0);
            var score = su * su + sv * sv;
            if (score < bestScore) {
              bestScore = score;
              best = [i00, i10, i01, i11];
              bestUV = uv;
              if (score === 0) {
                return bilinear(pts, i00, i10, i01, i11, uv[0], uv[1]);
              }
            }
          }
        }
        // Outside every cell: extrapolate from the closest cell.
        return bilinear(pts, best[0], best[1], best[2], best[3], bestUV[0], bestUV[1]);
      }
    };
  }

  // Build a runtime rotation deformer. Keyforms map param -> angle (radians,
  // scalar per key); the total angle is the SUM over params of the
  // interpolated angles (Cubism-style additive blending).
  function buildRotation(json) {
    var sets = [];
    if (json.keyforms) {
      for (var pid in json.keyforms) {
        if (!Object.prototype.hasOwnProperty.call(json.keyforms, pid)) continue;
        var entries = parseKeyTable(json.keyforms[pid]);
        if (entries) sets.push({ param: pid, entries: entries });
      }
    }
    return {
      id: json.id,
      type: 'rotation',
      pivot: json.pivot ? [json.pivot[0], json.pivot[1]] : [0, 0],
      sets: sets,
      _angle: 0,
      evaluate: function (params) {
        var angle = 0;
        for (var i = 0; i < this.sets.length; i++) {
          var p = params[this.sets[i].param];
          if (!p) continue;
          var sur = surround(this.sets[i].entries, p.value);
          var a = sur[0].data, b = sur[1].data;
          angle += a + (b - a) * sur[2];
        }
        this._angle = angle;
        return angle;
      },
      apply: function (px, py) {
        var ang = this._angle;
        if (!ang) return [px, py];
        var cos = Math.cos(ang), sin = Math.sin(ang);
        var dx = px - this.pivot[0], dy = py - this.pivot[1];
        return [this.pivot[0] + dx * cos - dy * sin,
                this.pivot[1] + dx * sin + dy * cos];
      }
    };
  }

  // ------------------------------------------------------------ shaders

  var VERT_SRC = [
    '#version 300 es',
    'layout(location=0) in vec2 aPos;',   // model space (1000x1000, y down)
    'layout(location=1) in vec2 aUv;',    // normalized atlas uv, v top-down
    'out vec2 vUv;',
    'void main() {',
    '  gl_Position = vec4(aPos.x / 500.0 - 1.0, 1.0 - aPos.y / 500.0, 0.0, 1.0);',
    '  vUv = aUv;',  // no flip: image top row sits at v=0, matching top-down atlas UVs
    '}'
  ].join('\n');

  var FRAG_SRC = [
    '#version 300 es',
    'precision mediump float;',
    'uniform sampler2D uTex;',
    'uniform float uOpacity;',
    'in vec2 vUv;',
    'out vec4 oColor;',
    'void main() {',
    '  vec4 c = texture(uTex, vUv);',
    '  float a = c.a * uOpacity;',
    '  oColor = vec4(c.rgb * a, a);',  // premultiplied: transparent texels contribute no colour (kills white edge halos)
    '}'
  ].join('\n');

  function compileShader(gl, type, src) {
    var sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      var log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error('CubismWeb shader compile failed: ' + log);
    }
    return sh;
  }

  // ------------------------------------------------------------ load

  function load(gl, modelJson, atlasImage) {
    if (!gl || typeof gl.createProgram !== 'function') {
      throw new Error('CubismWeb.load: a WebGL2 context is required');
    }
    var atlasW = (modelJson.atlas && modelJson.atlas.width) || atlasImage.width;
    var atlasH = (modelJson.atlas && modelJson.atlas.height) || atlasImage.height;

    // Program (one for the whole model).
    var prog = gl.createProgram();
    gl.attachShader(prog, compileShader(gl, gl.VERTEX_SHADER, VERT_SRC));
    gl.attachShader(prog, compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error('CubismWeb program link failed: ' + gl.getProgramInfoLog(prog));
    }
    var uTexLoc = gl.getUniformLocation(prog, 'uTex');
    var uOpacityLoc = gl.getUniformLocation(prog, 'uOpacity');

    // Texture: uploaded as-is, NO flip (see header convention).
    var tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, atlasImage);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    // Parameters.
    var params = {};
    (modelJson.parameters || []).forEach(function (pd) {
      var min = (pd.min !== undefined) ? pd.min : -1;
      var max = (pd.max !== undefined) ? pd.max : 1;
      var def = (pd.default !== undefined) ? pd.default : 0;
      params[pd.id] = { id: pd.id, min: min, max: max, value: clamp(def, min, max) };
    });

    // Deformers.
    var deformers = {};
    (modelJson.deformers || []).forEach(function (dd) {
      if (dd.type === 'warp') deformers[dd.id] = buildWarp(dd);
      else if (dd.type === 'rotation') deformers[dd.id] = buildRotation(dd);
      // Unknown deformer types are ignored (robustness).
    });

    // Resolve a drawable's parent chain into an ordered deformer list.
    // Spec: at most one warp + one rotation; WARP FIRST, then rotation,
    // regardless of listing order.
    function resolveChain(parentDeformer) {
      var ids = [];
      if (typeof parentDeformer === 'string') ids = [parentDeformer];
      else if (Array.isArray(parentDeformer)) ids = parentDeformer.slice();
      var warps = [], rotations = [];
      ids.forEach(function (id) {
        var d = deformers[id];
        if (!d) return;
        if (d.type === 'warp') warps.push(d);
        else if (d.type === 'rotation') rotations.push(d);
      });
      return warps.concat(rotations);
    }

    // Drawables.
    var drawables = (modelJson.drawables || []).map(function (dj) {
      var vertCount = dj.positions.length;
      var rest = flattenPairs(dj.positions);

      // Normalized UVs (atlas px -> 0..1), v top-down (flip in shader).
      var uvFlat = new Float32Array(vertCount * 2);
      for (var i = 0; i < vertCount; i++) {
        uvFlat[i * 2] = dj.uvs[i][0] / atlasW;
        uvFlat[i * 2 + 1] = dj.uvs[i][1] / atlasH;
      }
      var idx = (vertCount > 65535 || (dj.indices && dj.indices.some(function (v) { return v > 65535; })))
        ? new Uint32Array(dj.indices) : new Uint16Array(dj.indices);

      var vao = gl.createVertexArray();
      gl.bindVertexArray(vao);

      var posBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, rest.byteLength, gl.DYNAMIC_DRAW);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, rest);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      var uvBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
      gl.bufferData(gl.ARRAY_BUFFER, uvFlat, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);

      var idxBuf = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
      gl.bindVertexArray(null);

      return {
        id: dj.id,
        drawOrder: dj.drawOrder || 0,
        vertCount: vertCount,
        rest: rest,
        keyforms: parseOffsetKeyforms(dj.keyforms, vertCount),
        chain: resolveChain(dj.parentDeformer),
        opacity: (dj.opacity !== undefined) ? dj.opacity : 1,
        opacityParam: dj.opacityParam || null,
        vao: vao,
        posBuf: posBuf,
        indexCount: dj.indices.length,
        indexType: (idx instanceof Uint32Array) ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT,
        _work: new Float32Array(vertCount * 2), // evaluated verts, per frame
        _opacity: 1
      };
    });
    // Draw in drawOrder (stable sort).
    drawables.sort(function (a, b) { return a.drawOrder - b.drawOrder; });

    // ---------------------------------------------------------- model

    var model = {
      gl: gl,
      params: params,
      drawables: drawables,
      deformers: deformers,

      setParam: function (id, value) {
        var p = params[id];
        if (!p) return; // unknown param: ignore
        p.value = clamp(value, p.min, p.max);
      },

      getParam: function (id) {
        var p = params[id];
        return p ? p.value : 0;
      },

      // Evaluate keyforms + deformers for all drawables and push the
      // resulting vertex positions into the GPU buffers.
      update: function (dt) {
        // 1) Evaluate deformers once per frame.
        for (var did in deformers) {
          if (!Object.prototype.hasOwnProperty.call(deformers, did)) continue;
          var d = deformers[did];
          if (d.type === 'warp') {
            d._points.set(d.rest);
            accumulateOffsets(d.keyforms, params, d._points, d.count);
          } else if (d.type === 'rotation') {
            d.evaluate(params);
          }
        }

        // 2) Per drawable: rest + keyform offsets, then deformer chain.
        for (var i = 0; i < drawables.length; i++) {
          var dr = drawables[i];
          var work = dr._work;
          work.set(dr.rest);
          accumulateOffsets(dr.keyforms, params, work, dr.vertCount);

          if (dr.chain.length) {
            for (var vi = 0; vi < dr.vertCount; vi++) {
              var x = work[vi * 2], y = work[vi * 2 + 1];
              for (var ci = 0; ci < dr.chain.length; ci++) {
                var out = dr.chain[ci].apply(x, y);
                x = out[0]; y = out[1];
              }
              work[vi * 2] = x;
              work[vi * 2 + 1] = y;
            }
          }

          // Opacity: base * opacityParam value (param already clamped).
          var op = dr.opacity;
          if (dr.opacityParam) {
            var opParam = params[dr.opacityParam];
            if (opParam) op *= opParam.value;
          }
          dr._opacity = op;

          gl.bindBuffer(gl.ARRAY_BUFFER, dr.posBuf);
          gl.bufferSubData(gl.ARRAY_BUFFER, 0, work);
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, null);
      },

      // Draw all drawables in drawOrder with normal alpha blending.
      draw: function () {
        gl.useProgram(prog);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.uniform1i(uTexLoc, 0);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); // premultiplied alpha
        for (var i = 0; i < drawables.length; i++) {
          var dr = drawables[i];
          if (dr._opacity <= 0) continue;
          gl.uniform1f(uOpacityLoc, dr._opacity);
          gl.bindVertexArray(dr.vao);
          gl.drawElements(gl.TRIANGLES, dr.indexCount, dr.indexType, 0);
        }
        gl.bindVertexArray(null);
      }
    };

    return model;
  }

  // ------------------------------------------------------------ physics

  // Cubism-physics-style pendulum: a damped spring with unit-ish response.
  //   state: angle x, angular velocity v
  //   accel = (-stiffness * x - damping * v) / mass + inputVelocity
  // Integrated with fixed substeps (<= 1/120 s) for stability; the output
  // `value` is clamped to [-1, 1]. The page drives it with e.g. the
  // velocity of ParamAngleX and reads .value into a Hair parameter.
  function makePendulum(opts) {
    opts = opts || {};
    var stiffness = (opts.stiffness !== undefined) ? opts.stiffness : 40;
    var damping = (opts.damping !== undefined) ? opts.damping : 6;
    var mass = (opts.mass !== undefined && opts.mass > 0) ? opts.mass : 1;
    var pendulum = {
      value: 0,
      _x: 0,
      _v: 0,
      update: function (dt, inputVelocity) {
        if (!(dt > 0)) return this.value;
        var input = inputVelocity || 0;
        var remaining = dt;
        var hMax = 1 / 120;
        while (remaining > 0) {
          var h = Math.min(hMax, remaining);
          var a = (-stiffness * this._x - damping * this._v) / mass + input;
          this._v += a * h;
          this._x += this._v * h;
          remaining -= h;
        }
        this.value = clamp(this._x, -1, 1);
        return this.value;
      },
      reset: function () {
        this._x = 0;
        this._v = 0;
        this.value = 0;
      }
    };
    return pendulum;
  }

  // ------------------------------------------------------------ exports

  global.CubismWeb = {
    load: load,
    makePendulum: makePendulum
  };
})(typeof window !== 'undefined' ? window : this);
