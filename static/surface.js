function decodeMesh(buffer) {
  const [left, leftFaces, right, rightFaces] = new Uint32Array(buffer, 0, 4);
  const count = left + right;
  const faces = leftFaces + rightFaces;
  if (!count || !faces || buffer.byteLength !== 16 + 16 * count + 12 * faces) throw Error("Incomplete mesh");
  const points = new Float32Array(count * 3);
  const indices = new Uint32Array(faces * 3);
  const shade = new Float32Array(count);
  let offset = 16;
  function half(size, triangles, vertex, face) {
    points.set(new Float32Array(buffer, offset, 3 * size), 3 * vertex);
    offset += 12 * size;
    const source = new Uint32Array(buffer, offset, 3 * triangles);
    for (const [i, id] of source.entries()) {
      if (id >= size) throw Error("Missing vertex");
      indices[3 * face + i] = vertex + id;
    }
    offset += 12 * triangles;
    const sulcus = new Float32Array(buffer, offset, size);
    offset += 4 * size;
    let low = Infinity,
      high = -Infinity;
    for (const value of sulcus) {
      if (!Number.isFinite(value)) throw Error("Invalid surface");
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
    const width = high - low || 1;
    for (let i = 0; i < size; i++) shade[vertex + i] = 0.73 - (0.42 * (sulcus[i] - low)) / width;
  }
  half(left, leftFaces, 0, 0);
  half(right, rightFaces, left, leftFaces);
  const min = [Infinity, Infinity, Infinity];
  const max = min.map(() => -Infinity);
  for (const [i, coord] of points.entries()) {
    const axis = i % 3;
    min[axis] = Math.min(min[axis], coord);
    max[axis] = Math.max(max[axis], coord);
  }
  const center = min.map((low, i) => (max[i] + low) / 2);
  let radius = 0;
  for (let i = 0; i < points.length; i += 3) {
    for (let j = 0; j < 3; j++) points[i + j] -= center[j];
    radius = Math.max(radius, Math.hypot(points[i], points[i + 1], points[i + 2]));
  }
  if (!Number.isFinite(radius) || !radius) throw Error("Invalid bounds");
  for (let i = 0; i < points.length; i++) points[i] /= radius;
  return { points, indices, shade };
}

function decodeActivity(buffer, data, vertices) {
  const [frames, columns] = data.preds_shape;
  if (
    data.preds_dtype !== "float16" ||
    frames !== data.times.length ||
    columns !== vertices ||
    buffer.byteLength !== 2 * frames * columns
  )
    throw Error("Shape mismatch");
  return new Uint16Array(buffer);
}

if (typeof module !== "undefined") module.exports = { decodeMesh, decodeActivity };

function surfaceRenderer(canvas, mesh, values) {
  const gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
  if (!gl) throw Error("WebGL 2 unavailable");
  const program = gl.createProgram();
  const buffers = [];
  function dispose() {
    gl.useProgram(null);
    for (const buffer of buffers) gl.deleteBuffer(buffer);
    gl.deleteProgram(program);
  }
  function shader(type, source) {
    const code = gl.createShader(type);
    gl.shaderSource(code, source);
    gl.compileShader(code);
    const valid = gl.getShaderParameter(code, gl.COMPILE_STATUS);
    if (valid) gl.attachShader(program, code);
    gl.deleteShader(code);
    if (!valid) {
      dispose();
      throw Error("Unsupported shader");
    }
  }
  shader(
    gl.VERTEX_SHADER,
    `#version 300 es
    in vec3 point;
    in float shade;
    in float signalValue;
    uniform vec2 angle;
    uniform vec2 scale;
    out vec3 position;
    out float grey;
    out float activation;
    void main() {
      vec2 c = cos(angle), s = sin(angle);
      vec3 p = vec3(point.x*c.x + point.z*s.x, point.y, point.z*c.x - point.x*s.x);
      position = vec3(p.x, p.y*c.y - p.z*s.y, p.z*c.y + p.y*s.y);
      gl_Position = vec4(position.xy*scale, -position.z*.9, 1.);
      grey = shade;
      activation = signalValue;
    }`,
  );
  shader(
    gl.FRAGMENT_SHADER,
    `#version 300 es
    precision highp float;
    in vec3 position;
    in float grey;
    in float activation;
    uniform float threshold;
    out vec4 color;
    void main() {
      vec3 n = normalize(cross(dFdx(position),dFdy(position)));
      float light = .52 + .48*abs(dot(n,normalize(vec3(.4,.6,.85))));
      float intensity = clamp((activation-threshold)/max(.0001,1.-threshold),0.,1.);
      vec3 heat = mix(vec3(.9,.22,.08), vec3(1.,.96,.45),intensity);
      vec3 base = activation >= threshold ? heat : vec3(grey);
      color = vec4(base * light,1.);
    }`,
  );
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    dispose();
    throw Error("Unsupported program");
  }
  gl.useProgram(program);
  gl.enable(gl.DEPTH_TEST);
  gl.clearColor(0.05, 0.07, 0.085, 1);
  function buffer(type, items, usage) {
    const id = gl.createBuffer();
    buffers.push(id);
    gl.bindBuffer(type, id);
    gl.bufferData(type, items, usage);
    return id;
  }
  function attribute(name, size, type = gl.FLOAT) {
    const index = gl.getAttribLocation(program, name);
    gl.enableVertexAttribArray(index);
    gl.vertexAttribPointer(index, size, type, false, 0, 0);
  }
  buffer(gl.ARRAY_BUFFER, mesh.points, gl.STATIC_DRAW);
  attribute("point", 3);
  buffer(gl.ARRAY_BUFFER, mesh.shade, gl.STATIC_DRAW);
  attribute("shade", 1);
  buffer(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
  const count = mesh.shade.length;
  const signal = buffer(gl.ARRAY_BUFFER, count * 2, gl.DYNAMIC_DRAW);
  attribute("signalValue", 1, gl.HALF_FLOAT);
  const angle = gl.getUniformLocation(program, "angle");
  const scale = gl.getUniformLocation(program, "scale");
  const threshold = gl.getUniformLocation(program, "threshold");
  let previous = -1;
  function draw({ index, x, y, zoom, lower }) {
    const d = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(canvas.clientWidth * d),
      h = Math.round(canvas.clientHeight * d);
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    gl.viewport(0, 0, w, h);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (index !== previous && index !== undefined) {
      gl.bindBuffer(gl.ARRAY_BUFFER, signal);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, values, index * count, count);
      previous = index;
    }
    gl.uniform2f(angle, x, y);
    gl.uniform2f(scale, zoom * Math.min(1, h / w), zoom * Math.min(1, w / h));
    gl.uniform1f(threshold, index === undefined ? 2 : lower);
    gl.drawElements(gl.TRIANGLES, mesh.indices.length, gl.UNSIGNED_INT, 0);
  }
  return { draw, dispose };
}

function makeSurface(data) {
  const el = (id) => document.getElementById(id);
  const canvas = el("mesh");
  const status = el("brainState"),
    button = el("loadSurface"),
    wrapper = el("surface");
  const lifetime = new AbortController();
  const { signal } = lifetime;
  const initial = { x: 0, y: -0.06, zoom: 0.97 };
  const pose = { ...initial, lower: 0.6 };
  let renderer;
  const draw = () => renderer?.draw(pose);
  const observer = new ResizeObserver(draw);
  function on(target, action, fn) {
    target.addEventListener(action, fn, { signal });
  }
  function zoom(k) {
    pose.zoom = Math.max(0.6, Math.min(4, k * pose.zoom));
    draw();
  }
  function rotate(x, y) {
    pose.x += x;
    pose.y += y;
    draw();
  }
  function controls() {
    observer.observe(canvas);
    const actions = {
      closer: () => zoom(1.15),
      farther: () => zoom(1 / 1.15),
      left: () => rotate(-0.2, 0),
      right: () => rotate(0.2, 0),
      up: () => rotate(0, 0.2),
      down: () => rotate(0, -0.2),
      origin: () => {
        Object.assign(pose, initial);
        draw();
      },
    };
    for (const [id, fn] of Object.entries(actions)) on(el(id), "click", fn);
    on(el("limit"), "input", (e) => {
      pose.lower = e.target.valueAsNumber;
      el("cutoff").value = pose.lower.toFixed(2);
      draw();
    });
    on(canvas, "pointerdown", (e) => canvas.setPointerCapture(e.pointerId));
    on(canvas, "pointermove", (e) => {
      if (canvas.hasPointerCapture(e.pointerId)) rotate(e.movementX * 0.011, e.movementY * 0.011);
    });
    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        zoom(Math.exp(-e.deltaY * 0.001));
      },
      { passive: false, signal },
    );
    on(canvas, "webglcontextlost", () => {
      status.textContent = "3D表示を中断しました。ページを開き直してください。";
    });
  }
  async function binary(url) {
    const res = await fetch(url, { signal, redirect: "error" });
    if (!res.ok) throw Error("Missing file");
    return res.arrayBuffer();
  }
  async function load() {
    button.disabled = true;
    status.textContent = "予測データを読み込んでいます。";
    try {
      const mesh = decodeMesh(await binary(data.mesh_url));
      const values = decodeActivity(await binary(data.preds_url), data, mesh.shade.length);
      if (signal.aborted) return;
      renderer = surfaceRenderer(canvas, mesh, values);
      wrapper.hidden = false;
      button.hidden = true;
      controls();
      draw();
      status.textContent = "暖色は下限以上の予測値です。ドラッグで回転し、ホイールで拡大・縮小できます。";
    } catch {
      if (signal.aborted) return;
      status.textContent = "表示できません。WebGL 2 の対応状況とデータの有効期限を確認してください。";
      button.disabled = false;
    }
  }
  wrapper.hidden = true;
  button.hidden = button.disabled = false;
  el("limit").value = 0.6;
  el("cutoff").value = "0.60";
  status.textContent = "表示すると予測データを読み込みます。WebGL 2 が必要です。";
  on(button, "click", load);
  return {
    frame(index) {
      if (pose.index !== index) {
        pose.index = index;
        draw();
      }
    },
    dispose() {
      lifetime.abort();
      observer.disconnect();
      renderer?.dispose();
      wrapper.hidden = true;
    },
  };
}
