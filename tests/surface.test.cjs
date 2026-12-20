const test = require("node:test");
const assert = require("node:assert/strict");
const { decodeMesh, decodeActivity } = require("../static/surface.js");

function fixture() {
  const data = new ArrayBuffer(16 + 2 * (3 * 16 + 12));
  new Uint32Array(data, 0, 4).set([3, 1, 3, 1]);
  for (const [index, x] of [-2, 1].entries()) {
    const offset = 16 + index * 60;
    new Float32Array(data, offset, 9).set([x, 0, 0, x + 1, 0, 0, x, 1, 0]);
    new Uint32Array(data, offset + 36, 3).set([0, 1, 2]);
    new Float32Array(data, offset + 48, 3).set([0, 0, 0]);
  }
  return data;
}
test("the right side of the mesh uses its own vertices and activity columns", () => {
  const mesh = decodeMesh(fixture());
  assert.deepEqual([...mesh.indices], [0, 1, 2, 3, 4, 5]);
  assert.equal(mesh.points.length, 18);
  assert.equal(mesh.shade.length, 6);
  assert(mesh.shade.every(Number.isFinite));
  assert(Math.max(...mesh.points.map(Math.abs)) <= 1);
  const data = { preds_shape: [2, 6], preds_dtype: "float16", times: [0, 1] };
  const values = new Uint16Array(12);
  values[9] = 0x3c00;
  assert.equal(decodeActivity(values.buffer, data, 6)[9], 0x3c00);
});
test("reject incomplete mesh and prediction files before drawing", () => {
  assert.throws(() => decodeMesh(fixture().slice(0, -4)));
  const broken = fixture();
  new Uint32Array(broken, 52, 3)[1] = 3;
  assert.throws(() => decodeMesh(broken));
  const data = { preds_shape: [2, 6], preds_dtype: "float16", times: [0, 1] };
  assert.throws(() => decodeActivity(new ArrayBuffer(22), data, 6));
  assert.throws(() => decodeActivity(new ArrayBuffer(24), data, 8));
  assert.throws(() => decodeActivity(new ArrayBuffer(24), { ...data, times: [0] }, 6));
});
