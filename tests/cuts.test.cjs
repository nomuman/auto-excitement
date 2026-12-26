const test = require("node:test");
const assert = require("node:assert/strict");
const { segments, keep, omitted, at, next, command, volume } = require("../static/cuts.js");

test("omitted footage includes both edges and gaps, without changing the cut list", () => {
  const selected = [[0, 3.75], [14, 17]];
  assert.deepEqual(omitted(selected, 18), [[3.75, 14], [17, 18]]);
  assert.deepEqual(selected, [[0, 3.75], [14, 17]]);
  assert.deepEqual(omitted([[1, 2], [2, 3]], 3), [[0, 1]]);
  assert.deepEqual(omitted([], 18), [[0, 18]]);
  assert.deepEqual(omitted([[0, 18]], 18), []);
});

function fixture() {
  return {
    times: [-0.15, 0.1, 0.3, 0.95, 1.2, 1.4],
    durations: [0.25, 0.2, 0.2, 0.25, 0.35, 0.2],
    axes: { excitement: [1, 0, -0.01, 2, 1, -1] },
    tr: 0.225,
  };
}

test("use actual segment lengths, trim overlap at the next start and clamp to the video", () => {
  const rows = segments(fixture(), 1.45);
  assert.deepEqual(
    rows.map((r) => [r.start, r.end, r.value, r.index]),
    [
      [0, 0.1, 1, 0],
      [0.1, 0.3, 0, 1],
      [0.3, 0.5, -0.01, 2],
      [0.95, 1.2, 2, 3],
      [1.2, 1.4, 1, 4],
      [1.4, 1.45, -1, 5],
    ],
  );
  assert.equal(segments(fixture(), 0.25).at(-1).end, 0.25);
  assert.deepEqual(segments({ ...fixture(), times: fixture().times.map((t) => t + 2) }, 1), []);
});

test("reject ambiguous timestamps, mismatched series and non-finite data", () => {
  const data = fixture();
  for (const bad of [
    { ...data, times: [0, 0, 0.1, 0.2, 0.3, 0.4] },
    { ...data, durations: [1, 1, -1, 1, 1, 1] },
    { ...data, times: [0] },
    { ...data, axes: { excitement: [0, null, 0, 1, 0, 1] } },
    { ...data, durations: undefined },
    { ...data, times: data.times.reverse() },
  ])
    assert.throws(() => segments(bad, 2));
  assert.throws(() => segments(fixture(), Infinity));
});

test("join adjacent hits only, then enforce minimum duration including exact ties", () => {
  const rows = segments(fixture(), 1.45);
  assert.deepEqual(keep(rows, 0, 0.3), [
    [0, 0.3],
    [0.95, 1.4],
  ]);
  assert.deepEqual(keep(rows, 0, 0.45), [[0.95, 1.4]]);
  assert.deepEqual(keep(rows, -2, 0), [
    [0, 0.5],
    [0.95, 1.45],
  ]);
  assert.deepEqual(keep(rows, 3, 0), []);
  assert.throws(() => keep(rows, 0, -1));
  assert.throws(() => keep(rows, NaN, 0));
});

test("point to the next kept frame, never present a value in a gap", () => {
  const rows = segments(fixture(), 1.45);
  const ranges = keep(rows, 0, 0);
  assert.equal(at(rows, 0).index, 0);
  assert.equal(at(rows, 0.3).index, 2);
  assert.equal(at(rows, 0.5), undefined);
  assert.equal(at(rows, 1.45), undefined);
  assert.equal(next(ranges, 0.29), 0.29);
  assert.equal(next(ranges, 0.3), 0.95);
  assert.equal(next(ranges, 1.4), null);
  assert.equal(next([], 0), null);
});

test("export audio and video together with fixed names, without overwriting previous work", () => {
  assert.equal(command([]), "");
  const text = command([
    [0, 0.1],
    [0.3, 0.5],
  ]);
  assert.match(text, /^ffmpeg -n -i input\.mp4 /);
  assert.match(text, /atrim=start=0\.3:end=0\.5/);
  assert.match(text, /concat=n=2:v=1:a=1/);
  assert.match(text, /-map_metadata -1 .*output_kept\.mp4$/);
  for (const invalid of [
    [[0, NaN]],
    [[1, 1]],
    [
      [0, 1],
      [0.5, 2],
    ],
    [[0, "0.2"]],
    [[-1, 0.1]],
  ])
    assert.throws(() => command(invalid));
});

test("local mode measures RMS over all channels, ignoring audio after the video", () => {
  const channels = [Float32Array.of(-1, 1, 1, 0, 1, 1), Float32Array.of(1, -1, 0, 0, 1, 1)];
  const data = volume(channels, 8, 0.6);
  assert.deepEqual(data.times, [0, 0.25, 0.5]);
  assert.deepEqual(data.durations, [0.25, 0.25, 0.1]);
  assert.deepEqual(data.levels, [0, -6, 0]);
  assert.deepEqual(keep(segments(data, 0.6, data.levels), -3, 0), [
    [0, 0.25],
    [0.5, 0.6],
  ]);
  assert.ok(data.waveform.every((x) => x >= 0 && x <= 1));
  assert.equal(data.axes, undefined);
});
test("silent audio never becomes a positive score", () => {
  const data = volume([new Float32Array(8)], 8, 2);
  assert.deepEqual(data.levels, [-80, -80, -80, -80]);
  assert.deepEqual(keep(segments(data, 2, data.levels), -70, 0.1), []);
  assert.throws(() => volume([], 8, 1));
  assert.throws(() => volume([new Float32Array(4)], 0, 1));
});

test("the sample opens with three playable sections covering eleven seconds", () => {
  const sample = require("../static/scene.js")();
  const rows = segments(sample, 18);
  assert.deepEqual(keep(rows, 0, 1), [
    [0, 3.75],
    [5.75, 10],
    [14, 17],
  ]);
  for (const group of [sample.axes, sample.networks, sample.pca]) {
    for (const values of Object.values(group)) {
      assert.equal(values.length, rows.length);
      assert(values.every(Number.isFinite));
    }
  }
});

test("a protected second follows the playhead and stays inside the source", () => {
  const { moment } = require("../static/cuts.js");
  assert.deepEqual(moment(3.1234567, 9), [2.623457, 3.623457]);
  assert.deepEqual(moment(0, 18), [0, 1]);
  assert.deepEqual(moment(18, 18), [17, 18]);
  assert.deepEqual(moment(0.05, 0.25), [0, 0.25]);
  for (const pair of [[NaN, 1], [1, Infinity], [1, 0], [1, -1]]) {
    assert.throws(() => moment(...pair), RangeError);
  }
});

test("manual moments bridge intervals without double-counting or changing the source", () => {
  const { withMoments } = require("../static/cuts.js");
  const base = [[0, 1], [2.5, 5]];
  const pins = [[2, 3], [4, 5], [1, 2], [8, 9], [8.5, 9.5]];
  const merged = withMoments(base, pins);
  assert.deepEqual(merged, [[0, 5], [8, 9.5]]);
  assert.deepEqual(omitted(merged, 10), [[5, 8], [9.5, 10]]);
  assert.deepEqual(base, [[0, 1], [2.5, 5]]);
  assert.deepEqual(pins[3], [8, 9]);
  assert.deepEqual(withMoments([], []), []);
});

test("preview just one real join, bounded by the kept footage on either side", () => {
  const { joinPreview, withMoments } = require("../static/cuts.js");
  const kept = [[0, 3.75], [14, 17]];
  assert.deepEqual(joinPreview(kept, 0), [[2.75, 3.75], [14, 15]]);
  assert.deepEqual(joinPreview(kept, 1), []);
  assert.deepEqual(joinPreview([], 0), []);
  assert.deepEqual(joinPreview([[0, 1]], 0), []);
  const inserted = withMoments(kept, [[8, 8.25]]);
  assert.deepEqual(joinPreview(inserted, 0), [[2.75, 3.75], [8, 8.25]]);
  assert.deepEqual(joinPreview(inserted, 1), [[8, 8.25], [14, 15]]);
  assert.deepEqual(joinPreview(withMoments(kept, [[3.75, 14]]), 0), []);
  assert.deepEqual(kept, [[0, 3.75], [14, 17]]);
});
