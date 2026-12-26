const Cuts = (() => {
  const round = (seconds) => Math.round(seconds * 1e6) / 1e6;

  function segments({ times, durations, axes }, duration, values = axes?.excitement) {
    if (
      !Number.isFinite(duration) ||
      duration <= 0 ||
      !Array.isArray(times) ||
      !times.length ||
      !Array.isArray(durations) ||
      !Array.isArray(values) ||
      times.length !== durations.length ||
      times.length !== values.length
    ) {
      throw new TypeError("Missing timeline data");
    }
    const rows = [];
    for (let index = 0; index < times.length; index++) {
      const time = times[index];
      const length = durations[index];
      const value = values[index];
      if (
        ![time, length, value].every(Number.isFinite) ||
        length <= 0 ||
        (index && time <= times[index - 1])
      ) {
        throw new RangeError("Invalid time or score");
      }
      const start = round(Math.max(0, time));
      const end = round(Math.min(time + length, times[index + 1] ?? duration, duration));
      if (end > start) rows.push({ index, start, end, value });
    }
    return rows;
  }

  function keep(rows, threshold, minimum) {
    if (!Number.isFinite(threshold) || !Number.isFinite(minimum) || minimum < 0) {
      throw new RangeError("Invalid cut settings");
    }
    const ranges = [];
    for (const { start, end, value } of rows) {
      if (value < threshold) continue;
      const last = ranges.at(-1);
      if (last && last[1] === start) last[1] = end;
      else ranges.push([start, end]);
    }
    return ranges.filter(([start, end]) => round(end - start) >= minimum);
  }

  // The intervals from keep() are sorted and disjoint. Include gaps with no score.
  function omitted(ranges, duration) {
    const gaps = [];
    let cursor = 0;
    for (const [start, end] of ranges) {
      if (start > cursor) gaps.push([cursor, start]);
      cursor = end;
    }
    if (cursor < round(duration)) gaps.push([cursor, round(duration)]);
    return gaps;
  }

  // Centre on the playhead, sliding the window inward at either edge.
  function moment(time, duration) {
    if (!Number.isFinite(time) || !Number.isFinite(duration) || round(duration) <= 0) {
      throw new RangeError("Invalid playhead or duration");
    }
    const end = round(Math.min(duration, Math.max(1, time + 0.5)));
    return [round(Math.max(0, end - 1)), end];
  }

  function withMoments(selected, moments) {
    const merged = [];
    const intervals = [...selected, ...moments].sort(([a], [b]) => a - b);
    for (const [start, end] of intervals) {
      const last = merged.at(-1);
      if (last && last[1] >= start) last[1] = Math.max(last[1], end);
      else merged.push([start, end]);
    }
    return merged;
  }

  // Preview a single edit. Playing windows back-to-back would invent extra cuts.
  function joinPreview(ranges, index) {
    if (!Number.isInteger(index) || index < 0 || index + 1 >= ranges.length) return [];
    const [start, out] = ranges[index];
    const [into, end] = ranges[index + 1];
    return [
      [Math.max(start, round(out - 1)), out],
      [into, Math.min(end, round(into + 1))],
    ];
  }

  function at(rows, time) {
    let left = 0;
    let right = rows.length;
    while (left < right) {
      const mid = (left + right) >>> 1;
      if (rows[mid].end <= time) left = mid + 1;
      else right = mid;
    }
    if (rows[left]?.start <= time) return rows[left];
  }

  function next(ranges, time) {
    const range = ranges.find(([, end]) => end > time);
    return range ? Math.max(range[0], time) : null;
  }
  function command(ranges) {
    if (!ranges.length) return "";
    let previous = 0;
    const filters = [];
    const inputs = [];
    ranges.forEach(([start, end], i) => {
      if (![start, end].every(Number.isFinite) || start < previous || end <= start) {
        throw new RangeError("Invalid export interval");
      }
      previous = end;
      const clip = `start=${start}:end=${end}`;
      filters.push(
        `[0:v:0]trim=${clip},setpts=PTS-STARTPTS[v${i}]`,
        `[0:a:0]atrim=${clip},asetpts=PTS-STARTPTS[a${i}]`,
      );
      inputs.push(`[v${i}][a${i}]`);
    });
    filters.push(`${inputs.join("")}concat=n=${ranges.length}:v=1:a=1[v][a]`);
    return (
      `ffmpeg -n -i input.mp4 -filter_complex "${filters.join(";")}" ` +
      '-map "[v]" -map "[a]" -map_metadata -1 -map_chapters -1 ' +
      "-c:v libx264 -crf 20 -preset fast -c:a aac -b:a 192k -movflags +faststart output_kept.mp4"
    );
  }

  function volume(channels, sampleRate, duration) {
    if (
      !channels.length ||
      !Number.isFinite(duration) ||
      duration <= 0 ||
      !Number.isInteger(sampleRate) ||
      sampleRate < 4
    ) {
      throw new RangeError("Invalid audio track");
    }
    const count = Math.min(channels[0].length, Math.ceil(duration * sampleRate));
    const width = Math.round(sampleRate / 4);
    const times = [],
      durations = [],
      levels = [];
    const waveform = new Array(Math.min(1500, count)).fill(0);
    for (let start = 0; start < count; start += width) {
      const end = Math.min(count, start + width);
      let energy = 0;
      for (const samples of channels) {
        for (let i = start; i < end; i++) {
          const sample = samples[i];
          energy += sample * sample;
          const bin = Math.floor((i * waveform.length) / count);
          waveform[bin] = Math.max(waveform[bin], Math.abs(sample));
        }
      }
      times.push(start / sampleRate);
      durations.push(round(Math.min(duration, end / sampleRate) - start / sampleRate));
      const db = 10 * Math.log10(energy / ((end - start) * channels.length));
      levels.push(Math.max(-80, Math.min(0, Math.round(db * 10) / 10)));
    }
    const peak = Math.max(0.000001, ...waveform);
    return { times, durations, levels, waveform: waveform.map((v) => v / peak) };
  }

  return { segments, keep, omitted, moment, withMoments, joinPreview, at, next, command, volume };
})();

if (typeof module !== "undefined") module.exports = Cuts;
