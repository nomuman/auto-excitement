function makeTimeline(seek) {
  const graph = document.getElementById("graph");
  const legend = document.getElementById("legend");
  const select = document.getElementById("chart");
  const range = document.getElementById("playhead");
  const cursor = document.getElementById("cursor");
  const ctx = graph.getContext("2d");
  const colors = ["#8de7be", "#f6b57f", "#acb4ff", "#6ecbf2", "#ee95c0", "#dad77e", "#97cfa1"];
  const labels = {
    excitement: "Excitement",
    valence: "Valence",
    cognitive_load: "Cognitive Load",
    novelty: "Novelty",
    Visual: "視覚",
    Somatomotor: "体性感覚運動",
    DorsalAttn: "背側注意",
    VentralAttn: "腹側注意",
    Limbic: "辺縁系",
    FrontoParietal: "前頭頭頂系",
    Default: "デフォルトモード",
  };
  let data, duration, rows, threshold, ranges, lines, time;
  let lastIndex;
  const tickFont = '11px "LINE Seed JP"';
  let ticksReady = false;
  document.fonts.load(tickFont).then((faces) => {
    ticksReady = faces.length > 0;
    draw();
  }).catch(() => { /* Keep the graph usable even if labels cannot be drawn. */ });
  const fmt = (n, local) =>
    !Number.isFinite(n) ? "—" : local ? n.toFixed(1) : (n > 0 ? "+" : "") + n.toFixed(2);

  function setView() {
    const view = select.value;
    const group = data.levels ? { levels: data.levels } : data[view];
    const entries = Object.entries(group || {}).filter(
      ([, values]) =>
        Array.isArray(values) && values.length === data.times.length && values.every(Number.isFinite),
    );
    lines = entries.map(([key, values], i) => {
      let title = data.levels ? "音量 (dBFS)" : labels[key] || key;
      if (view === "pca") {
        title = "PC" + (i + 1);
        if (Number.isFinite(data.pca_var?.[i])) title += " · " + (data.pca_var[i] * 100).toFixed(1) + "%";
      }
      const node = document.createElement("div");
      const color = colors[i % colors.length];
      node.style.setProperty("--series", color);
      const value = document.createElement("strong");
      node.append(title, value);
      return { node, value, values, color };
    });
    legend.replaceChildren(...lines.map((line) => line.node));
    if (!lines.length) legend.textContent = "この系列のデータはありません。";
    document.getElementById("lineKey").hidden = view !== "axes";
    lastIndex = null;
    draw();
    update(time);
  }

  function draw() {
    if (!data || !lines) return;
    const w = graph.clientWidth,
      h = graph.clientHeight;
    if (!w || !h) return;
    const d = Math.min(window.devicePixelRatio || 1, 2);
    graph.width = Math.round(w * d);
    graph.height = Math.round(h * d);
    ctx.scale(d, d);
    const top = 32,
      bottom = h - 59,
      middle = (top + bottom) / 2;
    let bound = 2;
    for (const series of lines) for (const value of series.values) bound = Math.max(bound, Math.abs(value));
    const y = data.levels
      ? (v) => bottom - ((Math.max(-80, v) + 80) * (bottom - top)) / 80
      : (v) => middle - (v * (bottom - top)) / (bound * 2);
    const x = (t) => (t * w) / duration;
    ctx.fillStyle = "#87eac00d";
    for (const [start, end] of ranges) {
      ctx.fillRect(x(start), top, x(end - start), h - top - 5);
    }
    ctx.font = tickFont;
    ctx.textBaseline = "middle";
    const count = Math.max(2, Math.min(12, Math.floor(w / 105)));
    const step =
      [0.1, 0.2, 0.25, 0.5, 1, 2, 3, 5, 10, 15, 20, 30, 60, 120, 180, 300, 600].find(
        (n) => duration / n <= count,
      ) || Math.ceil(duration / count);
    const ticks = [0];
    for (let t = step; t < duration; t += step) if (x(duration - t) > 55) ticks.push(t);
    ticks.push(duration);
    for (const t of ticks) {
      ctx.textAlign = t === 0 ? "left" : t === duration ? "right" : "center";
      const seconds = Math.round(t * 10) / 10;
      const label =
        Math.floor(seconds / 60) +
        ":" +
        (seconds % 60)
          .toFixed(Number.isInteger(seconds) ? 0 : 1)
          .padStart(Number.isInteger(seconds) ? 2 : 4, "0");
      ctx.fillStyle = "#a5b4ba";
      if (ticksReady) ctx.fillText(label, Math.max(8, Math.min(w - 8, x(t))), 15);
      ctx.fillStyle = "#7e979729";
      ctx.fillRect(Math.round(x(t)), 25, 1, h - 30);
    }
    ctx.fillStyle = "#7e979724";
    for (let i = 0; i <= 4; i++) ctx.fillRect(0, Math.round(top + (i * (bottom - top)) / 4), w, 1);
    if (select.value === "axes") {
      ctx.beginPath();
      ctx.moveTo(0, y(threshold));
      ctx.lineTo(w, y(threshold));
      ctx.strokeStyle = "#d1e5de9e";
      ctx.setLineDash([4, 5]);
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.setLineDash([]);
    }
    for (const line of lines.slice().reverse()) {
      ctx.beginPath();
      let previous;
      for (const [i, row] of rows.entries()) {
        const level = y(line.values[row.index]);
        if (previous !== row.start) ctx.moveTo(x(row.start), level);
        ctx.lineTo(x((row.start + row.end) / 2), level);
        previous = row.end;
        if (rows[i + 1]?.start !== previous) ctx.lineTo(x(previous), level);
      }
      ctx.strokeStyle = line.color;
      ctx.globalAlpha = line === lines[0] ? 1 : 0.78;
      ctx.lineWidth = line === lines[0] ? 2.4 : 1.4;
      ctx.lineJoin = "round";
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    const sound = data.waveform || [];
    if (!sound.length) return;
    const bins = Math.floor(w / 3);
    for (let i = 0; i < bins; i++) {
      const a = Math.floor((i * sound.length) / bins);
      const b = Math.ceil(((i + 1) * sound.length) / bins);
      let loud = 0;
      for (let j = a; j < b; j++) loud = Math.max(loud, sound[j]);
      const height = Math.max(1, Math.min(19, loud * 20));
      const time = (duration * i) / bins;
      ctx.fillStyle = time === Cuts.next(ranges, time) ? "#8de7be" : "#52656b";
      ctx.fillRect(i * 3, h - 29 - height, 2, height * 2);
    }
  }

  function update(seconds) {
    time = seconds;
    range.value = seconds;
    cursor.style.left = (seconds * 100) / duration + "%";
    range.setAttribute("aria-valuetext", seconds.toFixed(1) + "秒");
    const index = Cuts.at(rows, time)?.index;
    if (index === lastIndex) return;
    lastIndex = index;
    for (const line of lines) line.value.textContent = fmt(line.values[index], data.levels);
  }

  function load(result, length, segments) {
    data = result;
    rows = segments;
    time = 0;
    duration = length;
    range.max = length;
    threshold = 0;
    ranges = [];
    select.value = "axes";
    document.getElementById("view").hidden = !!data.levels;
    for (const item of select.options)
      item.disabled = !Object.keys(data[item.value] || {}).length && item.value !== "axes";
    setView();
  }

  select.addEventListener("change", setView);
  new ResizeObserver(draw).observe(graph);
  range.addEventListener("input", () => seek(Number(range.value)));
  return {
    load,
    update,
    select(kept, lower) {
      ranges = kept;
      threshold = lower;
      draw();
    },
  };
}
