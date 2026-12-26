(() => {
  const byId = (id) => document.getElementById(id);
  const video = byId("video");
  const poster = video.poster;
  const movie = byId("exampleDownload");
  const timeline = makeTimeline((seconds) => seek(seconds));
  const threshold = byId("cutThresh"),
    minimum = byId("cutMinKeep");
  const slider = byId("seek");
  const preview = byId("previewCut");
  const omitted = byId("previewOmitted");
  const dialog = byId("importDialog");
  let clip, rows, ranges, defaultLower, defaultMin, surface;
  let request,
    file,
    animation,
    reviewing,
    lastTime = -1;
  let marks = [];
  const excluded = new Set();
  const pin = byId("pin");
  const moments = new Map();
  const clamp = (n, limit) => Math.min(limit, Math.max(0, n));
  const fmt = (n) => n.toFixed(2).replace(/0$/, "");
  function clock(time) {
    const ticks = Math.round(time * 100);
    return (
      String(Math.floor(ticks / 6000)).padStart(2, "0") +
      ":" +
      String(Math.floor(ticks / 100) % 60).padStart(2, "0") +
      "." +
      String(ticks % 100).padStart(2, "0")
    );
  }
  function rangeStyle(input, text) {
    const fraction = (input.valueAsNumber - Number(input.min)) / (Number(input.max) - Number(input.min));
    input.style.setProperty("--value", fraction * 100 + "%");
    input.setAttribute("aria-valuetext", text);
  }
  function symbol(id, name, label) {
    byId(id)
      .querySelector("use")
      .setAttribute("href", "#i-" + name);
    byId(id).setAttribute("aria-label", label);
  }
  function setReview(next) {
    reviewing?.button.setAttribute("aria-pressed", "false");
    reviewing = next;
    reviewing?.button.setAttribute("aria-pressed", "true");
    for (const button of [preview, omitted]) {
      const playing = reviewing?.button === button;
      const label = playing ? "再生を停止" : button === preview ? "選択部分を再生" : "外す部分を再生";
      symbol(button.id, playing ? "pause" : "play", label);
      button.querySelector("span").textContent = label;
    }
  }
  function review(button, intervals) {
    if (reviewing?.button === button) return stop();
    if (!intervals.length) return;
    const monitor = byId("monitor");
    const bounds = monitor.getBoundingClientRect();
    if (bounds.top < 0 || bounds.bottom > window.innerHeight) {
      monitor.scrollIntoView({ block: "center", behavior: "instant" });
    }
    video.currentTime = intervals[0][0];
    setReview({ button, intervals });
    play();
  }

  function problem(message = "") {
    byId("problem").textContent = message;
    byId("problem").hidden = !message;
  }
  function sync() {
    const t = clamp(video.currentTime, clip.duration);
    slider.value = t;
    const stamp = clock(t);
    if (stamp !== lastTime) {
      byId("current").textContent = stamp;
      rangeStyle(slider, stamp);
      lastTime = stamp;
    }
    timeline.update(t);
    surface?.frame(Cuts.at(rows, t)?.index);
    for (const mark of marks) {
      const current = t >= mark.start && t < mark.end;
      if (current !== mark.active) {
        mark.node.setAttribute("aria-current", String(current));
        mark.active = current;
      }
    }
  }
  function seek(seconds) {
    setReview();
    video.currentTime = clamp(seconds, clip.duration);
    sync();
  }
  function stop() {
    video.pause();
    setReview();
  }
  async function play() {
    problem();
    try {
      await video.play();
    } catch (error) {
      if (error.name === "AbortError") return;
      stop();
      problem("再生できません。動画の形式やサーバーの有効期限をご確認ください。");
    }
  }
  function toggle() {
    if (video.paused) play();
    else stop();
  }
  function update() {
    if (reviewing && !video.seeking) {
      const { intervals } = reviewing;
      const next = Cuts.next(intervals, video.currentTime);
      if (next === null) {
        stop();
        video.currentTime = intervals.at(-1)[1];
      } else if (next > video.currentTime) video.currentTime = next;
    }
    sync();
  }
  function loop() {
    update();
    if (!video.paused) animation = requestAnimationFrame(loop);
  }
  function configurePlayer() {
    video.controls = false;
    document.querySelector(".transport").hidden = false;
    byId("play").onclick = toggle;
    video.onclick = toggle;
    video.onplay = () => {
      symbol("play", "pause", "一時停止");
      cancelAnimationFrame(animation);
      animation = requestAnimationFrame(loop);
    };
    video.onpause = () => {
      symbol("play", "play", "再生");
      cancelAnimationFrame(animation);
      if (video.paused) setReview();
    };
    video.onended = () => {
      setReview();
      sync();
    };
    video.onseeked = update;
    video.ontimeupdate = update;
    video.onloadedmetadata = video.onemptied = updateOmitted;
    video.onerror = () => {
      stop();
      pin.disabled = omitted.disabled = true;
      byId("joinList").hidden = true;
      problem("映像を表示できません。ブラウザが対応する動画を選び直してください。");
    };
    slider.oninput = () => seek(slider.valueAsNumber);
    byId("mute").onclick = () => {
      video.muted = !video.muted;
    };
    video.onvolumechange = () =>
      symbol("mute", video.muted ? "mute" : "audio", video.muted ? "音を出す" : "ミュート");
    const full = byId("fullscreen");
    full.hidden = !document.fullscreenEnabled && !video.webkitEnterFullscreen;
    full.onclick = async () => {
      try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else if (document.fullscreenEnabled) await byId("monitor").requestFullscreen();
        else video.webkitEnterFullscreen();
      } catch {
        problem("全画面を開けませんでした。");
      }
    };
    document.addEventListener("fullscreenchange", () =>
      full.setAttribute("aria-label", document.fullscreenElement ? "全画面を終了" : "全画面"),
    );
    document.addEventListener("keydown", (e) => {
      if (
        e.altKey ||
        e.ctrlKey ||
        e.metaKey ||
        e.shiftKey ||
        document.querySelector("dialog[open]") ||
        e.target.closest("button, input, select, textarea, summary, a, [contenteditable]")
      )
        return;
      if (e.key === " " && !e.repeat) {
        e.preventDefault();
        toggle();
      }
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        seek(video.currentTime + (e.key === "ArrowLeft" ? -1 : 1));
      }
    });
    preview.setAttribute("aria-pressed", "false");
    preview.onclick = () => review(preview, ranges);
  }

  function marker(parent, start, end, content) {
    const node = document.createElement("button");
    node.append(...content);
    node.onclick = () => seek(start);
    marks.push({ node, start, end });
    parent.append(node);
    return node;
  }

  function chapters() {
    marks = [];
    const { data } = clip;
    const frames = byId("frames"),
      words = byId("words");
    frames.replaceChildren();
    words.replaceChildren();
    frames.hidden = !data.thumbs?.length;
    const labels = data.captions?.length ? data.captions : data.words || [];
    words.hidden = !labels.length;
    byId("notes").hidden = frames.hidden && words.hidden;
    for (const [i, frame] of (data.thumbs || []).entries()) {
      const img = new Image();
      img.alt = "";
      img.loading = "lazy";
      img.src = frame.url;
      img.onerror = () => {
        img.hidden = true;
      };
      const t = clamp(frame.t, clip.duration);
      const node = marker(frames, t, data.thumbs[i + 1]?.t ?? clip.duration, [img, clock(t)]);
      node.setAttribute("aria-label", clock(t) + " に移動");
    }
    for (const word of labels) {
      if (!Number.isFinite(word.t) || !Number.isFinite(word.d) || typeof word.text !== "string") continue;
      const time = document.createElement("time");
      time.textContent = clock(Math.max(0, word.t));
      marker(words, word.t, word.t + word.d, [time, word.text]);
    }
  }

  function updateCuts() {
    const lower = threshold.valueAsNumber,
      min = minimum.valueAsNumber;
    const local = clip.kind === "local";
    byId("threshold").value = local ? lower.toFixed(0) + " dBFS" : (lower > 0 ? "+" : "") + lower.toFixed(2);
    byId("minimum").value = fmt(min) + " 秒";
    rangeStyle(threshold, byId("threshold").value);
    rangeStyle(minimum, byId("minimum").value);
    const candidates = Cuts.keep(rows, lower, min);
    const list = byId("ranges");
    list.replaceChildren();
    const choices = candidates.map((range) => intervalChoice(list, range));
    byId("keptList").hidden = !choices.length;
    list.onchange = () => applySelection(choices, lower);
    applySelection(choices, lower);
  }

  function intervalChoice(list, range) {
    const [start, end] = range;
    const time = clock(start) + " – " + clock(end);
    const row = document.createElement("div");
    const playRange = document.createElement("button");
    const length = document.createElement("small");
    length.textContent = fmt(end - start) + "秒";
    playRange.append(time, length);
    playRange.setAttribute("aria-label", time + " の" + length.textContent + "を再生");
    playRange.setAttribute("aria-pressed", "false");
    playRange.onclick = () => review(playRange, [range]);
    const label = document.createElement("label");
    const check = document.createElement("input");
    check.type = "checkbox";
    const key = range.join("/");
    check.checked = !excluded.has(key);
    check.onchange = () => {
      if (check.checked) excluded.delete(key);
      else excluded.add(key);
    };
    check.setAttribute("aria-label", time + " を残す");
    label.append(check, "残す");
    row.append(playRange, label);
    list.append(row);
    return { range, check };
  }

  function updateOmitted() {
    const gaps = Cuts.omitted(ranges, clip.duration);
    pin.disabled = video.readyState < video.HAVE_METADATA || !!video.error;
    omitted.disabled = !gaps.length || pin.disabled;
    omitted.onclick = () => review(omitted, gaps);
    byId("joinList").hidden = pin.disabled || ranges.length < 2;
    showJoins();
  }

  function showJoins() {
    const list = byId("joinList");
    const joins = byId("joins");
    joins.replaceChildren();
    if (!list.open || list.hidden) return;
    for (let i = 0; i + 1 < ranges.length; i++) {
      const [before, after] = Cuts.joinPreview(ranges, i);
      const playJoin = document.createElement("button");
      const gap = document.createElement("small");
      gap.textContent = fmt(after[0] - before[1]) + "秒をカット";
      playJoin.append(clock(before[1]) + " → " + clock(after[0]), gap);
      playJoin.setAttribute("aria-pressed", "false");
      playJoin.onclick = () => review(playJoin, [before, after]);
      joins.append(playJoin);
    }
  }

  byId("joinList").ontoggle = () => {
    if (reviewing && byId("joins").contains(reviewing.button)) stop();
    showJoins();
  };

  function showMoments() {
    const list = byId("moments");
    list.hidden = !moments.size;
    list.replaceChildren();
    for (const [key, [start, end]] of moments) {
      const button = document.createElement("button");
      button.textContent = clock(start) + " – " + clock(end) + "　固定解除 / Unpin ×";
      button.onclick = () => {
        moments.delete(key);
        showMoments();
        updateCuts();
        pin.focus();
      };
      list.append(button);
    }
    list.scrollTop = list.scrollHeight;
  }

  pin.onclick = () => {
    stop();
    const range = Cuts.moment(video.currentTime, clip.duration);
    moments.set(range.join("/"), range);
    showMoments();
    updateCuts();
  };

  function applySelection(choices, lower) {
    if (reviewing) stop();
    const selected = choices.filter(({ check }) => check.checked).map(({ range }) => range);
    ranges = Cuts.withMoments(selected, moments.values());
    const total = ranges.reduce((v, [s, e]) => v + e - s, 0);
    byId("kept").textContent = fmt(total);
    byId("count").textContent = ranges.length + " 区間";
    preview.disabled = byId("export").disabled = !ranges.length;
    updateOmitted();
    const strip = byId("selection");
    strip.replaceChildren();
    for (const [start, end] of ranges) {
      const bar = document.createElement("i");
      bar.style.left = (start / clip.duration) * 100 + "%";
      bar.style.width = ((end - start) / clip.duration) * 100 + "%";
      strip.append(bar);
    }
    timeline.select(ranges, lower);
    const empty = byId("empty");
    empty.hidden = !!ranges.length;
    if (ranges.length) return;
    if (choices.length) empty.textContent = "残す区間を選んでください。";
    else if (clip.kind === "local" && clip.data.levels.every((value) => value < -70))
      empty.textContent = "音のある区間がありません。";
    else empty.textContent = "下限か最短時間を下げてください。";
  }

  function ticks(name, first, middle, last) {
    byId(name).replaceChildren(
      ...[first, middle, last].map((text) => {
        const element = document.createElement("span");
        element.textContent = text;
        return element;
      }),
    );
  }
  function reset() {
    excluded.clear();
    moments.clear();
    showMoments();
    threshold.value = defaultLower;
    minimum.value = defaultMin;
    updateCuts();
  }
  function openClip(next) {
    const { data, kind, duration, url } = next;
    const local = kind === "local";
    const sample = kind === "sample";
    const segments = Cuts.segments(data, duration, local ? data.levels : data.axes?.excitement);
    if (!segments.length) throw Error("表示できる時間のデータがありません。");
    stop();
    surface?.dispose();
    surface = undefined;
    if (clip?.kind === "local") {
      const previous = clip.url;
      video.addEventListener("loadstart", () => URL.revokeObjectURL(previous), { once: true });
    }
    clip = next;
    rows = segments;
    lastTime = -1;
    problem();
    byId("sample").hidden = sample;
    byId("title").textContent = sample ? "海辺を走る列車" : "選択した動画";
    byId("mode").textContent = sample ? "見本 · 架空のスコア" : local ? "音量 · 端末内" : "TRIBEv2 · 予測値";
    video.setAttribute("aria-label", sample ? "海辺を走る列車。音声は走行音と汽笛です。" : "選択した動画");
    if (sample) video.poster = poster;
    else video.removeAttribute("poster");
    video.src = url;
    slider.max = duration;
    byId("duration").textContent = clock(duration);
    byId("length").textContent = "/ " + fmt(duration) + " 秒";
    byId("thresholdLabel").textContent = local ? "音量の下限" : sample ? "スコアの下限" : "Excitement の下限";
    threshold.min = local ? -70 : -2;
    threshold.max = local ? 0 : 2;
    threshold.step = local ? 1 : 0.05;
    if (local) {
      const levels = data.levels.slice().sort((a, b) => a - b);
      defaultLower = Math.max(-70, Math.floor(levels[Math.floor(levels.length * 0.3)]));
      ticks("scale", "−70", "−35", "0");
    } else {
      defaultLower = sample ? 0 : -0.3;
      ticks("scale", "−2.0", "0", "+2.0");
    }
    minimum.max = Math.min(10, Math.max(0.5, Math.ceil(duration)));
    defaultMin = duration < 1 ? 0 : local ? 0.25 : 1;
    ticks("seconds", "0", Number(minimum.max) / 2, minimum.max + " 秒");
    timeline.load(data, duration, rows);
    chapters();
    const brain = byId("brain");
    brain.hidden = !data.preds_url;
    if (data.preds_url) surface = makeSurface(data);
    reset();
    sync();
  }
  function example() {
    openClip({ kind: "sample", data: coastExample(), duration: 18, url: movie.href });
  }
  function download(name, text, type) {
    const link = document.createElement("a");
    link.download = name;
    link.href = URL.createObjectURL(new Blob([text], { type }));
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  }

  function openDialog(target) {
    stop();
    byId(target).showModal();
  }

  function exportCuts() {
    if (!ranges.length) return;
    const sample = clip.kind === "sample";
    byId("videoExport").open = false;
    const result = {
      mode: clip.kind,
      metric: clip.kind === "local" ? "rms_dbfs" : "excitement",
      threshold: threshold.valueAsNumber,
      minimum_seconds: minimum.valueAsNumber,
      intervals: ranges.map(([start, end]) => ({ start, end })),
    };
    if (moments.size) {
      result.protected_intervals = Array.from(moments.values(), ([start, end]) => ({ start, end }));
    }
    const script = Cuts.command(ranges);
    byId("description").textContent =
      (sample ? "見本 · " : "") + ranges.length + " 区間、計 " + byId("kept").textContent + " 秒";
    const useFile = sample && movie.protocol === "file:";
    movie.hidden = !sample || useFile;
    const note = byId("sourceNote");
    if (useFile) {
      note.textContent = "scene.mp4 を input.mp4 としてコピーします。";
    } else {
      note.textContent = sample
        ? "見本を input.mp4 として保存します。"
        : "元の動画を input.mp4 としてコピーします。";
    }
    byId("ffmpegCmd").textContent = script;
    byId("downloadFfmpeg").onclick = () =>
      download("keep.sh", "#!/bin/sh\nset -eu\n" + script + "\n", "text/x-shellscript");
    byId("downloadJson").onclick = () =>
      download("intervals.json", JSON.stringify(result, null, 2) + "\n", "application/json");
    const status = byId("copyStatus");
    status.textContent = "";
    byId("copyFfmpeg").onclick = async () => {
      try {
        await navigator.clipboard.writeText(script);
        status.textContent = "コマンドをコピーしました。";
      } catch {
        status.textContent = "コピーできません。手動で選ぶか、.sh を保存してください。";
      }
    };
    openDialog("exportDialog");
  }

  function importControls() {
    const local = byId("local"),
      server = byId("server");
    const run = byId("run"),
      input = byId("file"),
      area = byId("drop");
    const language = byId("language");
    const status = byId("status");
    const bar = byId("progress");
    const enabled =
      !!document.querySelector('meta[name="tribev2"][content="enabled"]') &&
      ["http:", "https:"].includes(location.protocol);
    if (enabled) {
      byId("serverHint").textContent = byId("serverHint").textContent.replace("このサーバー", location.host);
    } else {
      server.closest("fieldset").replaceWith(byId("localHint"));
    }

    function pending(active) {
      run.disabled = input.disabled = local.disabled = language.disabled = active;
      server.disabled = active || !enabled;
      bar.hidden = !active;
    }
    function progress(message, percent) {
      status.className = "";
      if (Number.isFinite(percent)) {
        bar.value = clamp(percent, 100);
        status.textContent = message + " · " + bar.value + "%";
      } else {
        bar.removeAttribute("value");
        status.textContent = message;
      }
    }
    function method() {
      byId("languages").hidden = !server.checked;
      if (enabled) {
        byId("localHint").hidden = server.checked;
        byId("serverHint").hidden = !server.checked;
      }
      run.textContent = local.checked ? "端末内で開く" : "動画を送信して予測";
      status.textContent = "";
    }
    function setFile(value) {
      file = value;
      byId("filename").textContent = file?.name || "ファイルを選ぶかドロップ";
      byId("filesize").textContent = file
        ? (file.size / 1000000).toFixed(2) + " MB · 変更する"
        : "音声付きの動画";
      status.textContent = "";
    }
    input.onchange = () => setFile(input.files[0]);
    local.onchange = server.onchange = method;
    area.ondragover = (e) => {
      e.preventDefault();
      if (!request) area.classList.add("active");
    };
    area.ondragleave = () => area.classList.remove("active");
    area.ondrop = (e) => {
      e.preventDefault();
      area.classList.remove("active");
      if (!request) {
        input.value = "";
        setFile(e.dataTransfer.files[0]);
      }
    };
    byId("openFile").onclick = () => {
      local.checked = true;
      method();
      pending(false);
      openDialog("importDialog");
    };
    dialog.onclose = () => {
      request?.abort();
      request = undefined;
      input.value = "";
      setFile(null);
    };
    run.onclick = async () => {
      if (request) return;
      if (!file?.size || !/\.(mp4|mov|m4v|webm|mkv|avi|mpg|mpeg|3gp|ts)$/i.test(file.name)) {
        status.textContent = "MP4 などの動画を選んでください。";
        status.className = "error";
        return;
      }
      pending(true);
      request = new AbortController();
      const { signal } = request;
      const remote = server.checked && enabled;
      let result;
      try {
        result = remote
          ? await Source.predict(file, language.value, progress, signal)
          : await Source.local(file, progress, signal);
        signal.throwIfAborted();
        openClip(result);
        dialog.close();
      } catch (error) {
        if (result?.kind === "local" && clip !== result) URL.revokeObjectURL(result.url);
        if (!signal.aborted) {
          status.className = "error";
          status.textContent =
            error instanceof Source.UserError
              ? error.message
              : remote
                ? "解析結果を取得できません。送信先と動画を確認して再試行してください。"
                : "音声を処理できません。短い MP4 で再試行してください。";
        }
      } finally {
        if (request?.signal === signal) {
          pending(false);
          request = undefined;
        }
      }
    };
  }

  configurePlayer();
  importControls();
  threshold.oninput = minimum.oninput = updateCuts;
  byId("reset").onclick = reset;
  byId("sample").onclick = example;
  byId("export").onclick = exportCuts;
  byId("guide").onclick = () => openDialog("guideDialog");
  for (const button of document.querySelectorAll(".close"))
    button.onclick = () => button.closest("dialog").close();
  example();
})();
