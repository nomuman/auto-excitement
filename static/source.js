const Source = (() => {
  class UserError extends Error {}
  const phases = {
    "Normalizing video": "動画を変換しています",
    "Extract audio": "音声を取り出しています",
    "Extracting words": "文字起こしをしています",
    "Add context": "文脈を読み取っています",
    "Computing word embeddings": "言葉を処理しています",
    "Loading weights": "モデルを準備しています",
    "Encoding video": "映像を処理しています",
    "Building dataloader": "入力を準備しています",
    Predicting: "予測しています",
    Reducing: "予測値を集計しています",
    "Extracting thumbnails": "場面を抽出しています",
    "Decoding audio waveform": "波形を作っています",
    "Saving predictions": "結果を準備しています",
  };

  function media(url, signal) {
    return new Promise((resolve, reject) => {
      const probe = document.createElement("video");
      const stop = () => finish(false);
      const timeout = setTimeout(stop, 30000);
      function finish(ok) {
        clearTimeout(timeout);
        signal.removeEventListener("abort", stop);
        probe.onloadedmetadata = probe.onerror = null;
        const length = probe.duration;
        probe.removeAttribute("src");
        probe.load();
        if (ok && Number.isFinite(length) && length > 0) resolve(length);
        else reject(new UserError("動画を読み込めません。短い MP4（H.264 / AAC）をお試しください。"));
      }
      signal.addEventListener("abort", stop, { once: true });
      probe.onloadedmetadata = () => finish(probe.videoWidth > 0);
      probe.onerror = stop;
      probe.muted = true;
      probe.preload = "metadata";
      probe.src = url;
    });
  }

  async function local(file, progress, signal) {
    if (file.size > 120000000) throw new UserError("120 MB 以内の動画を選んでください。");
    const url = URL.createObjectURL(file);
    try {
      progress("動画の長さを確認しています");
      const duration = await media(url, signal);
      if (duration > 180) throw new UserError("3分以内の動画を選んでください。");
      progress("端末内で音量を調べています");
      const bytes = await file.arrayBuffer();
      signal.throwIfAborted();
      const buffer = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(bytes).catch(() => null);
      signal.throwIfAborted();
      if (!buffer?.numberOfChannels)
        throw new UserError("音声を読み取れません。音声付きの MP4 をお試しください。");
      const channels = Array.from({ length: buffer.numberOfChannels }, (_, i) => buffer.getChannelData(i));
      return { url, duration, kind: "local", data: Cuts.volume(channels, buffer.sampleRate, duration) };
    } catch (error) {
      URL.revokeObjectURL(url);
      throw error;
    }
  }

  function events(id, progress, signal) {
    return new Promise((resolve, reject) => {
      const stream = new EventSource("/events/" + id);
      const cancel = () => finish();
      const fail = () =>
        finish(new UserError("結果を取得できませんでした。サーバーの状態をご確認ください。"));
      function finish(error, result) {
        stream.close();
        signal.removeEventListener("abort", cancel);
        if (result) resolve(result);
        else reject(error);
      }
      signal.addEventListener("abort", cancel, { once: true });
      stream.onmessage = (event) => {
        let item;
        try {
          item = JSON.parse(event.data);
        } catch {
          fail();
          return;
        }
        if (item.type === "progress") progress(phases[item.phase] || "処理しています", item.percent);
      };
      stream.addEventListener("result", (event) => {
        try {
          finish(null, JSON.parse(event.data));
        } catch {
          fail();
        }
      });
      stream.onerror = (event) => {
        if (event.data)
          finish(new UserError("予測に失敗しました。映像と音声がある動画で再試行してください。"));
        else fail();
      };
    });
  }

  async function predict(file, language, progress, signal) {
    const body = new FormData();
    const suffix = file.name.split(".").pop().toLowerCase();
    body.append("video", file, "input." + suffix);
    body.append("language", language);
    progress("動画を送信しています");
    const response = await fetch("/predict", { method: "POST", body, signal, redirect: "error" });
    if (response.status === 403)
      throw new UserError("送信が拒否されました。サーバーのページを開き直してください。音量で選ぶ場合は送信不要です。");
    if (!response.ok) throw new UserError("送信できません。動画形式とサーバーの状態を確認してください。");
    const { job_id: id } = await response.json();
    if (!/^[0-9a-f]{32}$/.test(id))
      throw new UserError("処理番号を取得できません。サーバーの状態を確認してください。");
    signal.throwIfAborted();
    progress("サーバーで処理を待っています");
    const data = await events(id, progress, signal);
    signal.throwIfAborted();
    const root = "/jobs/" + id + "/";
    const url = data.preview_url === root + "preview" ? data.preview_url : root + "video";
    const duration = await media(url, signal);
    data.thumbs = (data.thumbs || []).filter(
      ({ url, t }) =>
        Number.isFinite(t) &&
        t >= 0 &&
        t < duration &&
        typeof url === "string" &&
        url.startsWith(root) &&
        /^thumbs\/\d+\.jpg$/.test(url.slice(root.length)),
    );
    if (data.mesh_url !== "/static/mesh/fsaverage5.bin" || data.preds_url !== root + "predictions")
      delete data.preds_url;
    return { url, duration, data, kind: "server" };
  }
  return { local, predict, UserError };
})();
