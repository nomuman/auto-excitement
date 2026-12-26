const assert = require("node:assert/strict");
const { readFile } = require("node:fs/promises");
const { resolve } = require("node:path");
const test = require("node:test");
const { pathToFileURL } = require("node:url");
const { chromium, webkit } = require("playwright");

for (const engine of [chromium, webkit]) {
  test(`${engine.name()} previews omitted footage without changing what is kept`, async (t) => {
    const browser = await engine.launch();
    t.after(() => browser.close());
    const page = await browser.newPage({ offline: true, viewport: { width: 320, height: 650 } });
    page.setDefaultTimeout(6000);
    await page.goto(pathToFileURL(resolve("static/index.html")).href);
    await page.locator("#keptList summary").click();
    const omitted = page.locator("#previewOmitted");
    const include = page.getByRole("checkbox");
    const video = page.locator("#video");
    await include.nth(1).uncheck();
    await omitted.press("Enter");
    await page.waitForFunction(() => !document.querySelector("video").paused);
    const time = await video.evaluate(v => v.currentTime);
    assert.ok(time >= 3.75 && time < 5.75);
    assert.equal(await omitted.getAttribute("aria-pressed"), "true");
    assert.equal(await page.locator("#kept").textContent(), "6.75");
    await video.evaluate(v => { v.currentTime = 14.5; });
    await page.waitForFunction(() => document.querySelector("video").currentTime >= 17);
    assert.equal(await include.nth(1).isChecked(), false);
    await include.nth(1).check();
    assert.ok(await video.evaluate(v => v.paused));
    assert.equal(await omitted.getAttribute("aria-pressed"), "false");
    await page.locator("#cutThresh").press("Home");
    assert.ok(await omitted.isDisabled());
    await page.locator("#reset").click();
    assert.ok(await omitted.isEnabled());
    await video.evaluate((v) => {
      v.removeAttribute("src");
      v.load();
    });
    await page.locator("#cutThresh").press("End");
    assert.ok(await omitted.isDisabled());
  });

  test(`${engine.name()} keeps video controls reachable with large text`, async (t) => {
    const browser = await engine.launch();
    t.after(() => browser.close());
    const page = await browser.newPage();
    await page.goto(pathToFileURL(resolve("static/index.html")).href);
    await page.locator("#seek").waitFor();
    const chart = page.locator("#chart");
    assert.ok((await chart.boundingBox()).height >= 44, "chart selector");
    await chart.selectOption("networks");
    assert.equal(await chart.inputValue(), "networks");
    await page.evaluate(() => (document.documentElement.style.fontSize = "200%"));
    for (const width of [926, 720, 390, 320]) {
      await page.setViewportSize({ width, height: 650 });
      for (const button of ["#openFile", "#seek", "#mute", "#fullscreen", "#export"]) {
        const box = await page.locator(button).boundingBox();
        assert.ok(box && box.width >= 40 && box.x >= 0 && box.x + box.width <= width + 1, button);
      }
      const visible = await page
        .locator(".transport")
        .evaluate((bar) => bar.scrollWidth <= bar.clientWidth + 1);
      assert.ok(visible, `transport at ${width}px`);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    }
    await page.locator("#openFile").click();
    const dialog = page.locator("dialog[open]");
    assert.ok(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth + 1));
  });

  test(`${engine.name()} keeps only selected intervals in the offline export`, async (t) => {
    const browser = await engine.launch();
    t.after(() => browser.close());
    const page = await browser.newPage({ viewport: { width: 320, height: 650 } });
    page.setDefaultTimeout(6000);
    const requests = [];
    await page.route(/^https?:/, (route) => {
      requests.push(route.request().method());
      return route.abort();
    });
    await page.goto(pathToFileURL(resolve("static/index.html")).href);
    await page.locator("#keptList summary").click();
    const include = page.getByRole("checkbox");
    assert.equal(await include.count(), 3);
    await include.nth(1).press("Space");
    assert.equal(await include.nth(1).isChecked(), false);
    assert.equal(await page.locator("#selection i").count(), 2);
    const middle = page.locator("#ranges button").nth(1);
    assert.match(await middle.innerText(), /4\.25\s*秒/);
    await middle.click();
    const video = page.locator("#video");
    await page.waitForFunction(() => !document.querySelector("video").paused);
    assert.equal(await middle.getAttribute("aria-pressed"), "true");
    assert.equal(await page.locator("#previewCut").getAttribute("aria-pressed"), "false");
    const visible = await video.boundingBox();
    assert.ok(visible.y >= -1 && visible.y + visible.height <= 650);
    await page.waitForFunction(() => document.querySelector("video").paused);
    assert.ok(Math.abs((await video.evaluate((v) => v.currentTime)) - 10) < 0.02);
    assert.equal(await middle.getAttribute("aria-pressed"), "false");
    assert.equal(await include.nth(1).isChecked(), false);
    const threshold = page.locator("#cutThresh");
    await threshold.press("End");
    assert.equal(await include.count(), 0);
    const omitted = page.locator("#previewOmitted");
    assert.ok(await omitted.isVisible());
    await video.evaluate((v) => { v.playbackRate = 4; });
    await omitted.click();
    await page.waitForFunction(() => !document.querySelector("video").paused);
    assert.ok(await video.evaluate((v) => v.currentTime < 2));
    assert.equal(await omitted.getAttribute("aria-pressed"), "true");
    assert.ok(await page.locator("#previewCut").isDisabled());
    assert.ok(await page.locator("#export").isDisabled());
    await page.waitForFunction(() => document.querySelector("video").paused, null, { timeout: 10000 });
    assert.ok(await video.evaluate((v) => Math.abs(v.currentTime - 18) < 0.02));
    assert.equal(await omitted.getAttribute("aria-pressed"), "false");
    assert.equal(await page.locator("#selection i").count(), 0);
    assert.ok(await page.locator("#export").isDisabled());
    await video.evaluate((v) => { v.playbackRate = 1; });
    await threshold.fill("0");
    assert.equal(await include.nth(1).isChecked(), false);
    const duration = page.locator("#cutMinKeep");
    await duration.press("End");
    assert.equal(await include.count(), 0);
    await duration.press("Home");
    assert.equal(await include.count(), 3);
    assert.equal(await include.nth(1).isChecked(), false);
    const summary = await page.locator("#count").innerText();
    assert.match(summary, /^2 /);
    await page.locator("#export").click();
    assert.equal(await page.locator("#downloadJson").isVisible(), true);
    assert.equal(await page.locator("#ffmpegCmd").isVisible(), false);
    await page.locator("#videoExport summary").press("Enter");
    assert.equal(await page.locator("#ffmpegCmd").isVisible(), true);
    assert.equal(await page.locator("#exampleDownload").isVisible(), false);
    assert.match(await page.locator("#sourceNote").innerText(), /scene\.mp4/);
    const event = page.waitForEvent("download");
    await page.locator("#downloadJson").click();
    const file = await event;
    const result = JSON.parse(await readFile(await file.path(), "utf8"));
    assert.deepEqual(result.intervals, [
      { start: 0, end: 3.75 },
      { start: 14, end: 17 },
    ]);
    await page.keyboard.press("Escape");
    await page.locator("#export").click();
    assert.equal(await page.locator("#ffmpegCmd").isVisible(), false);
    await page.keyboard.press("Escape");
    await include.first().uncheck();
    await page.locator("#previewCut").click();
    await page.waitForFunction(() => document.getElementById("video").currentTime >= 14);
    await include.last().uncheck();
    assert.equal(await page.locator("#video").evaluate((video) => video.paused), true);
    assert.equal(await page.locator("#previewCut").isDisabled(), true);
    assert.equal(await page.locator("#export").isDisabled(), true);
    assert.equal(await include.count(), 3);
    await page.locator("#reset").click();
    assert.equal(await page.getByRole("checkbox", { checked: true }).count(), 3);
    assert.equal(await page.locator("#export").isEnabled(), true);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320);
    await page.locator("#openFile").click();
    assert.equal(await page.getByRole("radio").count(), 0);
    assert.match(await page.locator("#importDialog").innerText(), /送信しません/);
    assert.deepEqual(requests, []);
  });

  test(`${engine.name()} switches from a selected file back to the sample`, async (t) => {
    const browser = await engine.launch();
    t.after(() => browser.close());
    const page = await browser.newPage();
    const errors = [];
    page.on("console", (message) => {
      if (message.type() === "error") errors.push(message.text());
    });
    await page.goto(pathToFileURL(resolve("static/index.html")).href);
    await page.evaluate(() => {
      const revoke = URL.revokeObjectURL;
      URL.revokeObjectURL = (url) => {
        const video = document.querySelector("#video");
        window.releasedWhileInUse = video.currentSrc === url || video.src === url;
        revoke.call(URL, url);
      };
    });
    await page.locator("#openFile").click();
    await page.setInputFiles("#file", "static/scene.mp4");
    await page.locator("#run").click();
    await page.waitForFunction(() => document.querySelector("#video").currentSrc.startsWith("blob:"));
    await page.locator("#sample").click();
    await page.locator("#play").click();
    await page.waitForFunction(() => {
      const video = document.querySelector("#video");
      return video.currentSrc.endsWith("/scene.mp4") && video.currentTime > 0;
    });
    assert.equal(await page.evaluate(() => window.releasedWhileInUse), false);
    assert.deepEqual(errors, []);
  });
}

for (const engine of [chromium, webkit]) {
  test(`${engine.name()} rescues a quiet moment independently of cut settings and exports it once`, async t => {
    const browser = await engine.launch();
    t.after(() => browser.close());
    const page = await browser.newPage({ offline: true, viewport: { width: 320, height: 690 } });
    page.setDefaultTimeout(5000);
    await page.goto(pathToFileURL(resolve("static/index.html")).href);
    const pin = page.locator("#pin");
    await page.locator("#keptList summary").click();
    await page.getByRole("checkbox").nth(1).uncheck();
    await page.locator("#seek").fill("8");
    await pin.click();
    await pin.press("Enter");
    assert.equal(await page.locator("#moments button").count(), 1);
    assert.equal(await page.locator("#kept").innerText(), "7.75");
    await page.locator("#cutThresh").press("End");
    await page.locator("#cutMinKeep").press("End");
    assert.equal(await page.locator("#kept").innerText(), "1.0");
    await page.locator("#seek").fill("8.25");
    await pin.click();
    assert.equal(await page.locator("#kept").innerText(), "1.25");
    await page.locator("#export").click();
    assert.match(await page.locator("#ffmpegCmd").textContent(), /trim=start=7\.5:end=8\.75/);
    const event = page.waitForEvent("download");
    await page.locator("#downloadJson").click();
    const json = JSON.parse(await readFile(await (await event).path(), "utf8"));
    assert.deepEqual(json.intervals, [{ start: 7.5, end: 8.75 }]);
    assert.equal(json.protected_intervals.length, 2);
    await page.keyboard.press("Escape");
    await page.locator("#moments button").first().click();
    assert.equal(await page.locator("#kept").innerText(), "1.0");
    await page.locator("#moments button").click();
    assert.ok(await page.locator("#export").isDisabled());
    await page.locator("#cutThresh").fill("0");
    await page.locator("#cutMinKeep").fill("1");
    assert.equal(await page.getByRole("checkbox").nth(1).isChecked(), false);
    await pin.click();
    await page.locator("#reset").click();
    assert.equal(await page.locator("#moments button").count(), 0);
    assert.equal(await page.locator("#kept").innerText(), "11.0");
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320);
  });
}

for (const engine of [chromium, webkit]) {
  test(engine.name() + " plays both sides of one join without changing the edit", async t => {
    const browser = await engine.launch();
    t.after(() => browser.close());
    const page = await browser.newPage({ offline: true, viewport: { width: 320, height: 650 } });
    page.setDefaultTimeout(5500);
    await page.goto(pathToFileURL(resolve("static/index.html")).href);
    await page.locator("#joinList summary").press("Enter");
    const joins = page.locator("#joins button");
    await joins.nth(1).waitFor();
    await page.locator("#keptList summary").click();
    await page.getByRole("checkbox").nth(1).uncheck();
    assert.equal(await joins.count(), 1);
    assert.match(await joins.innerText(), /00:03.75 → 00:14.00/);
    await joins.press("Enter");
    const video = page.locator("#video");
    await page.waitForFunction(() => !document.querySelector("video").paused);
    const time = await video.evaluate(v => v.currentTime);
    assert.ok(time >= 2.75 && time < 3.75);
    await page.waitForFunction(() => document.querySelector("video").paused);
    assert.ok(await video.evaluate(v => Math.abs(v.currentTime - 15) < 0.02));
    assert.equal(await page.locator("#kept").innerText(), "6.75");
    assert.equal(await joins.getAttribute("aria-pressed"), "false");
    await page.locator("#seek").fill("8");
    await page.locator("#pin").click();
    assert.equal(await joins.count(), 2);
    await joins.first().click();
    await page.locator("#cutThresh").press("End");
    assert.ok(await video.evaluate(v => v.paused));
    assert.ok(await page.locator("#joinList").isHidden());
    await page.locator("#reset").click();
    assert.equal(await joins.count(), 2);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320);
  });
}

for (const engine of [chromium, webkit]) {
  test(engine.name() + " shows the video on both sides of a join in portrait and landscape", async t => {
    const browser = await engine.launch();
    t.after(() => browser.close());
    for (const [width, height] of [[768, 1024], [812, 375], [320, 640]]) {
      const page = await browser.newPage({ offline: true, viewport: { width, height } });
      page.setDefaultTimeout(5000);
      await page.goto(pathToFileURL(resolve("static/index.html")).href);
      await page.locator("#keptList summary").click();
      await page.getByRole("checkbox").nth(1).uncheck();
      await page.locator("#joinList summary").click();
      await page.locator("#joins button").click();
      for (const [start, end] of [[2.75, 3.75], [14, 15]]) {
        await page.waitForFunction(([a, b]) => {
          const video = document.querySelector("#video");
          return !video.paused && !video.seeking && video.currentTime >= a && video.currentTime < b;
        }, [start, end]);
        const box = await page.locator("#video").boundingBox();
        assert.ok(box.height > 100 && box.y >= -1 && box.y + box.height <= height + 1,
          width + "×" + height + " @ " + start + "s " + JSON.stringify(box));
        const controls = await page.locator(".transport").boundingBox();
        assert.ok(controls.y >= box.y + box.height - 1 && controls.y + controls.height <= height + 1);
      }
      await page.close();
    }
  });
}
