const assert = require("node:assert/strict");
const { readFile } = require("node:fs/promises");
const { resolve } = require("node:path");
const test = require("node:test");
const { pathToFileURL } = require("node:url");
const { chromium, webkit } = require("playwright");

for (const engine of [chromium, webkit]) {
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
    const summary = await page.locator("#count").innerText();
    assert.match(summary, /^2 /);
    await page.locator("#export").click();
    const event = page.waitForEvent("download");
    await page.locator("#downloadJson").click();
    const file = await event;
    const result = JSON.parse(await readFile(await file.path(), "utf8"));
    assert.deepEqual(result.intervals, [{ start: 0, end: 3.75 }, { start: 14, end: 17 }]);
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
    assert.deepEqual(requests, []);
  });
}
