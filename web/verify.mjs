import { chromium } from "playwright-core";
import fs from "node:fs";
import assert from "node:assert/strict";
const url = "http://127.0.0.1:8176";
const browser = await chromium.launch({
  channel: "chrome",
  headless: true,
  args: ["--disable-gpu",
    "--use-fake-device-for-media-stream",
    "--use-fake-ui-for-media-stream",
  ],
});
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 960 },
    reducedMotion: "reduce",
  });
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(url);
  await page.waitForSelector(".ready", { timeout: 90000 });
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: "../reports/home.png", fullPage: true });
  await page.setViewportSize({ width: 390, height: 850 });
  await page.screenshot({ path: "../reports/mobile.png", fullPage: true });
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.locator(".hero .primary").click();
  const file = fs
    .readFileSync("../reports/calibration/split.csv", "utf8")
    .split("\n")[1]
    .split(",")[0];
  await page
    .locator("input[type=file]")
    .setInputFiles("../data/detection/valid/images/" + file);
  await page.locator(".full").click();
  await page.waitForSelector(".details", { timeout: 60000 });
  await page.screenshot({ path: "../reports/analysis.png" });
  console.log(await page.locator(".details").innerText());
  await page.getByText("Orijinali göster").click();
  assert.equal(await page.locator(".boxes").count(), 0);
  for (const path of ["history", "statistics", "model", "settings", "camera"]) {
    await page.locator('nav a[href="#' + path + '"]').click();
    await page.waitForTimeout(600);
    console.log(path, (await page.locator("main").innerText()).slice(0, 65));
    if (path === "history") {
      const download = page.waitForEvent("download");
      await page.getByText("CSV").click();
      await download;
    }
    if (path === "camera") {
      await page.locator("main .primary").click();
      await page.waitForTimeout(3000);console.log(await page.locator("main").innerText());await page.waitForSelector(".details");
      await page.locator("main .primary").click();
    }
  }
  await page.setViewportSize({ width: 375, height: 812 });
  for (const path of [
    "overview",
    "analyze",
    "history",
    "statistics",
    "model",
    "settings",
    "camera",
  ]) {
    await page.goto(url + "/#" + path);
    await page.waitForTimeout(300);
    if (
      await page.evaluate(
        () => document.documentElement.scrollWidth > innerWidth,
      )
    )
      console.log("overflow", path);
  }
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.locator(".language").click();
  await page.waitForSelector("html[lang=en]");
  await page.evaluate(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      throw new DOMException("Denied", "NotAllowedError");
    };
  });
  await page.locator("main .primary").click();
  await page.getByText(/Camera access denied/).waitFor();
  const bad = await page.request.post(url + "/api/analyze", {
    headers: { "X-FruitInspect": "1" },
    multipart: {
      file: {
        name: "bad.jpg",
        mimeType: "image/jpeg",
        buffer: Buffer.from("invalid"),
      },
    },
  });
  assert.equal(bad.status(), 422);
  console.log("English, permission denial, invalid JPEG OK");
  console.log(errors);
  assert.equal(errors.length, 0);
} finally {
  await browser.close();
}


