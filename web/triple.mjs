import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import fs from "node:fs";
const browser = await chromium.launch({ channel: "chrome", headless: true });
const base = "http://127.0.0.1:8176";
const data = fs
  .readFileSync("../reports/guard.csv", "utf8")
  .trim()
  .split("\n")
  .slice(1)
  .map((x) => x.trim().split(","))
  .filter((x) => x[1] === "0.0" && x.at(-1) === "True")
  .slice(0, 3)
  .map((r) =>
    fs
      .readFileSync("../data/detection/valid/images/" + r[0])
      .toString("base64"),
  );
try {
  const p = await browser.newPage({ viewport: { width: 1440, height: 950 } });
  p.on("pageerror", console.log);
  await p.addInitScript((images) => {
    const devices = images.map((_, i) => ({
      kind: "videoinput",
      label: "Test " + (i + 1),
      deviceId: "test" + i,
    }));
    navigator.mediaDevices.enumerateDevices = async () => devices;
    navigator.mediaDevices.getUserMedia = async ({ video }) => {
      const i = devices.findIndex((d) => d.deviceId === video.deviceId.exact);
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 640;
      const img = new Image();
      img.src = "data:image/jpeg;base64," + images[i];
      await img.decode();
      const paint = () => canvas.getContext("2d").drawImage(img, 0, 0);
      paint();
      const stream = canvas.captureStream(15);
      const id = setInterval(() => {
        if (stream.active) paint();
        else clearInterval(id);
      }, 66);
      return stream;
    };
  }, data);
  await p.goto(base + "/#camera");
  await p.waitForSelector(".system .ready");
  await p.locator("main .primary").click();
  await p.waitForFunction(
    () => document.querySelectorAll(".triple .ready").length === 3,
  );
  await p.waitForFunction(() =>
    Array.from(document.querySelectorAll(".triple small")).every((x) =>
      x.innerText.includes("5/5"),
    ),
  );
  assert.equal(
    new Set(
      await p
        .locator(".triple select")
        .evaluateAll((a) => a.map((k) => k.value)),
    ).size,
    3,
  );
  await p.waitForSelector(".details");
  console.log(await p.locator(".details").innerText());
  await p.screenshot({ path: "../reports/three_camera.png", fullPage: true });
  const history = async () =>
    await (await p.request.get(base + "/api/history")).json();
  const before = (await history()).length;
  await p.getByText("Sonraki ölçümü kaydet").click();
  await p.waitForSelector(".toast");
  const rows = await history();
  assert.equal(rows.length, before + 1);
  assert.equal(Object.keys(rows[0].views).length, 3);
  await p.locator("main .primary").click();
  assert.equal(
    await p
      .locator("video")
      .evaluateAll((a) => a.filter((v) => v.srcObject?.active).length),
    0,
  );
} finally {
  await browser.close();
}
