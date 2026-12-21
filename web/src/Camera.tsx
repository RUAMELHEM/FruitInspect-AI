import { useRef, useState, useEffect } from "react";
import { Video, Save, Square, RefreshCw } from "lucide-react";
import { Details, Boxes, fruit, t, type Props, type Row } from "./shared";
const angles = ["left", "front", "right"];
const labels = t("Sol,Ön,Sağ", "Left,Front,Right").split(",");
const available = async () =>
  (await navigator.mediaDevices.enumerateDevices()).filter(
    (d) => d.kind === "videoinput" && d.deviceId,
  );
const release = (s?: MediaStream) => s?.getTracks().forEach((k) => k.stop());

export function Camera({ model, refresh, notify }: Props) {
  const videos = useRef<HTMLVideoElement[]>([]),
    streams = useRef<(MediaStream | undefined)[]>([]),
    generation = useRef(0),
    persist = useRef(false),
    session = useRef("");
  const [options, list] = useState<MediaDeviceInfo[]>([]),
    [selected, select] = useState(["", "", ""]);
  const [on, setOn] = useState(false),
    [connected, setConnected] = useState<number[]>([]),
    [error, warn] = useState(""),
    [row, result] = useState<Row>(),
    [fps, speed] = useState(0),
    [counts, count] = useState([0, 0]),
    [saving, setSaving] = useState(false);
  function reset() {
    session.current = crypto.randomUUID();
    result(undefined);
    persist.current = false;
    setSaving(false);
  }
  function stop() {
    generation.current++;
    streams.current.forEach(release);
    streams.current = [];
    setOn(false);
    setConnected([]);
    speed(0);
    reset();
  }
  function assign(devices: MediaDeviceInfo[], current: string[]) {
    const ids = devices.map((d) => d.deviceId);
    const next = current.map((v) => (ids.includes(v) ? v : ""));
    for (const i of [1, 0, 2])
      if (!next[i]) next[i] = ids.find((v) => !next.includes(v)) || "";
    list(devices);
    select(next);
    return next;
  }
  useEffect(() => {
    const update = () =>
      available()
        .then((ds) => {
          if (!streams.current.length) assign(ds, selected);
        })
        .catch(() => {});
    update();
    navigator.mediaDevices?.addEventListener("devicechange", update);
    return () => {
      navigator.mediaDevices?.removeEventListener("devicechange", update);
      stop();
    };
  }, []);
  async function start() {
    const run = ++generation.current;
    warn("");
    setOn(true);
    reset();
    const active = () => generation.current === run;
    try {
      if (!navigator.mediaDevices)
        throw Error(
          t(
            "Kamera için localhost veya HTTPS gerekli.",
            "Use localhost or HTTPS.",
          ),
        );
      let first: MediaStream | undefined;
      if (!options.length) {
        const permission = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 } },
        });
        first = permission;
        if (!active()) {
          release(first);
          return;
        }
        streams.current[1] = first;
      }
      const devices = await available();
      if (!active()) return;
      const ids = assign(
        devices,
        first
          ? ["", first.getVideoTracks()[0].getSettings().deviceId || "", ""]
          : selected,
      );
      const opened: number[] = [];
      const actual = new Set<string>();
      for (const i of [1, 0, 2]) {
        if (!ids[i]) continue;
        try {
          const s =
            (i === 1 && first) ||
            (await navigator.mediaDevices.getUserMedia({
              video: {
                ...(devices.length > 1 ? { deviceId: { exact: ids[i] } } : {}),
                width: { ideal: 1280 },
              },
              audio: false,
            }));
          if (!active()) {
            release(s);
            return;
          }
          const track = s.getVideoTracks()[0],
            key = track.getSettings().deviceId || ids[i];
          if (actual.has(key)) {
            release(s);
            continue;
          }
          actual.add(key);
          streams.current[i] = s;
          const v = videos.current[i];
          v.srcObject = s;
          await v.play();
          if (!active()) return;
          track.onended = () => {
            if (active()) {
              stop();
              warn(
                t(
                  "Kamera bağlantısı kesildi. Kaynakları kontrol edip yeniden başlatın.",
                  "Camera disconnected. Check sources and restart.",
                ),
              );
            }
          };
          opened.push(i);
          setConnected([...opened]);
        } catch (e) {
          if (!active()) return;
          release(streams.current[i]);
          streams.current[i] = undefined;
          if (e instanceof DOMException && e.name === "NotAllowedError")
            throw e;
        }
      }
      if (!opened.length)
        throw Error(
          t(
            "Kamera açılamadı. Cihaz bağlantısını ve izinleri kontrol edin.",
            "Check the camera connection and permissions.",
          ),
        );
      for (
        let retry = 0;
        retry < 40 &&
        active() &&
        opened.some(
          (i) =>
            streams.current[i]?.getVideoTracks()[0].muted ||
            videos.current[i].readyState < 2,
        );
        retry++
      )
        await new Promise((resolve) => setTimeout(resolve, 50));
      const canvases = angles.map(() => document.createElement("canvas"));
      while (active()) {
        const start = performance.now(),
          sid = session.current;
        const blobs = await Promise.all(
          opened.map((i) => {
            const v = videos.current[i],
              c = canvases[i],
              track = streams.current[i]!.getVideoTracks()[0];
            if (track.muted || track.readyState !== "live" || v.readyState < 2)
              throw Error(
                labels[i] +
                  " " +
                  t("Görüntü akışı kesildi.", "Video interrupted."),
              );
            const scale = Math.min(
              1,
              1280 / Math.max(v.videoWidth, v.videoHeight),
            );
            c.width = Math.round(v.videoWidth * scale);
            c.height = Math.round(v.videoHeight * scale);
            c.getContext("2d")!.drawImage(v, 0, 0, c.width, c.height);
            return new Promise<Blob>((ok, fail) =>
              c.toBlob(
                (b) => (b ? ok(b) : fail(Error("JPEG"))),
                "image/jpeg",
                0.9,
              ),
            );
          }),
        );
        if (!active()) break;
        if (sid !== session.current) continue;
        const data = new FormData();
        opened.forEach((i, j) =>
          data.append(angles[i], blobs[j], angles[i] + ".jpg"),
        );
        const save = persist.current;
        const res = await fetch(
          "/api/live?" +
            new URLSearchParams({
              session: sid,
              save: String(save),
              preview: String(localStorage.preview !== "off"),
            }),
          {
            method: "POST",
            body: data,
            headers: { "X-FruitInspect": "1" },
            signal: AbortSignal.timeout(15000),
          },
        );
        if (!res.ok)
          throw Error(
            t("Kamera analizi başarısız.", "Camera analysis failed."),
          );
        const r: Row = await res.json();
        if (save) refresh();
        if (!active() || sid !== session.current) continue;
        result(r);
        speed(1000 / (performance.now() - start));
        if (save) {
          persist.current = false;
          setSaving(false);
          session.current = crypto.randomUUID();
          count(([h, d]) => [
            h + Number(r.status === "healthy"),
            d + Number(r.status === "defect"),
          ]);
          notify(t("Bir ürün kaydedildi.", "One inspection saved."));
        }
      }
    } catch (e) {
      if (active()) {
        stop();
        warn(
          e instanceof DOMException && e.name === "NotAllowedError"
            ? t(
                "Kamera izni verilmedi. Tarayıcı izinlerini kontrol edin.",
                "Camera access denied. Check site permissions.",
              )
            : e instanceof DOMException && e.name === "NotFoundError"
              ? t("Kamera bulunamadı.", "No camera found.")
              : String(e),
        );
      }
    }
  }
  return (
    <>
      <div className="actions">
        <button
          className="primary"
          disabled={!on && model.stage !== "ready"}
          onClick={on ? stop : start}
        >
          {on ? <Square /> : <Video />}
          {on ? t("Durdur", "Stop") : t("Kameraları başlat", "Start cameras")}
        </button>
        <button disabled={!on || saving} onClick={reset}>
          <RefreshCw />
          {t("Yeni ürün", "New product")}
        </button>
        <button
          disabled={!row || row.frames < 5 || saving}
          onClick={() => {
            persist.current = true;
            setSaving(true);
          }}
        >
          <Save />
          {t("Sonraki ölçümü kaydet", "Save next reading")}
        </button>
        <b>
          {connected.length}/3 · {fps.toFixed(1)} FPS
        </b>
      </div>
      {error && <p role="alert">{error}</p>}
      <p>
        {t(
          "Üç kamerayı aynı sabit ürüne yöneltin. Ürün değişince “Yeni ürün”e basın. Eksik açı varsa sağlıklı kararı verilmez.",
          "Point all three cameras at the same stationary fruit. Select New product between items. Missing views prevent a healthy decision.",
        )}
      </p>
      <section className="triple">
        {angles.map((key, i) => {
          const view = row?.views?.[key],
            ready = connected.includes(i);
          return (
            <article key={key}>
              <div className="spread">
                <h2>{labels[i]}</h2>
                <span className={"status " + (ready ? "ready" : "")}>
                  <i />
                  {ready
                    ? t("Bağlı", "Connected")
                    : t("Bağlı değil", "Offline")}
                </span>
              </div>
              <select
                disabled={on}
                aria-label={labels[i]}
                value={selected[i]}
                onChange={(e) => {
                  const v = e.target.value;
                  const next = [...selected];
                  const old = next.indexOf(v);
                  if (old >= 0 && v) next[old] = next[i];
                  next[i] = v;
                  select(next);
                }}
              >
                <option value="">{t("Otomatik", "Auto")}</option>
                {options.map((o, j) => (
                  <option value={o.deviceId} key={o.deviceId}>
                    {o.label || "Camera " + (j + 1)}
                  </option>
                ))}
              </select>
              <div className="stage live">
                <video
                  muted
                  playsInline
                  ref={(v) => {
                    if (v) videos.current[i] = v;
                  }}
                  hidden={!ready}
                />
                {!ready && <Video />}
                {view && <Boxes r={view} />}
              </div>
              <div className="spread">
                <b>{view ? fruit(view.fruit) : "—"}</b>
                <small>
                  {view?.frames || 0}/5 {t("kare", "frames")}
                </small>
              </div>
            </article>
          );
        })}
      </section>
      <section className="pair">
        <article>
          <h2>{t("Ortak karar", "Combined decision")}</h2>
          {row ? (
            <Details r={row} />
          ) : (
            <p>{t("Görüntü bekleniyor.", "Waiting for frames.")}</p>
          )}
        </article>
        <article>
          <h2>{t("Bu oturumda kaydedilen", "Saved this session")}</h2>
          <p>
            {t("Sağlıklı", "Healthy")} {counts[0]} · {t("Hasarlı", "Defective")}{" "}
            {counts[1]}
          </p>
          <small>
            {t(
              "Bir açıdaki kararlı kusur yeterlidir. Tür çelişirse veya birden fazla meyve görünürse sonuç kararsızdır. FPS, saniyedeki ortak analiz sayısıdır.",
              "One confirmed defect is sufficient. Conflicting species or multiple items produce an uncertain result. FPS measures combined analyses per second.",
            )}
          </small>
        </article>
      </section>
    </>
  );
}
