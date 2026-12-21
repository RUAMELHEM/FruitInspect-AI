import {
  Leaf,
  CheckCircle2,
  TriangleAlert,
  ScanLine,
  Timer,
  Inbox,
} from "lucide-react";
export const en = localStorage.lang === "en";
export const t = (tr: string, e: string) => (en ? e : tr);
export const lang = t("tr-TR", "en-GB");
export const fruits = t("Elma,Muz,Portakal", "Apple,Banana,Orange").split(",");
export const fruit = (k: number | null) => (k === null ? "—" : fruits[k]);
export const statuses: Record<string, string> = {
  healthy: t("Sağlıklı", "Healthy"),
  defect: t("Hasarlı", "Defective"),
  unknown: t("Kararsız", "Uncertain"),
  empty: t("Meyve yok", "No fruit"),
};
export const pct = (p: number | null) =>
  p == null
    ? "—"
    : p.toLocaleString(lang, { style: "percent", maximumFractionDigits: 1 });
export const date = (s: string) =>
  new Date(s).toLocaleString(lang, { dateStyle: "short", timeStyle: "medium" });
export type View = Pick<
  Row,
  | "width"
  | "height"
  | "boxes"
  | "fruit"
  | "confidence"
  | "prob"
  | "frames"
  | "status"
>;
export type Row = {
  views?: Record<string, View>;
  id: number;
  date: string;
  name: string;
  mode: string;
  status: string;
  reason: string;
  fruit: number | null;
  count: number;
  confidence: number | null;
  prob: number | null;
  ms: number;
  boxes: number[][];
  width: number;
  height: number;
  frames: number;
  preview: boolean;
  version: string;
};
export type Model = {
  stage: string;
  device: string;
  torch: string;
  ultra: string;
  quality: Record<string, string>;
  detector: Record<string, string>;
  config: Record<string, number>;
};
export type Props = {
  model: Model;
  rows: Row[];
  go: (n: number) => void;
  notify: (msg: string) => void;
  refresh: () => void;
};
export function Logo() {
  return (
    <span className="logo">
      <Leaf size={23} />
    </span>
  );
}
export function Empty({ text }: { text: string }) {
  return (
    <div className="empty">
      <Inbox size={30} />
      <span>{text}</span>
    </div>
  );
}
export function Badge({ r }: { r: Row }) {
  return (
    <span className={"badge " + r.status}>
      <i />
      {statuses[r.status]}
    </span>
  );
}
export function Metrics({ rows }: { rows: Row[] }) {
  const mean = rows.reduce((a, r) => a + r.ms, 0) / rows.length;
  return (
    <div className="metrics">
      {[ScanLine, CheckCircle2, TriangleAlert, Timer].map((Icon, i) => (
        <div key={i}>
          <span className={"metricIcon m" + i}>
            <Icon />
          </span>
          <div>
            <small>
              {
                [
                  t("Toplam analiz", "Inspections"),
                  statuses.healthy,
                  statuses.defect,
                  t("Ort. analiz süresi", "Avg. analysis time"),
                ][i]
              }
            </small>
            <strong>
              {
                [
                  rows.length,
                  rows.filter((r) => r.status === "healthy").length,
                  rows.filter((r) => r.status === "defect").length,
                  rows.length ? Math.round(mean) + " ms" : "—",
                ][i]
              }
            </strong>
          </div>
        </div>
      ))}
    </div>
  );
}
export function Details({ r }: { r: Row }) {
  const note: Record<string, string> = {
    ALL_REQUIRED_HEALTHY: t(
      "Üç açıda da yüzey sağlıklı görünüyor.",
      "All three views appear healthy.",
    ),
    MISSING: t(
      "Eksik kamera var. Sağlıklı kararı için üç açı da gerekli.",
      "All three views are required for a healthy decision.",
    ),
    IDENTITY_CONFLICT: t(
      "Türler uyuşmuyor veya birden fazla ürün var.",
      "Species conflict or multiple products.",
    ),
    SINGLE_VIEW_HEALTHY: t(
      "Yalnızca görünen yüzey değerlendirildi.",
      "Only the visible surface was evaluated.",
    ),
    DEFECT_CONFIRMED: t(
      "Görünür yüzeyde kusur belirtisi var.",
      "Signs of surface damage detected.",
    ),
    MULTIPLE: t("Tek meyve ile tekrar deneyin.", "Try again with one fruit."),
    WEAK: t(
      "Tespit güveni düşük. Kadrajı düzeltin.",
      "Low detection confidence. Adjust framing.",
    ),
    NO_FRUIT: t(
      "Kadrajda desteklenen bir meyve bulunamadı.",
      "No supported fruit in view.",
    ),
    WAIT: t("Beş kare bekleniyor…", "Waiting for five frames…"),
  };
  return (
    <div className="details">
      <div className="spread">
        <h2>{fruit(r.fruit)}</h2>
        <Badge r={r} />
      </div>
      <p>
        {note[r.reason] ||
          t(
            "Yeterli kanıt yok. Işığı veya açıyı değiştirin.",
            "Insufficient evidence. Try another angle or lighting.",
          )}
      </p>
      {r.views ? (
        <div>
          {["left", "front", "right"].map((key, i) => {
            const v = r.views?.[key];
            return (
              <div className="viewLine" key={key}>
                <b>{t("Sol,Ön,Sağ", "Left,Front,Right").split(",")[i]}</b>
                <span>
                  {v ? statuses[v.status] : t("Bağlı değil", "Offline")}
                </span>
                <small>
                  {v ? pct(v.confidence) + " / " + pct(v.prob) : "—"}
                </small>
              </div>
            );
          })}
          <small>
            {t(
              "Tespit güveni / Kusur olasılığı",
              "Detection confidence / Defect probability",
            )}
          </small>
        </div>
      ) : (
        [
          [t("Tespit güveni", "Detection confidence"), r.confidence],
          [t("Kusur olasılığı", "Defect probability"), r.prob],
        ].map(([label, v], i) => (
          <div className="score" key={i}>
            <div className="spread">
              {label}
              <b>{pct(v as number | null)}</b>
            </div>
            <div className="track">
              <div
                style={{
                  width: 100 * Number(v) + "%",
                  background: i ? "#9b7331" : "#278653",
                }}
              />
            </div>
          </div>
        ))
      )}
      <small>
        {t(
          "Kusur olasılığı, hasarlı alanın yüzdesini göstermez.",
          "Defect probability does not measure damaged area.",
        )}
      </small>
      <dl>
        <dt>{t("Tespit sayısı", "Detections")}</dt>
        <dd>{r.count}</dd>
        <dt>{t("Analiz süresi", "Inference time")}</dt>
        <dd>{r.ms} ms</dd>
        <dt>{t("Tarih ve saat", "Date and time")}</dt>
        <dd>{date(r.date)}</dd>
      </dl>
      {r.mode === "live" && (
        <small>
          {t(
            "Karar son karelere, skorlar son kareye aittir.",
            "Decision uses recent frames. Scores refer to the latest frame.",
          )}
        </small>
      )}
    </div>
  );
}
export function Boxes({ r }: { r: View }) {
  return (
    <svg className="boxes" viewBox={`0 0 ${r.width} ${r.height}`}>
      {r.boxes.map(([x, y, x2, y2, , k], i) => (
        <g key={i}>
          <rect
            x={x}
            y={y}
            width={x2 - x}
            height={y2 - y}
            vectorEffect="non-scaling-stroke"
            fill="none"
            stroke="#f8fcbd"
            strokeWidth="3"
          />
          <text
            x={x + 3}
            y={Math.max(y + 18, r.height * 0.05)}
            fill="white"
            stroke="#193d32"
            paintOrder="stroke"
            strokeWidth={r.width * 0.005}
            fontSize={r.width * 0.032}
          >
            {fruit(k)}
          </text>
        </g>
      ))}
    </svg>
  );
}
export async function analyze(file: Blob, session = "", save = true) {
  const body = new FormData();
  body.append("file", file, file instanceof File ? file.name : "camera.jpg");
  const res = await fetch(
    "/api/analyze?" +
      new URLSearchParams({
        live: String(!!session),
        save: String(save),
        session,
        preview: String(localStorage.preview !== "off"),
      }),
    {
      method: "POST",
      body,
      headers: { "X-FruitInspect": "1" },
      signal: AbortSignal.timeout(60000),
    },
  );
  if (!res.ok)
    throw Error(
      [413, 422].includes(res.status)
        ? t("Geçersiz veya çok büyük görüntü.", "Invalid or oversized image.")
        : t(
            "Analiz tamamlanamadı. Model bağlantısını kontrol edin.",
            "Analysis failed. Check model connection.",
          ),
    );
  return (await res.json()) as Row;
}
