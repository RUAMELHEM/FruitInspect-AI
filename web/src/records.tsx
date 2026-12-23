import { useState } from "react";
import { testRows } from "./benchmark";
import {
  Download,
  Search,
  ChevronDown,
  Camera,
  Image,
  ArrowRight,
} from "lucide-react";

import {
  Badge,
  Details,
  Metrics,
  Empty,
  t,
  fruit,
  fruits,
  lang,
  pct,
  date,
  statuses,
  type Props,
  type Row,
} from "./shared";
function download(rows: Row[]) {
  const text = [
    [
      "ID",
      "ISO",
      "File",
      "Mode",
      "Species",
      "Status",
      "Confidence",
      "DefectProbability",
      "Count",
      "ms",
      "Reason",
      "Model",
    ],
    ...rows.map((r) => [
      r.id,
      r.date,
      r.name,
      r.mode,
      fruit(r.fruit),
      statuses[r.status],
      r.confidence,
      r.prob,
      r.count,
      r.ms,
      r.reason,
      r.version,
    ]),
  ]
    .map((line) =>
      line
        .map(
          (x) =>
            '"' +
            String(x ?? "")
              .replace(/^[\s]*[=+@-]/, "'$&")
              .replaceAll('"', '""') +
            '"',
        )
        .join(";"),
    )
    .join("\r\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob(["\uFEFF" + text], { type: "text/csv;charset=utf-8" }),
  );
  a.download = "FruitInspect.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
export function Records({ rows, short, go }: Props & { short?: boolean }) {
  const [q, find] = useState(""),
    [status, set] = useState(""),
    [day, choose] = useState(""),
    [id, show] = useState(0),
    [limit, more] = useState(20);
  const filtered = rows.filter(
    (r) =>
      (!status || r.status === status) &&
      (!day || r.date.startsWith(day)) &&
      [r.name, fruit(r.fruit), r.id]
        .join(" ")
        .toLocaleLowerCase(lang)
        .includes(q.toLocaleLowerCase(lang)),
  );
  return (
    <article className="records">
      {!short && (
        <div className="filters">
          <label>
            <Search />
            <input
              value={q}
              placeholder={t("Meyve veya dosya ara", "Search fruit or file")}
              onChange={(e) => find(e.target.value)}
            />
          </label>
          <select
            aria-label={t("Durum", "Status")}
            value={status}
            onChange={(e) => set(e.target.value)}
          >
            <option value="">{t("Tüm sonuçlar", "All results")}</option>
            {Object.entries(statuses).map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
          <input
            aria-label={t("Tarih", "Date")}
            type="date"
            value={day}
            onChange={(e) => choose(e.target.value)}
          />
          <button
            disabled={!filtered.length}
            onClick={() => download(filtered)}
          >
            <Download />
            CSV
          </button>
        </div>
      )}
      {!filtered.length ? (
        <div className="blank">
          <Empty
            text={
              rows.length
                ? t("Eşleşen kayıt yok.", "No matches.")
                : t("Henüz analiz kaydı yok.", "No inspections yet.")
            }
          />
          {!rows.length && (
            <button className="link" onClick={() => go(1)}>
              {t("İlk görüntüyü yükle", "Upload your first image")}
              <ArrowRight />
            </button>
          )}
        </div>
      ) : (
        <>
          <div className="tr head">
            <span>{t("Görüntü", "Image")}</span>
            <span>{t("Meyve", "Fruit")}</span>
            <span>{t("Sonuç", "Result")}</span>
            <span>{t("Tespit güveni", "Confidence")}</span>
            <span>{t("Tarih ve saat", "Date and time")}</span>
            <span />
          </div>
          {filtered.slice(0, short ? 4 : limit).map((r) => (
            <div key={r.id}>
              <button
                className="tr"
                aria-expanded={id === r.id}
                onClick={() => show(r.id === id ? 0 : r.id)}
              >
                <span className="file">
                  {r.preview ? (
                    <img alt="" loading="lazy" src={"/api/image/" + r.id} />
                  ) : r.mode === "live" ? (
                    <Camera />
                  ) : (
                    <Image />
                  )}
                  <span className="clip">{r.name}</span>
                </span>
                <span>{fruit(r.fruit)}</span>
                <span>
                  <Badge r={r} />
                </span>
                <span>{pct(r.confidence)}</span>
                <span>{date(r.date)}</span>
                <ChevronDown />
              </button>
              {id === r.id && (
                <div className="expanded">
                  {r.preview && <img src={"/api/image/" + r.id} alt={r.name} />}
                  <div>
                    <Details r={r} />
                    <small>
                      #{r.id} · {r.width} × {r.height} · {r.version}
                    </small>
                  </div>
                </div>
              )}
            </div>
          ))}
          {!short && filtered.length > limit && (
            <button onClick={() => more(limit + 20)}>
              {t("Daha fazla", "Show more")}
            </button>
          )}
        </>
      )}
    </article>
  );
}
export function Info({ model: m }: Props) {
  if (m.stage !== "ready")
    return (
      <Empty
        text={
          m.stage === "loading"
            ? t("Ağırlıklar yükleniyor…", "Loading weights…")
            : t("Model bağlantısı yok.", "Model unavailable.")
        }
      />
    );
  const d = m.detector,
    q = m.quality;
  return (
    <>
      <div className="pair">
        {["YOLOv8n", "FruitQualityNet"].map((n, i) => (
          <article key={i}>
            <div className="eyebrow">
              0{i + 1} /{" "}
              {i
                ? t("Yüzey kalitesi", "Surface quality")
                : t("Tür tespiti", "Detection")}
            </div>
            <h2>{n}</h2>
            <p>
              {i
                ? t(
                    "ResNet18 · Ortalama ve maksimum havuzlama · İki kalite sınıfı",
                    "ResNet18 · Average and max pooling · Two quality classes",
                  )
                : fruits.join(" · ")}
            </p>
            <dl>
              <dt>{t("Giriş", "Input")}</dt>
              <dd>{i ? "320 × 320" : "640 × 640"}</dd>
              <dt>{t("Deney / tur", "Run / epoch")}</dt>
              <dd>
                {i ? "quality_only / " + q.epoch : "species / " + d.epoch}
              </dd>
              {(i
                ? [
                    ["Precision", q.box_precision],
                    ["Recall", q.box_recall],
                    ["Macro F1", q.box_macro_f1],
                    ["Accuracy", q.box_acc],
                  ]
                : [
                    ["Precision", d["metrics/precision(B)"]],
                    ["Recall", d["metrics/recall(B)"]],
                    ["mAP50", d["metrics/mAP50(B)"]],
                    ["mAP50–95", d["metrics/mAP50-95(B)"]],
                  ]
              ).map(([k, v]) => (
                <div className="flat" key={k}>
                  <dt>{k}</dt>
                  <dd>{pct(+v)}</dd>
                </div>
              ))}
            </dl>
            <small>
              {i
                ? t(
                    "3.427 etiketli doğrulama kutusu",
                    "3,427 labeled validation crops",
                  )
                : t("920 doğrulama görüntüsü", "920 validation images")}
            </small>
          </article>
        ))}
      </div>
      <article>
        <h2>{t("Ayrılmış test kümesi", "Held-out test set")} · YOLOv8n + ConvNeXt-Tiny</h2>
        <p>{t("Araştırma modeli · 902 fotoğraf. Canlı sistemde ResNet18 kullanılıyor. Bu deney nesne filtresini ve kamera birleştirmeyi kapsamıyor.",
          "Research model · 902 images. Live inference uses ResNet18. This evaluation excludes object filtering and camera fusion.")}</p>
        <dl>
          {testRows.map((r,i) => (
            <div className="flat" key={r.species}>
              <dt>{[t("Tümü","All"),t("Elma","Apple"),t("Muz","Banana"),t("Portakal","Orange")][i]} · {r.true_positive}/{r.gt_defective}</dt>
              <dd>{t("Yakalama","Recall")} {pct(+r.recall)} · {t("Kesinlik","Precision")} {pct(+r.precision)}</dd>
            </div>
          ))}
        </dl>
      </article>
      <article>
        <h2>{t("Çalışma ortamı", "Runtime")}</h2>
        <p>
          {m.device} · PyTorch {m.torch} · Ultralytics {m.ultra}
        </p>
        <p>
          {t(
            "Kalite modeli, %10 kenar payı ve ImageNet normalizasyonu kullanır. Bu sonuçlar ayrı doğrulama ölçümleridir. İç çürüme ve gıda güvenliği değerlendirilmez.",
            "The classifier uses 10% padding and ImageNet normalization. These are separate validation metrics. Internal decay and food safety are not assessed.",
          )}
        </p>
        <b>{t("Kusur olasılığı eşikleri", "Defect probability thresholds")}</b>
        <p>
          ≤ {pct(m.config.healthy)} {statuses.healthy} · ≥{" "}
          {pct(m.config.defective)} {statuses.defect} · T ={" "}
          {m.config.temperature.toFixed(3)}
        </p>
      </article>
    </>
  );
}
export function Settings({ notify }: Props) {
  const [preview, set] = useState(localStorage.preview !== "off");
  return (
    <article>
      <h2>{t("Yerel tercihler", "Local preferences")}</h2>
      <dl>
        <dt>{t("Dil", "Language")}</dt>
        <dd>
          <select
            aria-label="Language"
            value={lang.slice(0, 2)}
            onChange={(e) => {
              localStorage.lang = e.target.value;
              location.reload();
            }}
          >
            <option value="tr">Türkçe</option>
            <option value="en">English</option>
          </select>
        </dd>
        <dt>
          <label htmlFor="preview">
            {t("Geçmişte görüntü önizlemesi sakla", "Save preview in history")}
          </label>
        </dt>
        <dd>
          <input
            id="preview"
            type="checkbox"
            checked={preview}
            onChange={() => {
              localStorage.preview = preview ? "off" : "on";
              set(!preview);
              notify(t("Tercih kaydedildi.", "Preference saved."));
            }}
          />
        </dd>
      </dl>
      <p>
        {t(
          "Bu seçim yeni kayıtlar için geçerlidir. Önizleme kapalıyken dosya adı ve sonuçlar yerel SQLite veritabanında tutulur. Kamera yalnızca siz başlattığınızda açılır.",
          "Applies to future records. File names and results remain in local SQLite storage. The camera starts only on request.",
        )}
      </p>
    </article>
  );
}
