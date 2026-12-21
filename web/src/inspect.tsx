import { useEffect, useRef, useState } from "react";
import {
  ImageUp,
  X,
  ScanLine,
  RefreshCw,
  Video,
  Square,
  Save,
  LoaderCircle,
  Focus,
} from "lucide-react";
import { Details, Boxes, t, analyze, type Row, type Props } from "./shared";

export function Photo({ model, notify, refresh }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [file, pick] = useState<File>(),
    [url, src] = useState(""),
    [busy, work] = useState(false),
    [row, result] = useState<Row>(),
    [overlay, toggle] = useState(true),
    [drag, over] = useState(false);
  useEffect(
    () => () => {
      if (url) URL.revokeObjectURL(url);
    },
    [url],
  );
  const change = async (f?: File) => {
    if (busy) return;
    if (!f) {
      pick(undefined);
      src("");
      result(undefined);
      return;
    }
    if (
      !["image/jpeg", "image/png", "image/webp"].includes(f.type) ||
      f.size > 12 * 1024 ** 2
    )
      return notify(
        t(
          "JPG, PNG veya WebP seçin. Üst sınır 12 MB.",
          "Choose JPG, PNG or WebP up to 12 MB.",
        ),
      );
    const u = URL.createObjectURL(f),
      img = new Image();
    img.src = u;
    try {
      await img.decode();
      if (img.width * img.height > 20000000) throw Error();
      pick(f);
      src(u);
      result(undefined);
      toggle(true);
    } catch {
      URL.revokeObjectURL(u);
      notify(
        t(
          "Görüntü okunamadı veya 20 MP sınırını aşıyor.",
          "Cannot decode image or it exceeds 20 MP.",
        ),
      );
    }
  };
  const run = async () => {
    if (!file) return;
    work(true);
    try {
      result(await analyze(file));
      refresh();
      notify(t("Analiz kaydedildi.", "Inspection saved."));
    } catch (e) {
      notify(String(e));
    } finally {
      work(false);
    }
  };
  return (
    <section className="columns">
      <article>
        <div className="spread">
          <h2>{t("Ürün görüntüsü", "Product image")}</h2>
          {row && (
            <button onClick={() => toggle(!overlay)}>
              {overlay
                ? t("Orijinali göster", "Show original")
                : t("Kutuları göster", "Show boxes")}
            </button>
          )}
        </div>
        <input
          hidden
          type="file"
          accept="image/jpeg,image/png,image/webp"
          ref={input}
          onChange={(e) => {
            change(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
        <div
          className={"stage " + (drag ? "drag " : "") + (busy ? "scan" : "")}
          onDragOver={(e) => {
            e.preventDefault();
            over(true);
          }}
          onDragLeave={() => over(false)}
          onDrop={(e) => {
            e.preventDefault();
            over(false);
            change(e.dataTransfer.files[0]);
          }}
        >
          {file ? (
            <>
              <img src={url} alt={file.name} />
              {row && overlay && <Boxes r={row} />}
            </>
          ) : (
            <button className="drop" onClick={() => input.current?.click()}>
              <ImageUp />
              <b>{t("Görüntüyü buraya bırakın", "Drop an image here")}</b>
              <span>
                {t("veya bilgisayardan seçin", "or select from your device")}
              </span>
              <small>JPG · PNG · WebP / 12 MB / 20 MP</small>
            </button>
          )}
        </div>
        {file && (
          <div className="actions">
            <span className="clip">{file.name}</span>
            <button disabled={busy} onClick={() => input.current?.click()}>
              <RefreshCw />
              {t("Değiştir", "Change")}
            </button>
            <button
              disabled={busy}
              aria-label={t("Kaldır", "Remove")}
              onClick={() => change()}
            >
              <X />
            </button>
          </div>
        )}
        <p>
          {t(
            "Kutular meyveyi çevreler. Hasarın konumu ölçülmez.",
            "Boxes outline fruit. Damage location is not measured.",
          )}
        </p>
      </article>
      <article aria-live="polite">
        {row ? (
          <Details r={row} />
        ) : (
          <>
            <h2>{t("Analiz sonucu", "Analysis result")}</h2>
            <div className="hint">
              <Focus />
              <b>{t("Tek meyve ile başlayın", "Start with one fruit")}</b>
              <p>
                {t(
                  "Meyveyi iyi ışıkta, tamamı görünecek şekilde kadraja alın.",
                  "Use good lighting and keep the whole fruit in view.",
                )}
              </p>
            </div>
          </>
        )}
        <button
          className="primary full"
          disabled={!row && (busy || !file || model.stage !== "ready")}
          onClick={() => (row ? change() : run())}
        >
          {busy ? <LoaderCircle className="spin" /> : <ScanLine />}
          {busy
            ? t("Analiz ediliyor…", "Analyzing…")
            : row
              ? t("Yeni analiz", "New analysis")
              : model.stage !== "ready"
                ? t("Model hazır değil", "Model unavailable")
                : t("Analizi başlat", "Run analysis")}
        </button>
      </article>
    </section>
  );
}

export {Camera} from './Camera'
