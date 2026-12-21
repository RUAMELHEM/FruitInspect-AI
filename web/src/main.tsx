import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  LayoutDashboard,
  ScanLine,
  Video,
  History,
  ChartColumn,
  Boxes,
  Settings2,
  ArrowRight,
  Menu,
  X,
  Globe2,
  CalendarDays,
  PanelLeft,
  Activity,
  ChevronRight,
} from "lucide-react";
import {
  t,
  lang,
  en,
  Logo,
  Metrics,
  type Row,
  type Model,
  type Props,
} from "./shared";
import { Photo, Camera } from "./inspect";
import { lazy, Suspense } from "react";
const Stats = lazy(() => import("./Stats"));
import { Records, Info, Settings } from "./records";
import "@fontsource-variable/manrope";
import "./style.css";
const titles = t(
  "Genel Bakış,Görüntü Analizi,Canlı Kamera,Analiz Geçmişi,İstatistikler,Model Bilgileri,Ayarlar",
  "Overview,Image Analysis,Live Camera,History,Statistics,Model Information,Settings",
).split(",");
const routes = [
  "overview",
  "analyze",
  "camera",
  "history",
  "statistics",
  "model",
  "settings",
];
const current = () => Math.max(0, routes.indexOf(location.hash.slice(1)));
const go = (n: number) => (location.hash = routes[n]);
const icons = [
  LayoutDashboard,
  ScanLine,
  Video,
  History,
  ChartColumn,
  Boxes,
  Settings2,
];
function Home(props: Props) {
  const { rows, model } = props;
  return (
    <>
      <section className="hero">
        <svg className="contours" viewBox="0 0 630 420" aria-hidden="true">
          {Array.from({ length: 22 }, (_, i) => (
            <ellipse
              key={i}
              cx="360"
              cy="205"
              rx={152 + i * 9}
              ry={102 + i * 9}
              transform={`rotate(${-41 + i * 0.45} 360 205)`}
            />
          ))}
        </svg>
        <img
          className="fruits"
          src="/fruit.png"
          alt={t("Elma, portakal ve muz", "Apple, orange and bananas")}
        />
        <div className="heroText">
          <div className="eyebrow">
            <span />
            FruitInspect AI
          </div>
          <h1>
            {en ? (
              <>
                Intelligent Fruit
                <br />
                Quality Control
              </>
            ) : (
              <>
                Akıllı Meyve Kalite
                <br />
                Kontrol Sistemi
              </>
            )}
          </h1>
          <p>
            {t(
              "Elma, muz ve portakalların yüzey kalitesini yapay zekâ ile fotoğraftan veya canlı kameradan değerlendirin.",
              "Check the surface quality of apples, bananas and oranges using AI from a photo or a live camera.",
            )}
          </p>
          <div className="actions">
            <button className="primary" onClick={() => go(1)}>
              <ScanLine />
              {t("Analize Başla", "Start Analysis")}
              <ArrowRight />
            </button>
            <button onClick={() => go(2)}>
              <Video />
              {titles[2]}
            </button>
          </div>
          <div className="connection">
            <Status m={model} />
          </div>
        </div>
      </section>
      <div className="sectionTitle">
        <h2>{t("Bugünün özeti", "Today at a glance")}</h2>
        <button className="link" onClick={() => go(4)}>
          {titles[4]}
          <ChevronRight />
        </button>
      </div>
      <Metrics
        rows={rows.filter(
          (r) => new Date(r.date).toDateString() === new Date().toDateString(),
        )}
      />
      <div className="sectionTitle">
        <h2>{t("Son analizler", "Recent inspections")}</h2>
        <button className="link" onClick={() => go(3)}>
          {t("Tümünü gör", "View all")}
          <ArrowRight />
        </button>
      </div>
      <Records {...props} short />
    </>
  );
}
function Status({ m }: { m: Model }) {
  return (
    <span className={"status " + m.stage}>
      <i />
      {m.stage === "ready"
        ? t("Model bağlı", "Model connected")
        : m.stage === "loading"
          ? t("Model yükleniyor…", "Loading model…")
          : t("Model çevrimdışı", "Model offline")}
    </span>
  );
}
function App() {
  const [page, setPage] = useState(current),
    [menu, setMenu] = useState(false),
    [small, collapse] = useState(false);
  const [model, setModel] = useState<Model>({ stage: "loading" } as Model),
    [rows, setRows] = useState<Row[]>([]),
    [toast, notify] = useState(""),
    [now, setNow] = useState(new Date());
  const refresh = () => {
    fetch("/api/history")
      .then((r) => r.json())
      .then(setRows)
      .catch(() => notify(t("Kayıtlar okunamadı.", "History unavailable.")));
  };
  useEffect(() => {
    document.documentElement.lang = en ? "en" : "tr";
    window.onhashchange = () => {
      setPage(current());
      setMenu(false);
      window.scrollTo(0, 0);
    };
    const poll = () => {
      fetch("/api/status")
        .then((r) => r.json())
        .then(setModel)
        .catch(() => setModel({ stage: "error" } as Model));
      setNow(new Date());
    };
    poll();
    refresh();
    const id = setInterval(poll, 4000);
    return () => clearInterval(id);
  }, []);
  useEffect(() => {
    if (toast) {
      const id = setTimeout(() => notify(""), 4200);
      return () => clearTimeout(id);
    }
  }, [toast]);
  const Page = [Home, Photo, Camera, Records, Stats, Info, Settings][page];
  return (
    <div
      className={"app " + (menu ? "open " : "") + (small ? "small" : "")}
      onKeyDown={(e) => {
        if (e.key === "Escape") setMenu(false);
      }}
    >
      {menu && (
        <button
          className="scrim"
          aria-label="Kapat"
          onClick={() => setMenu(false)}
        />
      )}
      <aside>
        <a className="brand" href="#overview">
          <Logo />
          <span>
            FruitInspect <em>AI</em>
          </span>
        </a>
        <nav>
          {icons.map((Icon, i) => (
            <div key={i}>
              {(i === 0 || i === 5) && (
                <label>
                  {i === 0
                    ? t("Çalışma alanı", "Workspace")
                    : t("Sistem", "System")}
                </label>
              )}
              <a
                title={titles[i]}
                aria-current={i === page ? "page" : undefined}
                href={"#" + routes[i]}
                onClick={() => setMenu(false)}
              >
                <Icon />
                <span>{titles[i]}</span>
              </a>
            </div>
          ))}
        </nav>
        <button className="system" onClick={() => go(5)} title={titles[5]}>
          <Activity />
          <div>
            <b>{t("Model durumu", "Model status")}</b>
            <Status m={model} />
          </div>
        </button>
      </aside>
      <div className="content">
        <header>
          <button
            className="icon desk"
            aria-label={t("Menüyü daralt", "Toggle menu")}
            onClick={() => collapse(!small)}
          >
            <PanelLeft />
          </button>
          <button
            className="icon mobile"
            aria-label="Menu"
            onClick={() => setMenu(!menu)}
          >
            {menu ? <X /> : <Menu />}
          </button>
          <b>{titles[page]}</b>
          <span className="today">
            <CalendarDays />
            {now.toLocaleDateString(lang, {
              day: "numeric",
              month: "long",
              year: "numeric",
            })}
          </span>
          <button
            className="icon language"
            title={t("Switch to English", "Türkçeye geç")}
            onClick={() => {
              localStorage.lang = en ? "tr" : "en";
              location.reload();
            }}
          >
            <Globe2 />
            {en ? "EN" : "TR"}
          </button>
        </header>
        <main key={page}>
          {page !== 0 && <h1>{titles[page]}</h1>}
          <Suspense fallback={<p>?</p>}>
            <Page {...{ model, rows, go, notify, refresh }} />
          </Suspense>
        </main>
      </div>
      {toast && (
        <div className="toast" role="alert">
          {toast}
        </div>
      )}
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
