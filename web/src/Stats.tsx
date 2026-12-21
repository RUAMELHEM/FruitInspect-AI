import { useState } from "react";
import {
  Download,
  Search,
  ChevronDown,
  Camera,
  Image,
  ArrowRight,
} from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";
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
export default function Stats({ rows, go }: Props) {
  if (!rows.length)
    return (
      <article>
        <Empty
          text={t(
            "İstatistikler ilk analizden sonra görünecek.",
            "Statistics will appear after your first analysis.",
          )}
        />
        <button onClick={() => go(1)}>
          {t("Analize Başla", "Start Analysis")}
        </button>
      </article>
    );
  const valid = rows.filter((r) => r.confidence != null && r.fruit != null),
    decided = rows.filter((r) => ["healthy", "defect"].includes(r.status));
  const days = Array.from({ length: 7 }, (_, i) => {
    const d = new Date();
    d.setDate(d.getDate() - 6 + i);
    return {
      name: d.toLocaleDateString(lang, { weekday: "short" }),
      n: rows.filter(
        (r) => new Date(r.date).toDateString() === d.toDateString(),
      ).length,
    };
  });
  const species = fruits.map((name, i) => ({
    name,
    n: rows.filter((r) => r.fruit === i).length,
  }));
  return (
    <>
      <Metrics rows={rows} />
      <div className="pair">
        {[days, species].map((data, i) => (
          <article key={i}>
            <h2>
              {i
                ? t("Tek ürünlü kayıtlar", "Single fruit records")
                : t("Son 7 gün", "Last 7 days")}
            </h2>
            <ResponsiveContainer width="100%" height={230}>
              <BarChart data={data}>
                <XAxis dataKey="name" tickLine={false} />
                <YAxis width={35} allowDecimals={false} />
                <Tooltip />
                <Bar
                  name={t("Analiz", "Analyses")}
                  dataKey="n"
                  maxBarSize={46}
                  radius={[5, 5, 0, 0]}
                >
                  {data.map((v, j) => (
                    <Cell
                      key={v.name}
                      fill={
                        i ? ["#c94a42", "#D9A441", "#d67735"][j] : "#648B71"
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </article>
        ))}
      </div>
      <article>
        <dl>
          <dt>
            {t(
              "Karar verilenlerde hasarlı oranı",
              "Defective among classified records",
            )}
          </dt>
          <dd>
            {pct(
              decided.length
                ? decided.filter((r) => r.status === "defect").length /
                    decided.length
                : null,
            )}
          </dd>
          <dt>
            {t(
              "Ortalama tek ürün tespit güveni",
              "Average single-fruit confidence",
            )}
          </dt>
          <dd>
            {pct(
              valid.length
                ? valid.reduce((s, r) => s + r.confidence!, 0) / valid.length
                : null,
            )}
          </dd>
          <dt>{t("Kararsız veya boş", "Uncertain or empty")}</dt>
          <dd>{rows.length - decided.length}</dd>
        </dl>
        <small>
          {t(
            "Birim, kaydedilen incelemedir. Aynı ürün yeniden kaydedilebilir.",
            "Each saved inspection counts once. A fruit can be saved again.",
          )}
        </small>
      </article>
    </>
  );
}
