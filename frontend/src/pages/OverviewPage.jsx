import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowRight, CheckCircle2, Cpu, Database, Layers, ShieldCheck } from "lucide-react";
import patternsData from "../data/brfssHealthPatterns.json";
import { getChartPalette } from "../theme";

const DATASET_ORDER = [
  "diabetes_binary",
  "diabetes_binary_5050split",
  "diabetes_012",
];

const SHORT_NAMES = {
  diabetes_binary: "Binary (Imbalanced)",
  diabetes_binary_5050split: "Binary (50/50 Split)",
  diabetes_012: "3-Class (0/1/2)",
};

export default function OverviewPage({
  datasets,
  models,
  theme,
  onNavigate,
  onSelectDataset,
}) {
  const dsList = DATASET_ORDER.map((k) => datasets?.[k]).filter(Boolean);
  const totalRecordsAcrossFiles = dsList.reduce((sum, d) => sum + (d.rows || 0), 0);

  const modelCount = Object.values(models || {}).reduce(
    (sum, d) => sum + Object.keys(d.models || {}).length,
    0
  );

  const topIndicators = (patternsData.diabetes_binary?.top_correlations || []).slice(0, 10);
  const cp = getChartPalette(theme);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* Hero Intro Card */}
      <div className="card card-hero">
        <div className="card-header" style={{ marginBottom: 10 }}>
          <div>
            <span className="badge badge-green" style={{ marginBottom: 8 }}>
              VitalScope · BRFSS 2015 · 21 Survey Health Indicators
            </span>
            <h2 style={{ fontSize: 22, fontWeight: 700, color: "var(--dark-text)" }}>
              VitalScope — Educational Healthcare Risk Intelligence
            </h2>
            <p style={{ color: "var(--text-muted)", fontSize: 14, maxWidth: 860, marginTop: 6 }}>
              This datathon project analyses CDC BRFSS 2015 health survey records across{" "}
              <strong>three separate datasets</strong> without merging them. Each dataset has its
              own leakage-safe <code>StratifiedGroupKFold</code> train/test split, its own fitted
              preprocessing pipeline, and three separately evaluated machine learning models
              (Logistic Regression, Random Forest, and Gradient Boosting).
            </p>
          </div>
          <button className="btn-primary" onClick={() => onNavigate("analyze")}>
            Try Interactive Analysis <ArrowRight size={16} />
          </button>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid-4">
        <div className="kpi-card">
          <div className="kpi-top">
            <span>TOTAL RECORDS ANALYSED</span>
            <Database size={16} style={{ color: "var(--accent-green)" }} />
          </div>
          <div className="kpi-value">{totalRecordsAcrossFiles.toLocaleString()}</div>
          <div className="kpi-note">
            Across 3 separate CSV cohorts (253,680 full survey base)
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span>TRAINED ML MODELS</span>
            <Cpu size={16} style={{ color: "var(--heading-accent)" }} />
          </div>
          <div className="kpi-value">{modelCount}</div>
          <div className="kpi-note">3 algorithms × 3 isolated datasets</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span>DATA COMPLETENESS</span>
            <CheckCircle2 size={16} style={{ color: "var(--accent-green)" }} />
          </div>
          <div className="kpi-value">100%</div>
          <div className="kpi-note">0 missing values & 0 invalid entries</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span>TRAIN / TEST LEAKAGE</span>
            <ShieldCheck size={16} style={{ color: "var(--heading-accent)" }} />
          </div>
          <div className="kpi-value">0 Overlap</div>
          <div className="kpi-note">Grouped by exact 21-feature profile</div>
        </div>
      </div>

      {/* Three Dataset Summaries */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">Three Separate Dataset Summaries & Class Distributions</h3>
            <p className="card-subtitle">
              Fetched live from <code>GET /api/datasets</code> — click any dataset to inspect it in
              Dataset Explorer
            </p>
          </div>
          <Layers size={18} style={{ color: "var(--accent-green)" }} />
        </div>

        <div className="grid-3">
          {dsList.map((ds) => {
            const distEntries = Object.entries(ds.original_class_distribution || {}).map(
              ([k, info]) => ({
                name: k === "0" ? "No Diabetes" : info.label,
                pct: info.pct,
                count: info.count,
                key: k,
              })
            );

            return (
              <div
                key={ds.dataset_key}
                style={{
                  border: "1px solid var(--border)",
                  borderRadius: 12,
                  padding: 16,
                  background: "var(--bg-muted)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 12,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <strong style={{ fontSize: 14.5 }}>{SHORT_NAMES[ds.dataset_key]}</strong>
                  <span className="badge badge-green">{ds.rows.toLocaleString()} rows</span>
                </div>
                <div style={{ fontSize: 12.5, color: "var(--text-muted)", minHeight: 38 }}>
                  {ds.description}
                </div>

                <div style={{ width: "100%", height: 145 }}>
                  <ResponsiveContainer>
                    <BarChart data={distEntries} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={cp.grid} />
                      <XAxis dataKey="name" tick={{ fontSize: 11, fill: cp.axis }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: cp.axisSecondary }} unit="%" />
                      <Tooltip
                        contentStyle={cp.tooltipStyle}
                        labelStyle={cp.tooltipLabelStyle}
                        formatter={(value, _name, item) => [
                          `${value}% (${item.payload.count.toLocaleString()} rows)`,
                          "Share",
                        ]}
                      />
                      <Bar dataKey="pct" radius={[5, 5, 0, 0]}>
                        {distEntries.map((entry) => (
                          <Cell
                            key={entry.key}
                            fill={
                              entry.name === "Prediabetes"
                                ? cp.amberBar
                                : entry.key === "0"
                                ? cp.accentBar
                                : cp.primaryBar
                            }
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, color: "var(--text-light)" }}>
                  <span>Duplicates: {ds.duplicates.exact_full_row_duplicate_pct}%</span>
                  <span>Train/Test: 80% / 20%</span>
                </div>

                <button
                  className="btn-secondary"
                  style={{ width: "100%" }}
                  onClick={() => {
                    onSelectDataset(ds.dataset_key);
                    onNavigate("datasets");
                  }}
                >
                  Explore Dataset
                </button>
              </div>
            );
          })}
        </div>
      </div>

      {/* Important Health Indicators */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              Most Influential Health Indicators (Pearson Correlation with Diabetes)
            </h3>
            <p className="card-subtitle">
              Computed across the full 253,680-record binary survey dataset. Positive values indicate
              higher diabetes prevalence; negative values indicate lower prevalence.
            </p>
          </div>
          <button className="btn-secondary" onClick={() => onNavigate("patterns")}>
            View Pattern Charts
          </button>
        </div>

        <div style={{ width: "100%", height: 340 }}>
          <ResponsiveContainer>
            <BarChart
              data={topIndicators}
              layout="vertical"
              margin={{ top: 6, right: 30, left: 40, bottom: 6 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke={cp.grid} />
              <XAxis type="number" domain={[-0.25, 0.35]} tick={{ fontSize: 12, fill: cp.axisSecondary }} />
              <YAxis
                type="category"
                dataKey="feature"
                width={150}
                tick={{ fontSize: 12, fill: cp.axis, fontWeight: 500 }}
              />
              <Tooltip
                contentStyle={cp.tooltipStyle}
                labelStyle={cp.tooltipLabelStyle}
                formatter={(val) => [val.toFixed(4), "Correlation"]}
              />
              <Bar dataKey="correlation" radius={[0, 4, 4, 0]}>
                {topIndicators.map((item) => (
                  <Cell
                    key={item.feature}
                    fill={item.correlation >= 0 ? cp.primaryBar : cp.accentBar}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
