import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle, Award, Image as ImageIcon } from "lucide-react";
import { apiClient } from "../api/client";
import { getChartPalette } from "../theme";

const DATASET_TABS = [
  { key: "diabetes_binary", label: "Binary (Imbalanced)" },
  { key: "diabetes_binary_5050split", label: "Binary (50/50 Split)" },
  { key: "diabetes_012", label: "3-Class (0/1/2)" },
];

const ALGO_ORDER = ["logistic_regression", "random_forest", "gradient_boosting"];

function ConfusionMatrixCard({ title, cm }) {
  if (!cm) return null;
  const { labels, matrix } = cm;
  const maxVal = Math.max(...matrix.flat(), 1);

  return (
    <div
      style={{
        border: "1px solid var(--border)",
        borderRadius: 12,
        padding: 14,
        background: "var(--bg-muted)",
      }}
    >
      <div style={{ fontWeight: 700, fontSize: 14, marginBottom: 4 }}>{title}</div>
      <div style={{ fontSize: 11.5, color: "var(--text-light)", marginBottom: 10 }}>
        Rows = Actual Class · Columns = Predicted Class
      </div>
      <div style={{ overflowX: "auto" }}>
        <table className="data-table" style={{ fontSize: 12 }}>
          <thead>
            <tr>
              <th>Actual \ Pred</th>
              {labels.map((l) => (
                <th key={l} className="num">
                  {l}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rIdx) => {
              const rowTotal = row.reduce((a, b) => a + b, 0) || 1;
              return (
                <tr key={labels[rIdx]}>
                  <td style={{ fontWeight: 600 }}>{labels[rIdx]}</td>
                  {row.map((val, cIdx) => {
                    const isDiag = rIdx === cIdx;
                    const intensity = Math.min(0.85, 0.1 + (val / maxVal) * 0.7);
                    const bg = isDiag
                      ? `rgba(21, 155, 120, ${Math.max(0.16, intensity * 0.34)})`
                      : `rgba(217, 56, 72, ${Math.min(0.22, (val / rowTotal) * 0.24)})`;
                    return (
                      <td
                        key={cIdx}
                        className="num"
                        style={{
                          background: bg,
                          fontWeight: isDiag ? 700 : 500,
                        }}
                      >
                        <div>{val.toLocaleString()}</div>
                        <div style={{ fontSize: 10.5, color: "var(--text-light)" }}>
                          {((val / rowTotal) * 100).toFixed(1)}%
                        </div>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function ModelPerformancePage({
  models,
  confusionMatrices,
  theme,
  selectedDataset,
  onSelectDataset,
}) {
  const [showBackendSvg, setShowBackendSvg] = useState(false);

  const dsMetrics = models?.[selectedDataset];
  const dsCms = confusionMatrices?.[selectedDataset];
  if (!dsMetrics) return null;

  const cp = getChartPalette(theme);

  const modelRows = ALGO_ORDER.map((k) => ({
    key: k,
    ...dsMetrics.models[k],
  })).filter(Boolean);

  const chartData = modelRows.map((m) => ({
    name: m.algorithm_label,
    Accuracy: Number((m.accuracy * 100).toFixed(2)),
    "Balanced Acc": Number((m.balanced_accuracy * 100).toFixed(2)),
    Precision: Number((m.precision * 100).toFixed(2)),
    Recall: Number((m.recall * 100).toFixed(2)),
    "F1-Score": Number((m.f1_score * 100).toFixed(2)),
  }));

  const bestBalAcc = [...modelRows].sort(
    (a, b) => b.balanced_accuracy - a.balanced_accuracy
  )[0];

  const isThreeClass = selectedDataset === "diabetes_012";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* Selector & Summary */}
      <div className="card">
        <div className="card-header" style={{ marginBottom: 8 }}>
          <div>
            <h2 className="card-title">Model Evaluation by Dataset</h2>
            <p className="card-subtitle">
              Evaluated strictly on held-out leakage-safe test sets (n ={" "}
              {dsMetrics.test_rows.toLocaleString()}) from <code>GET /api/models</code>
            </p>
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 10, alignItems: "center" }}>
            <div className="seg-group">
              {DATASET_TABS.map((t) => (
                <button
                  key={t.key}
                  className={`seg-btn ${selectedDataset === t.key ? "active" : ""}`}
                  onClick={() => onSelectDataset(t.key)}
                >
                  {t.label}
                </button>
              ))}
            </div>
            <button
              className="btn-secondary"
              onClick={() => setShowBackendSvg((v) => !v)}
            >
              <ImageIcon size={15} />
              {showBackendSvg ? "Hide Backend SVG" : "View Backend SVG Chart"}
            </button>
          </div>
        </div>

        {bestBalAcc && (
          <div
            style={{
              marginTop: 10,
              display: "inline-flex",
              alignItems: "center",
              gap: 8,
              padding: "7px 12px",
              borderRadius: 9,
              background: "var(--bg-highlight)",
              border: "1px solid var(--border-strong)",
              fontSize: 13,
            }}
          >
            <Award size={16} style={{ color: "var(--accent-green)" }} />
            <span>
              Highest Balanced Accuracy on <strong>{dsMetrics.display_name}</strong>:{" "}
              <strong>{bestBalAcc.algorithm_label}</strong> (
              {(bestBalAcc.balanced_accuracy * 100).toFixed(2)}%)
            </span>
          </div>
        )}
      </div>

      {showBackendSvg && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Generated Model Comparison SVG</h3>
              <p className="card-subtitle">
                Served directly from <code>GET /api/chart/model-comparison</code>
              </p>
            </div>
          </div>
          <div style={{ width: "100%", overflowX: "auto", background: "#FFFFFF", borderRadius: 8, padding: 8 }}>
            <img
              src={apiClient.getModelComparisonSvgUrl()}
              alt="Model comparison chart across all three datasets"
              style={{ maxWidth: "100%", height: "auto", borderRadius: 8 }}
            />
          </div>
        </div>
      )}

      {/* Honest Warning on 3-Class Prediabetes Performance */}
      {isThreeClass && (
        <div className="card callout-warn">
          <div style={{ display: "flex", gap: 12, alignItems: "flex-start" }}>
            <AlertTriangle size={20} style={{ color: "var(--amber)", flexShrink: 0, marginTop: 2 }} />
            <div>
              <h3 style={{ fontSize: 15, fontWeight: 700, color: "var(--text-warn)" }}>
                Honest Limitation: Weak Prediabetes Classification on 3-Class Dataset
              </h3>
              <p style={{ fontSize: 13.5, color: "var(--text-warn)", margin: "6px 0 0" }}>
                In <code>diabetes_012</code>, Prediabetes makes up only{" "}
                <strong>1.83%</strong> of the dataset (926 test cases) and shares overlapping
                survey answers with both No Diabetes and Diabetes. As a result, all three models
                show very low Prediabetes precision (<strong>~3.0%</strong>) and F1-scores (
                <strong>0.035–0.056</strong>). A high overall accuracy (e.g., 72.5% for Random
                Forest) hides this limitation, which is why we report per-class metrics and
                balanced accuracy transparently.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Bar Chart + Metrics Table */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Algorithm Metric Comparison (%)</h3>
              <p className="card-subtitle">
                Averaging mode: <code>{modelRows[0]?.averaging_mode}</code>
              </p>
            </div>
          </div>
          <div style={{ width: "100%", height: 300 }}>
            <ResponsiveContainer>
              <BarChart data={chartData} margin={{ top: 10, right: 12, left: -12, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={cp.grid} />
                <XAxis dataKey="name" tick={{ fontSize: 11.5, fill: cp.axis }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11.5, fill: cp.axisSecondary }} />
                <Tooltip
                  contentStyle={cp.tooltipStyle}
                  labelStyle={cp.tooltipLabelStyle}
                  formatter={(val) => `${val}%`}
                />
                <Legend wrapperStyle={{ color: cp.axis, fontSize: 12 }} />
                <Bar dataKey="Accuracy" fill={cp.mutedBar} radius={[3, 3, 0, 0]} />
                <Bar dataKey="Balanced Acc" fill={cp.primaryBar} radius={[3, 3, 0, 0]} />
                <Bar dataKey="Precision" fill={cp.accentBar} radius={[3, 3, 0, 0]} />
                <Bar dataKey="Recall" fill={cp.softBar} radius={[3, 3, 0, 0]} />
                <Bar dataKey="F1-Score" fill={cp.amberBar} radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Exact Evaluation Metrics</h3>
              <p className="card-subtitle">
                All models verified for Joblib reload compatibility
              </p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Algorithm</th>
                  <th className="num">Accuracy</th>
                  <th className="num">Balanced Acc</th>
                  <th className="num">Precision</th>
                  <th className="num">Recall</th>
                  <th className="num">F1-Score</th>
                  <th className="num">Train (s)</th>
                </tr>
              </thead>
              <tbody>
                {modelRows.map((m) => (
                  <tr key={m.key}>
                    <td style={{ fontWeight: 600 }}>{m.algorithm_label}</td>
                    <td className="num">{(m.accuracy * 100).toFixed(2)}%</td>
                    <td className="num" style={{ fontWeight: 700, color: "var(--heading-accent)" }}>
                      {(m.balanced_accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="num">{(m.precision * 100).toFixed(2)}%</td>
                    <td className="num">{(m.recall * 100).toFixed(2)}%</td>
                    <td className="num">{(m.f1_score * 100).toFixed(2)}%</td>
                    <td className="num">{m.train_seconds}s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {isThreeClass && (
            <div style={{ marginTop: 18 }}>
              <h4 style={{ fontSize: 14, fontWeight: 700, marginBottom: 8 }}>
                Individual Class Metrics (<code>diabetes_012</code>)
              </h4>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Class</th>
                      <th className="num">Precision</th>
                      <th className="num">Recall</th>
                      <th className="num">F1-Score</th>
                      <th className="num">Support</th>
                    </tr>
                  </thead>
                  <tbody>
                    {modelRows.flatMap((m) =>
                      Object.entries(m.per_class_metrics || {}).map(([cls, cStats]) => (
                        <tr
                          key={`${m.key}-${cls}`}
                          style={{
                            background: cls === "Prediabetes" ? "var(--bg-warn)" : undefined,
                          }}
                        >
                          <td style={{ fontWeight: 600 }}>{m.algorithm_label}</td>
                          <td>
                            <span
                              className={`badge ${
                                cls === "Prediabetes"
                                  ? "badge-amber"
                                  : cls === "Diabetes"
                                  ? "badge-green"
                                  : "badge-teal"
                              }`}
                            >
                              {cls}
                            </span>
                          </td>
                          <td className="num">{(cStats.precision * 100).toFixed(2)}%</td>
                          <td className="num">{(cStats.recall * 100).toFixed(2)}%</td>
                          <td className="num">{(cStats.f1_score * 100).toFixed(2)}%</td>
                          <td className="num">{cStats.support.toLocaleString()}</td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Confusion Matrices */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">Confusion Matrices — {dsMetrics.display_name}</h3>
            <p className="card-subtitle">
              Exact test-set counts and row-normalized percentages from{" "}
              <code>confusion_matrices.json</code>
            </p>
          </div>
        </div>
        <div className="grid-3">
          {ALGO_ORDER.map((algoKey) => (
            <ConfusionMatrixCard
              key={algoKey}
              title={dsMetrics.models[algoKey]?.algorithm_label || algoKey}
              cm={dsCms?.[algoKey]}
            />
          ))}
        </div>
      </div>
    </div>
  );
}
