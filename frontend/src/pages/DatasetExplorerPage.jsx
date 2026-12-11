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
import patternsData from "../data/brfssHealthPatterns.json";
import { getChartPalette } from "../theme";

const DATASET_TABS = [
  { key: "diabetes_binary", label: "Binary (Imbalanced)" },
  { key: "diabetes_binary_5050split", label: "Binary (50/50 Split)" },
  { key: "diabetes_012", label: "3-Class (0/1/2)" },
];

export default function DatasetExplorerPage({
  datasets,
  theme,
  selectedDataset,
  onSelectDataset,
}) {
  const [searchTerm, setSearchTerm] = useState("");
  const ds = datasets?.[selectedDataset];
  const pat = patternsData?.[selectedDataset];

  if (!ds || !pat) return null;

  const cp = getChartPalette(theme);

  const splitChartData = Object.entries(ds.original_class_distribution || {}).map(
    ([clsKey, orig]) => ({
      classLabel: orig.label,
      Original: orig.pct,
      Train: ds.split_summary?.train_class_distribution?.[clsKey]?.pct || 0,
      Test: ds.split_summary?.test_class_distribution?.[clsKey]?.pct || 0,
    })
  );

  const comparisonRows = DATASET_TABS.map((t) => {
    const item = datasets[t.key];
    return {
      key: t.key,
      label: t.label,
      rows: item.rows,
      train: item.split_summary.train_rows,
      test: item.split_summary.test_rows,
      dups: item.duplicates.exact_full_row_duplicates,
      dupPct: item.duplicates.exact_full_row_duplicate_pct,
      conflicts: item.duplicates.conflicting_label_profiles,
      overlap: item.split_summary.train_test_feature_profile_overlap,
      weights: item.preprocessing_summary.train_balanced_class_weights,
    };
  });

  const filteredStats = (pat.indicator_summary_stats || []).filter((s) =>
    s.feature.toLowerCase().includes(searchTerm.toLowerCase())
  );

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* Dataset Selector */}
      <div className="card">
        <div className="card-header" style={{ marginBottom: 8 }}>
          <div>
            <h2 className="card-title">Select Dataset Cohort</h2>
            <p className="card-subtitle">
              Each dataset is analysed and preprocessed independently — never merged
            </p>
          </div>
          <div className="seg-group" role="tablist">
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
        </div>

        <div className="grid-4" style={{ marginTop: 14 }}>
          <div className="kpi-card">
            <div className="kpi-top">TOTAL ROWS</div>
            <div className="kpi-value">{ds.rows.toLocaleString()}</div>
            <div className="kpi-note">{ds.columns} columns (all verified int8)</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-top">TRAIN / TEST SPLIT</div>
            <div className="kpi-value" style={{ fontSize: 21 }}>
              {ds.split_summary.train_rows.toLocaleString()} / {ds.split_summary.test_rows.toLocaleString()}
            </div>
            <div className="kpi-note">
              80% / 20% · Overlap: {ds.split_summary.train_test_feature_profile_overlap}
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-top">EXACT DUPLICATES</div>
            <div className="kpi-value">{ds.duplicates.exact_full_row_duplicates.toLocaleString()}</div>
            <div className="kpi-note">
              {ds.duplicates.exact_full_row_duplicate_pct}% · {ds.duplicates.conflicting_label_profiles.toLocaleString()} conflicting profiles
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-top">MISSING / INVALID</div>
            <div className="kpi-value" style={{ color: "var(--accent-green)" }}>
              {ds.missing_values_total} / {Object.keys(ds.valid_value_violations || {}).length}
            </div>
            <div className="kpi-note">
              BMI range: {ds.bmi_outliers_summary.min}–{ds.bmi_outliers_summary.max}
            </div>
          </div>
        </div>
      </div>

      {/* Distribution Preservation & Original vs Balanced Comparison */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Class Distribution Preservation (Original vs. Train vs. Test)</h3>
              <p className="card-subtitle">
                <code>StratifiedGroupKFold</code> keeps exact original proportions in the held-out test set
              </p>
            </div>
          </div>
          <div style={{ width: "100%", height: 270 }}>
            <ResponsiveContainer>
              <BarChart data={splitChartData} margin={{ top: 10, right: 16, left: -12, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={cp.grid} />
                <XAxis dataKey="classLabel" tick={{ fontSize: 11.5, fill: cp.axis }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11.5, fill: cp.axisSecondary }} />
                <Tooltip
                  contentStyle={cp.tooltipStyle}
                  labelStyle={cp.tooltipLabelStyle}
                  formatter={(v) => [`${v}%`, "Class Share"]}
                />
                <Legend wrapperStyle={{ color: cp.axis, fontSize: 12 }} />
                <Bar dataKey="Original" fill={cp.primaryBar} radius={[4, 4, 0, 0]} />
                <Bar dataKey="Train" fill={cp.accentBar} radius={[4, 4, 0, 0]} />
                <Bar dataKey="Test" fill={cp.softBar} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Original vs. Balanced & 3-Class Comparison</h3>
              <p className="card-subtitle">
                Comparing dataset balance, duplicate rates, and train-only class weights
              </p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th className="num">Rows</th>
                  <th className="num">Duplicates</th>
                  <th className="num">Overlap</th>
                  <th>Train Class Weights</th>
                </tr>
              </thead>
              <tbody>
                {comparisonRows.map((r) => (
                  <tr
                    key={r.key}
                    style={{
                      background: r.key === selectedDataset ? "var(--bg-highlight)" : undefined,
                    }}
                  >
                    <td style={{ fontWeight: 600 }}>{r.label}</td>
                    <td className="num">{r.rows.toLocaleString()}</td>
                    <td className="num">{r.dupPct}%</td>
                    <td className="num">
                      <span className="badge badge-green">{r.overlap}</span>
                    </td>
                    <td style={{ fontFamily: "monospace", fontSize: 12 }}>
                      {Object.entries(r.weights)
                        .map(([k, w]) => `c${k}:${w}`)
                        .join(" · ")}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div
            style={{
              marginTop: 14,
              padding: 12,
              borderRadius: 10,
              background: "var(--bg-subtle)",
              border: "1px solid var(--border)",
              fontSize: 12.5,
              color: "var(--dark-text)",
            }}
          >
            <strong>Preprocessing Pipeline Applied:</strong>{" "}
            <code>RobustScaler</code> on skewed numeric indicators (BMI, MentHlth, PhysHlth),{" "}
            <code>StandardScaler</code> on ordinal scales (GenHlth, Age, Education, Income), and
            passthrough on the 14 binary flags—fitted strictly on <code>X_train</code>.
          </div>
        </div>
      </div>

      {/* Indicator Statistics Table */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              Health Indicator Statistics — {DATASET_TABS.find((t) => t.key === selectedDataset)?.label}
            </h3>
            <p className="card-subtitle">
              Exact min, median, mean, standard deviation, max, and target correlation across all 21 indicators
            </p>
          </div>
          <input
            type="text"
            className="field-input"
            style={{ width: 230 }}
            placeholder="Filter indicator name..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
          />
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Indicator</th>
                <th className="num">Min</th>
                <th className="num">Median</th>
                <th className="num">Mean</th>
                <th className="num">Std Dev</th>
                <th className="num">Max</th>
                <th className="num">Target Corr</th>
              </tr>
            </thead>
            <tbody>
              {filteredStats.map((row) => (
                <tr key={row.feature}>
                  <td style={{ fontWeight: 600 }}>{row.feature}</td>
                  <td className="num">{row.min}</td>
                  <td className="num">{row.median}</td>
                  <td className="num">{row.mean.toFixed(3)}</td>
                  <td className="num">{row.std.toFixed(3)}</td>
                  <td className="num">{row.max}</td>
                  <td className="num">
                    <span
                      className={`badge ${
                        row.corr_with_target >= 0.15
                          ? "badge-green"
                          : row.corr_with_target <= -0.1
                          ? "badge-teal"
                          : "badge-amber"
                      }`}
                    >
                      {row.corr_with_target > 0 ? "+" : ""}
                      {row.corr_with_target.toFixed(4)}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
