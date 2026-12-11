import {
  Area,
  AreaChart,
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

export default function HealthPatternsPage({
  theme,
  selectedDataset,
  onSelectDataset,
}) {
  const pat = patternsData?.[selectedDataset];
  if (!pat) return null;

  const cp = getChartPalette(theme);
  const isThreeClass = selectedDataset === "diabetes_012";
  const pctKey = "Diabetes (%)";
  const prePctKey = "Prediabetes (%)";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* Header & Selector */}
      <div className="card">
        <div className="card-header" style={{ marginBottom: 4 }}>
          <div>
            <h2 className="card-title">BRFSS 2015 Health Indicator Pattern Analysis</h2>
            <p className="card-subtitle">
              Observed survey distributions and diabetes prevalence across BMI, Blood Pressure,
              Cholesterol, General Health, Physical Activity, and Age
            </p>
          </div>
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
        </div>
      </div>

      {/* Row 1: BMI Distribution + General Health */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">1. BMI Distribution & Diabetes Prevalence</h3>
              <p className="card-subtitle">
                {pat.bmi_by_class
                  .map((b) => `${b.class_name}: mean ${b.mean} (median ${b.median})`)
                  .join(" · ")}
              </p>
            </div>
          </div>
          <div style={{ width: "100%", height: 280 }}>
            <ResponsiveContainer>
              <BarChart data={pat.bmi_distribution} margin={{ top: 10, right: 16, left: -12, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={cp.grid} />
                <XAxis dataKey="label" tick={{ fontSize: 11.5, fill: cp.axis }} />
                <YAxis unit="%" tick={{ fontSize: 11.5, fill: cp.axisSecondary }} />
                <Tooltip
                  contentStyle={cp.tooltipStyle}
                  labelStyle={cp.tooltipLabelStyle}
                  formatter={(v, name, item) => [
                    `${v}% (group n = ${item.payload.total.toLocaleString()})`,
                    name,
                  ]}
                />
                <Legend wrapperStyle={{ color: cp.axis, fontSize: 12 }} />
                <Bar dataKey={pctKey} name="Diabetes %" fill={cp.accentBar} radius={[4, 4, 0, 0]} />
                {isThreeClass && (
                  <Bar dataKey={prePctKey} name="Prediabetes %" fill={cp.amberBar} radius={[4, 4, 0, 0]} />
                )}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">2. General Health Rating (1 = Excellent to 5 = Poor)</h3>
              <p className="card-subtitle">
                Self-rated general health shows the strongest correlation with diabetes status
              </p>
            </div>
          </div>
          <div style={{ width: "100%", height: 280 }}>
            <ResponsiveContainer>
              <BarChart data={pat.gen_hlth} margin={{ top: 10, right: 16, left: -12, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={cp.grid} />
                <XAxis dataKey="label" tick={{ fontSize: 11.5, fill: cp.axis }} />
                <YAxis unit="%" tick={{ fontSize: 11.5, fill: cp.axisSecondary }} />
                <Tooltip
                  contentStyle={cp.tooltipStyle}
                  labelStyle={cp.tooltipLabelStyle}
                  formatter={(v, name, item) => [
                    `${v}% (group n = ${item.payload.total.toLocaleString()})`,
                    name,
                  ]}
                />
                <Legend wrapperStyle={{ color: cp.axis, fontSize: 12 }} />
                <Bar dataKey={pctKey} name="Diabetes %" fill={cp.primaryBar} radius={[4, 4, 0, 0]} />
                {isThreeClass && (
                  <Bar dataKey={prePctKey} name="Prediabetes %" fill={cp.amberBar} radius={[4, 4, 0, 0]} />
                )}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Row 2: HighBP, HighChol, PhysActivity */}
      <div className="grid-3">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">3. High Blood Pressure</h3>
              <p className="card-subtitle">Diabetes rate by HighBP status</p>
            </div>
          </div>
          <div style={{ width: "100%", height: 230 }}>
            <ResponsiveContainer>
              <BarChart data={pat.high_bp} margin={{ top: 8, right: 10, left: -14, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={cp.grid} />
                <XAxis dataKey="label" tick={{ fontSize: 11.5, fill: cp.axis }} />
                <YAxis unit="%" tick={{ fontSize: 11.5, fill: cp.axisSecondary }} />
                <Tooltip
                  contentStyle={cp.tooltipStyle}
                  labelStyle={cp.tooltipLabelStyle}
                  formatter={(v) => `${v}%`}
                />
                <Bar dataKey={pctKey} name="Diabetes %" fill={cp.primaryBar} radius={[5, 5, 0, 0]} />
                {isThreeClass && (
                  <Bar dataKey={prePctKey} name="Prediabetes %" fill={cp.amberBar} radius={[5, 5, 0, 0]} />
                )}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">4. High Cholesterol</h3>
              <p className="card-subtitle">Diabetes rate by HighChol status</p>
            </div>
          </div>
          <div style={{ width: "100%", height: 230 }}>
            <ResponsiveContainer>
              <BarChart data={pat.high_chol} margin={{ top: 8, right: 10, left: -14, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={cp.grid} />
                <XAxis dataKey="label" tick={{ fontSize: 11.5, fill: cp.axis }} />
                <YAxis unit="%" tick={{ fontSize: 11.5, fill: cp.axisSecondary }} />
                <Tooltip
                  contentStyle={cp.tooltipStyle}
                  labelStyle={cp.tooltipLabelStyle}
                  formatter={(v) => `${v}%`}
                />
                <Bar dataKey={pctKey} name="Diabetes %" fill={cp.accentBar} radius={[5, 5, 0, 0]} />
                {isThreeClass && (
                  <Bar dataKey={prePctKey} name="Prediabetes %" fill={cp.amberBar} radius={[5, 5, 0, 0]} />
                )}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">5. Physical Activity</h3>
              <p className="card-subtitle">Diabetes rate: Inactive vs. Active</p>
            </div>
          </div>
          <div style={{ width: "100%", height: 230 }}>
            <ResponsiveContainer>
              <BarChart data={pat.phys_activity} margin={{ top: 8, right: 10, left: -14, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={cp.grid} />
                <XAxis dataKey="label" tick={{ fontSize: 11.5, fill: cp.axis }} />
                <YAxis unit="%" tick={{ fontSize: 11.5, fill: cp.axisSecondary }} />
                <Tooltip
                  contentStyle={cp.tooltipStyle}
                  labelStyle={cp.tooltipLabelStyle}
                  formatter={(v) => `${v}%`}
                />
                <Bar dataKey={pctKey} name="Diabetes %" fill={cp.softBar} radius={[5, 5, 0, 0]} />
                {isThreeClass && (
                  <Bar dataKey={prePctKey} name="Prediabetes %" fill={cp.amberBar} radius={[5, 5, 0, 0]} />
                )}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Row 3: Age Group Patterns */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">6. Age Group Patterns (13 BRFSS Brackets: 18–24 to 80+)</h3>
            <p className="card-subtitle">
              Percentage of respondents reporting diabetes across age cohorts
            </p>
          </div>
        </div>
        <div style={{ width: "100%", height: 300 }}>
          <ResponsiveContainer>
            <AreaChart data={pat.age_groups} margin={{ top: 10, right: 20, left: -10, bottom: 5 }}>
              <defs>
                <linearGradient id="ageGreen" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor={cp.areaStop} stopOpacity={0.34} />
                  <stop offset="95%" stopColor={cp.areaStop} stopOpacity={0.03} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke={cp.grid} />
              <XAxis dataKey="label" tick={{ fontSize: 11.5, fill: cp.axis }} />
              <YAxis unit="%" tick={{ fontSize: 11.5, fill: cp.axisSecondary }} />
              <Tooltip
                contentStyle={cp.tooltipStyle}
                labelStyle={cp.tooltipLabelStyle}
                formatter={(v, name, item) => [
                  `${v}% (group n = ${item.payload.total.toLocaleString()})`,
                  name,
                ]}
              />
              <Legend wrapperStyle={{ color: cp.axis, fontSize: 12 }} />
              <Area
                type="monotone"
                dataKey={pctKey}
                name="Diabetes %"
                stroke={cp.areaStroke}
                strokeWidth={2.5}
                fillOpacity={1}
                fill="url(#ageGreen)"
              />
              {isThreeClass && (
                <Area
                  type="monotone"
                  dataKey={prePctKey}
                  name="Prediabetes %"
                  stroke={cp.amberBar}
                  strokeWidth={2}
                  fillOpacity={0.14}
                  fill={cp.amberBar}
                />
              )}
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
