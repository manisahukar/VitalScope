import { useEffect, useState } from "react";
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
import { AlertCircle, CheckCircle2, Info, Loader2, Play, RotateCcw } from "lucide-react";
import { apiClient } from "../api/client";
import { ErrorState, LoadingState } from "../components/StateFeedback";
import { getChartPalette } from "../theme";

const DATASET_OPTIONS = [
  { value: "diabetes_binary_5050split", label: "Binary (50/50 Balanced Split)" },
  { value: "diabetes_binary", label: "Binary (Imbalanced Real-World Split)" },
  { value: "diabetes_012", label: "3-Class (No Diabetes / Prediabetes / Diabetes)" },
];

const ALGO_OPTIONS = [
  { value: "all", label: "Compare All 3 Algorithms" },
  { value: "logistic_regression", label: "Logistic Regression" },
  { value: "random_forest", label: "Random Forest" },
  { value: "gradient_boosting", label: "Gradient Boosting" },
];

const GROUP_LABELS = {
  HighBP: "Medical Conditions",
  HighChol: "Medical Conditions",
  CholCheck: "Medical Conditions",
  BMI: "Body & General Health",
  Stroke: "Medical Conditions",
  HeartDiseaseorAttack: "Medical Conditions",
  GenHlth: "Body & General Health",
  MentHlth: "Body & General Health",
  PhysHlth: "Body & General Health",
  DiffWalk: "Body & General Health",
  Smoker: "Lifestyle Habits",
  PhysActivity: "Lifestyle Habits",
  Fruits: "Lifestyle Habits",
  Veggies: "Lifestyle Habits",
  HvyAlcoholConsump: "Lifestyle Habits",
  AnyHealthcare: "Healthcare & Demographics",
  NoDocbcCost: "Healthcare & Demographics",
  Sex: "Healthcare & Demographics",
  Age: "Healthcare & Demographics",
  Education: "Healthcare & Demographics",
  Income: "Healthcare & Demographics",
};

function cleanBinaryDescription(feature) {
  if (feature.name === "Sex") {
    return "Respondent sex category in survey";
  }
  return feature.description.replace(/^0\s*=\s*No,\s*1\s*=\s*/i, "");
}

function BinarySegmentedInput({ field, value, onChange }) {
  const isSex = field.name === "Sex";
  const options = isSex
    ? [
        { label: "Female", numValue: 0 },
        { label: "Male", numValue: 1 },
      ]
    : [
        { label: "No", numValue: 0 },
        { label: "Yes", numValue: 1 },
      ];

  return (
    <div
      className="yn-toggle"
      role="radiogroup"
      aria-label={field.label}
      data-field={field.name}
    >
      {options.map((opt) => {
        const selected = Number(value) === opt.numValue;
        const activeClass = selected
          ? opt.numValue === 1
            ? "active-yes"
            : "active-no"
          : "";
        return (
          <button
            key={opt.label}
            type="button"
            role="radio"
            aria-checked={selected}
            className={`yn-option ${activeClass}`}
            onClick={() => onChange(field.name, opt.numValue)}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}

export default function InteractiveAnalysisPage({
  theme,
  selectedDataset,
  onSelectDataset,
}) {
  const [schema, setSchema] = useState(null);
  const [schemaLoading, setSchemaLoading] = useState(true);
  const [schemaError, setSchemaError] = useState(null);

  const [algorithm, setAlgorithm] = useState("all");
  const [formValues, setFormValues] = useState({});
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState(null);
  const [analysisResult, setAnalysisResult] = useState(null);

  const cp = getChartPalette(theme);

  const fetchSchema = async () => {
    setSchemaLoading(true);
    setSchemaError(null);
    try {
      const data = await apiClient.getSchema();
      setSchema(data);
      const defaults = {};
      (data.features || []).forEach((f) => {
        defaults[f.name] = f.default;
      });
      setFormValues(defaults);
    } catch (err) {
      setSchemaError(err);
    } finally {
      setSchemaLoading(false);
    }
  };

  useEffect(() => {
    fetchSchema();
  }, []);

  const handleResetDefaults = () => {
    if (!schema?.features) return;
    const defaults = {};
    schema.features.forEach((f) => {
      defaults[f.name] = f.default;
    });
    setFormValues(defaults);
    setSubmitError(null);
    setAnalysisResult(null);
  };

  const handleFieldChange = (name, rawVal) => {
    const parsed = rawVal === "" ? "" : Number(rawVal);
    setFormValues((prev) => ({ ...prev, [name]: parsed }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setSubmitting(true);
    setSubmitError(null);
    try {
      const payload = {
        dataset: selectedDataset,
        algorithm,
        features: formValues,
      };
      const res = await apiClient.analyzeProfile(payload);
      setAnalysisResult(res);
    } catch (err) {
      setSubmitError(err);
    } finally {
      setSubmitting(false);
    }
  };

  if (schemaLoading) {
    return <LoadingState message="Loading 21-indicator schema from GET /api/schema..." />;
  }

  if (schemaError) {
    return <ErrorState title="Unable to load /api/schema" error={schemaError} onRetry={fetchSchema} />;
  }

  const featuresByGroup = (schema?.features || []).reduce((acc, f) => {
    const grp = GROUP_LABELS[f.name] || "Other Indicators";
    if (!acc[grp]) acc[grp] = [];
    acc[grp].push(f);
    return acc;
  }, {});

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* Configuration & Form */}
      <form onSubmit={handleSubmit} className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Interactive Survey-Pattern Analysis (21 Health Indicators)</h2>
            <p className="card-subtitle">
              Connected live to <code>POST /api/analyze</code>. Select a dataset and ML algorithm to
              inspect historical survey-pattern probabilities.
            </p>
          </div>
          <button type="button" className="btn-secondary" onClick={handleResetDefaults}>
            <RotateCcw size={14} /> Reset to Schema Defaults
          </button>
        </div>

        {/* Dataset + Algorithm Selector */}
        <div className="grid-2" style={{ marginBottom: 18 }}>
          <div className="field-box field-box-highlight">
            <label className="field-label" htmlFor="dataset-select">
              Target Dataset Pipeline
            </label>
            <select
              id="dataset-select"
              className="field-select"
              value={selectedDataset}
              onChange={(e) => {
                onSelectDataset(e.target.value);
                setAnalysisResult(null);
              }}
            >
              {DATASET_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
            <span className="field-desc">
              Uses that dataset&apos;s separately fitted scaler and trained models
            </span>
          </div>

          <div className="field-box field-box-highlight">
            <label className="field-label" htmlFor="algo-select">
              Machine Learning Algorithm
            </label>
            <select
              id="algo-select"
              className="field-select"
              value={algorithm}
              onChange={(e) => setAlgorithm(e.target.value)}
            >
              {ALGO_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
            <span className="field-desc">
              Compare all three models side-by-side or run a single model
            </span>
          </div>
        </div>

        {/* Grouped 21 Inputs */}
        <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
          {Object.entries(featuresByGroup).map(([groupName, fields]) => (
            <div key={groupName}>
              <h3
                style={{
                  fontSize: 13.5,
                  fontWeight: 700,
                  color: "var(--heading-accent)",
                  marginBottom: 10,
                  textTransform: "uppercase",
                  letterSpacing: "0.04em",
                }}
              >
                {groupName}
              </h3>
              <div className="form-grid">
                {fields.map((f) => {
                  const isBinary = f.type === "binary";
                  return (
                    <div key={f.name} className="field-box">
                      <label className="field-label" htmlFor={isBinary ? undefined : `field-${f.name}`}>
                        {f.label}{" "}
                        <span style={{ color: "var(--text-light)", fontWeight: 400 }}>
                          ({f.name})
                        </span>
                      </label>
                      {isBinary ? (
                        <BinarySegmentedInput
                          field={f}
                          value={formValues[f.name] ?? f.default}
                          onChange={handleFieldChange}
                        />
                      ) : (
                        <input
                          id={`field-${f.name}`}
                          type="number"
                          className="field-input"
                          min={f.min}
                          max={f.max}
                          step={1}
                          required
                          value={formValues[f.name] ?? ""}
                          onChange={(e) => handleFieldChange(f.name, e.target.value)}
                        />
                      )}
                      <span className="field-desc">
                        {isBinary ? cleanBinaryDescription(f) : f.description}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>

        {submitError && (
          <div className="callout-error" style={{ marginTop: 16 }}>
            <AlertCircle size={17} />
            <span>
              {submitError.message}
              {submitError.details
                ? ` — ${submitError.details.map((d) => `${d.loc?.join(".")}: ${d.msg}`).join("; ")}`
                : ""}
            </span>
          </div>
        )}

        <div style={{ marginTop: 20, display: "flex", flexWrap: "wrap", alignItems: "center", gap: 12 }}>
          <button type="submit" className="btn-primary" disabled={submitting}>
            {submitting ? <Loader2 size={16} className="spinner" /> : <Play size={16} />}
            {submitting ? "Analyzing Survey Pattern..." : "Run Historical Pattern Estimate"}
          </button>
          <span style={{ fontSize: 12.5, color: "var(--text-light)" }}>
            Estimates reflect statistical similarity to historical BRFSS 2015 respondents — not a medical diagnosis.
          </span>
        </div>
      </form>

      {/* Results Display */}
      {analysisResult && (
        <div className="card" style={{ borderColor: "var(--border-strong)" }}>
          <div className="card-header">
            <div>
              <span className="badge badge-green" style={{ marginBottom: 6 }}>
                Historical Survey-Pattern Estimate (Not a Medical Diagnosis)
              </span>
              <h3 className="card-title">
                Analysis Results — {analysisResult.dataset_label}
              </h3>
              <p className="card-subtitle">
                These outputs represent historical BRFSS 2015 survey-pattern probabilities, not
                clinical diagnoses or predictions of future diabetes.
              </p>
            </div>
          </div>

          <div className="grid-3">
            {Object.entries(analysisResult.results || {}).map(([algoKey, res]) => {
              const probData = Object.entries(res.class_probabilities || {}).map(
                ([cname, p]) => ({
                  name: cname,
                  probability: Number((p * 100).toFixed(2)),
                })
              );

              const badgeCls =
                res.risk_tier.includes("Elevated")
                  ? "badge-rose"
                  : res.risk_tier.includes("Moderate")
                  ? "badge-amber"
                  : "badge-teal";

              return (
                <div
                  key={algoKey}
                  style={{
                    border: "1px solid var(--border)",
                    borderRadius: 12,
                    padding: 16,
                    background: "var(--bg-muted)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 10,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                    <strong style={{ fontSize: 15 }}>{res.algorithm_label}</strong>
                    <span className={`badge ${badgeCls}`}>{res.risk_tier}</span>
                  </div>

                  <div style={{ fontSize: 13, color: "var(--text-muted)" }}>
                    Closest Survey Pattern Group:{" "}
                    <strong style={{ color: "var(--heading-accent)" }}>{res.predicted_group}</strong>
                  </div>
                  <div style={{ fontSize: 12.5, color: "var(--text-light)" }}>
                    Elevated Pattern Score:{" "}
                    <strong style={{ color: "var(--heading-accent)" }}>
                      {(res.elevated_risk_pattern_score * 100).toFixed(1)}%
                    </strong>
                  </div>

                  <div style={{ width: "100%", height: 150 }}>
                    <ResponsiveContainer>
                      <BarChart
                        data={probData}
                        layout="vertical"
                        margin={{ top: 4, right: 18, left: 10, bottom: 4 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke={cp.grid} />
                        <XAxis
                          type="number"
                          domain={[0, 100]}
                          unit="%"
                          tick={{ fontSize: 11, fill: cp.axisSecondary }}
                        />
                        <YAxis
                          type="category"
                          dataKey="name"
                          width={88}
                          tick={{ fontSize: 11.5, fill: cp.axis }}
                        />
                        <Tooltip
                          contentStyle={cp.tooltipStyle}
                          labelStyle={cp.tooltipLabelStyle}
                          formatter={(v) => [`${v}%`, "Survey Probability"]}
                        />
                        <Bar dataKey="probability" radius={[0, 4, 4, 0]}>
                          {probData.map((entry) => (
                            <Cell
                              key={entry.name}
                              fill={
                                entry.name === "Prediabetes"
                                  ? cp.amberBar
                                  : entry.name === "Diabetes"
                                  ? cp.primaryBar
                                  : cp.accentBar
                              }
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Profile Indicator Highlights */}
          <div style={{ marginTop: 18 }}>
            <h4 style={{ fontSize: 14, fontWeight: 700, marginBottom: 8 }}>
              Submitted Profile Indicator Summary
            </h4>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
              {(analysisResult.profile_indicators || []).map((ind) => (
                <span
                  key={ind.indicator}
                  className={`badge ${
                    ind.status === "protective"
                      ? "badge-teal"
                      : ind.status === "moderate"
                      ? "badge-amber"
                      : "badge-rose"
                  }`}
                  style={{ padding: "5px 10px", fontSize: 12 }}
                >
                  {ind.status === "protective" ? (
                    <CheckCircle2 size={13} />
                  ) : (
                    <Info size={13} />
                  )}
                  {ind.detail}
                </span>
              ))}
            </div>
          </div>

          <div
            style={{
              marginTop: 14,
              fontSize: 12.5,
              color: "var(--text-light)",
              borderTop: "1px solid var(--border)",
              paddingTop: 10,
            }}
          >
            {analysisResult.disclaimer}
          </div>
        </div>
      )}
    </div>
  );
}
