import { AlertCircle, Loader2, RefreshCw, ShieldAlert } from "lucide-react";

export function DisclaimerBanner({ text }) {
  return (
    <div className="disclaimer-banner" role="note">
      <ShieldAlert size={18} style={{ color: "var(--accent-green)", flexShrink: 0, marginTop: 2 }} />
      <div>
        <strong>Educational Healthcare Data-Analysis Prototype:</strong>{" "}
        {text ||
          "This dashboard explores statistical patterns in historical BRFSS 2015 survey data. It does NOT diagnose diabetes, predict future diabetes, or provide medical advice."}
      </div>
    </div>
  );
}

export function LoadingState({ message = "Loading data from Flask backend..." }) {
  return (
    <div className="state-box">
      <Loader2 size={28} className="spinner" style={{ color: "var(--accent-green)" }} />
      <div style={{ fontWeight: 600 }}>{message}</div>
      <div style={{ fontSize: 13, color: "var(--text-light)" }}>
        Fetching live metadata from http://127.0.0.1:5000
      </div>
    </div>
  );
}

export function ErrorState({ title = "Could not connect to backend API", error, onRetry }) {
  return (
    <div
      className="state-box"
      style={{ borderColor: "var(--border-error)", background: "var(--bg-error)" }}
    >
      <AlertCircle size={30} style={{ color: "var(--rose)" }} />
      <div style={{ fontWeight: 700, color: "var(--text-error)" }}>{title}</div>
      <div style={{ fontSize: 13, color: "var(--text-muted)", maxWidth: 520 }}>
        {error?.message ||
          "Ensure the Flask server is running on http://127.0.0.1:5000 (python src/backend_app.py)."}
      </div>
      {onRetry && (
        <button className="btn-secondary" onClick={onRetry}>
          <RefreshCw size={15} /> Retry Connection
        </button>
      )}
    </div>
  );
}
