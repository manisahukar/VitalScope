import {
  Activity,
  BarChart3,
  Database,
  HeartPulse,
  LayoutDashboard,
  Menu,
  Moon,
  RefreshCw,
  SlidersHorizontal,
  Sun,
  X,
} from "lucide-react";
import { DisclaimerBanner } from "./StateFeedback";

const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "datasets", label: "Dataset Explorer", icon: Database },
  { id: "models", label: "Model Performance", icon: BarChart3 },
  { id: "patterns", label: "Health Pattern Analysis", icon: Activity },
  { id: "analyze", label: "Interactive Analysis", icon: SlidersHorizontal },
];

export default function Layout({
  activePage,
  onNavigate,
  sidebarOpen,
  setSidebarOpen,
  health,
  healthLoading,
  onRefreshAll,
  theme,
  onToggleTheme,
  children,
}) {
  const isOnline = health?.status === "ok";
  const isDark = theme === "dark";
  const activeMeta = NAV_ITEMS.find((n) => n.id === activePage) || NAV_ITEMS[0];

  return (
    <div className="app-shell">
      <div
        className={`sidebar-backdrop ${sidebarOpen ? "open" : ""}`}
        onClick={() => setSidebarOpen(false)}
      />

      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="brand">
          <div className="brand-icon">
            <HeartPulse size={22} />
          </div>
          <div>
            <div className="brand-title">VitalScope</div>
            <div className="brand-sub">Healthcare Risk Intelligence</div>
          </div>
          <button
            className="mobile-menu-btn"
            style={{ marginLeft: "auto" }}
            onClick={() => setSidebarOpen(false)}
            aria-label="Close menu"
          >
            <X size={16} />
          </button>
        </div>

        <nav className="nav-list" aria-label="Dashboard sections">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                className={`nav-btn ${activePage === item.id ? "active" : ""}`}
                onClick={() => {
                  onNavigate(item.id);
                  setSidebarOpen(false);
                }}
              >
                <Icon size={18} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div style={{ fontWeight: 600, color: "var(--dark-text)", marginBottom: 4 }}>
            API Target
          </div>
          <div style={{ fontFamily: "monospace", fontSize: 11.5, marginBottom: 8 }}>
            http://127.0.0.1:5000
          </div>
          <div>
            {isOnline
              ? `${health.datasets_loaded?.length || 3} pipelines · ${health.models_loaded || 9} models ready`
              : "Backend unreachable"}
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open menu"
            >
              <Menu size={18} />
            </button>
            <div>
              <h1 style={{ fontSize: 18, fontWeight: 700 }}>
                VitalScope{" "}
                <span style={{ color: "var(--accent-green)", fontWeight: 600 }}>
                  / {activeMeta.label}
                </span>
              </h1>
              <div style={{ fontSize: 12, color: "var(--text-light)" }}>
                Educational Survey Pattern Analytics · BRFSS 2015 · Non-Diagnostic Prototype
              </div>
            </div>
          </div>

          <div className="topbar-actions">
            <span className={`status-pill ${isOnline ? "online" : "offline"}`}>
              <span className="status-dot" />
              {healthLoading
                ? "Checking API..."
                : isOnline
                ? `Backend Online (${health.models_loaded} Models)`
                : "Backend Offline"}
            </span>

            <button
              type="button"
              className="btn-secondary"
              onClick={onToggleTheme}
              aria-label={isDark ? "Switch to Light Mode" : "Switch to Dark Mode"}
              title={isDark ? "Switch to Light Mode" : "Switch to Dark Mode"}
            >
              {isDark ? <Sun size={15} /> : <Moon size={15} />}
              <span>{isDark ? "Light Mode" : "Dark Mode"}</span>
            </button>

            <button
              type="button"
              className="btn-secondary"
              onClick={onRefreshAll}
              title="Refresh data from Flask backend"
            >
              <RefreshCw size={14} />
              <span>Refresh</span>
            </button>
          </div>
        </header>

        <main className="page-body">
          <DisclaimerBanner text={health?.disclaimer} />
          {children}
        </main>
      </div>
    </div>
  );
}
