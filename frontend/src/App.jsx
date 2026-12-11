import { useCallback, useEffect, useState } from "react";
import { apiClient } from "./api/client";
import Layout from "./components/Layout";
import { ErrorState, LoadingState } from "./components/StateFeedback";
import DatasetExplorerPage from "./pages/DatasetExplorerPage";
import HealthPatternsPage from "./pages/HealthPatternsPage";
import InteractiveAnalysisPage from "./pages/InteractiveAnalysisPage";
import ModelPerformancePage from "./pages/ModelPerformancePage";
import OverviewPage from "./pages/OverviewPage";

const THEME_STORAGE_KEY = "vitalscope-theme";

function getInitialTheme() {
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "dark" || saved === "light") return saved;
  } catch {
    // ignore storage access issues
  }
  return "light";
}

export default function App() {
  const [activePage, setActivePage] = useState("overview");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [selectedDataset, setSelectedDataset] = useState("diabetes_binary");
  const [theme, setTheme] = useState(getInitialTheme);

  const [health, setHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(true);

  const [datasets, setDatasets] = useState(null);
  const [models, setModels] = useState(null);
  const [confusionMatrices, setConfusionMatrices] = useState(null);
  const [dataLoading, setDataLoading] = useState(true);
  const [dataError, setDataError] = useState(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore storage access issues
    }
  }, [theme]);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  }, []);

  const loadBackendData = useCallback(async () => {
    setHealthLoading(true);
    setDataLoading(true);
    setDataError(null);
    try {
      const [healthRes, dsRes, modelsRes] = await Promise.all([
        apiClient.getHealth(),
        apiClient.getDatasets(),
        apiClient.getModels(),
      ]);
      setHealth(healthRes);
      setDatasets(dsRes.datasets);
      setModels(modelsRes.metrics);
      setConfusionMatrices(modelsRes.confusion_matrices);
    } catch (err) {
      setHealth(null);
      setDataError(err);
    } finally {
      setHealthLoading(false);
      setDataLoading(false);
    }
  }, []);

  useEffect(() => {
    loadBackendData();
  }, [loadBackendData]);

  const renderPage = () => {
    if (dataLoading) {
      return <LoadingState message="Loading dataset summaries and ML evaluation metrics..." />;
    }
    if (dataError && activePage !== "patterns") {
      return (
        <ErrorState
          title="Backend API Not Reachable"
          error={dataError}
          onRetry={loadBackendData}
        />
      );
    }

    switch (activePage) {
      case "overview":
        return (
          <OverviewPage
            datasets={datasets}
            models={models}
            theme={theme}
            onNavigate={setActivePage}
            onSelectDataset={setSelectedDataset}
          />
        );
      case "datasets":
        return (
          <DatasetExplorerPage
            datasets={datasets}
            theme={theme}
            selectedDataset={selectedDataset}
            onSelectDataset={setSelectedDataset}
          />
        );
      case "models":
        return (
          <ModelPerformancePage
            models={models}
            confusionMatrices={confusionMatrices}
            theme={theme}
            selectedDataset={selectedDataset}
            onSelectDataset={setSelectedDataset}
          />
        );
      case "patterns":
        return (
          <HealthPatternsPage
            theme={theme}
            selectedDataset={selectedDataset}
            onSelectDataset={setSelectedDataset}
          />
        );
      case "analyze":
        return (
          <InteractiveAnalysisPage
            theme={theme}
            selectedDataset={selectedDataset}
            onSelectDataset={setSelectedDataset}
          />
        );
      default:
        return null;
    }
  };

  return (
    <Layout
      activePage={activePage}
      onNavigate={setActivePage}
      sidebarOpen={sidebarOpen}
      setSidebarOpen={setSidebarOpen}
      health={health}
      healthLoading={healthLoading}
      onRefreshAll={loadBackendData}
      theme={theme}
      onToggleTheme={toggleTheme}
    >
      {renderPage()}
    </Layout>
  );
}
