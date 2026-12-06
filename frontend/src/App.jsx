import { useCallback, useEffect, useState } from "react";
import { BarChart3, FileUp, Globe2, RefreshCw, Satellite } from "lucide-react";
import { fetchHealth, fetchMetrics, fetchScenes } from "./api.js";
import CustomUpload from "./components/CustomUpload.jsx";
import MetricsAndTrain from "./components/MetricsAndTrain.jsx";
import SceneExplorer from "./components/SceneExplorer.jsx";

const TABS = [
  { id: "explorer", label: "Scene Explorer & Inference", icon: Satellite },
  { id: "upload", label: "Custom GeoTIFF Upload", icon: FileUp },
  { id: "metrics", label: "Evaluation & Training", icon: BarChart3 },
];

export default function App() {
  const [tab, setTab] = useState("explorer");
  const [datasets, setDatasets] = useState([]);
  const [models, setModels] = useState([]);
  const [activeDataset, setActiveDataset] = useState("demo");
  const [selectedModel, setSelectedModel] = useState("");
  const [scenes, setScenes] = useState([]);
  const [selectedSceneId, setSelectedSceneId] = useState(null);
  const [runs, setRuns] = useState([]);
  const [loadingScenes, setLoadingScenes] = useState(false);
  const [apiError, setApiError] = useState(null);

  const loadWorkspace = useCallback(async () => {
    try {
      setApiError(null);
      const [health, metricsRes] = await Promise.all([fetchHealth(), fetchMetrics()]);
      setDatasets(health.datasets || []);
      setModels(health.models || []);
      setRuns(metricsRes.runs || []);

      if (health.datasets?.length > 0 && !health.datasets.some((d) => d.name === activeDataset)) {
        setActiveDataset(health.datasets[0].name);
      }
      if (health.models?.length > 0 && !health.models.some((m) => m.path === selectedModel)) {
        setSelectedModel(health.models[0].path);
      }
    } catch (err) {
      setApiError(err.message);
    }
  }, [activeDataset, selectedModel]);

  useEffect(() => {
    loadWorkspace();
  }, [loadWorkspace]);

  useEffect(() => {
    if (!activeDataset) return;
    let cancelled = false;
    setLoadingScenes(true);
    fetchScenes(activeDataset)
      .then((res) => {
        if (!cancelled) setScenes(res.scenes || []);
      })
      .catch((err) => {
        if (!cancelled) setApiError(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoadingScenes(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeDataset]);

  function handleInspectScene(sceneId) {
    setSelectedSceneId(sceneId);
    setTab("explorer");
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark">
              <Globe2 size={20} />
            </div>
            <div>
              <h1 className="brand-title font-serif-editorial">
                SEN12-FLOOD Satellite Flood Detection
              </h1>
              <div className="brand-subtitle">
                Sentinel-2 Multispectral + NDWI · Explainable AI (Grad-CAM)
              </div>
            </div>
          </div>

          <div className="controls-bar">
            <div className="select-pill">
              <span>Dataset:</span>
              <select
                value={activeDataset}
                onChange={(e) => setActiveDataset(e.target.value)}
                disabled={datasets.length === 0}
              >
                {datasets.map((d) => (
                  <option key={d.name} value={d.name}>
                    {d.name} ({d.scene_count})
                  </option>
                ))}
              </select>
            </div>

            <div className="select-pill">
              <span>Model:</span>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                disabled={models.length === 0}
              >
                {models.map((m) => (
                  <option key={m.path} value={m.path}>
                    {m.path} ({m.kind.toUpperCase()})
                  </option>
                ))}
              </select>
            </div>

            <button
              type="button"
              className="select-pill"
              style={{ cursor: "pointer" }}
              onClick={loadWorkspace}
              title="Refresh datasets and models"
            >
              <RefreshCw size={14} />
              <span>Refresh</span>
            </button>
          </div>
        </div>

        <nav className="nav-tabs-bar" aria-label="Workspace sections">
          {TABS.map((t) => {
            const Icon = t.icon;
            return (
              <button
                key={t.id}
                type="button"
                className={`nav-tab ${tab === t.id ? "active" : ""}`}
                onClick={() => setTab(t.id)}
              >
                <Icon size={15} />
                {t.label}
              </button>
            );
          })}
        </nav>
      </header>

      <main className="main-content">
        {apiError && (
          <div className="error-box" style={{ marginBottom: 16 }}>
            Backend connection issue: {apiError}. Make sure <span className="mono">Code/api.py</span> is running on port 8000.
          </div>
        )}

        {tab === "explorer" && (
          <SceneExplorer
            dataset={activeDataset}
            scenes={scenes}
            selectedModel={selectedModel}
            loadingScenes={loadingScenes}
            selectedId={selectedSceneId}
            onSelectId={setSelectedSceneId}
          />
        )}

        {tab === "upload" && (
          <CustomUpload selectedModel={selectedModel} models={models} />
        )}

        {tab === "metrics" && (
          <MetricsAndTrain
            runs={runs}
            datasets={datasets}
            activeDataset={activeDataset}
            onTrainingDone={loadWorkspace}
            onInspectScene={handleInspectScene}
          />
        )}
      </main>
    </div>
  );
}
