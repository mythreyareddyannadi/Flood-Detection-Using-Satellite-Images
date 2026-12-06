import { useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  Droplets,
  Layers,
  List,
  Loader2,
  MapPin,
  Play,
  Satellite,
  Search,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { predictScene, previewUrl } from "../api.js";
import SceneMap from "./SceneMap.jsx";

const VIEW_MODES = [
  { id: "rgb", label: "True Color (RGB)", bands: "B04 · B03 · B02" },
  { id: "false_color", label: "False Color (NIR)", bands: "B08 · B04 · B03" },
  { id: "ndwi", label: "Water Index (NDWI)", bands: "(B03 − B08) / (B03 + B08)" },
  { id: "gradcam", label: "Grad-CAM (AI Focus)", bands: "Conv2D Saliency Overlay" },
];

export default function SceneExplorer({
  dataset,
  scenes,
  selectedModel,
  loadingScenes,
  selectedId,
  onSelectId,
}) {
  const [search, setSearch] = useState("");
  const [filterClass, setFilterClass] = useState("all");
  const [browseTab, setBrowseTab] = useState("list");
  const [viewMode, setViewMode] = useState("rgb");
  const [predicting, setPredicting] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [error, setError] = useState(null);
  const [imgLoaded, setImgLoaded] = useState(false);

  const filteredScenes = useMemo(() => {
    const q = search.trim().toLowerCase();
    return scenes.filter((scene) => {
      if (filterClass === "flood" && scene.flooding !== true) return false;
      if (filterClass === "no flood" && scene.flooding !== false) return false;
      if (!q) return true;
      return (
        scene.id.toLowerCase().includes(q) ||
        scene.tile.toLowerCase().includes(q) ||
        (scene.date || "").toLowerCase().includes(q)
      );
    });
  }, [scenes, search, filterClass]);

  useEffect(() => {
    if (scenes.length > 0 && (!selectedId || !scenes.some((s) => s.id === selectedId))) {
      onSelectId(scenes[0].id);
      setPrediction(null);
      setError(null);
    }
  }, [scenes, selectedId, onSelectId]);

  const selectedScene = useMemo(
    () => scenes.find((s) => s.id === selectedId) || null,
    [scenes, selectedId]
  );

  useEffect(() => {
    setImgLoaded(false);
  }, [dataset, selectedId, viewMode, selectedModel]);

  async function handlePredict(sceneIdToRun = selectedId) {
    if (!sceneIdToRun || !selectedModel) return;
    setPredicting(true);
    setError(null);
    try {
      const result = await predictScene({
        dataset,
        sceneId: sceneIdToRun,
        modelPath: selectedModel,
      });
      setPrediction(result);
    } catch (err) {
      setError(err.message);
    } finally {
      setPredicting(false);
    }
  }

  function handleSelectScene(scene) {
    onSelectId(scene.id);
    setPrediction(null);
    setError(null);
  }

  const activeModeMeta = VIEW_MODES.find((m) => m.id === viewMode);
  const floodProb = prediction?.probabilities?.["flood"] ?? 0;
  const safeProb = prediction?.probabilities?.["no flood"] ?? 0;

  return (
    <div className="explorer-grid">
      {/* Left: Scene Selector (List or Map) */}
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">
            <Satellite size={16} color="#0369a1" />
            Sentinel-2 Scenes
          </h2>
          <div className="segmented" style={{ padding: 2 }}>
            <button
              type="button"
              className={browseTab === "list" ? "active" : ""}
              onClick={() => setBrowseTab("list")}
              title="List view"
              style={{ padding: "4px 8px", display: "inline-flex", alignItems: "center", gap: 4 }}
            >
              <List size={13} />
              List
            </button>
            <button
              type="button"
              className={browseTab === "map" ? "active" : ""}
              onClick={() => setBrowseTab("map")}
              title="Map view"
              style={{ padding: "4px 8px", display: "inline-flex", alignItems: "center", gap: 4 }}
            >
              <MapPin size={13} />
              Map
            </button>
          </div>
        </div>

        <div className="scene-filters">
          <div className="search-input-wrap">
            <Search size={14} />
            <input
              className="search-input"
              type="text"
              placeholder="Search tile ID or date..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>
          <div className="chip-row">
            {[
              { id: "all", label: `All (${scenes.length})` },
              { id: "flood", label: "Flood" },
              { id: "no flood", label: "No Flood" },
            ].map((chip) => (
              <button
                key={chip.id}
                type="button"
                className={`chip ${filterClass === chip.id ? "active" : ""}`}
                onClick={() => setFilterClass(chip.id)}
              >
                {chip.label}
              </button>
            ))}
          </div>
        </div>

        {browseTab === "map" ? (
          <SceneMap
            scenes={filteredScenes}
            selectedId={selectedId}
            onSelect={handleSelectScene}
          />
        ) : (
          <div className="scene-list">
            {loadingScenes ? (
              <div style={{ padding: 24, textAlign: "center", color: "var(--ink-muted)" }}>
                <Loader2 size={20} className="spin" />
                <div style={{ marginTop: 8, fontSize: "0.84rem" }}>Loading scenes...</div>
              </div>
            ) : filteredScenes.length === 0 ? (
              <div style={{ padding: 24, textAlign: "center", color: "var(--ink-muted)", fontSize: "0.85rem" }}>
                No matching scenes found.
              </div>
            ) : (
              filteredScenes.map((scene) => {
                const isSelected = scene.id === selectedId;
                return (
                  <button
                    key={scene.id}
                    type="button"
                    className={`scene-item ${isSelected ? "selected" : ""}`}
                    onClick={() => handleSelectScene(scene)}
                  >
                    <div>
                      <div className="scene-id mono">{scene.id}</div>
                      <div className="scene-meta">
                        Tile {scene.tile} · {scene.date}
                      </div>
                    </div>
                    {scene.ground_truth === "flood" ? (
                      <span className="badge badge-flood">Flood</span>
                    ) : scene.ground_truth === "no flood" ? (
                      <span className="badge badge-safe">No Flood</span>
                    ) : (
                      <span className="badge badge-neutral">Unlabeled</span>
                    )}
                  </button>
                );
              })
            )}
          </div>
        )}
      </section>

      {/* Center: Multispectral Preview + Grad-CAM */}
      <section className="card">
        <div className="card-header" style={{ flexWrap: "wrap" }}>
          <h2 className="card-title">
            <Layers size={16} color="#0369a1" />
            Spectral Imagery Viewer
          </h2>
          <div className="segmented" role="tablist" aria-label="Spectral composite mode" style={{ flexWrap: "wrap" }}>
            {VIEW_MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                className={viewMode === m.id ? "active" : ""}
                onClick={() => setViewMode(m.id)}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        <div className="card-body">
          {selectedScene ? (
            <>
              <div className="viewer-frame">
                {!imgLoaded && (
                  <div style={{ position: "absolute", color: "var(--ink-muted)", display: "flex", alignItems: "center", gap: 8 }}>
                    <Loader2 size={18} className="spin" />
                    <span style={{ fontSize: "0.84rem" }}>
                      {viewMode === "gradcam" ? "Computing Grad-CAM heatmap..." : "Rendering GeoTIFF composite..."}
                    </span>
                  </div>
                )}
                <img
                  src={previewUrl(dataset, selectedScene.id, viewMode, selectedModel)}
                  alt={`${selectedScene.id} ${viewMode}`}
                  onLoad={() => setImgLoaded(true)}
                  style={{ opacity: imgLoaded ? 1 : 0, transition: "opacity 0.2s ease" }}
                />
              </div>

              <div className="viewer-caption">
                <span>
                  Composite: <strong className="mono">{activeModeMeta?.bands}</strong>
                </span>
                <span>
                  {viewMode === "gradcam"
                    ? "Warm amber/crimson highlights regions driving the model's prediction"
                    : viewMode === "ndwi"
                    ? "Cyan/blue highlights potential surface water (NDWI > 0)"
                    : viewMode === "false_color"
                    ? "NIR highlights vegetation (red) vs. water (dark)"
                    : "Sentinel-2 L2A 10m natural color stretch"}
                </span>
              </div>

              <div className="meta-grid">
                <div className="meta-box">
                  <div className="meta-label">Site / Tile ID</div>
                  <div className="meta-value mono">{selectedScene.tile}</div>
                </div>
                <div className="meta-box">
                  <div className="meta-label">Acquisition Date</div>
                  <div className="meta-value mono">{selectedScene.date}</div>
                </div>
                <div className="meta-box">
                  <div className="meta-label">Available Bands</div>
                  <div className="meta-value mono">{selectedScene.bands.join(", ")}</div>
                </div>
                <div className="meta-box">
                  <div className="meta-label">Bounding Box (Lon/Lat)</div>
                  <div className="meta-value mono" style={{ fontSize: "0.78rem" }}>
                    {selectedScene.bbox ? selectedScene.bbox.join(", ") : "N/A"}
                  </div>
                </div>
              </div>
            </>
          ) : (
            <div style={{ padding: 48, textAlign: "center", color: "var(--ink-muted)" }}>
              Select a satellite scene from the list or map to inspect its spectral bands.
            </div>
          )}
        </div>
      </section>

      {/* Right: Inference Inspector */}
      <section className="card explorer-inspector">
        <div className="card-header">
          <h2 className="card-title">
            <Droplets size={16} color="#0369a1" />
            Flood Detection Inference
          </h2>
        </div>

        <div className="card-body">
          <div style={{ fontSize: "0.84rem", color: "var(--ink-secondary)", marginBottom: 14 }}>
            Runs <span className="mono">{selectedModel || "none"}</span> on{" "}
            <span className="mono">{selectedScene?.id || "—"}</span> resized to{" "}
            <span className="mono">128×128</span>.
          </div>

          <button
            type="button"
            className="btn-primary"
            disabled={!selectedScene || !selectedModel || predicting}
            onClick={() => handlePredict()}
          >
            {predicting ? (
              <>
                <Loader2 size={16} className="spin" />
                Analyzing Satellite Bands...
              </>
            ) : (
              <>
                <Play size={16} />
                Run Flood Detection
              </>
            )}
          </button>

          {error && (
            <div className="error-box" style={{ marginTop: 14 }}>
              {error}
            </div>
          )}

          {prediction ? (
            <div style={{ marginTop: 18 }}>
              <div className={`result-banner ${prediction.prediction === "flood" ? "flood" : "safe"}`}>
                <div>
                  <div style={{ fontSize: "0.74rem", textTransform: "uppercase", letterSpacing: "0.06em", opacity: 0.85 }}>
                    Model Prediction
                  </div>
                  <div style={{ fontSize: "1.25rem", fontWeight: 700, textTransform: "capitalize" }}>
                    {prediction.prediction}
                  </div>
                </div>
                <div className="mono" style={{ fontSize: "1.2rem", fontWeight: 700 }}>
                  {(prediction.confidence * 100).toFixed(1)}%
                </div>
              </div>

              <div className="prob-block">
                <div>
                  <div className="prob-header">
                    <span>Flood Probability</span>
                    <span className="mono">{(floodProb * 100).toFixed(2)}%</span>
                  </div>
                  <div className="prob-track">
                    <div className="prob-fill-flood" style={{ width: `${floodProb * 100}%` }} />
                  </div>
                </div>

                <div>
                  <div className="prob-header">
                    <span>No Flood Probability</span>
                    <span className="mono">{(safeProb * 100).toFixed(2)}%</span>
                  </div>
                  <div className="prob-track">
                    <div className="prob-fill-safe" style={{ width: `${safeProb * 100}%` }} />
                  </div>
                </div>
              </div>

              <div className="meta-grid" style={{ marginTop: 16 }}>
                <div className="meta-box">
                  <div className="meta-label">Ground Truth</div>
                  <div className="meta-value" style={{ textTransform: "capitalize" }}>
                    {prediction.scene?.ground_truth || "Unknown"}
                  </div>
                </div>
                <div className="meta-box">
                  <div className="meta-label">Match Status</div>
                  <div className="meta-value" style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    {prediction.matches_ground_truth === true ? (
                      <>
                        <CheckCircle2 size={16} color="#0f766e" />
                        <span style={{ color: "#0f766e" }}>Correct</span>
                      </>
                    ) : prediction.matches_ground_truth === false ? (
                      <>
                        <XCircle size={16} color="#be123c" />
                        <span style={{ color: "#be123c" }}>Mismatch</span>
                      </>
                    ) : (
                      "—"
                    )}
                  </div>
                </div>
                <div className="meta-box">
                  <div className="meta-label">NDWI Water Area</div>
                  <div className="meta-value mono">
                    {prediction.water_fraction != null
                      ? `${(prediction.water_fraction * 100).toFixed(1)}%`
                      : "N/A"}
                  </div>
                </div>
                <div className="meta-box">
                  <div className="meta-label">Tensor Shape</div>
                  <div className="meta-value mono">
                    {prediction.input_shape ? prediction.input_shape.join("×") : "128×128×5"}
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div
              style={{
                marginTop: 18,
                padding: 18,
                borderRadius: "var(--radius-sm)",
                border: "1px dashed var(--border-strong)",
                background: "var(--surface-subtle)",
                fontSize: "0.83rem",
                color: "var(--ink-secondary)",
                display: "flex",
                gap: 10,
                alignItems: "flex-start",
              }}
            >
              <ShieldCheck size={18} color="#0369a1" style={{ flexShrink: 0, marginTop: 2 }} />
              <span>
                Click <strong>Run Flood Detection</strong> to evaluate the scene, or switch to{" "}
                <strong>Grad-CAM (AI Focus)</strong> to inspect where the model is looking.
              </span>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
