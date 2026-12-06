import { useState } from "react";
import { CheckCircle2, FileUp, Loader2, Play, Sparkles } from "lucide-react";
import { predictUpload } from "../api.js";

const BAND_SLOTS = [
  { key: "b04", label: "B04 · Red (665 nm)", required: true },
  { key: "b03", label: "B03 · Green (560 nm)", required: true },
  { key: "b02", label: "B02 · Blue (490 nm)", required: true },
  { key: "b08", label: "B08 · NIR (842 nm)", required: false, note: "Required for CNN & NDWI" },
];

export default function CustomUpload({ selectedModel, models }) {
  const [files, setFiles] = useState({ b04: null, b03: null, b02: null, b08: null });
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [previewMode, setPreviewMode] = useState("rgb");

  const activeModelMeta = models.find((m) => m.path === selectedModel);
  const needsB08 = !activeModelMeta || activeModelMeta.kind === "cnn";

  function handleFileChange(key, fileList) {
    const file = fileList?.[0] || null;
    setFiles((prev) => ({ ...prev, [key]: file }));
    setError(null);
  }

  async function handleSubmit(e) {
    e.preventDefault();
    if (!files.b04 || !files.b03 || !files.b02) {
      setError("Please upload B04, B03, and B02 GeoTIFF files.");
      return;
    }
    if (needsB08 && !files.b08) {
      setError("The selected CNN model requires B08 (Near-Infrared) in addition to RGB.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await predictUpload({
        modelPath: selectedModel,
        ...files,
      });
      setResult(res);
      setPreviewMode("rgb");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const activePreview = result?.previews?.[previewMode] || result?.previews?.rgb;
  const floodProb = result?.probabilities?.["flood"] ?? 0;
  const safeProb = result?.probabilities?.["no flood"] ?? 0;

  return (
    <div className="upload-layout">
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">
            <FileUp size={16} color="#0369a1" />
            Upload Custom Sentinel-2 GeoTIFF Bands
          </h2>
          <span className="badge badge-neutral mono">
            {needsB08 ? "CNN (RGB + NIR/NDWI)" : `${activeModelMeta?.kind?.toUpperCase()} (RGB)`}
          </span>
        </div>

        <form className="card-body" onSubmit={handleSubmit}>
          <p style={{ marginTop: 0, fontSize: "0.86rem", color: "var(--ink-secondary)" }}>
            Select single-band Sentinel-2 <span className="mono">.tif</span> files from any scene folder (for example inside{" "}
            <span className="mono">data/demo/</span> or your own GeoTIFF export).
          </p>

          <div className="band-drop-grid">
            {BAND_SLOTS.map((slot) => {
              const file = files[slot.key];
              const isRequired = slot.required || (slot.key === "b08" && needsB08);
              return (
                <label key={slot.key} className={`band-drop ${file ? "filled" : ""}`}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span className="mono" style={{ fontSize: "0.82rem", fontWeight: 600 }}>
                      {slot.label}
                    </span>
                    {file ? (
                      <CheckCircle2 size={15} color="#0f766e" />
                    ) : (
                      <span className="badge badge-neutral">{isRequired ? "Required" : "Optional"}</span>
                    )}
                  </div>
                  <div style={{ fontSize: "0.78rem", color: "var(--ink-muted)" }}>
                    {file ? file.name : slot.note || "Click to choose .tif"}
                  </div>
                  <input
                    type="file"
                    accept=".tif,.tiff"
                    style={{ display: "none" }}
                    onChange={(e) => handleFileChange(slot.key, e.target.files)}
                  />
                </label>
              );
            })}
          </div>

          {error && (
            <div className="error-box" style={{ marginTop: 14 }}>
              {error}
            </div>
          )}

          <button
            type="submit"
            className="btn-primary"
            style={{ marginTop: 16 }}
            disabled={loading || !selectedModel}
          >
            {loading ? (
              <>
                <Loader2 size={16} className="spin" />
                Running Inference...
              </>
            ) : (
              <>
                <Play size={16} />
                Predict Flood Event
              </>
            )}
          </button>
        </form>
      </section>

      <section className="card">
        <div className="card-header" style={{ flexWrap: "wrap" }}>
          <h2 className="card-title">
            <Sparkles size={16} color="#0369a1" />
            Uploaded Scene Analysis
          </h2>
          {result?.previews && (
            <div className="segmented">
              {Object.keys(result.previews).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  className={previewMode === mode ? "active" : ""}
                  onClick={() => setPreviewMode(mode)}
                >
                  {mode === "rgb"
                    ? "RGB"
                    : mode === "false_color"
                    ? "False Color"
                    : mode === "ndwi"
                    ? "NDWI"
                    : "Grad-CAM"}
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="card-body">
          {result ? (
            <>
              <div className="viewer-frame" style={{ maxHeight: 360 }}>
                <img src={activePreview} alt="Uploaded composite" />
              </div>

              <div
                className={`result-banner ${result.prediction === "flood" ? "flood" : "safe"}`}
                style={{ marginTop: 16 }}
              >
                <div>
                  <div style={{ fontSize: "0.74rem", textTransform: "uppercase", letterSpacing: "0.06em" }}>
                    Prediction
                  </div>
                  <div style={{ fontSize: "1.2rem", fontWeight: 700, textTransform: "capitalize" }}>
                    {result.prediction}
                  </div>
                </div>
                <div className="mono" style={{ fontSize: "1.15rem", fontWeight: 700 }}>
                  {(result.confidence * 100).toFixed(1)}%
                </div>
              </div>

              <div className="prob-block">
                <div>
                  <div className="prob-header">
                    <span>Flood</span>
                    <span className="mono">{(floodProb * 100).toFixed(2)}%</span>
                  </div>
                  <div className="prob-track">
                    <div className="prob-fill-flood" style={{ width: `${floodProb * 100}%` }} />
                  </div>
                </div>
                <div>
                  <div className="prob-header">
                    <span>No Flood</span>
                    <span className="mono">{(safeProb * 100).toFixed(2)}%</span>
                  </div>
                  <div className="prob-track">
                    <div className="prob-fill-safe" style={{ width: `${safeProb * 100}%` }} />
                  </div>
                </div>
              </div>
            </>
          ) : (
            <div style={{ padding: 48, textAlign: "center", color: "var(--ink-muted)", fontSize: "0.86rem" }}>
              Upload GeoTIFF bands and run prediction to inspect RGB, NDWI, Grad-CAM salience, and flood probability.
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
