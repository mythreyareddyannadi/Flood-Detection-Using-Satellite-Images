import { useEffect, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  CloudDownload,
  Cpu,
  Eye,
  GitCompare,
  Loader2,
  Play,
  Terminal,
  XCircle,
} from "lucide-react";
import {
  fetchDownloadStatus,
  fetchTrainStatus,
  startDownload,
  startTraining,
} from "../api.js";

function HistoryChart({ title, seriesA, seriesB, labelA, labelB, colorA, colorB, isPercent = false }) {
  const count = Math.max(seriesA?.length || 0, seriesB?.length || 0);
  if (count === 0) return null;

  const w = 440;
  const h = 180;
  const pad = { top: 18, right: 16, bottom: 28, left: 42 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;

  const allVals = [...(seriesA || []), ...(seriesB || [])];
  const minVal = isPercent ? 0 : Math.min(0, ...allVals);
  const maxVal = isPercent ? 1 : Math.max(1, ...allVals) * 1.05;

  function toPoints(arr) {
    if (!arr || arr.length === 0) return "";
    return arr
      .map((v, i) => {
        const x = pad.left + (arr.length === 1 ? innerW / 2 : (i / (arr.length - 1)) * innerW);
        const y = pad.top + innerH - ((v - minVal) / (maxVal - minVal || 1)) * innerH;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  }

  return (
    <div style={{ border: "1px solid var(--border)", borderRadius: "var(--radius-sm)", padding: 14, background: "var(--surface-subtle)" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
        <span style={{ fontSize: "0.84rem", fontWeight: 600 }}>{title}</span>
        <div style={{ display: "flex", gap: 12, fontSize: "0.74rem", color: "var(--ink-secondary)" }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span style={{ width: 9, height: 9, borderRadius: 99, background: colorA }} />
            {labelA}
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span style={{ width: 9, height: 9, borderRadius: 99, background: colorB }} />
            {labelB}
          </span>
        </div>
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto", display: "block" }}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const y = pad.top + innerH - t * innerH;
          const val = minVal + t * (maxVal - minVal);
          return (
            <g key={t}>
              <line x1={pad.left} y1={y} x2={w - pad.right} y2={y} stroke="#e2e8f0" strokeDasharray="3 3" />
              <text x={pad.left - 6} y={y + 3} textAnchor="end" fontSize="10" fill="#64748b" className="mono">
                {isPercent ? `${Math.round(val * 100)}%` : val.toFixed(2)}
              </text>
            </g>
          );
        })}

        {seriesA?.length > 1 && (
          <polyline fill="none" stroke={colorA} strokeWidth="2.4" strokeLinecap="round" points={toPoints(seriesA)} />
        )}
        {seriesB?.length > 1 && (
          <polyline fill="none" stroke={colorB} strokeWidth="2.4" strokeLinecap="round" points={toPoints(seriesB)} />
        )}

        {[seriesA, seriesB].map((arr, sIdx) =>
          (arr || []).map((v, i) => {
            const x = pad.left + (arr.length === 1 ? innerW / 2 : (i / (arr.length - 1)) * innerW);
            const y = pad.top + innerH - ((v - minVal) / (maxVal - minVal || 1)) * innerH;
            return <circle key={`${sIdx}-${i}`} cx={x} cy={y} r="3.2" fill={sIdx === 0 ? colorA : colorB} />;
          })
        )}

        {Array.from({ length: count }, (_, i) => {
          if (count > 12 && i % 2 === 1 && i !== count - 1) return null;
          const x = pad.left + (count === 1 ? innerW / 2 : (i / (count - 1)) * innerW);
          return (
            <text key={i} x={x} y={h - 6} textAnchor="middle" fontSize="10" fill="#64748b" className="mono">
              E{i + 1}
            </text>
          );
        })}
      </svg>
    </div>
  );
}

function RocChart({ rocCurve, auc }) {
  if (!rocCurve?.fpr?.length) return null;
  const w = 440;
  const h = 190;
  const pad = { top: 18, right: 16, bottom: 28, left: 42 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;

  const pts = rocCurve.fpr
    .map((xVal, i) => {
      const yVal = rocCurve.tpr[i];
      const x = pad.left + xVal * innerW;
      const y = pad.top + innerH - yVal * innerH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <div style={{ border: "1px solid var(--border)", borderRadius: "var(--radius-sm)", padding: 14, background: "var(--surface-subtle)" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
        <span style={{ fontSize: "0.84rem", fontWeight: 600 }}>ROC Curve (Test Split)</span>
        <span className="badge badge-flood mono">AUC = {auc != null ? auc.toFixed(3) : "—"}</span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto", display: "block" }}>
        <line
          x1={pad.left}
          y1={pad.top + innerH}
          x2={w - pad.right}
          y2={pad.top}
          stroke="#cbd5e1"
          strokeDasharray="4 4"
        />
        <polyline fill="none" stroke="#0369a1" strokeWidth="2.6" strokeLinecap="round" points={pts} />
        <text x={pad.left + innerW / 2} y={h - 6} textAnchor="middle" fontSize="10" fill="#64748b" className="mono">
          False Positive Rate
        </text>
        <text x={12} y={pad.top + innerH / 2} textAnchor="middle" fontSize="10" fill="#64748b" className="mono" transform={`rotate(-90 12 ${pad.top + innerH / 2})`}>
          TPR
        </text>
      </svg>
    </div>
  );
}

function summarizeRun(run) {
  const m = run?.metrics || {};
  const rep = m.classification_report || {};
  const flood = rep.flood || {};
  const macro = rep["macro avg"] || {};
  return {
    accuracy: m.test?.accuracy ?? rep.accuracy ?? 0,
    floodRecall: flood.recall ?? 0,
    floodF1: flood["f1-score"] ?? 0,
    macroF1: macro["f1-score"] ?? 0,
    rocAuc: m.roc_auc,
    prAuc: m.pr_auc,
  };
}

export default function MetricsAndTrain({ runs, datasets, activeDataset, onTrainingDone, onInspectScene }) {
  const [selectedRunId, setSelectedRunId] = useState(runs[0]?.id || "");
  const [compareRunId, setCompareRunId] = useState(runs[1]?.id || "");
  const [trainDataset, setTrainDataset] = useState(activeDataset || "demo");
  const [trainModel, setTrainModel] = useState("cnn");
  const [epochs, setEpochs] = useState(10);
  const [outputName, setOutputName] = useState("");
  const [trainStatus, setTrainStatus] = useState({ status: "idle", logs: [] });
  const [trainError, setTrainError] = useState(null);

  const [dlDataset, setDlDataset] = useState("experiment");
  const [dlTiles, setDlTiles] = useState(30);
  const [dlStatus, setDlStatus] = useState({ status: "idle", logs: [] });
  const [dlError, setDlError] = useState(null);
  const [onlyMismatches, setOnlyMismatches] = useState(false);

  useEffect(() => {
    if (runs.length > 0 && !runs.some((r) => r.id === selectedRunId)) {
      setSelectedRunId(runs[0].id);
    }
    if (runs.length > 1 && !runs.some((r) => r.id === compareRunId)) {
      setCompareRunId(runs[1].id);
    }
  }, [runs, selectedRunId, compareRunId]);

  useEffect(() => {
    let timer = null;
    async function poll() {
      try {
        const st = await fetchTrainStatus();
        setTrainStatus(st);
        if (st.status === "running") {
          timer = setTimeout(poll, 1500);
        } else if (st.status === "completed") {
          onTrainingDone?.();
        }
      } catch {
        // Ignore transient polling errors
      }
    }
    poll();
    return () => {
      if (timer) clearTimeout(timer);
    };
  }, [onTrainingDone]);

  useEffect(() => {
    let timer = null;
    async function poll() {
      try {
        const st = await fetchDownloadStatus();
        setDlStatus(st);
        if (st.status === "running") {
          timer = setTimeout(poll, 1500);
        } else if (st.status === "completed") {
          onTrainingDone?.();
        }
      } catch {
        // Ignore transient polling errors
      }
    }
    poll();
    return () => {
      if (timer) clearTimeout(timer);
    };
  }, [onTrainingDone]);

  async function handleStartTrain(e) {
    e.preventDefault();
    setTrainError(null);
    try {
      const st = await startTraining({
        dataset: trainDataset,
        model: trainModel,
        epochs,
        outputName,
      });
      setTrainStatus(st);
      const loop = async () => {
        const next = await fetchTrainStatus();
        setTrainStatus(next);
        if (next.status === "running") {
          setTimeout(loop, 1500);
        } else if (next.status === "completed") {
          onTrainingDone?.();
        }
      };
      setTimeout(loop, 1200);
    } catch (err) {
      setTrainError(err.message);
    }
  }

  async function handleStartDownload(e) {
    e.preventDefault();
    setDlError(null);
    try {
      const st = await startDownload({ dataset: dlDataset, tiles: dlTiles });
      setDlStatus(st);
      const loop = async () => {
        const next = await fetchDownloadStatus();
        setDlStatus(next);
        if (next.status === "running") {
          setTimeout(loop, 1500);
        } else if (next.status === "completed") {
          onTrainingDone?.();
        }
      };
      setTimeout(loop, 1200);
    } catch (err) {
      setDlError(err.message);
    }
  }

  const activeRun = runs.find((r) => r.id === selectedRunId) || runs[0];
  const compareRun = runs.find((r) => r.id === compareRunId);
  const m = activeRun?.metrics;
  const activeSummary = summarizeRun(activeRun);
  const compareSummary = summarizeRun(compareRun);
  const cm = m?.confusion_matrix || [
    [0, 0],
    [0, 0],
  ];
  const testPreds = (m?.test_predictions || []).filter((p) =>
    onlyMismatches ? !p.correct : true
  );

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* Dataset Downloader + Training Studio */}
      <div className="analytics-grid" style={{ marginTop: 0 }}>
        {/* Dataset Downloader */}
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">
              <CloudDownload size={16} color="#0369a1" />
              SEN12-FLOOD Dataset Downloader
            </h2>
            <span className={`badge ${dlStatus.status === "running" ? "badge-flood" : dlStatus.status === "completed" ? "badge-safe" : dlStatus.status === "failed" ? "badge-danger" : "badge-neutral"}`}>
              {dlStatus.status === "running" && <Loader2 size={12} className="spin" />}
              {dlStatus.status.toUpperCase()}
            </span>
          </div>
          <form className="card-body" onSubmit={handleStartDownload}>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
              <div className="field">
                <label htmlFor="dl-dataset">Target Folder (inside data/)</label>
                <input
                  id="dl-dataset"
                  type="text"
                  value={dlDataset}
                  onChange={(e) => setDlDataset(e.target.value)}
                  placeholder="experiment"
                />
              </div>
              <div className="field">
                <label htmlFor="dl-tiles">Sites to Download (0 = all)</label>
                <input
                  id="dl-tiles"
                  type="number"
                  min={0}
                  max={500}
                  value={dlTiles}
                  onChange={(e) => setDlTiles(e.target.value)}
                />
              </div>
            </div>
            <div style={{ marginTop: 14, display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
              <button
                type="submit"
                className="btn-primary"
                style={{ width: "auto", padding: "9px 18px" }}
                disabled={dlStatus.status === "running"}
              >
                {dlStatus.status === "running" ? (
                  <>
                    <Loader2 size={15} className="spin" />
                    Downloading...
                  </>
                ) : (
                  <>
                    <CloudDownload size={15} />
                    Download Sentinel-2 Data
                  </>
                )}
              </button>
              <span style={{ fontSize: "0.78rem", color: "var(--ink-muted)" }}>
                Downloads B04, B03, B02, B08 + labels
              </span>
            </div>
            {dlError && <div className="error-box" style={{ marginTop: 12 }}>{dlError}</div>}
            {dlStatus.logs?.length > 0 && (
              <div className="log-box mono" style={{ maxHeight: 150 }}>
                {dlStatus.logs.map((line, i) => <div key={i}>{line}</div>)}
              </div>
            )}
          </form>
        </section>

        {/* Train Model Studio */}
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">
              <Cpu size={16} color="#0369a1" />
              Train Model Studio
            </h2>
            <span className={`badge ${trainStatus.status === "running" ? "badge-flood" : trainStatus.status === "completed" ? "badge-safe" : trainStatus.status === "failed" ? "badge-danger" : "badge-neutral"}`}>
              {trainStatus.status === "running" && <Loader2 size={12} className="spin" />}
              {trainStatus.status.toUpperCase()}
            </span>
          </div>

          <form className="card-body" onSubmit={handleStartTrain}>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
              <div className="field">
                <label htmlFor="train-dataset">Dataset Folder</label>
                <select id="train-dataset" value={trainDataset} onChange={(e) => setTrainDataset(e.target.value)}>
                  {datasets.map((d) => (
                    <option key={d.name} value={d.name}>
                      data/{d.name} ({d.scene_count} scenes)
                    </option>
                  ))}
                </select>
              </div>

              <div className="field">
                <label htmlFor="train-model">Architecture</label>
                <select id="train-model" value={trainModel} onChange={(e) => setTrainModel(e.target.value)}>
                  <option value="cnn">Custom 5-Band CNN (RGB+NIR+NDWI)</option>
                  <option value="vgg">VGG16 ImageNet (RGB)</option>
                  <option value="resnet50">ResNet50 ImageNet (RGB)</option>
                  <option value="efficientnet">EfficientNetB0 ImageNet (RGB)</option>
                </select>
              </div>

              <div className="field">
                <label htmlFor="train-epochs">Epochs</label>
                <input id="train-epochs" type="number" min={1} max={100} value={epochs} onChange={(e) => setEpochs(e.target.value)} />
              </div>

              <div className="field">
                <label htmlFor="train-output">Output Subfolder (optional)</label>
                <input id="train-output" type="text" placeholder="default: results/" value={outputName} onChange={(e) => setOutputName(e.target.value)} />
              </div>
            </div>

            <div style={{ marginTop: 14, display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
              <button
                type="submit"
                className="btn-primary"
                style={{ width: "auto", padding: "9px 18px" }}
                disabled={trainStatus.status === "running" || datasets.length === 0}
              >
                {trainStatus.status === "running" ? (
                  <>
                    <Loader2 size={15} className="spin" />
                    Training...
                  </>
                ) : (
                  <>
                    <Play size={15} />
                    Start Training
                  </>
                )}
              </button>
              <span style={{ fontSize: "0.78rem", color: "var(--ink-muted)" }}>
                Uses balanced class weights &amp; EarlyStopping
              </span>
            </div>

            {trainError && <div className="error-box" style={{ marginTop: 12 }}>{trainError}</div>}
            {trainStatus.logs?.length > 0 && (
              <div className="log-box mono" style={{ maxHeight: 150 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6, color: "#94a3b8", marginBottom: 4 }}>
                  <Terminal size={12} />
                  <span>Training Output</span>
                </div>
                {trainStatus.logs.map((line, i) => <div key={i}>{line}</div>)}
              </div>
            )}
          </form>
        </section>
      </div>

      {/* Evaluation Dashboard */}
      {m ? (
        <>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
            <div>
              <h2 className="font-serif-editorial" style={{ margin: 0, fontSize: "1.4rem" }}>
                Model Evaluation Report
              </h2>
              <div style={{ fontSize: "0.83rem", color: "var(--ink-muted)" }}>
                Site-disjoint split · {m.model_kind ? `${m.model_kind.toUpperCase()} (${m.input_channels}-band)` : "CNN"}
              </div>
            </div>

            <div className="select-pill">
              <span>Run:</span>
              <select value={activeRun?.id || ""} onChange={(e) => setSelectedRunId(e.target.value)}>
                {runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {activeSummary.floodRecall === 0 && (
            <div className="notice-box">
              <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <strong>Small-sample warning:</strong> This run has <span className="mono">0.0%</span> flood recall on the test split.
                Download more sites above (e.g. 30+ sites) and train with the upgraded balanced CNN/ResNet/EfficientNet for real metrics.
              </div>
            </div>
          )}

          <div className="kpi-grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))" }}>
            <div className="kpi-card">
              <div className="kpi-label">Test Accuracy</div>
              <div className="kpi-value mono">{(activeSummary.accuracy * 100).toFixed(1)}%</div>
              <div className="kpi-note">Loss: {(m?.test?.loss ?? 0).toFixed(4)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Flood Recall</div>
              <div className="kpi-value mono">{(activeSummary.floodRecall * 100).toFixed(1)}%</div>
              <div className="kpi-note">Sensitivity to flood events</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Flood F1-Score</div>
              <div className="kpi-value mono">{(activeSummary.floodF1 * 100).toFixed(1)}%</div>
              <div className="kpi-note">Macro F1: {(activeSummary.macroF1 * 100).toFixed(1)}%</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">ROC-AUC / PR-AUC</div>
              <div className="kpi-value mono">
                {activeSummary.rocAuc != null ? activeSummary.rocAuc.toFixed(3) : "—"}
              </div>
              <div className="kpi-note">
                PR-AUC: {activeSummary.prAuc != null ? activeSummary.prAuc.toFixed(3) : "—"}
              </div>
            </div>
          </div>

          <div className="analytics-grid">
            <section className="card">
              <div className="card-header">
                <h3 className="card-title">
                  <BarChart3 size={16} color="#0369a1" />
                  Training History &amp; ROC Curve
                </h3>
              </div>
              <div className="card-body" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                <HistoryChart
                  title="Accuracy by Epoch"
                  seriesA={m.history?.accuracy}
                  seriesB={m.history?.val_accuracy}
                  labelA="Train"
                  labelB="Validation"
                  colorA="#0369a1"
                  colorB="#0f766e"
                  isPercent
                />
                <HistoryChart
                  title="Loss by Epoch"
                  seriesA={m.history?.loss}
                  seriesB={m.history?.val_loss}
                  labelA="Train"
                  labelB="Validation"
                  colorA="#0369a1"
                  colorB="#d97706"
                />
                <RocChart rocCurve={m.roc_curve} auc={m.roc_auc} />
              </div>
            </section>

            <section className="card">
              <div className="card-header">
                <h3 className="card-title">Confusion Matrix &amp; Site Splits</h3>
              </div>
              <div className="card-body">
                <table className="cm-table">
                  <thead>
                    <tr style={{ fontSize: "0.76rem", color: "var(--ink-muted)" }}>
                      <th />
                      <th>Predicted: No Flood</th>
                      <th>Predicted: Flood</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <th style={{ fontSize: "0.76rem", color: "var(--ink-muted)", textAlign: "right", paddingRight: 8 }}>
                        Actual: No Flood
                      </th>
                      <td className="cm-cell cm-cell-diag">
                        <div className="mono" style={{ fontSize: "1.35rem", fontWeight: 700 }}>{cm[0]?.[0] ?? 0}</div>
                        <div style={{ fontSize: "0.72rem" }}>True Negative</div>
                      </td>
                      <td className="cm-cell cm-cell-off">
                        <div className="mono" style={{ fontSize: "1.35rem", fontWeight: 700 }}>{cm[0]?.[1] ?? 0}</div>
                        <div style={{ fontSize: "0.72rem" }}>False Positive</div>
                      </td>
                    </tr>
                    <tr>
                      <th style={{ fontSize: "0.76rem", color: "var(--ink-muted)", textAlign: "right", paddingRight: 8 }}>
                        Actual: Flood
                      </th>
                      <td className="cm-cell cm-cell-off">
                        <div className="mono" style={{ fontSize: "1.35rem", fontWeight: 700 }}>{cm[1]?.[0] ?? 0}</div>
                        <div style={{ fontSize: "0.72rem" }}>False Negative</div>
                      </td>
                      <td className="cm-cell cm-cell-diag">
                        <div className="mono" style={{ fontSize: "1.35rem", fontWeight: 700 }}>{cm[1]?.[1] ?? 0}</div>
                        <div style={{ fontSize: "0.72rem" }}>True Positive</div>
                      </td>
                    </tr>
                  </tbody>
                </table>

                <table className="data-table" style={{ marginTop: 18 }}>
                  <thead>
                    <tr>
                      <th>Split</th>
                      <th>Scenes</th>
                      <th>No Flood / Flood</th>
                      <th>Sites</th>
                    </tr>
                  </thead>
                  <tbody>
                    {["train", "validation", "test"].map((splitName) => {
                      const sp = m.splits?.[splitName];
                      if (!sp) return null;
                      return (
                        <tr key={splitName}>
                          <td style={{ fontWeight: 600, textTransform: "capitalize" }}>{splitName}</td>
                          <td className="mono">{sp.scenes}</td>
                          <td className="mono">{sp.class_counts?.[0] ?? 0} / {sp.class_counts?.[1] ?? 0}</td>
                          <td className="mono" style={{ fontSize: "0.75rem", color: "var(--ink-secondary)" }}>
                            {sp.sites?.join(", ")}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          </div>

          {/* Side-by-Side Comparison */}
          {runs.length > 1 && compareRun && (
            <section className="card">
              <div className="card-header" style={{ flexWrap: "wrap" }}>
                <h3 className="card-title">
                  <GitCompare size={16} color="#0369a1" />
                  Side-by-Side Model Comparison
                </h3>
                <div className="select-pill">
                  <span>Compare against:</span>
                  <select value={compareRun.id} onChange={(e) => setCompareRunId(e.target.value)}>
                    {runs.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.label}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              <div className="card-body">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th>{activeRun.label}</th>
                      <th>{compareRun.label}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      ["Test Accuracy", `${(activeSummary.accuracy * 100).toFixed(1)}%`, `${(compareSummary.accuracy * 100).toFixed(1)}%`],
                      ["Flood Recall", `${(activeSummary.floodRecall * 100).toFixed(1)}%`, `${(compareSummary.floodRecall * 100).toFixed(1)}%`],
                      ["Flood F1-Score", `${(activeSummary.floodF1 * 100).toFixed(1)}%`, `${(compareSummary.floodF1 * 100).toFixed(1)}%`],
                      ["Macro Avg F1", `${(activeSummary.macroF1 * 100).toFixed(1)}%`, `${(compareSummary.macroF1 * 100).toFixed(1)}%`],
                      ["ROC-AUC", activeSummary.rocAuc != null ? activeSummary.rocAuc.toFixed(3) : "—", compareSummary.rocAuc != null ? compareSummary.rocAuc.toFixed(3) : "—"],
                      ["PR-AUC", activeSummary.prAuc != null ? activeSummary.prAuc.toFixed(3) : "—", compareSummary.prAuc != null ? compareSummary.prAuc.toFixed(3) : "—"],
                    ].map(([label, a, b]) => (
                      <tr key={label}>
                        <td style={{ fontWeight: 600 }}>{label}</td>
                        <td className="mono">{a}</td>
                        <td className="mono">{b}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* Test Split Predictions & Error Gallery */}
          {m.test_predictions?.length > 0 && (
            <section className="card">
              <div className="card-header" style={{ flexWrap: "wrap" }}>
                <h3 className="card-title">Test Split Predictions &amp; Error Gallery</h3>
                <div className="segmented">
                  <button type="button" className={!onlyMismatches ? "active" : ""} onClick={() => setOnlyMismatches(false)}>
                    All ({m.test_predictions.length})
                  </button>
                  <button type="button" className={onlyMismatches ? "active" : ""} onClick={() => setOnlyMismatches(true)}>
                    Mismatches ({m.test_predictions.filter((p) => !p.correct).length})
                  </button>
                </div>
              </div>
              <div className="card-body" style={{ overflowX: "auto" }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Scene</th>
                      <th>Actual</th>
                      <th>Predicted</th>
                      <th>Flood Prob</th>
                      <th>Status</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {testPreds.map((row) => (
                      <tr key={row.scene_id}>
                        <td className="mono">{row.scene_id}</td>
                        <td style={{ textTransform: "capitalize" }}>{row.actual}</td>
                        <td style={{ textTransform: "capitalize" }}>{row.predicted}</td>
                        <td className="mono">{(row.flood_probability * 100).toFixed(1)}%</td>
                        <td>
                          {row.correct ? (
                            <span className="badge badge-safe"><CheckCircle2 size={12} /> Correct</span>
                          ) : (
                            <span className="badge badge-danger"><XCircle size={12} /> Mismatch</span>
                          )}
                        </td>
                        <td>
                          <button
                            type="button"
                            className="chip"
                            style={{ display: "inline-flex", alignItems: "center", gap: 5 }}
                            onClick={() => onInspectScene?.(row.scene_id)}
                          >
                            <Eye size={13} /> Inspect
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      ) : (
        <div className="card card-body" style={{ textAlign: "center", color: "var(--ink-muted)" }}>
          No saved evaluation runs found in <span className="mono">results/</span> yet. Train a model above to inspect metrics.
        </div>
      )}
    </div>
  );
}
