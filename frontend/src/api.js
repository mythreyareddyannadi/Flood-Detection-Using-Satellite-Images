async function requestJson(url, options) {
  const res = await fetch(url, options);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  if (!res.ok) {
    throw new Error(data?.detail || `Request failed (${res.status})`);
  }
  return data;
}

export function fetchHealth() {
  return requestJson("/api/health");
}

export function fetchScenes(dataset) {
  return requestJson(`/api/scenes?dataset=${encodeURIComponent(dataset)}`);
}

export function previewUrl(dataset, sceneId, mode, modelPath) {
  const params = new URLSearchParams({ mode });
  if (mode === "gradcam" && modelPath) {
    params.set("model_path", modelPath);
  }
  return `/api/scenes/${encodeURIComponent(dataset)}/${encodeURIComponent(sceneId)}/preview?${params.toString()}`;
}

export function predictScene({ dataset, sceneId, modelPath }) {
  return requestJson("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      dataset,
      scene_id: sceneId,
      model_path: modelPath,
    }),
  });
}

export function predictUpload({ modelPath, b04, b03, b02, b08 }) {
  const form = new FormData();
  form.append("model_path", modelPath);
  form.append("b04", b04);
  form.append("b03", b03);
  form.append("b02", b02);
  if (b08) {
    form.append("b08", b08);
  }
  return requestJson("/api/predict-upload", {
    method: "POST",
    body: form,
  });
}

export function fetchMetrics() {
  return requestJson("/api/metrics");
}

export function startTraining({ dataset, model, epochs, outputName }) {
  return requestJson("/api/train", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      dataset,
      model,
      epochs: Number(epochs),
      output_name: outputName || "",
    }),
  });
}

export function fetchTrainStatus() {
  return requestJson("/api/train/status");
}

export function startDownload({ dataset, tiles }) {
  return requestJson("/api/download", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      dataset,
      tiles: Number(tiles),
    }),
  });
}

export function fetchDownloadStatus() {
  return requestJson("/api/download/status");
}
