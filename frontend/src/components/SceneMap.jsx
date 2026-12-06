import { useEffect, useRef } from "react";
import L from "leaflet";

export default function SceneMap({ scenes, selectedId, onSelect }) {
  const containerRef = useRef(null);
  const mapRef = useRef(null);
  const layerRef = useRef(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = L.map(containerRef.current, {
      center: [10, 20],
      zoom: 2,
      zoomControl: true,
    });
    L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", {
      attribution: "&copy; OpenStreetMap &copy; CARTO",
      maxZoom: 18,
    }).addTo(map);
    layerRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
      layerRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    const group = layerRef.current;
    if (!map || !group) return;
    group.clearLayers();

    const bounds = [];
    scenes.forEach((scene) => {
      if (!scene.center) return;
      const isSelected = scene.id === selectedId;
      const isFlood = scene.flooding === true;
      const color = isFlood ? "#0369a1" : "#0f766e";

      if (scene.bbox && isSelected) {
        const [minX, minY, maxX, maxY] = scene.bbox;
        L.rectangle(
          [
            [minY, minX],
            [maxY, maxX],
          ],
          { color: "#0284c7", weight: 2, fillOpacity: 0.16 }
        ).addTo(group);
      }

      const marker = L.circleMarker(scene.center, {
        radius: isSelected ? 8 : 5.5,
        color: isSelected ? "#0f172a" : "#ffffff",
        weight: isSelected ? 2.5 : 1.5,
        fillColor: color,
        fillOpacity: 0.9,
      });
      marker.bindTooltip(
        `${scene.id} · ${scene.ground_truth || "unlabeled"}`,
        { direction: "top", offset: [0, -6] }
      );
      marker.on("click", () => onSelect(scene));
      marker.addTo(group);
      bounds.push(scene.center);
    });

    if (bounds.length > 0 && !selectedId) {
      map.fitBounds(bounds, { padding: [24, 24], maxZoom: 6 });
    }
  }, [scenes, selectedId, onSelect]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !selectedId) return;
    const active = scenes.find((s) => s.id === selectedId);
    if (active?.center) {
      map.setView(active.center, Math.max(map.getZoom(), 6), { animate: true });
    }
  }, [scenes, selectedId]);

  return (
    <div style={{ padding: 10 }}>
      <div
        ref={containerRef}
        style={{
          height: 460,
          width: "100%",
          borderRadius: "var(--radius-sm)",
          border: "1px solid var(--border)",
          overflow: "hidden",
        }}
      />
      <div
        style={{
          marginTop: 10,
          display: "flex",
          justifyContent: "space-between",
          fontSize: "0.76rem",
          color: "var(--ink-muted)",
        }}
      >
        <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <span style={{ width: 9, height: 9, borderRadius: 99, background: "#0369a1" }} />
          Flood
          <span style={{ width: 9, height: 9, borderRadius: 99, background: "#0f766e", marginLeft: 8 }} />
          No Flood
        </span>
        <span>Click any marker to inspect</span>
      </div>
    </div>
  );
}
