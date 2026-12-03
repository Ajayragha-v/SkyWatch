"use client";

import React, { useEffect, useRef } from "react";
import type { PlumeCentroid } from "@/types/bigchunk";

interface FirePoint {
  latitude: number;
  longitude: number;
  frp_mw: number;
  distance_to_target_km: number;
  estimated_transport_hours: number;
  is_upwind: boolean;
}

interface DispersionMapProps {
  geojson: GeoJSON.FeatureCollection | null;
  trajectories?: PlumeCentroid[];
  fireHotspots?: FirePoint[];
  centerLat?: number;
  centerLon?: number;
  height?: number;
}

export function DispersionMap({
  geojson,
  trajectories = [],
  fireHotspots = [],
  centerLat = 28.6139,
  centerLon = 77.209,
  height = 440,
}: DispersionMapProps) {
  const mapElRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<import("leaflet").Map | null>(null);
  const layerGroupRef = useRef<import("leaflet").LayerGroup | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function initAndDraw() {
      if (!mapElRef.current) return;
      const L = (await import("leaflet")).default;
      if (cancelled || !mapElRef.current) return;

      if (!mapRef.current) {
        mapRef.current = L.map(mapElRef.current, {
          center: [centerLat, centerLon],
          zoom: 10,
          zoomControl: true,
        });
        L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", {
          attribution: "&copy; OpenStreetMap &copy; CARTO",
          maxZoom: 18,
        }).addTo(mapRef.current);
      }

      if (layerGroupRef.current) {
        layerGroupRef.current.clearLayers();
      } else {
        layerGroupRef.current = L.layerGroup().addTo(mapRef.current);
      }

      const group = layerGroupRef.current;

      // Grid cells from spatial advection-diffusion GeoJSON
      if (geojson && Array.isArray(geojson.features)) {
        for (const feature of geojson.features) {
          if (feature.geometry.type !== "Point") continue;
          const [lon, lat] = feature.geometry.coordinates;
          const p = (feature.properties || {}) as Record<string, unknown>;
          const pm25 = Number(p.pm25 ?? 0);
          const color = String(p.marker_color || "#22d3ee");

          const marker = L.circleMarker([lat, lon], {
            radius: Math.max(8, Math.min(20, pm25 / 16)),
            fillColor: color,
            color: "#0f172a",
            weight: 1.5,
            fillOpacity: 0.72,
          });
          marker.bindPopup(
            `<div style="font-family:Inter,sans-serif;font-size:12px;color:#0f172a;">
              <strong>Cell (${p.row}, ${p.col}) — ${p.hazard}</strong><br/>
              PM2.5: <b>${pm25}</b> µg/m³ | PM10: <b>${p.pm10}</b> µg/m³<br/>
              NO2: ${p.no2} µg/m³ | O3: ${p.o3} µg/m³<br/>
              Wind: ${p.wind_speed_ms} m/s @ ${p.wind_direction_deg}°
            </div>`
          );
          marker.addTo(group);
        }
      }

      // 72h Plume Trajectory Polyline
      if (trajectories.length > 1) {
        const latlngs = trajectories.map((pt) => [pt.centroid_lat, pt.centroid_lon] as [number, number]);
        L.polyline(latlngs, {
          color: "#22d3ee",
          weight: 3,
          opacity: 0.9,
          dashArray: "6 5",
        })
          .bindPopup("72h Plume Centroid Trajectory (Hybrid Grid)")
          .addTo(group);

        const startPt = trajectories[0];
        const endPt = trajectories[trajectories.length - 1];
        L.circleMarker([startPt.centroid_lat, startPt.centroid_lon], {
          radius: 6,
          fillColor: "#2dd4bf",
          color: "#ffffff",
          weight: 2,
          fillOpacity: 1,
        })
          .bindPopup(`Plume Origin (t=0h): Peak ${startPt.peak_pm25} µg/m³`)
          .addTo(group);

        L.circleMarker([endPt.centroid_lat, endPt.centroid_lon], {
          radius: 6,
          fillColor: "#f43f5e",
          color: "#ffffff",
          weight: 2,
          fillOpacity: 1,
        })
          .bindPopup(`Plume Endpoint (t=${endPt.hour_index}h): Peak ${endPt.peak_pm25} µg/m³`)
          .addTo(group);
      }

      // Optional FIRMS Fire Hotspots
      for (const fire of fireHotspots.slice(0, 40)) {
        L.circleMarker([fire.latitude, fire.longitude], {
          radius: Math.max(4, Math.min(11, fire.frp_mw / 15)),
          fillColor: fire.is_upwind ? "#fb7185" : "#fbbf24",
          color: "#ffffff",
          weight: 1,
          fillOpacity: 0.85,
        })
          .bindPopup(
            `<div style="font-family:Inter,sans-serif;font-size:12px;color:#0f172a;">
              <strong>VIIRS Fire Detection</strong><br/>
              FRP: <b>${fire.frp_mw} MW</b><br/>
              Dist: ${fire.distance_to_target_km} km | ETA: ${fire.estimated_transport_hours}h<br/>
              Status: ${fire.is_upwind ? "Upwind Corridor" : "Off-axis"}
            </div>`
          )
          .addTo(group);
      }
    }

    initAndDraw();

    return () => {
      cancelled = true;
    };
  }, [geojson, trajectories, fireHotspots, centerLat, centerLon]);

  useEffect(() => {
    return () => {
      if (mapRef.current) {
        mapRef.current.remove();
        mapRef.current = null;
      }
    };
  }, []);

  return (
    <div
      ref={mapElRef}
      className="w-full rounded-xl overflow-hidden border border-cyan-500/20"
      style={{ height: `${height}px`, background: "#070b14" }}
    />
  );
}
