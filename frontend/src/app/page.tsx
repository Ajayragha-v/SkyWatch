"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Brain,
  CheckCircle2,
  CloudSun,
  Compass,
  Database,
  Flame,
  Layers,
  Play,
  RefreshCw,
  Sliders,
  Thermometer,
  Wind,
} from "lucide-react";

import { DispersionMap } from "@/components/DispersionMap";
import { PlotlyChart } from "@/components/PlotlyChart";
import { bigchunkApi } from "@/lib/api";
import type {
  DataStatusResponse,
  ForecastPayload,
  ModelStatusResponse,
  SimulationResponse,
  StationOption,
} from "@/types/bigchunk";

type SectionId = "overview" | "forecast" | "diagnostics" | "dispersion" | "emissions" | "model";
type PollutantTab = "pm25" | "pm10" | "no2" | "o3" | "aqi";

const POLLUTANT_META: Record<
  Exclude<PollutantTab, "aqi">,
  { label: string; unit: string; color: string; bandColor: string }
> = {
  pm25: {
    label: "PM2.5",
    unit: "µg/m³",
    color: "#22d3ee",
    bandColor: "rgba(34, 211, 238, 0.16)",
  },
  pm10: {
    label: "PM10",
    unit: "µg/m³",
    color: "#2dd4bf",
    bandColor: "rgba(45, 212, 191, 0.16)",
  },
  no2: {
    label: "NO2",
    unit: "µg/m³",
    color: "#fbbf24",
    bandColor: "rgba(251, 191, 36, 0.16)",
  },
  o3: {
    label: "O3",
    unit: "µg/m³",
    color: "#a78bfa",
    bandColor: "rgba(167, 139, 250, 0.16)",
  },
};

function shortIstLabel(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("en-IN", {
    timeZone: "Asia/Kolkata",
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}

function statusBadgeClass(status?: string): string {
  if (!status) return "badge badge-warn";
  if (status === "ok" || status === "trained") return "badge badge-ok";
  if (status.includes("unavailable") || status.includes("error")) return "badge badge-err";
  return "badge badge-warn";
}

export default function BigchunkDashboardPage() {
  const [section, setSection] = useState<SectionId>("overview");
  const [pollutantTab, setPollutantTab] = useState<PollutantTab>("pm25");
  const [dispersionHour, setDispersionHour] = useState<string>("0");

  const [stations, setStations] = useState<StationOption[]>([
    { id: "delhi-cen", name: "Delhi Central (Connaught Place)", latitude: 28.6315, longitude: 77.2167 },
  ]);
  const [selectedStationId, setSelectedStationId] = useState<string>("delhi-cen");

  const [dataStatus, setDataStatus] = useState<DataStatusResponse | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelStatusResponse | null>(null);
  const [forecast, setForecast] = useState<ForecastPayload | null>(null);
  const [simulation, setSimulation] = useState<SimulationResponse | null>(null);

  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Simulator controls
  const [simStubble, setSimStubble] = useState<number>(-50);
  const [simWind, setSimWind] = useState<number>(0);
  const [simTraffic, setSimTraffic] = useState<number>(-30);
  const [simRain, setSimRain] = useState<boolean>(false);

  const activeStation = useMemo(
    () => stations.find((s) => s.id === selectedStationId) || stations[0],
    [stations, selectedStationId]
  );

  const loadLocalState = useCallback(async () => {
    try {
      setErrorMsg(null);
      const [stRes, dsRes, msRes, latestRes] = await Promise.all([
        bigchunkApi.getStations(),
        bigchunkApi.getDataStatus(),
        bigchunkApi.getModelStatus(),
        bigchunkApi.getLatestForecast(),
      ]);
      if (Array.isArray(stRes) && stRes.length > 0) setStations(stRes);
      setDataStatus(dsRes);
      setModelStatus(msRes);
      if ("hourly_forecast" in latestRes && Array.isArray(latestRes.hourly_forecast)) {
        setForecast(latestRes);
        const keys = Object.keys(latestRes.dispersion_diagnostics?.geojson_snapshots || {});
        if (keys.length > 0) setDispersionHour(keys[0]);
      } else {
        setForecast(null);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to reach BIGCHUNK backend API.");
    }
  }, []);

  useEffect(() => {
    loadLocalState();
  }, [loadLocalState]);

  async function handleRefreshData() {
    setBusyAction("refresh");
    setErrorMsg(null);
    try {
      await bigchunkApi.refreshData(activeStation.latitude, activeStation.longitude);
      await loadLocalState();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Data refresh failed.");
    } finally {
      setBusyAction(null);
    }
  }

  async function handleGenerateForecast(forceRefresh = false) {
    setBusyAction("forecast");
    setErrorMsg(null);
    try {
      const payload = await bigchunkApi.generateForecast(
        activeStation.latitude,
        activeStation.longitude,
        activeStation.name,
        forceRefresh
      );
      setForecast(payload);
      const keys = Object.keys(payload.dispersion_diagnostics?.geojson_snapshots || {});
      if (keys.length > 0) setDispersionHour(keys[0]);
      await loadLocalState();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Forecast generation failed.");
    } finally {
      setBusyAction(null);
    }
  }

  async function handleTrainModel() {
    setBusyAction("train");
    setErrorMsg(null);
    try {
      const res = await bigchunkApi.trainModel();
      setModelStatus(res);
      await loadLocalState();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Offline PINN training failed.");
    } finally {
      setBusyAction(null);
    }
  }

  async function handleSimulate() {
    setBusyAction("simulate");
    setErrorMsg(null);
    try {
      const res = await bigchunkApi.simulateScenario({
        delta_stubble_pct: simStubble,
        delta_wind_pct: simWind,
        delta_traffic_pct: simTraffic,
        artificial_rain: simRain,
        latitude: activeStation.latitude,
        longitude: activeStation.longitude,
      });
      setSimulation(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Scenario simulation failed.");
    } finally {
      setBusyAction(null);
    }
  }

  const hourly = forecast?.hourly_forecast || [];
  const firstHour = hourly[0];
  const xLabels = hourly.map((h) => shortIstLabel(h.timestamp_ist));

  // Build Forecast Plotly Traces
  const forecastChartData = useMemo(() => {
    if (hourly.length === 0) return [];
    if (pollutantTab === "aqi") {
      return [
        {
          x: xLabels,
          y: hourly.map((h) => h.aqi.aqi),
          type: "scatter",
          mode: "lines+markers",
          name: "CPCB AQI (Hybrid)",
          line: { color: "#22d3ee", width: 2.5 },
          marker: { size: 4, color: hourly.map((h) => h.aqi.color || "#22d3ee") },
        },
      ];
    }
    const meta = POLLUTANT_META[pollutantTab];
    const upper = hourly.map((h) => h.uncertainty[pollutantTab].p90);
    const lower = hourly.map((h) => h.uncertainty[pollutantTab].p10);
    return [
      {
        x: [...xLabels, ...[...xLabels].reverse()],
        y: [...upper, ...[...lower].reverse()],
        fill: "toself",
        fillcolor: meta.bandColor,
        line: { color: "transparent" },
        name: "80% Ensemble Uncertainty (P10-P90)",
        type: "scatter",
        hoverinfo: "skip",
      },
      {
        x: xLabels,
        y: hourly.map((h) => h.pollutants_physics_only[pollutantTab]),
        type: "scatter",
        mode: "lines",
        name: `${meta.label} Physics-Only`,
        line: { color: "#94a3b8", width: 1.8, dash: "dash" },
      },
      {
        x: xLabels,
        y: hourly.map((h) => h.pollutants_hybrid[pollutantTab]),
        type: "scatter",
        mode: "lines",
        name: `${meta.label} Hybrid (Physics + PINN)`,
        line: { color: meta.color, width: 2.6 },
      },
    ];
  }, [hourly, pollutantTab, xLabels]);

  const navItems: Array<{ id: SectionId; label: string; icon: React.ReactNode }> = [
    { id: "overview", label: "Overview", icon: <Activity size={16} /> },
    { id: "forecast", label: "72-Hour Forecast", icon: <CloudSun size={16} /> },
    { id: "diagnostics", label: "Atmospheric Diagnostics", icon: <Thermometer size={16} /> },
    { id: "dispersion", label: "Pollution Dispersion", icon: <Compass size={16} /> },
    { id: "emissions", label: "Emissions & Fires", icon: <Flame size={16} /> },
    { id: "model", label: "Model Info & Simulator", icon: <Brain size={16} /> },
  ];

  const snapshotKeys = Object.keys(forecast?.dispersion_diagnostics?.geojson_snapshots || {});
  const activeGeojson =
    forecast?.dispersion_diagnostics?.geojson_snapshots?.[dispersionHour] ||
    forecast?.dispersion_diagnostics?.latest_geojson ||
    null;

  return (
    <div className="app-shell">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="brand-box">
          <div className="brand-mark">
            <Layers size={20} />
          </div>
          <div>
            <div style={{ fontWeight: 800, fontSize: "1.05rem", letterSpacing: "0.02em" }}>
              BIGCHUNK <span style={{ color: "#22d3ee" }}>2.0</span>
            </div>
            <div style={{ fontSize: "0.74rem", color: "#94a3b8" }}>SIH26082 • Delhi-NCR</div>
          </div>
        </div>

        <div>
          <label style={{ display: "block", fontSize: "0.75rem", color: "#94a3b8", marginBottom: "0.4rem" }}>
            TARGET STATION / CELL
          </label>
          <select
            className="select-dark"
            value={selectedStationId}
            onChange={(e) => setSelectedStationId(e.target.value)}
          >
            {stations.map((st) => (
              <option key={st.id} value={st.id}>
                {st.name}
              </option>
            ))}
          </select>
        </div>

        <nav style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
          {navItems.map((item) => (
            <button
              key={item.id}
              onClick={() => setSection(item.id)}
              className={`nav-btn ${section === item.id ? "active" : ""}`}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <div style={{ marginTop: "auto", display: "flex", flexDirection: "column", gap: "0.6rem" }}>
          <button
            className="btn-primary"
            disabled={busyAction !== null}
            onClick={() => handleGenerateForecast(false)}
          >
            <Play size={15} />
            {busyAction === "forecast" ? "Running 72h Rollout..." : "Generate 72h Forecast"}
          </button>
          <button
            className="btn-secondary"
            disabled={busyAction !== null}
            onClick={handleRefreshData}
          >
            <RefreshCw size={14} />
            {busyAction === "refresh" ? "Refreshing Feeds..." : "Refresh External APIs"}
          </button>
          <div style={{ fontSize: "0.72rem", color: "#64748b", paddingTop: "0.25rem" }}>
            API-light mode: Forecast reads cached SQLite/Parquet data unless refreshed.
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-area">
        {/* Top Context Banner */}
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            justifyContent: "space-between",
            alignItems: "center",
            gap: "1rem",
            marginBottom: "1.25rem",
          }}
        >
          <div>
            <div className="mono" style={{ fontSize: "0.75rem", color: "#22d3ee" }}>
              HYBRID COUPLED PHYSICS + PINN ATMOSPHERIC INTELLIGENCE
            </div>
            <h1 style={{ margin: "0.2rem 0 0", fontSize: "1.45rem", fontWeight: 700 }}>
              {activeStation.name}
            </h1>
            <div style={{ fontSize: "0.82rem", color: "#94a3b8", marginTop: "0.2rem" }}>
              {forecast
                ? `Forecast Run ${forecast.run_id} • Generated ${shortIstLabel(forecast.generated_at_ist)} IST`
                : "No forecast persisted yet — ready to generate from cached/live data"}
            </div>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem" }}>
            <span className={statusBadgeClass(modelStatus?.trained ? "trained" : "pending")}>
              <Brain size={12} />
              {modelStatus?.trained ? "PINN Checkpoint Active" : "PINN Training Pending"}
            </span>
            <span className={statusBadgeClass(dataStatus?.credentials.open_meteo.configured ? "ok" : "warn")}>
              Open-Meteo: Ready
            </span>
            <span className={statusBadgeClass(dataStatus?.credentials.openaq.configured ? "ok" : "warn")}>
              OpenAQ: {dataStatus?.credentials.openaq.configured ? "Key Set" : "Key Blank (.env)"}
            </span>
            <span className={statusBadgeClass(dataStatus?.credentials.nasa_firms.configured ? "ok" : "warn")}>
              FIRMS: {dataStatus?.credentials.nasa_firms.configured ? "Key Set" : "Key Blank (.env)"}
            </span>
          </div>
        </div>

        {errorMsg && (
          <div
            className="panel-card"
            style={{
              borderColor: "rgba(244, 63, 94, 0.45)",
              background: "rgba(127, 29, 29, 0.22)",
              marginBottom: "1rem",
              display: "flex",
              alignItems: "center",
              gap: "0.6rem",
              color: "#fda4af",
            }}
          >
            <AlertTriangle size={18} />
            <span>{errorMsg}</span>
          </div>
        )}

        {/* Honest Empty State when no forecast exists */}
        {!forecast && section !== "model" && (
          <div className="panel-card" style={{ padding: "2rem", textAlign: "center" }}>
            <Database size={34} color="#22d3ee" style={{ marginBottom: "0.75rem" }} />
            <h2 style={{ margin: "0 0 0.5rem", fontSize: "1.2rem" }}>No 72-Hour Forecast Generated Yet</h2>
            <p style={{ color: "#94a3b8", maxWidth: "600px", margin: "0 auto 1.25rem", fontSize: "0.9rem" }}>
              BIGCHUNK 2.0 never populates dashboards with mock numbers. Click{" "}
              <strong style={{ color: "#e2e8f0" }}>Generate 72h Forecast</strong> to run the coupled physics +
              PINN engine, or inspect data & model status first.
            </p>
            <div style={{ display: "flex", justifyContent: "center", gap: "0.75rem", flexWrap: "wrap" }}>
              <button className="btn-primary" disabled={busyAction !== null} onClick={() => handleGenerateForecast(false)}>
                <Play size={15} /> Generate 72h Forecast
              </button>
              {!modelStatus?.trained && (
                <button className="btn-secondary" disabled={busyAction !== null} onClick={handleTrainModel}>
                  <Brain size={15} /> Train Offline PINN First
                </button>
              )}
            </div>
          </div>
        )}

        {/* SECTION 1: OVERVIEW */}
        {section === "overview" && forecast && firstHour && (
          <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
            <div
              className="panel-card"
              style={{
                display: "flex",
                flexWrap: "wrap",
                justifyContent: "space-between",
                alignItems: "center",
                gap: "0.75rem",
                padding: "0.85rem 1.15rem",
                background: "rgba(16, 25, 43, 0.88)",
              }}
            >
              <div style={{ fontSize: "0.82rem", color: "#cbd5e1" }}>
                <strong style={{ color: "#22d3ee" }}>Seed Source:</strong>{" "}
                <span className="mono">{forecast.summary.initial_state_source}</span>
                {forecast.data_status.quality?.latest_observation_ist && (
                  <span style={{ color: "#94a3b8" }}>
                    {" "}
                    • Latest Ground Reading:{" "}
                    <span className="mono">{shortIstLabel(forecast.data_status.quality.latest_observation_ist)} IST</span>
                  </span>
                )}
              </div>
              {forecast.data_status.quality?.pollutant_availability && (
                <div className="mono" style={{ fontSize: "0.76rem", color: "#2dd4bf" }}>
                  Elapsed Obs Coverage ({forecast.data_status.quality.elapsed_hours ?? 72}h):{" "}
                  {["pm25", "pm10", "no2", "o3"]
                    .map((sp) => {
                      const info = forecast.data_status.quality?.pollutant_availability?.[sp];
                      return info ? `${sp.toUpperCase()} ${info.availability_pct}%` : null;
                    })
                    .filter(Boolean)
                    .join(" • ")}
                </div>
              )}
            </div>

            {forecast.data_status.missing_data_warnings.length > 0 && (
              <div
                className="panel-card"
                style={{
                  borderColor: "rgba(251, 191, 36, 0.35)",
                  background: "rgba(120, 53, 15, 0.16)",
                }}
              >
                <div style={{ fontWeight: 700, color: "#fbbf24", marginBottom: "0.35rem", display: "flex", gap: "0.45rem", alignItems: "center" }}>
                  <AlertTriangle size={15} /> Data Provenance & Missing-Data Warnings
                </div>
                <ul style={{ margin: 0, paddingLeft: "1.2rem", color: "#fde68a", fontSize: "0.84rem" }}>
                  {forecast.data_status.missing_data_warnings.map((w, idx) => (
                    <li key={idx}>{w}</li>
                  ))}
                </ul>
              </div>
            )}

            <div className="kpi-grid">
              <div className="panel-card">
                <div style={{ fontSize: "0.75rem", color: "#94a3b8" }}>INITIAL CPCB AQI</div>
                <div className="mono" style={{ fontSize: "2rem", fontWeight: 800, color: firstHour.aqi.color }}>
                  {forecast.summary.current_aqi ?? "—"}
                </div>
                <div style={{ fontSize: "0.82rem", color: "#cbd5e1" }}>
                  {forecast.summary.current_category} ({firstHour.aqi.prominent_pollutant || "—"})
                </div>
              </div>

              <div className="panel-card">
                <div style={{ fontSize: "0.75rem", color: "#94a3b8" }}>PM2.5 / PM10 (t=0h)</div>
                <div className="mono" style={{ fontSize: "1.55rem", fontWeight: 700, color: "#22d3ee" }}>
                  {firstHour.pollutants_hybrid.pm25} / {firstHour.pollutants_hybrid.pm10}
                </div>
                <div style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
                  µg/m³ • 72h Mean PM2.5: {forecast.summary.mean_pm25_72h}
                </div>
              </div>

              <div className="panel-card">
                <div style={{ fontSize: "0.75rem", color: "#94a3b8" }}>VERTICAL INVERSION STRENGTH</div>
                <div className="mono" style={{ fontSize: "1.65rem", fontWeight: 700, color: "#fbbf24" }}>
                  {firstHour.inversion.available && firstHour.inversion.inversion_strength_c !== null
                    ? `${firstHour.inversion.inversion_strength_c > 0 ? "+" : ""}${firstHour.inversion.inversion_strength_c} °C`
                    : "Unavailable"}
                </div>
                <div style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
                  {firstHour.inversion.trapping_indicator.replace(/_/g, " ")}
                </div>
              </div>

              <div className="panel-card">
                <div style={{ fontSize: "0.75rem", color: "#94a3b8" }}>EFFECTIVE PBL HEIGHT</div>
                <div className="mono" style={{ fontSize: "1.65rem", fontWeight: 700, color: "#2dd4bf" }}>
                  {firstHour.weather.pbl_height_effective_m} m
                </div>
                <div style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
                  Raw Met PBL: {firstHour.weather.pbl_height_raw_m} m (Aerosol feedback)
                </div>
              </div>

              <div className="panel-card">
                <div style={{ fontSize: "0.75rem", color: "#94a3b8" }}>72H PEAK AQI</div>
                <div className="mono" style={{ fontSize: "1.65rem", fontWeight: 700, color: "#fb7185" }}>
                  {forecast.summary.peak_aqi_72h ?? "—"}
                </div>
                <div style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
                  Severe Hours (&gt;400): {forecast.summary.severe_hours_count}
                </div>
              </div>
            </div>

            <div className="panel-card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.5rem" }}>
                <div>
                  <h3 style={{ margin: 0, fontSize: "1.02rem" }}>72-Hour PM2.5 Hybrid Forecast Preview</h3>
                  <div style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
                    Physics baseline vs. PINN-corrected forecast with 80% ensemble uncertainty band
                  </div>
                </div>
                <button className="btn-secondary" onClick={() => setSection("forecast")}>
                  Explore All Pollutants
                </button>
              </div>
              <PlotlyChart
                height={310}
                data={[
                  {
                    x: [...xLabels, ...[...xLabels].reverse()],
                    y: [
                      ...hourly.map((h) => h.uncertainty.pm25.p90),
                      ...hourly.map((h) => h.uncertainty.pm25.p10).reverse(),
                    ],
                    fill: "toself",
                    fillcolor: "rgba(34, 211, 238, 0.14)",
                    line: { color: "transparent" },
                    name: "P10–P90 Uncertainty",
                    type: "scatter",
                  },
                  {
                    x: xLabels,
                    y: hourly.map((h) => h.pollutants_physics_only.pm25),
                    type: "scatter",
                    mode: "lines",
                    name: "Physics-Only",
                    line: { color: "#94a3b8", dash: "dash", width: 1.8 },
                  },
                  {
                    x: xLabels,
                    y: hourly.map((h) => h.pollutants_hybrid.pm25),
                    type: "scatter",
                    mode: "lines",
                    name: "Hybrid Physics + PINN",
                    line: { color: "#22d3ee", width: 2.6 },
                  },
                ]}
                layout={{ yaxis: { title: "PM2.5 (µg/m³)" } }}
              />
            </div>
          </div>
        )}

        {/* SECTION 2: 72-HOUR FORECAST */}
        {section === "forecast" && forecast && (
          <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
            <div className="panel-card">
              <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "0.75rem", marginBottom: "0.85rem" }}>
                <div>
                  <h2 style={{ margin: 0, fontSize: "1.1rem" }}>72-Hour Multi-Pollutant Trajectory</h2>
                  <div style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
                    Hourly integration over IST horizon with {forecast.model_info.ensemble_members}-member perturbation ensemble
                  </div>
                </div>
                <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
                  {(["pm25", "pm10", "no2", "o3", "aqi"] as PollutantTab[]).map((tab) => (
                    <button
                      key={tab}
                      onClick={() => setPollutantTab(tab)}
                      className={`tab-pill ${pollutantTab === tab ? "active" : ""}`}
                    >
                      {tab.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>
              <PlotlyChart
                height={380}
                data={forecastChartData}
                layout={{
                  yaxis: {
                    title:
                      pollutantTab === "aqi"
                        ? "CPCB AQI"
                        : `${POLLUTANT_META[pollutantTab].label} (${POLLUTANT_META[pollutantTab].unit})`,
                  },
                }}
              />
            </div>

            <div className="panel-card" style={{ overflowX: "auto" }}>
              <h3 style={{ margin: "0 0 0.75rem", fontSize: "1rem" }}>Hourly Forecast Ledger (IST)</h3>
              <table className="data-table mono">
                <thead>
                  <tr>
                    <th>Hr</th>
                    <th>Time (IST)</th>
                    <th>AQI</th>
                    <th>PM2.5 (P10–P90)</th>
                    <th>PM10</th>
                    <th>NO2</th>
                    <th>O3</th>
                    <th>PBL Eff</th>
                    <th>Wind</th>
                  </tr>
                </thead>
                <tbody>
                  {hourly.slice(0, 72).map((pt) => (
                    <tr key={pt.hour_index}>
                      <td>{pt.hour_index}</td>
                      <td>{shortIstLabel(pt.timestamp_ist)}</td>
                      <td style={{ color: pt.aqi.color, fontWeight: 700 }}>
                        {pt.aqi.aqi} ({pt.aqi.category})
                      </td>
                      <td>
                        {pt.pollutants_hybrid.pm25}{" "}
                        <span style={{ color: "#64748b" }}>
                          ({pt.uncertainty.pm25.p10}–{pt.uncertainty.pm25.p90})
                        </span>
                      </td>
                      <td>{pt.pollutants_hybrid.pm10}</td>
                      <td>{pt.pollutants_hybrid.no2}</td>
                      <td>{pt.pollutants_hybrid.o3}</td>
                      <td>{pt.weather.pbl_height_effective_m} m</td>
                      <td>
                        {pt.weather.wind_speed_10m_ms} m/s @ {pt.weather.wind_direction_10m_deg}°
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* SECTION 3: ATMOSPHERIC DIAGNOSTICS */}
        {section === "diagnostics" && forecast && (
          <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
            <div className="panel-card">
              <h2 style={{ margin: "0 0 0.35rem", fontSize: "1.1rem" }}>
                Temperature Inversion Diagnostics (S_inv = T(z2) − T(z1))
              </h2>
              <p style={{ margin: "0 0 0.9rem", fontSize: "0.82rem", color: "#94a3b8" }}>
                Derived strictly from vertical atmospheric pressure-level profiles (e.g. 975–850 hPa), never from surface-soil proxy temperatures.
              </p>
              {forecast.summary.inversion_profile_available_hours === 0 ? (
                <div className="badge badge-warn">
                  Vertical temperature levels unavailable in current weather dataset; inversion diagnostics marked unavailable.
                </div>
              ) : (
                <PlotlyChart
                  height={330}
                  data={[
                    {
                      x: xLabels,
                      y: hourly.map((h) => h.inversion.inversion_strength_c),
                      type: "scatter",
                      mode: "lines+markers",
                      name: "Inversion Strength S_inv (°C)",
                      line: { color: "#fbbf24", width: 2.3 },
                      marker: { size: 4 },
                    },
                    {
                      x: xLabels,
                      y: hourly.map((h) => h.inversion.inversion_layer_depth_m),
                      type: "bar",
                      name: "Inversion Depth (m)",
                      yaxis: "y2",
                      marker: { color: "rgba(34, 211, 238, 0.28)" },
                    },
                  ]}
                  layout={{
                    yaxis: { title: "S_inv (°C)" },
                    yaxis2: {
                      title: "Depth (m)",
                      overlaying: "y",
                      side: "right",
                      gridcolor: "transparent",
                    },
                  }}
                />
              )}
            </div>

            <div className="panel-card">
              <h2 style={{ margin: "0 0 0.35rem", fontSize: "1.1rem" }}>
                Two-Way Aerosol–Weather Feedback Loop
              </h2>
              <p style={{ margin: "0 0 0.9rem", fontSize: "0.82rem", color: "#94a3b8" }}>
                Pollutant loading attenuates shortwave heating (Q_rad), cools daytime surface air, and compresses effective PBL mixing depth.
              </p>
              <PlotlyChart
                height={340}
                data={[
                  {
                    x: xLabels,
                    y: hourly.map((h) => h.weather.pbl_height_raw_m),
                    type: "scatter",
                    mode: "lines",
                    name: "Raw Met PBL Height (m)",
                    line: { color: "#94a3b8", dash: "dash", width: 1.8 },
                  },
                  {
                    x: xLabels,
                    y: hourly.map((h) => h.weather.pbl_height_effective_m),
                    type: "scatter",
                    mode: "lines",
                    name: "Aerosol-Suppressed Effective PBL (m)",
                    line: { color: "#2dd4bf", width: 2.5 },
                  },
                  {
                    x: xLabels,
                    y: hourly.map((h) => h.aerosol_feedback.q_rad_surface_wm2),
                    type: "scatter",
                    mode: "lines",
                    name: "Surface Radiative Cooling Q_rad (W/m²)",
                    yaxis: "y2",
                    line: { color: "#fb7185", width: 1.8 },
                  },
                ]}
                layout={{
                  yaxis: { title: "PBL Height (m)" },
                  yaxis2: {
                    title: "Q_rad Surface (W/m²)",
                    overlaying: "y",
                    side: "right",
                    gridcolor: "transparent",
                  },
                }}
              />
            </div>
          </div>
        )}

        {/* SECTION 4: POLLUTION DISPERSION */}
        {section === "dispersion" && forecast && (
          <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
            <div className="panel-card">
              <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "1rem", marginBottom: "0.9rem" }}>
                <div>
                  <h2 style={{ margin: 0, fontSize: "1.1rem" }}>
                    Delhi-NCR Regional 2D Advection-Diffusion Grid ({forecast.dispersion_diagnostics.rows}×
                    {forecast.dispersion_diagnostics.cols})
                  </h2>
                  <div style={{ fontSize: "0.8rem", color: "#94a3b8", marginTop: "0.2rem" }}>
                    Cell Spacing: {forecast.dispersion_diagnostics.dx_km} km × {forecast.dispersion_diagnostics.dy_km} km •
                    Init: {forecast.dispersion_diagnostics.grid_init_mode} • Max Substep CFL:{" "}
                    {forecast.dispersion_diagnostics.stability_summary.max_cfl}
                  </div>
                </div>
                <div style={{ display: "flex", gap: "0.45rem", alignItems: "center" }}>
                  <span style={{ fontSize: "0.8rem", color: "#94a3b8" }}>Forecast Snapshot:</span>
                  {snapshotKeys.map((hrKey) => (
                    <button
                      key={hrKey}
                      onClick={() => setDispersionHour(hrKey)}
                      className={`tab-pill ${dispersionHour === hrKey ? "active" : ""}`}
                    >
                      t+{hrKey}h
                    </button>
                  ))}
                </div>
              </div>

              <DispersionMap
                geojson={activeGeojson}
                trajectories={forecast.dispersion_diagnostics.plume_trajectories}
                fireHotspots={forecast.emissions_diagnostics.fire_summary.annotated_hotspots}
                centerLat={activeStation.latitude}
                centerLon={activeStation.longitude}
              />

              <div style={{ marginTop: "0.85rem", fontSize: "0.78rem", color: "#94a3b8" }}>
                <strong>Model Scope & Limitations:</strong> {forecast.model_info.grid_limitations}
              </div>
            </div>
          </div>
        )}

        {/* SECTION 5: EMISSIONS */}
        {section === "emissions" && forecast && (
          <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
            <div className="kpi-grid">
              <div className="panel-card">
                <div style={{ fontSize: "0.75rem", color: "#94a3b8" }}>MEAN URBAN BASELINE SHARE</div>
                <div className="mono" style={{ fontSize: "1.75rem", fontWeight: 700, color: "#22d3ee" }}>
                  {forecast.emissions_diagnostics.mean_urban_pm25_share_pct}%
                </div>
                <div style={{ fontSize: "0.78rem", color: "#94a3b8" }}>
                  Traffic + Industrial + Urban (±{forecast.emissions_diagnostics.urban_uncertainty_pct}% prior)
                </div>
              </div>
              <div className="panel-card">
                <div style={{ fontSize: "0.75rem", color: "#94a3b8" }}>MEAN EXTERNAL FIRE SHARE</div>
                <div className="mono" style={{ fontSize: "1.75rem", fontWeight: 700, color: "#fb7185" }}>
                  {forecast.emissions_diagnostics.mean_external_pm25_share_pct}%
                </div>
                <div style={{ fontSize: "0.78rem", color: "#94a3b8" }}>
                  Upwind Aligned Fires: {forecast.emissions_diagnostics.fire_summary.upwind_aligned_count} /{" "}
                  {forecast.emissions_diagnostics.fire_summary.total_detections}
                </div>
              </div>
              <div className="panel-card">
                <div style={{ fontSize: "0.75rem", color: "#94a3b8" }}>TOTAL DETECTED FRP</div>
                <div className="mono" style={{ fontSize: "1.75rem", fontWeight: 700, color: "#fbbf24" }}>
                  {forecast.emissions_diagnostics.fire_summary.total_frp_mw} MW
                </div>
                <div style={{ fontSize: "0.78rem", color: "#94a3b8" }}>
                  Mean Transport Lag:{" "}
                  {forecast.emissions_diagnostics.fire_summary.mean_transport_hours !== null
                    ? `${forecast.emissions_diagnostics.fire_summary.mean_transport_hours} hrs`
                    : "None / Key Blank"}
                </div>
              </div>
            </div>

            <div className="panel-card">
              <h2 style={{ margin: "0 0 0.35rem", fontSize: "1.08rem" }}>
                Hourly Emissions Forcing: {forecast.emissions_diagnostics.equation}
              </h2>
              <p style={{ margin: "0 0 0.85rem", fontSize: "0.8rem", color: "#94a3b8" }}>
                {forecast.emissions_diagnostics.urban_provenance}
              </p>
              <PlotlyChart
                height={330}
                data={[
                  {
                    x: xLabels,
                    y: hourly.map((h) => h.emissions.urban_pm25_flux),
                    type: "bar",
                    name: "Urban Baseline E_urban (µg/m²/hr)",
                    marker: { color: "rgba(34, 211, 238, 0.75)" },
                  },
                  {
                    x: xLabels,
                    y: hourly.map((h) => h.emissions.external_pm25_flux),
                    type: "bar",
                    name: "External Upwind Fires E_external (µg/m²/hr)",
                    marker: { color: "rgba(251, 113, 133, 0.85)" },
                  },
                ]}
                layout={{ barmode: "stack", yaxis: { title: "Surface Flux (µg / m² / hr)" } }}
              />
            </div>

            <div className="panel-card">
              <h3 style={{ margin: "0 0 0.6rem", fontSize: "1rem" }}>NASA FIRMS Upwind Fire Detections</h3>
              {forecast.emissions_diagnostics.fire_summary.annotated_hotspots.length === 0 ? (
                <div style={{ color: "#94a3b8", fontSize: "0.85rem" }}>
                  {dataStatus?.credentials.nasa_firms.configured
                    ? "No high/nominal-confidence active fires detected in upwind corridor for current cache."
                    : "NASA_FIRMS_MAP_KEY is blank in .env. Add your key and refresh feeds to populate live VIIRS hotspots."}
                </div>
              ) : (
                <div style={{ overflowX: "auto" }}>
                  <table className="data-table mono">
                    <thead>
                      <tr>
                        <th>Lat</th>
                        <th>Lon</th>
                        <th>FRP (MW)</th>
                        <th>Distance</th>
                        <th>Bearing</th>
                        <th>Transport ETA</th>
                        <th>Corridor</th>
                      </tr>
                    </thead>
                    <tbody>
                      {forecast.emissions_diagnostics.fire_summary.annotated_hotspots.slice(0, 20).map((f, i) => (
                        <tr key={i}>
                          <td>{f.latitude.toFixed(3)}</td>
                          <td>{f.longitude.toFixed(3)}</td>
                          <td>{f.frp_mw}</td>
                          <td>{f.distance_to_target_km} km</td>
                          <td>{f.plume_bearing_deg}°</td>
                          <td>{f.estimated_transport_hours} h</td>
                          <td style={{ color: f.is_upwind ? "#fb7185" : "#94a3b8" }}>
                            {f.is_upwind ? "UPWIND" : "Crosswind"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        )}

        {/* SECTION 6: MODEL INFORMATION & WHAT-IF SIMULATOR */}
        {section === "model" && (
          <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
            <div className="panel-card">
              <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "1rem", marginBottom: "0.9rem" }}>
                <div>
                  <h2 style={{ margin: 0, fontSize: "1.1rem" }}>Offline PINN Training & Validation Benchmark</h2>
                  <div style={{ fontSize: "0.82rem", color: "#94a3b8", marginTop: "0.2rem" }}>
                    Status: <strong style={{ color: "#22d3ee" }}>{modelStatus?.status || "unknown"}</strong> •{" "}
                    {modelStatus?.trained_at_utc ? `Last Trained: ${shortIstLabel(modelStatus.trained_at_utc)} IST` : "Not trained yet"}
                    {modelStatus?.train_rows ? ` • Split: ${modelStatus.train_rows}h train / ${modelStatus.val_rows}h held-out val` : ""}
                  </div>
                </div>
                <button className="btn-primary" disabled={busyAction !== null} onClick={handleTrainModel}>
                  <Brain size={15} />
                  {busyAction === "train" ? "Training Offline PINN..." : "Train / Validate Offline PINN"}
                </button>
              </div>

              {modelStatus?.metrics ? (
                <table className="data-table mono">
                  <thead>
                    <tr>
                      <th>Species</th>
                      <th>Valid Obs</th>
                      <th>Physics-Only MAE</th>
                      <th>Hybrid PINN MAE</th>
                      <th>Physics-Only RMSE</th>
                      <th>Hybrid PINN RMSE</th>
                    </tr>
                  </thead>
                  <tbody>
                    {["pm25", "pm10", "no2", "o3"].map((sp) => {
                      const phys = modelStatus.metrics?.physics_only?.[sp];
                      const hyb = modelStatus.metrics?.hybrid_pinn?.[sp];
                      const improved =
                        phys?.mae !== null &&
                        phys?.mae !== undefined &&
                        hyb?.mae !== null &&
                        hyb?.mae !== undefined &&
                        hyb.mae < phys.mae;
                      return (
                        <tr key={sp}>
                          <td style={{ fontWeight: 700 }}>{sp.toUpperCase()}</td>
                          <td>{hyb?.n_valid ?? 0}</td>
                          <td>{phys?.mae ?? "—"}</td>
                          <td style={{ color: improved ? "#2dd4bf" : "#e2e8f0", fontWeight: 700 }}>
                            {hyb?.mae ?? "—"} {improved ? "↓" : ""}
                          </td>
                          <td>{phys?.rmse ?? "—"}</td>
                          <td>{hyb?.rmse ?? "—"}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              ) : (
                <div style={{ color: "#94a3b8", fontSize: "0.86rem" }}>
                  No validation metrics stored yet. Click <strong>Train / Validate Offline PINN</strong> to evaluate Physics-Only vs. Hybrid MAE/RMSE on the held-out historical Greater Noida split.
                </div>
              )}
            </div>

            {/* Policy What-If Simulator */}
            <div className="panel-card">
              <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "1rem", marginBottom: "1rem" }}>
                <div>
                  <h2 style={{ margin: 0, fontSize: "1.1rem", display: "flex", alignItems: "center", gap: "0.45rem" }}>
                    <Sliders size={18} color="#22d3ee" /> Counterfactual Policy & Meteorology Simulator
                  </h2>
                  <div style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
                    Runs counterfactual emission & wind sensitivity on cached data without external API calls.
                  </div>
                </div>
                <button className="btn-primary" disabled={busyAction !== null} onClick={handleSimulate}>
                  <Play size={15} />
                  {busyAction === "simulate" ? "Simulating..." : "Run Counterfactual"}
                </button>
              </div>

              <div className="grid-2" style={{ marginBottom: "1rem" }}>
                <div style={{ display: "flex", flexDirection: "column", gap: "0.8rem" }}>
                  <label style={{ fontSize: "0.84rem" }}>
                    Stubble Fire Delta: <strong className="mono">{simStubble}%</strong>
                    <input
                      type="range"
                      min={-100}
                      max={200}
                      step={10}
                      value={simStubble}
                      onChange={(e) => setSimStubble(Number(e.target.value))}
                      style={{ width: "100%" }}
                    />
                  </label>
                  <label style={{ fontSize: "0.84rem" }}>
                    Urban Traffic Emissions Delta (GRAP): <strong className="mono">{simTraffic}%</strong>
                    <input
                      type="range"
                      min={-80}
                      max={100}
                      step={5}
                      value={simTraffic}
                      onChange={(e) => setSimTraffic(Number(e.target.value))}
                      style={{ width: "100%" }}
                    />
                  </label>
                  <label style={{ fontSize: "0.84rem" }}>
                    Wind Speed Perturbation: <strong className="mono">{simWind}%</strong>
                    <input
                      type="range"
                      min={-60}
                      max={150}
                      step={10}
                      value={simWind}
                      onChange={(e) => setSimWind(Number(e.target.value))}
                      style={{ width: "100%" }}
                    />
                  </label>
                  <label style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontSize: "0.85rem" }}>
                    <input type="checkbox" checked={simRain} onChange={(e) => setSimRain(e.target.checked)} />
                    Simulate Artificial Rain / Wet Scavenging Mitigation
                  </label>
                </div>

                <div>
                  {simulation ? (
                    <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
                      <div className="kpi-grid">
                        <div className="panel-card" style={{ background: "#0b1220" }}>
                          <div style={{ fontSize: "0.72rem", color: "#94a3b8" }}>MEAN PM2.5 DELTA</div>
                          <div className="mono" style={{ fontSize: "1.4rem", fontWeight: 700, color: "#2dd4bf" }}>
                            {simulation.impact.mean_pm25_delta_ugm3 > 0 ? "+" : ""}
                            {simulation.impact.mean_pm25_delta_ugm3} µg/m³ ({simulation.impact.mean_pm25_pct_change}%)
                          </div>
                        </div>
                        <div className="panel-card" style={{ background: "#0b1220" }}>
                          <div style={{ fontSize: "0.72rem", color: "#94a3b8" }}>SEVERE HOURS AVOIDED</div>
                          <div className="mono" style={{ fontSize: "1.4rem", fontWeight: 700, color: "#22d3ee" }}>
                            {simulation.impact.severe_hours_avoided} hrs
                          </div>
                        </div>
                      </div>
                      <PlotlyChart
                        height={220}
                        data={[
                          {
                            x: simulation.hourly_comparison.map((h) => shortIstLabel(h.timestamp_ist)),
                            y: simulation.hourly_comparison.map((h) => h.baseline_pm25),
                            type: "scatter",
                            mode: "lines",
                            name: "Baseline PM2.5",
                            line: { color: "#94a3b8", dash: "dash" },
                          },
                          {
                            x: simulation.hourly_comparison.map((h) => shortIstLabel(h.timestamp_ist)),
                            y: simulation.hourly_comparison.map((h) => h.scenario_pm25),
                            type: "scatter",
                            mode: "lines",
                            name: "Scenario PM2.5",
                            line: { color: "#2dd4bf", width: 2.5 },
                          },
                        ]}
                      />
                    </div>
                  ) : (
                    <div style={{ color: "#94a3b8", fontSize: "0.85rem", padding: "1.2rem" }}>
                      Adjust policy sliders and click <strong>Run Counterfactual</strong> to compare baseline vs. intervention trajectories.
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* Freshness & System Status */}
            <div className="panel-card">
              <h3 style={{ margin: "0 0 0.75rem", fontSize: "1rem" }}>Data Freshness & Credential Checklist</h3>
              {dataStatus ? (
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Source</th>
                      <th>Configured</th>
                      <th>Status</th>
                      <th>Details</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(dataStatus.credentials).map(([name, info]) => {
                      const rec = dataStatus.sources[name];
                      return (
                        <tr key={name}>
                          <td className="mono" style={{ fontWeight: 700 }}>{name}</td>
                          <td>
                            {info.configured ? (
                              <span style={{ color: "#2dd4bf", display: "inline-flex", alignItems: "center", gap: "0.25rem" }}>
                                <CheckCircle2 size={14} /> Ready
                              </span>
                            ) : (
                              <span style={{ color: "#fbbf24" }}>Key Required in .env</span>
                            )}
                          </td>
                          <td>{rec?.status || "not_fetched_yet"}</td>
                          <td style={{ color: "#94a3b8" }}>{rec?.message || info.message}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              ) : (
                <div style={{ color: "#94a3b8" }}>Loading data status...</div>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
