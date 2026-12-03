import type {
  DataStatusResponse,
  ForecastPayload,
  ModelStatusResponse,
  SimulationResponse,
  StationOption,
} from "@/types/bigchunk";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api";

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      detail = errBody.detail || errBody.message || detail;
    } catch {
      // ignore json parse failure
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const bigchunkApi = {
  getHealth: () => apiFetch<{ status: string; service: string; version: string; pinn_trained: boolean }>("/health"),
  getStations: () => apiFetch<StationOption[]>("/stations"),
  getDataStatus: () => apiFetch<DataStatusResponse>("/data/status"),
  refreshData: (latitude: number, longitude: number) =>
    apiFetch<{ status: string; data_quality: unknown; sources: unknown }>("/data/refresh", {
      method: "POST",
      body: JSON.stringify({ latitude, longitude, force_refresh: true }),
    }),
  getLatestForecast: () =>
    apiFetch<ForecastPayload | { has_forecast: false; status: string; message: string }>("/forecast/latest"),
  generateForecast: (latitude: number, longitude: number, city: string, forceRefresh = false) =>
    apiFetch<ForecastPayload>("/forecast/generate", {
      method: "POST",
      body: JSON.stringify({
        latitude,
        longitude,
        city,
        force_refresh_data: forceRefresh,
      }),
    }),
  getForecastHistory: () =>
    apiFetch<{
      count: number;
      runs: Array<{
        run_id: string;
        created_at_utc: string;
        city: string;
        model_version: string;
        uses_pinn: boolean;
        summary: ForecastPayload["summary"];
      }>;
    }>("/forecast/history"),
  getModelStatus: () => apiFetch<ModelStatusResponse>("/model/status"),
  trainModel: () =>
    apiFetch<ModelStatusResponse>("/model/train", {
      method: "POST",
      body: JSON.stringify({ val_hours: 72, ode_epochs: 60, pinn_epochs: 90 }),
    }),
  simulateScenario: (params: {
    delta_stubble_pct: number;
    delta_wind_pct: number;
    delta_traffic_pct: number;
    artificial_rain: boolean;
    latitude: number;
    longitude: number;
  }) =>
    apiFetch<SimulationResponse>("/simulate", {
      method: "POST",
      body: JSON.stringify(params),
    }),
};
