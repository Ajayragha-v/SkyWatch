export interface SourceMeta {
  source?: string;
  status?: string;
  from_cache?: boolean;
  stale_fallback?: boolean;
  fetched_at_utc?: string;
  message?: string;
  error?: string;
  warning?: string;
}

export interface CredentialStatus {
  configured: boolean;
  api_key_present: boolean;
  key_required: boolean;
  message: string;
}

export interface DataStatusResponse {
  credentials: {
    open_meteo: CredentialStatus;
    openaq: CredentialStatus;
    nasa_firms: CredentialStatus;
  };
  sources: Record<
    string,
    {
      source: string;
      configured: boolean;
      status: string;
      message: string;
      last_attempt_utc: string;
      last_success_utc: string | null;
      record_count: number;
    }
  >;
  datasets: {
    unified_live_parquet_available: boolean;
    unified_rows: number;
    historical_processed_available: boolean;
    historical_raw_available: boolean;
    historical_rows: number;
  };
}

export interface SpeciesMetric {
  mae: number | null;
  rmse: number | null;
  n_valid: number;
}

export interface ModelStatusResponse {
  status: string;
  trained: boolean;
  model_version?: string;
  trained_at_utc?: string;
  checkpoint_path?: string;
  train_rows?: number;
  val_rows?: number;
  message?: string;
  metrics?: {
    physics_only: Record<string, SpeciesMetric>;
    hybrid_pinn: Record<string, SpeciesMetric>;
    final_ode_train_loss?: number;
    final_pinn_train_loss?: number;
    ode_epochs?: number;
    pinn_epochs?: number;
    val_start_utc?: string;
    val_end_utc?: string;
  };
}

export interface PollutantMap {
  pm25: number;
  pm10: number;
  no2: number;
  o3: number;
}

export interface UncertaintyBand {
  p10: number;
  p90: number;
  std: number;
}

export interface HourlyForecastPoint {
  hour_index: number;
  timestamp_utc: string;
  timestamp_ist: string;
  pollutants_hybrid: PollutantMap;
  pollutants_physics_only: PollutantMap;
  uncertainty: Record<keyof PollutantMap, UncertaintyBand>;
  aqi: {
    aqi: number | null;
    prominent_pollutant: string | null;
    category: string;
    color: string;
    health_implication: string;
  };
  weather: {
    temperature_2m_c: number;
    temperature_effective_c: number;
    relative_humidity_pct: number;
    wind_speed_10m_ms: number;
    wind_direction_10m_deg: number;
    wind_u_ms: number;
    wind_v_ms: number;
    pbl_height_raw_m: number;
    pbl_height_effective_m: number;
    sw_radiation_wm2: number;
    precipitation_mm: number;
  };
  aerosol_feedback: {
    tau_aerosol_proxy: number;
    sw_transmittance: number;
    q_rad_surface_wm2: number;
    q_rad_aloft_wm2: number;
    delta_t_surface_c: number;
    temperature_effective_c: number;
    pbl_suppression_factor: number;
    pbl_effective_m: number;
  };
  inversion: {
    available: boolean;
    diagnostic_mode: string;
    is_inversion_active: boolean | null;
    inversion_strength_c: number | null;
    inversion_layer_depth_m: number | null;
    inversion_base_m_agl: number | null;
    inversion_top_m_agl: number | null;
    pbl_height_m: number;
    ventilation_index_m2s: number;
    bulk_richardson_number: number | null;
    trapping_indicator: string;
    trapping_efficiency_pct: number | null;
    vertical_levels_used: string[];
    note: string;
  };
  emissions: {
    urban_pm25_flux: number;
    external_pm25_flux: number;
    total_pm25_flux: number;
    urban_pm10_flux: number;
    external_pm10_flux: number;
    urban_share_pct: number;
    external_share_pct: number;
    upwind_frp_forcing: number;
  };
}

export interface PlumeCentroid {
  hour_index: number;
  timestamp_utc: string;
  centroid_lat: number;
  centroid_lon: number;
  peak_lat: number;
  peak_lon: number;
  peak_pm25: number;
  mean_pm25: number;
  mean_pm10: number;
  mean_u_ms: number;
  mean_v_ms: number;
}

export interface ForecastPayload {
  has_forecast?: boolean;
  status: string;
  run_id: string;
  project: string;
  version: string;
  generated_at_utc: string;
  generated_at_ist: string;
  location: {
    latitude: number;
    longitude: number;
    city: string;
  };
  model_info: {
    uses_pinn: boolean;
    pinn_status: ModelStatusResponse;
    initial_state_source: string;
    ensemble_members: number;
    grid_dimensions: string;
    grid_resolution_km: { dx_km: number; dy_km: number };
    grid_limitations: string;
  };
  data_status: {
    open_meteo?: SourceMeta;
    openaq?: SourceMeta;
    nasa_firms?: SourceMeta;
    quality?: {
      elapsed_hours?: number;
      future_forecast_hours?: number;
      latest_observation_ist?: string | null;
      pollutant_availability?: Record<
        string,
        { valid_count: number; missing_count: number; evaluated_hours?: number; availability_pct: number }
      >;
    };
    missing_data_warnings: string[];
  };
  summary: {
    run_id: string;
    horizon_hours: number;
    current_aqi: number | null;
    current_category: string;
    peak_aqi_72h: number | null;
    peak_aqi_timestamp_ist: string | null;
    average_aqi_72h: number | null;
    mean_pm25_72h: number;
    mean_pm10_72h: number;
    severe_hours_count: number;
    inversion_hours_detected: number;
    inversion_profile_available_hours: number;
    uses_pinn: boolean;
    initial_state_source: string;
  };
  emissions_diagnostics: {
    equation: string;
    units: string;
    urban_provenance: string;
    urban_uncertainty_pct: number;
    external_provenance: string;
    mean_urban_pm25_share_pct: number;
    mean_external_pm25_share_pct: number;
    fire_summary: {
      total_detections: number;
      upwind_aligned_count: number;
      total_frp_mw: number;
      mean_transport_hours: number | null;
      annotated_hotspots: Array<{
        latitude: number;
        longitude: number;
        frp_mw: number;
        distance_to_target_km: number;
        plume_bearing_deg: number;
        estimated_transport_hours: number;
        is_upwind: boolean;
        acq_timestamp_utc: string;
      }>;
    };
  };
  dispersion_diagnostics: {
    grid_init_mode: string;
    rows: number;
    cols: number;
    dx_km: number;
    dy_km: number;
    plume_trajectories: PlumeCentroid[];
    stability_summary: { max_substeps: number; max_cfl: number };
    geojson_snapshots: Record<string, GeoJSON.FeatureCollection>;
    latest_geojson: GeoJSON.FeatureCollection;
  };
  hourly_forecast: HourlyForecastPoint[];
}

export interface StationOption {
  id: string;
  name: string;
  latitude: number;
  longitude: number;
}

export interface SimulationResponse {
  status: string;
  simulation_id: string;
  scenario_parameters: {
    delta_stubble_pct: number;
    delta_wind_pct: number;
    delta_traffic_pct: number;
    artificial_rain: boolean;
  };
  baseline_summary: ForecastPayload["summary"];
  scenario_summary: ForecastPayload["summary"];
  impact: {
    mean_pm25_delta_ugm3: number;
    mean_pm25_pct_change: number;
    average_aqi_delta: number;
    severe_hours_avoided: number;
  };
  hourly_comparison: Array<{
    hour_index: number;
    timestamp_ist: string;
    baseline_pm25: number;
    scenario_pm25: number;
    baseline_aqi: number | null;
    scenario_aqi: number | null;
  }>;
}
