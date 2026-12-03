"use client";

import React, { useEffect, useRef } from "react";

interface PlotlyChartProps {
  data: Record<string, unknown>[];
  layout?: Record<string, unknown>;
  height?: number;
}

export function PlotlyChart({ data, layout = {}, height = 340 }: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    let plotlyInstance: { purge: (el: HTMLElement) => void } | null = null;

    async function renderPlot() {
      if (!containerRef.current) return;
      const Plotly = (await import("plotly.js-dist-min")).default;
      if (!active || !containerRef.current) return;
      plotlyInstance = Plotly;

      const mergedLayout = {
        paper_bgcolor: "rgba(13, 20, 36, 0)",
        plot_bgcolor: "rgba(9, 14, 26, 0.7)",
        font: { color: "#cbd5e1", family: "Inter, system-ui, sans-serif", size: 12 },
        margin: { l: 54, r: 24, t: 32, b: 44 },
        xaxis: {
          gridcolor: "rgba(34, 211, 238, 0.08)",
          zerolinecolor: "rgba(148, 163, 184, 0.15)",
          tickfont: { color: "#94a3b8", size: 10 },
        },
        yaxis: {
          gridcolor: "rgba(34, 211, 238, 0.08)",
          zerolinecolor: "rgba(148, 163, 184, 0.15)",
          tickfont: { color: "#94a3b8", size: 10 },
        },
        legend: {
          orientation: "h",
          yanchor: "bottom",
          y: 1.02,
          xanchor: "right",
          x: 1,
          font: { color: "#cbd5e1", size: 11 },
        },
        hovermode: "x unified",
        ...layout,
      };

      await Plotly.react(containerRef.current, data, mergedLayout, {
        responsive: true,
        displayModeBar: false,
      });
    }

    renderPlot();

    return () => {
      active = false;
      if (plotlyInstance && containerRef.current) {
        plotlyInstance.purge(containerRef.current);
      }
    };
  }, [data, layout]);

  return <div ref={containerRef} style={{ width: "100%", height: `${height}px` }} />;
}
