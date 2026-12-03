import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "BIGCHUNK 2.0 | Hybrid Physics-PINN Atmospheric Intelligence",
  description:
    "SIH26082 72-Hour Coupled Weather-Pollution Forecasting Dashboard for Delhi-NCR",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <head>
        <link
          rel="stylesheet"
          href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
          crossOrigin=""
        />
      </head>
      <body className="bg-navy text-slate-100 antialiased">{children}</body>
    </html>
  );
}
