/** Shared display formatting + palette constants (client & server safe). */

/** Fixed city identity colors — consistent across ALL charts and pages.
 *  Professional dark-theme palette: distinct hues, all readable on #111827. */
export const CITY_COLORS: Record<string, string> = {
  Lahore: "#22B8C7", // Accent teal — hero city
  Karachi: "#F59E0B", // Amber — coastal
  Islamabad: "#2DD4A7", // Green-teal — capital
  Peshawar: "#E7714C", // Terracotta — hot summers
  Quetta: "#9CA3AF", // Cool grey — highland
};

export const ALL_CITIES_COLOR = "#22B8C7";

export const cityColor = (city: string): string =>
  CITY_COLORS[city] ?? ALL_CITIES_COLOR;

/** Metric-family ramps: temperature = warm, precipitation = teal, wind = greys. */
export const METRIC_COLORS = {
  tempMax: "#F59E0B",
  tempMean: "#E7714C",
  tempMin: "#2DD4A7",
  precipitation: "#22B8C7",
  precipitationDeep: "#0E9F8A",
  rain: "#5EEAD4",
  wind: "#9CA3AF",
  windHighlight: "#F9FAFB",
  gusts: "#22B8C7",
} as const;

export const CHART_GRID = "rgba(55, 65, 81, 0.5)";
export const CHART_AXIS = "#9CA3AF";

// ---------- formatters ----------

const nf1 = new Intl.NumberFormat("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const nf0 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

export function fmtTemp(value: number | null | undefined, withUnit = true): string {
  if (value === null || value === undefined) return "—";
  return `${nf1.format(value)}${withUnit ? "°C" : ""}`;
}

export function fmtMm(value: number | null | undefined, withUnit = true): string {
  if (value === null || value === undefined) return "—";
  return `${nf1.format(value)}${withUnit ? " mm" : ""}`;
}

export function fmtKmh(value: number | null | undefined, withUnit = true): string {
  if (value === null || value === undefined) return "—";
  return `${nf1.format(value)}${withUnit ? " km/h" : ""}`;
}

export function fmtInt(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return nf0.format(value);
}

export function fmtNum(value: number | null | undefined, decimals = 1): string {
  if (value === null || value === undefined) return "—";
  return new Intl.NumberFormat("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value);
}

export function fmtPct(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return `${fmtNum(value, 1)}%`;
}

const MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "2024-03-05" -> "Mar 5, 2024" */
export function fmtDate(iso: string | null | undefined): string {
  if (!iso) return "—";
  const [y, m, d] = iso.split("-").map((v) => parseInt(v, 10));
  if (!y || !m || !d) return iso;
  return `${MONTHS_SHORT[m - 1]} ${d}, ${y}`;
}

/** "2024-03-05" -> "5 Mar 2024" (compact variant) */
export function fmtDateCompact(iso: string | null | undefined): string {
  if (!iso) return "—";
  const [y, m, d] = iso.split("-").map((v) => parseInt(v, 10));
  if (!y || !m || !d) return iso;
  return `${d} ${MONTHS_SHORT[m - 1]} ${y}`;
}

/** Dataset period label: "Jan 1, 2024 – Dec 31, 2025" */
export function fmtDateRange(start: string, end: string): string {
  return `${fmtDate(start)} – ${fmtDate(end)}`;
}

export function fmtTempDelta(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  const sign = value > 0 ? "+" : "";
  return `${sign}${nf1.format(value)}°C`;
}
