"use client";

/**
 * WEATHER PREDICTION — Project 3 ML integration (PyTorch + MLflow).
 *
 * Calls the Project 3 PyTorch ML service through the same-origin proxies
 * (/api/ml/*). The service loads the EXISTING trained neural network
 * (models/weather_pytorch_model.pth, 15 → 64 → 32 → 1) and the scikit-learn
 * preprocessor (models/weather_preprocessor.joblib) — the exact artifacts
 * produced by src/train.py. The form collects the previous day's weather
 * plus the target date (year/month/day calendar features); those are the
 * exact 15 inputs the network was trained on. Nothing is retrained here.
 *
 * MLflow data (experiment, run, per-epoch curves) is read from the project's
 * real tracking store (mlflow.db) — never fabricated.
 */

import { useEffect, useMemo, useState } from "react";
import {
  BrainCircuit,
  CalendarDays,
  CloudRain,
  Database,
  FlaskConical,
  Info,
  Loader2,
  MapPin,
  Sparkles,
  Thermometer,
  TriangleAlert,
  Wind,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  EmptyState,
  ErrorState,
  SectionBody,
  SectionHeader,
  StatTile,
} from "@/components/dashboard/ui-bits";
import { LineSeriesChart } from "@/components/charts/chart-kit";
import { CITY_NAMES } from "@/lib/weather/types";
import { cityColor, fmtDate } from "@/lib/weather/format";
import { cn } from "@/lib/utils";

// ---------- types (Project 3 ML service contract) ----------

interface ModelInfo {
  project?: string;
  model?: string;
  framework?: string;
  architecture: {
    type: string;
    layers: string;
    input_features: number;
    hidden_layer_1: number;
    hidden_layer_2: number;
    output: number;
    activation: string;
  };
  training?: Record<string, string | number>;
  metrics: {
    test_mae_c: number;
    test_rmse_c: number;
    test_mse: number;
    best_validation_mse: number;
  };
  dataset?: {
    original_records?: number;
    usable_records?: number;
    records?: number;
    test_records?: number;
    cities?: string[];
    target?: string;
    train_range?: [string, string];
    test_range?: [string, string];
  };
  features?: string[];
}

interface PredictionResult {
  city: string;
  date: string;
  predicted_max_temp_c: number;
  model: string;
  features_used: string[];
  previous_day: Record<string, number>;
  disclaimer: string;
}

interface MlflowMetricPoint {
  step: number;
  value: number;
}

interface MlflowRun {
  run_id: string;
  run_name: string;
  status: string;
  start_time: number;
  duration_ms: number | null;
  params: Record<string, string>;
  metrics: Record<string, number>;
  metric_history: Record<string, MlflowMetricPoint[]>;
}

interface MlflowPayload {
  available: boolean;
  message?: string;
  store?: { available: boolean; backend: string; tracking_uri: string };
  experiments?: Array<{
    experiment_id: string;
    name: string;
    stage: string;
    runs: MlflowRun[];
    logged_models: Array<{ name: string; model_id: string; status: string; source_run_id: string }>;
  }>;
}

interface BacktestSample {
  city: string;
  target_day: { date: string; actual_temperature_max: number | null };
  previous_day: {
    date: string;
    temperature_max: number | null;
    temperature_min: number | null;
    temperature_mean: number | null;
    precipitation: number | null;
    rain: number | null;
    wind_speed_max: number | null;
    wind_gusts_max: number | null;
  } | null;
}

type FormState = {
  city: string;
  targetDate: string;
  temperatureMax: string;
  temperatureMin: string;
  temperatureMean: string;
  precipitation: string;
  rain: string;
  windSpeedMax: string;
  windGustsMax: string;
};

const EMPTY_FORM: FormState = {
  city: "Lahore",
  targetDate: "",
  temperatureMax: "",
  temperatureMin: "",
  temperatureMean: "",
  precipitation: "",
  rain: "",
  windSpeedMax: "",
  windGustsMax: "",
};

// ---------- input field ----------

function NumberField({
  label,
  unit,
  icon: Icon,
  value,
  onChange,
  min,
  max,
}: {
  label: string;
  unit: string;
  icon: React.ComponentType<{ className?: string; "aria-hidden"?: boolean | undefined }>;
  value: string;
  onChange: (v: string) => void;
  min: number;
  max: number;
}) {
  const numeric = Number(value);
  const invalid = value !== "" && (Number.isNaN(numeric) || numeric < min || numeric > max);
  return (
    <div>
      <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
        <Icon className="h-3.5 w-3.5 text-fog" aria-hidden />
        {label}
      </label>
      <div className="relative">
        <Input
          type="number"
          inputMode="decimal"
          step="0.1"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={`${min}–${max}`}
          aria-label={`${label} (${unit})`}
          aria-invalid={invalid}
          className={cn(
            "h-9 border-border/80 bg-panel-2/50 pr-12 text-sm tabular",
            invalid && "border-destructive/60 focus-visible:ring-destructive/30"
          )}
        />
        <span className="pointer-events-none absolute inset-y-0 right-3 flex items-center text-[11px] text-muted-foreground">
          {unit}
        </span>
      </div>
      {invalid ? (
        <p className="mt-1 text-[11px] text-destructive">
          Enter a value between {min} and {max} {unit}.
        </p>
      ) : null}
    </div>
  );
}

// ---------- section ----------

export default function SectionPrediction() {
  const [form, setForm] = useState<FormState>(EMPTY_FORM);
  const [loading, setLoading] = useState(false);
  const [prefilling, setPrefilling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [clientError, setClientError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [actualMax, setActualMax] = useState<number | null>(null);

  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [modelInfoError, setModelInfoError] = useState<string | null>(null);
  const [mlflow, setMlflow] = useState<MlflowPayload | null>(null);
  const [mlflowError, setMlflowError] = useState<string | null>(null);

  const set = (key: keyof FormState) => (value: string) =>
    setForm((f) => ({ ...f, [key]: value }));

  const cityAccent = useMemo(() => cityColor(form.city), [form.city]);

  // Fetch real model metadata + real MLflow tracking data on mount.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await fetch("/api/ml/model-info", { cache: "no-store" });
        const payload = await res.json().catch(() => null);
        if (!res.ok) throw new Error(payload?.error ?? `HTTP ${res.status}`);
        if (!cancelled) setModelInfo(payload as ModelInfo);
      } catch (e) {
        if (!cancelled) setModelInfoError(e instanceof Error ? e.message : "Model info unavailable.");
      }
      try {
        const res = await fetch("/api/ml/mlflow", { cache: "no-store" });
        const payload = await res.json().catch(() => null);
        if (!res.ok) throw new Error(payload?.error ?? `HTTP ${res.status}`);
        if (!cancelled) setMlflow(payload as MlflowPayload);
      } catch (e) {
        if (!cancelled) setMlflowError(e instanceof Error ? e.message : "MLflow data unavailable.");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const formValid = useMemo(() => {
    const required: (keyof FormState)[] = [
      "targetDate",
      "temperatureMax",
      "temperatureMin",
      "temperatureMean",
      "precipitation",
      "rain",
      "windSpeedMax",
      "windGustsMax",
    ];
    if (required.some((k) => String(form[k]).trim() === "")) return false;
    const n = (k: keyof FormState) => Number(form[k]);
    return (
      !Number.isNaN(n("temperatureMax")) &&
      !Number.isNaN(n("temperatureMin")) &&
      n("precipitation") >= 0 &&
      n("rain") >= 0 &&
      n("windSpeedMax") >= 0 &&
      n("windGustsMax") >= 0
    );
  }, [form]);

  const minMaxViolation =
    form.temperatureMax !== "" &&
    form.temperatureMin !== "" &&
    Number(form.temperatureMin) > Number(form.temperatureMax);

  async function handlePrefill() {
    setClientError(null);
    setPrefilling(true);
    try {
      const res = await fetch(`/api/weather/latest?city=${encodeURIComponent(form.city)}`);
      if (!res.ok) {
        const payload = await res.json().catch(() => null);
        throw new Error(payload?.error ?? "Could not load dataset values.");
      }
      const sample: BacktestSample = await res.json();
      const prev = sample.previous_day;
      const clean = (v: number | null) => (v === null ? "" : String(Number(v.toFixed(1))));
      setForm((f) => ({
        ...f,
        city: sample.city,
        targetDate: sample.target_day.date,
        temperatureMax: clean(prev?.temperature_max),
        temperatureMin: clean(prev?.temperature_min),
        temperatureMean: clean(prev?.temperature_mean),
        precipitation: clean(prev?.precipitation),
        rain: clean(prev?.rain),
        windSpeedMax: clean(prev?.wind_speed_max),
        windGustsMax: clean(prev?.wind_gusts_max),
      }));
      setActualMax(sample.target_day.actual_temperature_max);
    } catch (e) {
      setClientError(e instanceof Error ? e.message : "Prefill failed.");
    } finally {
      setPrefilling(false);
    }
  }

  async function handlePredict() {
    setClientError(null);
    setError(null);

    const n = (k: keyof FormState) => Number(form[k]);
    if (n("temperatureMin") > n("temperatureMax")) {
      setClientError("Previous-day minimum temperature cannot exceed the maximum.");
      return;
    }

    setLoading(true);
    try {
      // Same-origin proxy -> Project 3 PyTorch ML service (loads the
      // existing .pth weights + joblib preprocessor; nothing retrained).
      const res = await fetch("/api/ml/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          city: form.city,
          date: form.targetDate,
          previous_day: {
            temperature_max: n("temperatureMax"),
            temperature_min: n("temperatureMin"),
            temperature_mean: n("temperatureMean"),
            precipitation: n("precipitation"),
            rain: n("rain"),
            wind_speed_max: n("windSpeedMax"),
            wind_gusts_max: n("windGustsMax"),
          },
        }),
      });
      const payload = await res.json().catch(() => null);
      if (!res.ok) {
        throw new Error(payload?.error ?? `ML service returned HTTP ${res.status}.`);
      }
      setResult(payload as PredictionResult);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Prediction failed.");
    } finally {
      setLoading(false);
    }
  }

  // ---------- MLflow training curve (real per-epoch history) ----------

  const trainingCurve = useMemo(() => {
    const run = mlflow?.experiments?.[0]?.runs?.[0];
    if (!run) return null;
    const train = run.metric_history?.train_mse ?? [];
    const validation = run.metric_history?.validation_mse ?? [];
    if (!train.length && !validation.length) return null;
    const steps = new Set<number>([
      ...train.map((p) => p.step),
      ...validation.map((p) => p.step),
    ]);
    const trainByStep = new Map(train.map((p) => [p.step, p.value]));
    const validationByStep = new Map(validation.map((p) => [p.step, p.value]));
    return Array.from(steps)
      .sort((a, b) => a - b)
      .map((step) => ({
        epoch: step + 1,
        trainMse: trainByStep.get(step) ?? null,
        validationMse: validationByStep.get(step) ?? null,
      }));
  }, [mlflow]);

  const metrics = modelInfo?.metrics;
  const arch = modelInfo?.architecture;
  const training = modelInfo?.training;
  const dataset = modelInfo?.dataset;
  const run = mlflow?.experiments?.[0]?.runs?.[0];
  const experiment = mlflow?.experiments?.[0];
  const loggedModel = experiment?.logged_models?.[0];

  return (
    <SectionBody>
      <SectionHeader
        title="Weather Prediction"
        subtitle="Estimate next-day maximum temperature with the trained PyTorch neural network (15 → 64 → 32 → 1) — the model you trained in Project 3, tracked with MLflow and loaded directly from your saved weights. Nothing here is retrained or fabricated."
        actions={
          <span className="inline-flex items-center gap-1.5 rounded-full border border-violet/25 bg-violet/10 px-2.5 py-1 text-[11px] font-medium text-lav">
            <BrainCircuit className="h-3 w-3" aria-hidden />
            PyTorch · Neural Network
          </span>
        }
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[400px_1fr]">
        {/* ---------- input form ---------- */}
        <section
          aria-label="Prediction inputs"
          className="rounded-xl border border-border/80 bg-card p-6"
        >
          <div className="mb-5 flex items-center gap-2">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg border border-violet/25 bg-violet/10">
              <FlaskConical className="h-4 w-4 text-lav" aria-hidden />
            </span>
            <h2 className="text-sm font-semibold text-foreground">Model inputs</h2>
          </div>

          {/* city */}
          <div className="mb-4">
            <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
              <MapPin className="h-3.5 w-3.5 text-fog" aria-hidden />
              City
            </label>
            <Select value={form.city} onValueChange={(v) => setForm((f) => ({ ...f, city: v }))}>
              <SelectTrigger
                className="h-9 w-full border-border/80 bg-panel-2/50 text-sm"
                aria-label="City for prediction"
              >
                <span className="flex items-center gap-2">
                  <span
                    className="h-2 w-2 shrink-0 rounded-full"
                    style={{ backgroundColor: cityAccent }}
                    aria-hidden
                  />
                  <SelectValue />
                </span>
              </SelectTrigger>
              <SelectContent className="border-border bg-popover">
                {CITY_NAMES.map((city) => (
                  <SelectItem key={city} value={city} className="text-sm">
                    {city}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          {/* target date */}
          <div className="mb-4">
            <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
              <CalendarDays className="h-3.5 w-3.5 text-fog" aria-hidden />
              Day to predict (calendar features)
            </label>
            <Input
              type="date"
              value={form.targetDate}
              onChange={(e) => set("targetDate")(e.target.value)}
              aria-label="Day to predict"
              className="h-9 border-border/80 bg-panel-2/50 text-sm tabular"
            />
          </div>

          {/* previous-day features */}
          <p className="mb-3 mt-5 text-[11px] font-semibold uppercase tracking-[0.08em] text-muted-foreground">
            Previous-day weather
          </p>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2">
            <NumberField
              label="Max temperature" unit="°C" icon={Thermometer}
              value={form.temperatureMax} onChange={set("temperatureMax")} min={-50} max={60}
            />
            <NumberField
              label="Min temperature" unit="°C" icon={Thermometer}
              value={form.temperatureMin} onChange={set("temperatureMin")} min={-50} max={60}
            />
            <NumberField
              label="Mean temperature" unit="°C" icon={Thermometer}
              value={form.temperatureMean} onChange={set("temperatureMean")} min={-50} max={60}
            />
            <NumberField
              label="Precipitation" unit="mm" icon={CloudRain}
              value={form.precipitation} onChange={set("precipitation")} min={0} max={500}
            />
            <NumberField
              label="Rain" unit="mm" icon={CloudRain}
              value={form.rain} onChange={set("rain")} min={0} max={500}
            />
            <NumberField
              label="Max wind speed" unit="km/h" icon={Wind}
              value={form.windSpeedMax} onChange={set("windSpeedMax")} min={0} max={80}
            />
            <NumberField
              label="Max wind gusts" unit="km/h" icon={Wind}
              value={form.windGustsMax} onChange={set("windGustsMax")} min={0} max={120}
            />
          </div>

          {minMaxViolation ? (
            <div
              role="alert"
              className="mt-4 flex items-start gap-2 rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive"
            >
              <TriangleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
              Previous-day minimum temperature cannot exceed the maximum — the model was
              trained on physically valid records only.
            </div>
          ) : null}

          {clientError ? (
            <div
              role="alert"
              className="mt-4 flex items-start gap-2 rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive"
            >
              <TriangleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
              {clientError}
            </div>
          ) : null}

          <div className="mt-5 flex flex-col gap-2 sm:flex-row">
            <Button
              type="button"
              onClick={handlePredict}
              disabled={loading || !formValid || minMaxViolation}
              className="h-9 flex-1 gap-2 bg-primary text-[13px] font-semibold text-primary-foreground hover:bg-primary/90"
            >
              {loading ? (
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
              ) : (
                <Sparkles className="h-4 w-4" aria-hidden />
              )}
              {loading ? "Predicting…" : "Predict temperature"}
            </Button>
            <Button
              type="button"
              variant="outline"
              onClick={handlePrefill}
              disabled={prefilling}
              className="h-9 gap-2 border-border/80 bg-panel-2/40 text-[13px] text-secondary-foreground hover:bg-panel-2 hover:text-foreground"
              title="Fill the form with the latest dataset observation for this city (a genuine backtest sample)"
            >
              {prefilling ? (
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
              ) : (
                <CalendarDays className="h-4 w-4" aria-hidden />
              )}
              Prefill from dataset
            </Button>
          </div>
          <p className="mt-3 text-[11px] leading-relaxed text-muted-foreground">
            &quot;Prefill from dataset&quot; loads the latest dataset day for the selected
            city: its previous day supplies the model inputs, so you can compare the
            prediction against the recorded actual maximum temperature.
          </p>
        </section>

        {/* ---------- result ---------- */}
        <section aria-label="Prediction result" aria-live="polite">
          {error ? (
            <ErrorState title="Prediction unavailable" message={error} onRetry={handlePredict} />
          ) : result ? (
            <div className="flex h-full flex-col gap-6">
              {/* headline */}
              <div className="relative overflow-hidden rounded-xl border border-border/80 bg-card p-6">
                <div
                  aria-hidden
                  className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-violet/[0.25] to-transparent"
                />
                <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <div className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-[0.08em] text-muted-foreground">
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: cityColor(result.city) }}
                        aria-hidden
                      />
                      {result.city} · predicted maximum temperature
                    </div>
                    <div className="mt-2 flex items-baseline gap-2">
                      <span
                        className="tabular text-[44px] font-bold leading-none tracking-tight"
                        style={{ color: cityColor(result.city) }}
                      >
                        {result.predicted_max_temp_c.toFixed(1)}
                      </span>
                      <span className="text-lg font-medium text-muted-foreground">°C</span>
                    </div>
                    <div className="mt-2 text-xs text-muted-foreground">
                      For {fmtDate(result.date)} · PyTorch feedforward network · 15 inputs
                      (calendar + previous-day weather + city)
                    </div>
                  </div>
                  {actualMax !== null && result.date === form.targetDate ? (
                    <div className="rounded-lg border border-border/60 bg-panel-2/60 px-4 py-3 text-center">
                      <div className="text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
                        Actual (dataset)
                      </div>
                      <div className="tabular mt-1 text-xl font-semibold text-foreground">
                        {actualMax.toFixed(1)} °C
                      </div>
                      <div
                        className={cn(
                          "mt-0.5 text-[11px] font-semibold tabular",
                          Math.abs(result.predicted_max_temp_c - actualMax) <= 1.15
                            ? "text-aqua"
                            : "text-sand"
                        )}
                      >
                        Δ {result.predicted_max_temp_c - actualMax >= 0 ? "+" : ""}
                        {(result.predicted_max_temp_c - actualMax).toFixed(1)} °C vs actual
                      </div>
                    </div>
                  ) : null}
                </div>

                <div className="mt-4 flex items-start gap-2 rounded-lg border border-sand/25 bg-sand/[0.08] px-3 py-2.5 text-[11px] leading-relaxed text-sand">
                  <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
                  {result.disclaimer}
                </div>
              </div>

              {/* feature contract — exactly what the network consumed */}
              <div className="rounded-xl border border-border/80 bg-card p-6">
                <h3 className="mb-4 text-sm font-semibold text-foreground">
                  Features fed to the network
                </h3>
                <div className="flex flex-wrap gap-2">
                  {(result.features_used ?? []).map((feature) => (
                    <span
                      key={feature}
                      className="rounded-full border border-border/70 bg-panel-2/50 px-2.5 py-1 text-[11px] text-secondary-foreground"
                    >
                      {feature}
                    </span>
                  ))}
                </div>
                <p className="mt-3 text-[11px] leading-relaxed text-muted-foreground">
                  10 numeric features are standardised and the city column is one-hot encoded
                  into 5 inputs — 15 values in total, in the exact order used during training
                  (src/data_loader.py). The saved preprocessor (models/weather_preprocessor.joblib)
                  reproduces the identical transformation before inference.
                </p>
              </div>
            </div>
          ) : (
            <div className="flex h-full items-center justify-center rounded-xl border border-border/80 bg-card">
              <EmptyState
                icon={BrainCircuit}
                title="No prediction yet"
                description="Pick a city and a day, provide the previous day's weather (or use “Prefill from dataset” for real recorded values), then press Predict temperature."
              />
            </div>
          )}
        </section>
      </div>

      {/* ---------- held-out model performance (real metrics) ---------- */}
      <div className="rounded-xl border border-border/80 bg-card p-6">
        <div className="mb-1 flex items-center gap-2">
          <Database className="h-4 w-4 text-fog" aria-hidden />
          <h3 className="text-sm font-semibold text-foreground">
            Held-out model performance
          </h3>
        </div>
        <p className="mb-4 text-[11px] text-muted-foreground">
          Straight from reports/ml_evaluation.json — the neural network&apos;s evaluation on the
          chronologically held-out test set ({dataset?.test_records ?? 730} records,
          {dataset?.test_range ? ` ${dataset.test_range[0]} → ${dataset.test_range[1]}` : ""}).
        </p>
        <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
          <StatTile
            label="Test MAE"
            value={metrics ? metrics.test_mae_c.toFixed(2) : "—"}
            unit="°C"
            hint="On average the prediction is this far off"
          />
          <StatTile
            label="Test RMSE"
            value={metrics ? metrics.test_rmse_c.toFixed(2) : "—"}
            unit="°C"
            hint="Penalises large misses more than MAE"
          />
          <StatTile
            label="Test MSE"
            value={metrics ? metrics.test_mse.toFixed(2) : "—"}
            hint="Squared-error loss the network trained on"
          />
          <StatTile
            label="Best Validation MSE"
            value={metrics ? metrics.best_validation_mse.toFixed(2) : "—"}
            hint="Lowest validation loss reached during training"
          />
        </div>
        {arch ? (
          <div className="mt-4 flex flex-wrap gap-2">
            <span className="rounded-full border border-violet/25 bg-violet/10 px-2.5 py-1 text-[11px] font-medium text-lav">
              {arch.layers}
            </span>
            {training ? (
              <>
                <span className="rounded-full border border-border/70 bg-panel-2/50 px-2.5 py-1 text-[11px] text-secondary-foreground">
                  {String(training.optimizer)} · lr {String(training.learning_rate)}
                </span>
                <span className="rounded-full border border-border/70 bg-panel-2/50 px-2.5 py-1 text-[11px] text-secondary-foreground">
                  batch {String(training.batch_size)} · up to {String(training.maximum_epochs)} epochs
                </span>
                <span className="rounded-full border border-border/70 bg-panel-2/50 px-2.5 py-1 text-[11px] text-secondary-foreground">
                  early stopping (patience {String(training.early_stopping_patience)})
                </span>
              </>
            ) : null}
          </div>
        ) : null}
        {modelInfoError ? (
          <p className="mt-3 text-[11px] text-destructive">{modelInfoError}</p>
        ) : null}
      </div>

      {/* ---------- MLflow experiment tracking (real tracking store) ---------- */}
      <div className="rounded-xl border border-border/80 bg-card p-6">
        <div className="mb-1 flex items-center gap-2">
          <FlaskConical className="h-4 w-4 text-fog" aria-hidden />
          <h3 className="text-sm font-semibold text-foreground">MLflow experiment tracking</h3>
        </div>
        {mlflowError ? (
          <p className="mt-3 text-[11px] text-destructive">{mlflowError}</p>
        ) : mlflow === null ? (
          <p className="mt-3 flex items-center gap-2 text-[11px] text-muted-foreground">
            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
            Reading the MLflow tracking store…
          </p>
        ) : !mlflow.available ? (
          <p className="mt-3 text-[11px] text-muted-foreground">{mlflow.message}</p>
        ) : experiment && run ? (
          <div className="mt-4 grid grid-cols-1 gap-6 xl:grid-cols-[1fr_360px]">
            <div>
              <p className="mb-3 text-[11px] text-muted-foreground">
                Per-epoch training and validation MSE, read from the project&apos;s real
                MLflow tracking store — the same values src/train.py logged.
              </p>
              {trainingCurve ? (
                <LineSeriesChart
                  data={trainingCurve}
                  xKey="epoch"
                  height={260}
                  unit=""
                  xFormatter={(v) => `Epoch ${v}`}
                  yFormatter={(v) => v.toFixed(1)}
                  series={[
                    { key: "trainMse", label: "Train MSE", color: "#F59E0B", strokeWidth: 1.8 },
                    { key: "validationMse", label: "Validation MSE", color: "#22B8C7", strokeWidth: 2.2 },
                  ]}
                />
              ) : (
                <p className="text-[11px] text-muted-foreground">
                  No per-epoch metric history found in this run.
                </p>
              )}
            </div>
            <div className="space-y-3">
              <div className="rounded-lg border border-border/60 bg-panel-2/40 p-4">
                <div className="text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
                  Experiment
                </div>
                <div className="mt-1 text-sm font-semibold text-foreground">{experiment.name}</div>
                <div className="mt-0.5 text-[11px] text-muted-foreground">
                  {mlflow.store?.backend ?? "Local tracking store"}
                </div>
              </div>
              <div className="rounded-lg border border-border/60 bg-panel-2/40 p-4">
                <div className="text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
                  Run
                </div>
                <div className="mt-1 text-sm font-semibold text-foreground">{run.run_name}</div>
                <div className="mt-0.5 flex items-center gap-2 text-[11px] text-muted-foreground">
                  <span className="inline-flex items-center gap-1 rounded-full border border-aqua/30 bg-aqua/10 px-2 py-0.5 text-[10px] font-medium text-aqua">
                    <span className="h-1.5 w-1.5 rounded-full bg-aqua" aria-hidden />
                    {run.status}
                  </span>
                  {run.duration_ms != null ? `${(run.duration_ms / 1000).toFixed(0)}s · ` : ""}
                  {trainingCurve ? `${trainingCurve.length} epochs (early stopped)` : ""}
                </div>
              </div>
              {loggedModel ? (
                <div className="rounded-lg border border-border/60 bg-panel-2/40 p-4">
                  <div className="text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
                    Logged model
                  </div>
                  <div className="mt-1 text-sm font-semibold text-foreground">{loggedModel.name}</div>
                  <div className="mt-0.5 text-[11px] text-muted-foreground">
                    mlflow.pytorch · {loggedModel.status}
                  </div>
                </div>
              ) : null}
              {Object.keys(run.params).length > 0 ? (
                <div className="rounded-lg border border-border/60 bg-panel-2/40 p-4">
                  <div className="text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
                    Logged parameters
                  </div>
                  <dl className="mt-2 space-y-1.5">
                    {Object.entries(run.params)
                      .slice(0, 8)
                      .map(([key, value]) => (
                        <div key={key} className="flex items-baseline justify-between gap-3 text-[11px]">
                          <dt className="text-muted-foreground">{key.replace(/_/g, " ")}</dt>
                          <dd className="tabular font-medium text-foreground">{value}</dd>
                        </div>
                      ))}
                  </dl>
                </div>
              ) : null}
            </div>
          </div>
        ) : null}
      </div>
    </SectionBody>
  );
}
