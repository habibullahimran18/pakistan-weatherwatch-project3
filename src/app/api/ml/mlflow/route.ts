/**
 * GET /api/ml/mlflow — server-side proxy to the Project 3 PyTorch ML service,
 * which reads the REAL MLflow tracking store (mlflow.db + mlruns/) produced by
 * src/train.py. Returns experiments, runs, params, metrics and per-epoch
 * metric history (train_mse / validation_mse). Never fabricates runs.
 */

import { NextResponse } from "next/server";

const P3_ML_SERVICE_URL = (
  process.env.ML_API_URL ?? "http://localhost:8006"
).replace(/\/+$/, "");

export async function GET() {
  try {
    const response = await fetch(`${P3_ML_SERVICE_URL}/mlflow`, { cache: "no-store" });
    const payload = await response.json().catch(() => null);
    return NextResponse.json(payload ?? { error: "ML service returned an unreadable response." }, {
      status: response.status,
    });
  } catch (error) {
    console.error("[api/ml/mlflow]", error);
    const reason = error instanceof Error ? error.message : String(error);
    return NextResponse.json(
      {
        error: `Failed to reach the Project 3 PyTorch ML service at ${P3_ML_SERVICE_URL} (${reason}).`,
      },
      { status: 503 }
    );
  }
}
