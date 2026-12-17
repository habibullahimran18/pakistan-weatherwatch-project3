/**
 * GET /api/ml/model-info — server-side proxy to the Project 3 PyTorch ML
 * service. Exposes the trained neural network's architecture (15 → 64 → 32 → 1),
 * training configuration, real evaluation metrics from reports/ml_evaluation.json
 * and the dataset split — nothing is hardcoded in the dashboard.
 */

import { NextResponse } from "next/server";

const P3_ML_SERVICE_URL = (
  process.env.ML_API_URL ?? "http://localhost:8006"
).replace(/\/+$/, "");

export async function GET() {
  try {
    const response = await fetch(`${P3_ML_SERVICE_URL}/model-info`, { cache: "no-store" });
    const payload = await response.json().catch(() => null);
    return NextResponse.json(payload ?? { error: "ML service returned an unreadable response." }, {
      status: response.status,
    });
  } catch (error) {
    console.error("[api/ml/model-info]", error);
    const reason = error instanceof Error ? error.message : String(error);
    return NextResponse.json(
      {
        error: `Failed to reach the Project 3 PyTorch ML service at ${P3_ML_SERVICE_URL} (${reason}).`,
      },
      { status: 503 }
    );
  }
}
