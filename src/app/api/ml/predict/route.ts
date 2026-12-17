/**
 * POST /api/ml/predict — server-side proxy to the Project 3 PyTorch ML service
 * (mini-services/p3-ml), which loads the trained PyTorch neural network
 * (models/weather_pytorch_model.pth) and the scikit-learn preprocessor
 * (models/weather_preprocessor.joblib) exactly as trained in src/train.py.
 *
 * Target resolution order:
 *   1. ML_API_URL   (server-side env override)
 *   2. http://localhost:8006 (local Project 3 ML service)
 */

import { NextRequest, NextResponse } from "next/server";

const P3_ML_SERVICE_URL = (
  process.env.ML_API_URL ?? "http://localhost:8006"
).replace(/\/+$/, "");

export async function POST(request: NextRequest) {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: "Request body must be valid JSON." }, { status: 400 });
  }

  try {
    const response = await fetch(`${P3_ML_SERVICE_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      cache: "no-store",
    });

    const payload = await response.json().catch(() => null);
    return NextResponse.json(payload ?? { error: "ML service returned an unreadable response." }, {
      status: response.status,
    });
  } catch (error) {
    console.error("[api/ml/predict]", error);
    const reason = error instanceof Error ? error.message : String(error);
    return NextResponse.json(
      {
        error:
          `Failed to reach the Project 3 PyTorch ML service at ${P3_ML_SERVICE_URL} (${reason}). ` +
          `Start it with: python index.py (inside mini-services/p3-ml), or set ML_API_URL.`,
      },
      { status: 503 }
    );
  }
}
