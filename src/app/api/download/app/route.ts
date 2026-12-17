/**
 * GET /api/download/app — serves the packaged Project 3 web application zip
 * with an explicit Content-Disposition: attachment header so browsers and
 * preview gateways reliably trigger a file download instead of navigation.
 *
 * The zip contains the full corrected web app: the Next.js dashboard source
 * (with the PyTorch + MLflow integration) and mini-services/p3-ml (the ML
 * service with the real trained model, preprocessor and MLflow tracking store).
 */

import { NextResponse } from "next/server";
import { readFile } from "fs/promises";
import path from "path";

const FILE_NAME = "pakistan-weatherwatch-project3-webapp.zip";

export async function GET() {
  try {
    const filePath = path.join(process.cwd(), "public", FILE_NAME);
    const data = await readFile(filePath);
    return new NextResponse(new Uint8Array(data), {
      status: 200,
      headers: {
        "Content-Type": "application/zip",
        "Content-Disposition": `attachment; filename="${FILE_NAME}"`,
        "Content-Length": String(data.length),
        "Cache-Control": "no-store",
      },
    });
  } catch (error) {
    console.error("[api/download/app]", error);
    return NextResponse.json(
      { error: "The application package is not available on the server." },
      { status: 503 }
    );
  }
}
