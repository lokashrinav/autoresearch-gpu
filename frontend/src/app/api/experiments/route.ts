import { NextResponse } from "next/server";
import { readFileSync, existsSync } from "fs";
import { join } from "path";

export const dynamic = "force-dynamic";

export async function GET() {
  const root = join(process.cwd(), "..");

  const experimentsPath = join(root, "experiments.json");
  const experiments = existsSync(experimentsPath)
    ? JSON.parse(readFileSync(experimentsPath, "utf-8"))
    : [];

  const knowledgePath = join(root, "knowledge.json");
  const knowledge = existsSync(knowledgePath)
    ? JSON.parse(readFileSync(knowledgePath, "utf-8"))
    : [];

  const kernelPath = join(root, "test_kernel.cu");
  const bestKernel = existsSync(kernelPath)
    ? readFileSync(kernelPath, "utf-8")
    : "";

  return NextResponse.json({ experiments, knowledge, bestKernel });
}
