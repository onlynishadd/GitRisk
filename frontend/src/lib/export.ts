import type { FileRisk, RiskLevel } from "../api/types";

const LEVEL_LABELS: Record<RiskLevel, string> = {
  high: "High",
  medium: "Medium",
  low: "Low",
};

export function escapeCsvCell(value: string | number): string {
  const text = String(value);
  if (/[",\r\n]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

export function escapeMarkdownCell(value: string): string {
  return value.replace(/\r?\n/g, " ").replace(/\|/g, "\\|").replace(/`/g, "'");
}

export function buildCsvExport(
  files: readonly FileRisk[],
  repoSlug: string,
  trainedAt: string | null,
): string {
  const header = "rank,file,percentile,level,repo,date";
  const dateVal = trainedAt ?? "";
  const rows = files.map((file) =>
    [
      escapeCsvCell(file.rank),
      escapeCsvCell(file.file_path),
      escapeCsvCell(file.risk_percentile.toFixed(1)),
      escapeCsvCell(LEVEL_LABELS[file.risk_level]),
      escapeCsvCell(repoSlug),
      escapeCsvCell(dateVal),
    ].join(","),
  );
  return [header, ...rows].join("\n");
}

export function buildMarkdownExport(
  files: readonly FileRisk[],
  repoSlug: string,
  modelName: string | null,
  trainedAt: string | null,
  limit = 20,
): string {
  const topFiles = files.slice(0, Math.max(0, limit));
  const lines: string[] = [`## ${repoSlug} Defect Risk Ranking`];

  const metaParts: string[] = [];
  if (modelName) {
    metaParts.push(`Model: ${modelName}`);
  }
  if (trainedAt) {
    metaParts.push(`Trained: ${trainedAt}`);
  }
  if (metaParts.length > 0) {
    lines.push("", metaParts.join(", "));
  }

  lines.push(
    "",
    "| Rank | File | Percentile | Level |",
    "| ---: | --- | ---: | --- |",
  );

  for (const file of topFiles) {
    lines.push(
      `| ${file.rank} | \`${escapeMarkdownCell(file.file_path)}\` | ${file.risk_percentile.toFixed(1)}% | ${LEVEL_LABELS[file.risk_level]} |`,
    );
  }

  lines.push("");
  if (files.length > topFiles.length) {
    lines.push(`Showing top ${topFiles.length} of ${files.length} files.`);
  } else {
    lines.push(`Total: ${files.length} files.`);
  }
  return lines.join("\n");
}

export function triggerCsvDownload(filename: string, csvContent: string): void {
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.style.display = "none";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 1000);
}

export async function copyTextToClipboard(text: string): Promise<boolean> {
  if (
    typeof navigator !== "undefined" &&
    navigator.clipboard &&
    typeof navigator.clipboard.writeText === "function"
  ) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand fallback below.
    }
  }
  try {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.left = "-9999px";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(area);
    return ok;
  } catch {
    return false;
  }
}
