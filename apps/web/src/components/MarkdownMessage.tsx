"use client";

import React from "react";

interface MarkdownMessageProps {
  content: string;
  className?: string;
}

function renderInline(text: string): React.ReactNode[] {
  const parts: React.ReactNode[] = [];
  const regex = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;
  let lastIndex = 0;
  let key = 0;
  let match: RegExpExecArray | null;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      parts.push(
        <strong key={key++} className="font-semibold text-[var(--ink-primary)]">
          {token.slice(2, -2)}
        </strong>,
      );
    } else if (token.startsWith("`") && token.endsWith("`")) {
      parts.push(
        <code
          key={key++}
          className="rounded bg-[var(--bg-subtle)] px-1 py-0.5 font-mono text-[12px] text-[var(--ink-primary)]"
        >
          {token.slice(1, -1)}
        </code>,
      );
    } else if (token.startsWith("*") && token.endsWith("*")) {
      parts.push(
        <em key={key++} className="italic">
          {token.slice(1, -1)}
        </em>,
      );
    }
    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }
  return parts;
}

function splitTableRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return trimmed.split("|").map((cell) => cell.trim());
}

function isSeparatorLine(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes("|") && !trimmed.includes("---")) return false;
  return /^\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?$/.test(trimmed);
}

export function MarkdownMessage({ content, className = "" }: MarkdownMessageProps) {
  const lines = (content || "").replace(/\r\n/g, "\n").split("\n");
  const blocks: React.ReactNode[] = [];
  let i = 0;
  let key = 0;

  while (i < lines.length) {
    const rawLine = lines[i];
    const line = rawLine.trim();

    if (!line) {
      i += 1;
      continue;
    }

    // GFM Markdown table
    if (line.includes("|") && i + 1 < lines.length && isSeparatorLine(lines[i + 1])) {
      const headers = splitTableRow(line);
      i += 2; // skip header & separator
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().includes("|")) {
        rows.push(splitTableRow(lines[i]));
        i += 1;
      }
      blocks.push(
        <div
          key={key++}
          className="my-2 overflow-x-auto rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)]"
        >
          <table className="w-full border-collapse text-left text-[13px]">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)]">
                {headers.map((h, idx) => (
                  <th
                    key={idx}
                    className="px-3 py-2 text-[11px] font-semibold uppercase tracking-wide text-[var(--ink-secondary)]"
                  >
                    {renderInline(h)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)]">
              {rows.map((row, rIdx) => (
                <tr key={rIdx} className="transition-colors hover:bg-[var(--bg-hover)]">
                  {headers.map((_, cIdx) => {
                    const cell = row[cIdx] ?? "";
                    const isMono = cell.includes("@");
                    return (
                      <td
                        key={cIdx}
                        className={`px-3 py-2 text-[var(--ink-primary)] ${
                          isMono ? "font-mono text-[12px]" : ""
                        }`}
                      >
                        {renderInline(cell)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    // Bullet list
    if (/^[-*•]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*•]\s+/, ""));
        i += 1;
      }
      blocks.push(
        <ul key={key++} className="my-1.5 list-disc space-y-1 pl-5 text-[14px] leading-[1.6] text-[var(--ink-primary)]">
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item)}</li>
          ))}
        </ul>,
      );
      continue;
    }

    // Numbered list
    if (/^\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ""));
        i += 1;
      }
      blocks.push(
        <ol key={key++} className="my-1.5 list-decimal space-y-1 pl-5 text-[14px] leading-[1.6] text-[var(--ink-primary)]">
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item)}</li>
          ))}
        </ol>,
      );
      continue;
    }

    // Headings
    if (line.startsWith("### ") || line.startsWith("## ") || line.startsWith("# ")) {
      const cleanHeading = line.replace(/^#{1,3}\s+/, "");
      blocks.push(
        <div key={key++} className="mt-2 mb-1 text-[14px] font-semibold text-[var(--ink-primary)]">
          {renderInline(cleanHeading)}
        </div>,
      );
      i += 1;
      continue;
    }

    // Regular paragraph (group adjacent plain text lines)
    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !/^[-*•]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim()) &&
      !(lines[i].includes("|") && i + 1 < lines.length && isSeparatorLine(lines[i + 1]))
    ) {
      paraLines.push(lines[i].trim());
      i += 1;
    }
    blocks.push(
      <p key={key++} className="text-[14px] leading-[1.6] text-[var(--ink-primary)]">
        {renderInline(paraLines.join(" "))}
      </p>,
    );
  }

  return <div className={`space-y-1.5 ${className}`}>{blocks}</div>;
}
