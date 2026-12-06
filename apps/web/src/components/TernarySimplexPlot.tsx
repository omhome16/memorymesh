"use client";

import React, { useMemo, useState } from "react";
import { projectTernaryPoint } from "@/lib/epistemic";
import type { Opinion } from "@/lib/types";

interface TernarySimplexPlotProps {
  opinion: Opinion;
  incumbentOpinion?: Opinion | null;
}

const WIDTH = 240;
const HEIGHT = 176;
const PAD = 24;

export function TernarySimplexPlot({
  opinion,
  incumbentOpinion,
}: TernarySimplexPlotProps) {
  const [hoveredTarget, setHoveredTarget] = useState<"primary" | "incumbent" | null>(null);

  const primary = useMemo(
    () => projectTernaryPoint(opinion, WIDTH, HEIGHT, PAD),
    [opinion],
  );
  const incumbent = useMemo(
    () => (incumbentOpinion ? projectTernaryPoint(incumbentOpinion, WIDTH, HEIGHT, PAD) : null),
    [incumbentOpinion],
  );

  const projectedP =
    typeof opinion.projected_probability === "number"
      ? opinion.projected_probability
      : opinion.b + opinion.a * opinion.u;

  const v = primary.vertices;
  const gridLevels = [0.25, 0.5, 0.75];

  const lerp = (p1: { x: number; y: number }, p2: { x: number; y: number }, t: number) => ({
    x: p1.x + (p2.x - p1.x) * t,
    y: p1.y + (p2.y - p1.y) * t,
  });

  const activePoint =
    hoveredTarget === "incumbent" && incumbent && incumbentOpinion
      ? {
          b: incumbent.normalized.b,
          d: incumbent.normalized.d,
          u: incumbent.normalized.u,
        }
      : {
          b: primary.normalized.b,
          d: primary.normalized.d,
          u: primary.normalized.u,
        };

  return (
    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-hover)] p-3">
      <div className="mb-1.5 flex items-center justify-between">
        <span className="text-xs font-semibold text-[var(--ink-primary)]">Trust Triangle</span>
        <span className="font-mono text-xs font-semibold text-[var(--truth-emerald)] tabular-nums">
          {(projectedP * 100).toFixed(0)}% trusted
        </span>
      </div>

      <div className="flex flex-col items-center">
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          className="w-full max-w-[230px] select-none overflow-visible"
          role="img"
          aria-label="Trust calibration triangle"
        >
          <polygon
            points={`${v.uncertainty.x},${v.uncertainty.y} ${v.disbelief.x},${v.disbelief.y} ${v.belief.x},${v.belief.y}`}
            fill="var(--bg-surface)"
            stroke="var(--border-hairline)"
            strokeWidth={1.25}
          />

          {gridLevels.map((t) => {
            const uLeft = lerp(v.disbelief, v.uncertainty, t);
            const uRight = lerp(v.belief, v.uncertainty, t);
            const bTop = lerp(v.uncertainty, v.belief, t);
            const bBottom = lerp(v.disbelief, v.belief, t);
            const dTop = lerp(v.uncertainty, v.disbelief, t);
            const dBottom = lerp(v.belief, v.disbelief, t);
            return (
              <g key={t} stroke="var(--border-hairline)" strokeOpacity={0.6} strokeWidth={0.9}>
                <line x1={uLeft.x} y1={uLeft.y} x2={uRight.x} y2={uRight.y} />
                <line x1={bTop.x} y1={bTop.y} x2={bBottom.x} y2={bBottom.y} />
                <line x1={dTop.x} y1={dTop.y} x2={dBottom.x} y2={dBottom.y} />
              </g>
            );
          })}

          {incumbent ? (
            <g
              className="cursor-pointer"
              onMouseEnter={() => setHoveredTarget("incumbent")}
              onMouseLeave={() => setHoveredTarget(null)}
            >
              <line
                x1={incumbent.x}
                y1={incumbent.y}
                x2={primary.x}
                y2={primary.y}
                stroke="#94A3B8"
                strokeWidth={1}
                strokeDasharray="3 2"
              />
              <circle cx={incumbent.x} cy={incumbent.y} r={4} fill="#94A3B8" stroke="var(--bg-surface)" strokeWidth={1.5} />
            </g>
          ) : null}

          <g
            className="cursor-pointer"
            onMouseEnter={() => setHoveredTarget("primary")}
            onMouseLeave={() => setHoveredTarget(null)}
          >
            <circle cx={primary.x} cy={primary.y} r={8} fill="#10B981" fillOpacity={0.18} />
            <circle cx={primary.x} cy={primary.y} r={4.5} fill="#10B981" stroke="var(--bg-surface)" strokeWidth={1.5} />
          </g>

          <text x={v.uncertainty.x} y={v.uncertainty.y - 7} textAnchor="middle" className="fill-amber-600 dark:fill-amber-400 text-[9.5px] font-medium">
            Uncertain
          </text>
          <text x={v.disbelief.x - 2} y={v.disbelief.y + 13} textAnchor="start" className="fill-rose-600 dark:fill-rose-400 text-[9.5px] font-medium">
            Doubt
          </text>
          <text x={v.belief.x + 2} y={v.belief.y + 13} textAnchor="end" className="fill-emerald-700 dark:fill-emerald-400 text-[9.5px] font-medium">
            Trusted
          </text>
        </svg>

        <div className="mt-1.5 grid w-full grid-cols-3 gap-1.5 text-center font-mono text-[11px] tabular-nums">
          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1">
            <div className="text-[9px] text-[var(--ink-muted)]">Belief</div>
            <div className="font-semibold text-[var(--truth-emerald)]">{(activePoint.b * 100).toFixed(0)}%</div>
          </div>
          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1">
            <div className="text-[9px] text-[var(--ink-muted)]">Doubt</div>
            <div className="font-semibold text-rose-600 dark:text-rose-400">{(activePoint.d * 100).toFixed(0)}%</div>
          </div>
          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1">
            <div className="text-[9px] text-[var(--ink-muted)]">Uncertain</div>
            <div className="font-semibold text-amber-600 dark:text-amber-400">{(activePoint.u * 100).toFixed(0)}%</div>
          </div>
        </div>
      </div>
    </div>
  );
}
