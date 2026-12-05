"use client";

import React, { useMemo, useState } from "react";
import { projectTernaryPoint } from "@/lib/epistemic";
import type { Opinion } from "@/lib/types";

interface TernarySimplexPlotProps {
  opinion: Opinion;
  incumbentOpinion?: Opinion | null;
}

const WIDTH = 250;
const HEIGHT = 188;
const PAD = 26;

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
          title: "Previous belief",
          b: incumbent.normalized.b,
          d: incumbent.normalized.d,
          u: incumbent.normalized.u,
        }
      : {
          title: "Current belief",
          b: primary.normalized.b,
          d: primary.normalized.d,
          u: primary.normalized.u,
        };

  return (
    <div className="rounded-xl border border-[#E5E7EB] bg-[#FAFBFD] p-3.5">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-xs font-semibold text-[#14171C]">
          Confidence Triangle
        </span>
        <span className="font-mono text-xs font-semibold text-[#0F766E] tabular-nums">
          {(projectedP * 100).toFixed(0)}% trusted
        </span>
      </div>

      <div className="flex flex-col items-center">
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          className="w-full max-w-[250px] select-none overflow-visible"
          role="img"
          aria-label="Subjective Logic ternary simplex plot"
        >
          <polygon
            points={`${v.uncertainty.x},${v.uncertainty.y} ${v.disbelief.x},${v.disbelief.y} ${v.belief.x},${v.belief.y}`}
            fill="#FFFFFF"
            stroke="#CBD5E1"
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
              <g key={t} stroke="#F1F5F9" strokeWidth={1}>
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
              <circle
                cx={incumbent.x}
                cy={incumbent.y}
                r={4.5}
                fill="#94A3B8"
                stroke="#FFFFFF"
                strokeWidth={1.5}
              />
            </g>
          ) : null}

          <g
            className="cursor-pointer"
            onMouseEnter={() => setHoveredTarget("primary")}
            onMouseLeave={() => setHoveredTarget(null)}
          >
            <circle cx={primary.x} cy={primary.y} r={9} fill="#0F766E" fillOpacity={0.14} />
            <circle
              cx={primary.x}
              cy={primary.y}
              r={5}
              fill="#0F766E"
              stroke="#FFFFFF"
              strokeWidth={1.5}
            />
          </g>

          <text
            x={v.uncertainty.x}
            y={v.uncertainty.y - 8}
            textAnchor="middle"
            className="fill-[#B45309] text-[10px] font-medium"
          >
            Uncertain
          </text>
          <text
            x={v.disbelief.x - 2}
            y={v.disbelief.y + 14}
            textAnchor="start"
            className="fill-[#B91C1C] text-[10px] font-medium"
          >
            Doubt
          </text>
          <text
            x={v.belief.x + 2}
            y={v.belief.y + 14}
            textAnchor="end"
            className="fill-[#0F766E] text-[10px] font-medium"
          >
            Trusted
          </text>
        </svg>

        <div className="mt-2 grid w-full grid-cols-3 gap-2 text-center font-mono text-[11px] tabular-nums">
          <div className="rounded-lg border border-[#E5E7EB] bg-white px-2 py-1.5">
            <div className="text-[10px] text-[#5B616E]">Belief</div>
            <div className="font-semibold text-[#0F766E]">{(activePoint.b * 100).toFixed(0)}%</div>
          </div>
          <div className="rounded-lg border border-[#E5E7EB] bg-white px-2 py-1.5">
            <div className="text-[10px] text-[#5B616E]">Disbelief</div>
            <div className="font-semibold text-[#B91C1C]">{(activePoint.d * 100).toFixed(0)}%</div>
          </div>
          <div className="rounded-lg border border-[#E5E7EB] bg-white px-2 py-1.5">
            <div className="text-[10px] text-[#5B616E]">Uncertain</div>
            <div className="font-semibold text-[#B45309]">{(activePoint.u * 100).toFixed(0)}%</div>
          </div>
        </div>
      </div>
    </div>
  );
}
