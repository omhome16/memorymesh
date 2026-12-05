"use client";

import React, { useMemo, useState } from "react";
import { projectTernaryPoint } from "@/lib/epistemic";
import type { Opinion } from "@/lib/types";

interface TernarySimplexPlotProps {
  opinion: Opinion;
  incumbentOpinion?: Opinion | null;
  label?: string;
}

const WIDTH = 264;
const HEIGHT = 212;
const PAD = 28;

export function TernarySimplexPlot({
  opinion,
  incumbentOpinion,
  label = "Subjective Logic Simplex",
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
          title: "Incumbent Opinion",
          b: incumbent.normalized.b,
          d: incumbent.normalized.d,
          u: incumbent.normalized.u,
          a: incumbentOpinion.a,
        }
      : {
          title: "Selected Claim Opinion",
          b: primary.normalized.b,
          d: primary.normalized.d,
          u: primary.normalized.u,
          a: opinion.a,
        };

  return (
    <div className="rounded-xl border border-slate-800/90 bg-[#0b1220] p-3">
      <div className="mb-2 flex items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          {label}
        </span>
        <span className="rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-[11px] font-semibold text-cyan-300 tabular-nums">
          P(ω) = {(projectedP * 100).toFixed(1)}%
        </span>
      </div>

      <div className="flex flex-col items-center">
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          className="w-full max-w-[264px] select-none overflow-visible"
          role="img"
          aria-label="Subjective Logic ternary simplex plot"
        >
          <defs>
            <linearGradient id="simplexGrad" x1="0%" y1="100%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#ef4444" stopOpacity="0.12" />
              <stop offset="50%" stopColor="#f59e0b" stopOpacity="0.08" />
              <stop offset="100%" stopColor="#22d3ee" stopOpacity="0.14" />
            </linearGradient>
          </defs>

          {/* Simplex triangle body */}
          <polygon
            points={`${v.uncertainty.x},${v.uncertainty.y} ${v.disbelief.x},${v.disbelief.y} ${v.belief.x},${v.belief.y}`}
            fill="url(#simplexGrad)"
            stroke="#334155"
            strokeWidth={1.5}
          />

          {/* Barycentric grid lines */}
          {gridLevels.map((t) => {
            const uLeft = lerp(v.disbelief, v.uncertainty, t);
            const uRight = lerp(v.belief, v.uncertainty, t);
            const bTop = lerp(v.uncertainty, v.belief, t);
            const bBottom = lerp(v.disbelief, v.belief, t);
            const dTop = lerp(v.uncertainty, v.disbelief, t);
            const dBottom = lerp(v.belief, v.disbelief, t);
            return (
              <g key={t} stroke="#1e293b" strokeWidth={0.9} strokeDasharray="3 3">
                <line x1={uLeft.x} y1={uLeft.y} x2={uRight.x} y2={uRight.y} />
                <line x1={bTop.x} y1={bTop.y} x2={bBottom.x} y2={bBottom.y} />
                <line x1={dTop.x} y1={dTop.y} x2={dBottom.x} y2={dBottom.y} />
              </g>
            );
          })}

          {/* Base rate projection guide along b-d axis */}
          <line
            x1={primary.x}
            y1={primary.y}
            x2={
              v.disbelief.x +
              (v.belief.x - v.disbelief.x) * (primary.normalized.b + opinion.a * primary.normalized.u)
            }
            y2={v.belief.y}
            stroke="#22d3ee"
            strokeOpacity={0.45}
            strokeWidth={1}
            strokeDasharray="2 2"
          />

          {/* Incumbent point comparison */}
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
                stroke="#94a3b8"
                strokeWidth={1}
                strokeDasharray="3 2"
              />
              <circle
                cx={incumbent.x}
                cy={incumbent.y}
                r={5}
                fill="#475569"
                stroke="#cbd5e1"
                strokeWidth={1.5}
              />
            </g>
          ) : null}

          {/* Active Claim point */}
          <g
            className="cursor-pointer"
            onMouseEnter={() => setHoveredTarget("primary")}
            onMouseLeave={() => setHoveredTarget(null)}
          >
            <circle
              cx={primary.x}
              cy={primary.y}
              r={10}
              fill="#22d3ee"
              fillOpacity={0.18}
            />
            <circle
              cx={primary.x}
              cy={primary.y}
              r={5.5}
              fill="#22d3ee"
              stroke="#070b12"
              strokeWidth={1.5}
            />
          </g>

          {/* Vertex Labels */}
          <text
            x={v.uncertainty.x}
            y={v.uncertainty.y - 10}
            textAnchor="middle"
            className="fill-amber-300 text-[10px] font-semibold"
          >
            Uncertainty (u=1)
          </text>
          <text
            x={v.disbelief.x - 4}
            y={v.disbelief.y + 15}
            textAnchor="start"
            className="fill-rose-300 text-[10px] font-semibold"
          >
            Disbelief (d=1)
          </text>
          <text
            x={v.belief.x + 4}
            y={v.belief.y + 15}
            textAnchor="end"
            className="fill-cyan-300 text-[10px] font-semibold"
          >
            Belief (b=1)
          </text>
        </svg>

        <div className="mt-2 grid w-full grid-cols-4 gap-1.5 text-center font-mono text-[11px] tabular-nums">
          <div className="rounded-md border border-cyan-500/25 bg-cyan-500/10 px-1.5 py-1">
            <div className="text-[9px] uppercase text-cyan-300/80">b (Belief)</div>
            <div className="font-semibold text-cyan-200">{activePoint.b.toFixed(3)}</div>
          </div>
          <div className="rounded-md border border-rose-500/25 bg-rose-500/10 px-1.5 py-1">
            <div className="text-[9px] uppercase text-rose-300/80">d (Disb)</div>
            <div className="font-semibold text-rose-200">{activePoint.d.toFixed(3)}</div>
          </div>
          <div className="rounded-md border border-amber-500/25 bg-amber-500/10 px-1.5 py-1">
            <div className="text-[9px] uppercase text-amber-300/80">u (Uncert)</div>
            <div className="font-semibold text-amber-200">{activePoint.u.toFixed(3)}</div>
          </div>
          <div className="rounded-md border border-slate-700 bg-slate-800/70 px-1.5 py-1">
            <div className="text-[9px] uppercase text-slate-400">a (Prior)</div>
            <div className="font-semibold text-slate-200">{activePoint.a.toFixed(2)}</div>
          </div>
        </div>

        {incumbent ? (
          <div className="mt-1.5 flex w-full items-center justify-between text-[10px] text-slate-400">
            <span>{activePoint.title}</span>
            <span className="flex items-center gap-2">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-cyan-400" /> Selected
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-slate-400" /> Incumbent
              </span>
            </span>
          </div>
        ) : null}
      </div>
    </div>
  );
}
