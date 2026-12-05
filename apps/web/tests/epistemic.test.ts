import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import type * as EpistemicMod from "../src/lib/epistemic";

const require = createRequire(import.meta.url);
const epistemic = require("../src/lib/epistemic.ts") as typeof EpistemicMod;

describe("epistemic UI helpers", () => {
  it("maps every ClaimStatus to distinct semantic palette metadata", () => {
    const statuses = [
      "ACTIVE",
      "SUPERSEDED",
      "MODIFIED",
      "STALE_DEPENDENCY",
      "DISPUTED",
      "REJECTED",
    ] as const;

    for (const status of statuses) {
      const meta = epistemic.getStatusMeta(status);
      assert.ok(meta.color.startsWith("#"), `missing hex color for ${status}`);
      assert.ok(meta.label.length > 0);
      assert.ok(meta.badgeClass.length > 0);
    }
    assert.notEqual(
      epistemic.getStatusMeta("ACTIVE").color,
      epistemic.getStatusMeta("STALE_DEPENDENCY").color,
    );
    assert.notEqual(
      epistemic.getStatusMeta("DISPUTED").color,
      epistemic.getStatusMeta("REJECTED").color,
    );
  });

  it("projects subjective logic (b, d, u) onto equilateral simplex vertices and interior", () => {
    const geom = epistemic.getSimplexGeometry(260, 220, 24);
    const pureBelief = epistemic.projectTernaryPoint({ b: 1, d: 0, u: 0 }, 260, 220, 24);
    const pureDisbelief = epistemic.projectTernaryPoint({ b: 0, d: 1, u: 0 }, 260, 220, 24);
    const pureUncertainty = epistemic.projectTernaryPoint({ b: 0, d: 0, u: 1 }, 260, 220, 24);
    const balanced = epistemic.projectTernaryPoint({ b: 0.5, d: 0.25, u: 0.25 }, 260, 220, 24);

    assert.ok(Math.abs(pureBelief.x - geom.belief.x) < 1e-6);
    assert.ok(Math.abs(pureBelief.y - geom.belief.y) < 1e-6);
    assert.ok(Math.abs(pureDisbelief.x - geom.disbelief.x) < 1e-6);
    assert.ok(Math.abs(pureDisbelief.y - geom.disbelief.y) < 1e-6);
    assert.ok(Math.abs(pureUncertainty.x - geom.uncertainty.x) < 1e-6);
    assert.ok(Math.abs(pureUncertainty.y - geom.uncertainty.y) < 1e-6);
    assert.ok(balanced.x > geom.disbelief.x && balanced.x < geom.belief.x);
    assert.ok(balanced.y > geom.uncertainty.y && balanced.y < geom.belief.y);
  });

  it("extracts 5-term dominance waterfall from decision scorecard", () => {
    const waterfall = epistemic.extractDominanceWaterfall({
      decision_id: "dec_1",
      episode_id: "ep_1",
      incoming_claim_id: "clm_new",
      target_claim_ids: ["clm_old"],
      action: "REPLACE",
      relation_label: "TEMPORAL_SUCCESSION",
      margin: 0.42,
      incoming_score: 0.85,
      incumbent_score: 0.43,
      scorecard: {
        challenger_breakdown: {
          total: 0.85,
          authority: 0.35,
          corroboration: 0.12,
          recency: 0.2,
          specificity: 0.08,
          cue: 0.1,
        },
        incumbent_breakdown: {
          total: 0.43,
          authority: 0.25,
          corroboration: 0.1,
          recency: 0.05,
          specificity: 0.03,
          cue: 0.0,
        },
        gates: { triggered: null },
      },
      rationale: "Newer authoritative runtime version supersedes prior state.",
      json_patch: null,
      affected_claim_ids: ["clm_old"],
      classifier_tier: "L0_SYMBOLIC",
      created_at: "2026-08-18T12:00:00Z",
    });

    assert.equal(waterfall.terms.length, 5);
    assert.equal(waterfall.terms[0].key, "authority");
    assert.equal(waterfall.terms[0].challenger, 0.35);
    assert.equal(waterfall.terms[0].incumbent, 0.25);
    assert.ok(Math.abs(waterfall.margin - 0.42) < 1e-6);
  });

  it("parses context frame key=value strings and JSON safely", () => {
    assert.deepEqual(epistemic.parseContextFrameInput("env=prod, region = EU , * "), {
      env: "prod",
      region: "eu",
    });
    assert.deepEqual(
      epistemic.parseContextFrameInput('{"Domain":"Personal","Context":"intl_travel"}'),
      { domain: "personal", context: "intl_travel" },
    );
    assert.deepEqual(epistemic.parseContextFrameInput(""), {});
  });

  it("computes dynamic bi-temporal bounds and blast-radius highlights without hardcoding", () => {
    const nodes = [
      {
        id: "clm_a",
        claim_id: "clm_a",
        predicate: "runs_runtime",
        object_value: "3.12",
        surface_text: "Server A runs Python 3.12",
        status: "ACTIVE" as const,
        jtms_label: "IN" as const,
        opinion: { b: 0.85, d: 0.05, u: 0.1, a: 0.5 },
        projected_probability: 0.9,
        context_frame: { env: "prod" },
        t_valid_start: "2026-08-01T09:00:00Z",
        t_valid_end: null,
        t_tx_start: "2026-08-01T09:00:00Z",
        t_tx_end: null,
        authority_tier: "T1_SYSTEM_OF_RECORD" as const,
        primary_source_id: "cmdb",
        is_grounded_premise: true,
        epistemic_debt: 0,
        visible_at_view: true,
        json_patch_from: null,
        qualifiers: {},
      },
      {
        id: "clm_b",
        claim_id: "clm_b",
        predicate: "release_cleared",
        object_value: true,
        surface_text: "Checkout v4.2 cleared",
        status: "ACTIVE" as const,
        jtms_label: "IN" as const,
        opinion: { b: 0.8, d: 0.05, u: 0.15, a: 0.5 },
        projected_probability: 0.875,
        context_frame: { env: "prod" },
        t_valid_start: "2026-08-18T10:00:00Z",
        t_valid_end: null,
        t_tx_start: "2026-09-05T12:00:00Z",
        t_tx_end: null,
        authority_tier: "T1_SYSTEM_OF_RECORD" as const,
        primary_source_id: "cmdb",
        is_grounded_premise: false,
        epistemic_debt: 0,
        visible_at_view: true,
        json_patch_from: null,
        qualifiers: {},
      },
    ];
    const edges = [
      {
        id: "e1",
        src_id: "clm_b",
        dst_id: "clm_a",
        edge_type: "DEPENDS_ON",
        properties: { rule_type: "DERIVED" },
      },
    ];

    const bounds = epistemic.computeTimeWindowBounds(nodes);
    assert.ok(bounds.minMs <= Date.parse("2026-08-01T09:00:00Z"));
    assert.ok(bounds.maxMs >= Date.parse("2026-09-05T12:00:00Z"));
    assert.ok(bounds.markers.length >= 2);

    const dag = epistemic.buildBlastRadiusGraph(nodes, edges, "clm_a", {
      hypothetical_flip_out: ["clm_a"],
      impacted_ids: ["clm_b"],
      transitions: {
        clm_b: { from_status: "ACTIVE", to_status: "STALE_DEPENDENCY" },
      },
      delta_prob: { clm_b: -0.375 },
      justification_paths: { clm_b: ["clm_a", "clm_b"] },
    });

    const nodeA = dag.nodes.find((n) => n.id === "clm_a");
    const nodeB = dag.nodes.find((n) => n.id === "clm_b");
    assert.equal(nodeA?.isSeed, true);
    assert.equal(nodeB?.isImpacted, true);
    assert.equal(nodeB?.deltaProb, -0.375);
    assert.equal(dag.edges.length, 1);
  });

  it("builds clean graph query URLs without undefined parameters", () => {
    assert.equal(
      epistemic.buildGraphPath({
        t_valid: "2026-08-19T15:00:00Z",
        t_tx: "2026-09-01T12:00:00Z",
        include_history: true,
      }),
      "/v1/graph?t_valid=2026-08-19T15%3A00%3A00Z&t_tx=2026-09-01T12%3A00%3A00Z&include_history=true",
    );
    assert.equal(epistemic.buildGraphPath({}), "/v1/graph");
  });

  it("formats structured object values and context scopes cleanly without [object Object]", () => {
    const formatted = epistemic.formatClaimValue({
      date: "2026-08-21",
      time: "20:00",
      venue: "Indiranagar",
    });
    assert.ok(formatted.includes("Indiranagar"));
    assert.ok(!formatted.includes("[object Object]"));
    assert.equal(epistemic.formatContextFrameLabel({ env: "prod", region: "eu" }), "env=prod · region=eu");
    assert.equal(epistemic.formatContextFrameLabel({}), "Global");
  });
});
