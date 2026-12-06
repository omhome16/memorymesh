"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Play,
  RotateCcw,
  Search,
  Send,
  ShieldAlert,
  Sparkles,
  Wrench,
} from "lucide-react";
import type { ChatMessage, ChatToolCall } from "@/lib/types";

interface ChatPanelProps {
  messages: ChatMessage[];
  sending: boolean;
  storyPlaying: boolean;
  storyIndex: number;
  totalStoryTurns: number;
  onStartStory: () => void;
  onNextStoryTurn: () => void;
  onResetAll: () => void;
  onSendMessage: (payload: {
    message: string;
    sourceId: string;
    authorityTier: string;
    contextFrame: Record<string, string>;
  }) => Promise<void>;
  onSelectClaim: (claimId: string) => void;
}

const PERSONA_OPTIONS = [
  {
    id: "founder",
    label: "Founder (Verified)",
    sourceId: "founder",
    authorityTier: "T2_OWNER_OR_EXEC",
  },
  {
    id: "ops",
    label: "System Record (CMDB)",
    sourceId: "cmdb",
    authorityTier: "T1_SYSTEM_OF_RECORD",
  },
  {
    id: "chat",
    label: "Team Chat (Lower Trust)",
    sourceId: "slack_member",
    authorityTier: "T3_TEAM_OR_CHAT",
  },
  {
    id: "external",
    label: "External Webhook (Untrusted)",
    sourceId: "external_webhook",
    authorityTier: "T4_UNVERIFIED_EXTERNAL",
  },
] as const;

const SCOPE_CHIPS: { label: string; value: Record<string, string> }[] = [
  { label: "Auto / Global", value: {} },
  { label: "Prod", value: { env: "prod" } },
  { label: "Staging", value: { env: "staging" } },
  { label: "Personal", value: { domain: "personal" } },
];

const SUGGESTED_PROMPTS = [
  "What Python runtime is Server A running in prod vs staging?",
  "We upgraded Server B in prod to Python 3.12.",
  "Resolve the EU Service log retention conflict in favor of 180 days.",
];

const TOOL_LABELS: Record<string, string> = {
  save_memory: "Save & Verify Memory",
  search_memory: "Search Verified Memory",
  check_impact: "Check Downstream Impact",
  resolve_conflict: "Resolve Conflict",
  compare_rag: "Compare vs Naive RAG",
  time_travel_check: "Time-Travel Check",
};

function toolStatusBadge(status: ChatToolCall["status"]): string {
  switch (status) {
    case "blocked":
      return "border-rose-500/30 bg-rose-500/10 text-rose-600 dark:text-rose-400";
    case "alert":
      return "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300";
    default:
      return "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300";
  }
}

function ToolCallItem({ tc }: { tc: ChatToolCall }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-xs transition">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left"
      >
        <div className="flex min-w-0 items-center gap-2">
          <Wrench className="h-3.5 w-3.5 shrink-0 text-[var(--accent-primary)]" />
          <span className="font-medium text-[var(--ink-primary)]">
            {TOOL_LABELS[tc.tool_name] ?? tc.tool_name}
          </span>
          <span className="truncate text-[var(--ink-secondary)]">{tc.summary}</span>
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          {tc.latency_ms > 0 ? (
            <span className="font-mono text-[10px] text-[var(--ink-muted)] tabular-nums">
              {Math.round(tc.latency_ms)}ms
            </span>
          ) : null}
          <span className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${toolStatusBadge(tc.status)}`}>
            {tc.status === "blocked" ? "Blocked" : tc.status === "alert" ? "Alert" : "Done"}
          </span>
          {open ? (
            <ChevronDown className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
          )}
        </div>
      </button>

      {open ? (
        <div className="space-y-1.5 border-t border-[var(--border-hairline)] px-3 py-2 font-mono text-[11px] text-[var(--ink-secondary)]">
          <div>
            <span className="text-[var(--ink-muted)]">Input: </span>
            {JSON.stringify(tc.arguments)}
          </div>
          {tc.result && Object.keys(tc.result).length > 0 ? (
            <div>
              <span className="text-[var(--ink-muted)]">Result: </span>
              {JSON.stringify(tc.result)}
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

export function ChatPanel({
  messages,
  sending,
  storyPlaying,
  storyIndex,
  totalStoryTurns,
  onStartStory,
  onNextStoryTurn,
  onResetAll,
  onSendMessage,
  onSelectClaim,
}: ChatPanelProps) {
  const [draft, setDraft] = useState("");
  const [personaId, setPersonaId] = useState<string>("founder");
  const [scopeIndex, setScopeIndex] = useState<number>(0);
  const scrollEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, sending]);

  const persona = PERSONA_OPTIONS.find((p) => p.id === personaId) ?? PERSONA_OPTIONS[0];
  const scope = SCOPE_CHIPS[scopeIndex] ?? SCOPE_CHIPS[0];

  async function submitText(text: string) {
    const clean = text.trim();
    if (!clean || sending) return;
    setDraft("");
    await onSendMessage({
      message: clean,
      sourceId: persona.sourceId,
      authorityTier: persona.authorityTier,
      contextFrame: scope.value,
    });
  }

  return (
    <section
      aria-label="Multi-turn AI Companion Chat"
      className="flex h-full min-h-[460px] flex-col overflow-hidden rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] shadow-sm"
    >
      {/* Top Chat Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-4 py-2.5">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-[var(--accent-soft)] text-[var(--accent-primary)]">
            <Sparkles className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
              Memory Companion Chat
            </h2>
            <p className="text-[11px] text-[var(--ink-muted)]">
              Multi-turn conversation with live tool calls &amp; graph updates
            </p>
          </div>
        </div>

        <div className="flex items-center gap-1.5">
          {storyIndex < totalStoryTurns ? (
            <button
              type="button"
              disabled={sending}
              onClick={storyIndex === 0 ? onStartStory : onNextStoryTurn}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent-primary)] px-2.5 py-1.5 text-xs font-medium text-white transition hover:opacity-90 disabled:opacity-40"
            >
              <Play className="h-3 w-3" />
              {storyPlaying
                ? "Playing..."
                : storyIndex === 0
                  ? "Play 7-Turn Demo"
                  : `Next Turn (${storyIndex}/${totalStoryTurns})`}
            </button>
          ) : (
            <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-700 dark:text-emerald-300">
              All 7 Turns Complete
            </span>
          )}
          <button
            type="button"
            disabled={sending}
            onClick={onResetAll}
            title="Reset conversation and memory graph"
            className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--ink-secondary)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)] disabled:opacity-40"
          >
            <RotateCcw className="h-3 w-3" />
            Reset
          </button>
        </div>
      </div>

      {/* Scrollable Message Thread */}
      <div className="flex-1 space-y-4 overflow-y-auto px-4 py-4">
        {messages.length === 0 ? (
          <div className="mx-auto flex h-full max-w-md flex-col items-center justify-center py-8 text-center">
            <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--accent-primary)]">
              <Sparkles className="h-5 w-5" />
            </div>
            <h3 className="font-display text-2xl text-[var(--ink-primary)]">
              Talk to an AI with real memory rules
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-[var(--ink-secondary)]">
              Watch every turn update the graph on the right, block fake rumors or prompt injections,
              flag at-risk dependencies, and prove zero stale leaks compared to standard RAG.
            </p>
            <div className="mt-5 flex flex-wrap justify-center gap-2">
              <button
                type="button"
                onClick={onStartStory}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--accent-primary)] px-4 py-2 text-xs font-medium text-white shadow-sm transition hover:opacity-90"
              >
                <Play className="h-3.5 w-3.5" />
                Play Multi-Turn Demo
              </button>
              <button
                type="button"
                onClick={onNextStoryTurn}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3.5 py-2 text-xs font-medium text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)]"
              >
                Step Turn 1
              </button>
            </div>
            <div className="mt-5 w-full space-y-1.5 text-left">
              <div className="text-[11px] font-medium text-[var(--ink-muted)]">
                Or ask / test directly:
              </div>
              {SUGGESTED_PROMPTS.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => void submitText(q)}
                  className="flex w-full items-center gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-2 text-left text-xs text-[var(--ink-secondary)] transition hover:border-[var(--accent-primary)]/40 hover:text-[var(--ink-primary)]"
                >
                  <Search className="h-3.5 w-3.5 shrink-0 text-[var(--accent-primary)]" />
                  <span>{q}</span>
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => {
            const isUser = msg.role === "user";
            return (
              <div
                key={msg.id}
                className={`flex flex-col ${isUser ? "items-end" : "items-start"}`}
              >
                <div className="mb-1 flex items-center gap-2 px-1 text-[11px] text-[var(--ink-muted)]">
                  <span className="font-medium text-[var(--ink-secondary)]">
                    {isUser ? msg.senderLabel || "You" : "MemoryMesh Assistant"}
                  </span>
                  {msg.authorityLabel ? <span>· {msg.authorityLabel}</span> : null}
                  {msg.turnLabel ? (
                    <span className="rounded-full bg-[var(--bg-subtle)] px-2 py-0.5 text-[10px]">
                      {msg.turnLabel}
                    </span>
                  ) : null}
                </div>

                {isUser ? (
                  <div className="max-w-[88%] rounded-2xl rounded-tr-sm bg-[var(--accent-primary)] px-4 py-2.5 text-sm leading-relaxed text-white shadow-sm">
                    {msg.content}
                  </div>
                ) : (
                  <div className="w-full max-w-[94%] space-y-2">
                    {msg.toolCalls && msg.toolCalls.length > 0 ? (
                      <div className="space-y-1.5">
                        {msg.toolCalls.map((tc) => (
                          <ToolCallItem key={tc.id} tc={tc} />
                        ))}
                      </div>
                    ) : null}

                    <div className="rounded-2xl rounded-tl-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4 py-3 text-sm leading-relaxed text-[var(--ink-primary)]">
                      {msg.content}
                      {msg.highlightedIds && msg.highlightedIds.length > 0 ? (
                        <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-[var(--border-hairline)] pt-2">
                          <span className="text-[11px] text-[var(--ink-muted)]">
                            Touched on graph:
                          </span>
                          {msg.highlightedIds.slice(0, 4).map((cid, idx) => (
                            <button
                              key={cid}
                              type="button"
                              onClick={() => onSelectClaim(cid)}
                              className="rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 font-mono text-[10px] text-[var(--accent-primary)] transition hover:border-[var(--accent-primary)]"
                            >
                              Node #{idx + 1}
                            </button>
                          ))}
                        </div>
                      ) : null}
                    </div>
                  </div>
                )}
              </div>
            );
          })
        )}

        {sending ? (
          <div className="flex items-start">
            <div className="inline-flex items-center gap-2 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3.5 py-2 text-xs text-[var(--ink-secondary)]">
              <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--accent-primary)]" />
              Running tools &amp; updating live graph...
            </div>
          </div>
        ) : null}

        <div ref={scrollEndRef} />
      </div>

      {/* Bottom Sticky Multi-Turn Composer */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void submitText(draft);
        }}
        className="space-y-2 border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-3"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <label className="flex items-center gap-1.5 text-[var(--ink-secondary)]">
            <ShieldAlert className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
            <span>Speak as:</span>
            <select
              value={personaId}
              onChange={(e) => setPersonaId(e.target.value)}
              aria-label="Message sender role"
              className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-xs font-medium text-[var(--ink-primary)] outline-none focus:border-[var(--accent-primary)]"
            >
              {PERSONA_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>

          <div className="flex items-center gap-1">
            {SCOPE_CHIPS.map((chip, idx) => (
              <button
                key={chip.label}
                type="button"
                onClick={() => setScopeIndex(idx)}
                className={`rounded-full px-2 py-0.5 text-[10px] font-medium transition ${
                  scopeIndex === idx
                    ? "bg-[var(--ink-primary)] text-[var(--bg-surface)]"
                    : "bg-[var(--bg-subtle)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {chip.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex gap-2">
          <input
            type="text"
            value={draft}
            disabled={sending}
            onChange={(e) => setDraft(e.target.value)}
            placeholder="Tell MemoryMesh a new update, rumor, or ask a question..."
            aria-label="Chat message input"
            className="flex-1 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3.5 py-2 text-sm text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] outline-none focus:border-[var(--accent-primary)] disabled:opacity-60"
          />
          <button
            type="submit"
            disabled={sending || !draft.trim()}
            aria-label="Send message"
            className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--accent-primary)] px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-40"
          >
            <Send className="h-3.5 w-3.5" />
            Send
          </button>
        </div>
      </form>
    </section>
  );
}
