"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowUp,
  Ban,
  Check,
  ChevronDown,
  ChevronRight,
  MessageCircle,
  RotateCcw,
} from "lucide-react";
import type { ChatMessage, ChatToolCall } from "@/lib/types";
import { MarkdownMessage } from "@/components/MarkdownMessage";
import { getActionMeta } from "@/lib/epistemic";

interface ChatPanelProps {
  messages: ChatMessage[];
  sending: boolean;
  hasClaims: boolean;
  onResetAll: () => void;
  onSendMessage: (payload: {
    message: string;
    sourceId: string;
    authorityTier: string;
    contextFrame: Record<string, string>;
  }) => Promise<void>;
}

const SOURCE_OPTIONS = [
  {
    id: "direct",
    label: "Direct message",
    sourceId: "user",
    authorityTier: "T2_OWNER_OR_EXEC",
  },
  {
    id: "verified_system",
    label: "Verified record",
    sourceId: "system_record",
    authorityTier: "T1_SYSTEM_OF_RECORD",
  },
  {
    id: "team_chat",
    label: "Team chat (unverified)",
    sourceId: "team_chat",
    authorityTier: "T3_TEAM_OR_CHAT",
  },
  {
    id: "external",
    label: "External link (untrusted)",
    sourceId: "external_link",
    authorityTier: "T4_UNVERIFIED_EXTERNAL",
  },
] as const;

const TOOL_LABELS: Record<string, string> = {
  save_memory: "Save memory",
  search_memory: "Search memory",
  check_impact: "Check impact",
  resolve_conflict: "Resolve conflict",
  compare_rag: "Compare vs RAG",
  time_travel_check: "Check past date",
};

function ToolGlyph({ status }: { status: ChatToolCall["status"] }) {
  if (status === "blocked") {
    return <Ban className="h-3.5 w-3.5 shrink-0 text-rose-500" />;
  }
  if (status === "alert") {
    return <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-500" />;
  }
  return <Check className="h-3.5 w-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" />;
}

function ToolCallRow({ tc }: { tc: ChatToolCall }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] text-xs transition-colors duration-150">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between gap-3 px-3 py-2 text-left hover:bg-[var(--bg-hover)]"
      >
        <div className="flex min-w-0 items-center gap-2">
          <ToolGlyph status={tc.status} />
          <span className="shrink-0 font-medium text-[var(--ink-primary)]">
            {TOOL_LABELS[tc.tool_name] ?? tc.tool_name}
          </span>
          <span className="truncate text-[var(--ink-secondary)]">{tc.summary}</span>
        </div>
        <div className="flex shrink-0 items-center gap-2 text-[var(--ink-muted)]">
          {tc.latency_ms > 0 ? (
            <span className="font-mono text-[11px] tabular-nums">
              {Math.round(tc.latency_ms)} ms
            </span>
          ) : null}
          {open ? (
            <ChevronDown className="h-3.5 w-3.5" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" />
          )}
        </div>
      </button>

      {open ? (
        <div className="space-y-1 border-t border-[var(--border-hairline)] px-3 py-2 font-mono text-[11px] leading-relaxed text-[var(--ink-secondary)]">
          <div>
            <span className="text-[var(--ink-muted)]">Input </span>
            {JSON.stringify(tc.arguments)}
          </div>
          {tc.result && Object.keys(tc.result).length > 0 ? (
            <div>
              <span className="text-[var(--ink-muted)]">Output </span>
              {JSON.stringify(tc.result)}
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

function MemoryTraceDisclosure({ toolCalls }: { toolCalls: ChatToolCall[] }) {
  const [traceOpen, setTraceOpen] = useState(false);

  const primary = toolCalls[0];
  const toolTitles = Array.from(
    new Set(toolCalls.map((tc) => TOOL_LABELS[tc.tool_name] ?? tc.tool_name)),
  ).join(" · ");

  const rawActions = toolCalls.flatMap((tc) => {
    const acts = (tc.result as { actions?: unknown })?.actions;
    return Array.isArray(acts) ? acts.map((a) => String(a)) : [];
  });
  const totalClaims = toolCalls.reduce((acc, tc) => {
    const cls = (tc.result as { claims?: unknown })?.claims;
    return acc + (Array.isArray(cls) ? cls.length : 0);
  }, 0);
  const totalLatencyMs = Math.round(
    toolCalls.reduce((acc, tc) => acc + Number(tc.latency_ms || 0), 0),
  );

  const primaryAction = rawActions[0];
  const actionMeta =
    primaryAction && ["ADD", "REPLACE", "MODIFY", "COEXIST", "REJECT", "DISPUTED"].includes(primaryAction)
      ? getActionMeta(primaryAction as Parameters<typeof getActionMeta>[0])
      : null;

  return (
    <div className="pt-1">
      <button
        type="button"
        onClick={() => setTraceOpen((v) => !v)}
        aria-expanded={traceOpen}
        className="inline-flex max-w-full flex-wrap items-center gap-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2.5 py-1 text-[11px] text-[var(--ink-secondary)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
      >
        <ToolGlyph status={primary.status} />
        <span className="font-medium text-[var(--ink-primary)]">Memory trace</span>
        <span className="text-[var(--ink-muted)]">·</span>
        <span>{toolTitles}</span>
        {actionMeta ? (
          <span className={`rounded border px-1.5 py-0.2 text-[10px] font-medium ${actionMeta.badgeClass}`}>
            {actionMeta.label}
          </span>
        ) : null}
        {totalClaims > 0 ? (
          <span className="text-[var(--ink-muted)]">
            {totalClaims} {totalClaims === 1 ? "claim" : "claims"}
          </span>
        ) : null}
        {totalLatencyMs > 0 ? (
          <span className="font-mono text-[10px] text-[var(--ink-muted)] tabular-nums">
            {totalLatencyMs} ms
          </span>
        ) : null}
        {traceOpen ? (
          <ChevronDown className="h-3 w-3 text-[var(--ink-muted)]" />
        ) : (
          <ChevronRight className="h-3 w-3 text-[var(--ink-muted)]" />
        )}
      </button>

      {traceOpen ? (
        <div className="mt-2 space-y-1.5">
          {toolCalls.map((tc) => (
            <ToolCallRow key={tc.id} tc={tc} />
          ))}
        </div>
      ) : null}
    </div>
  );
}

export function ChatPanel({
  messages,
  sending,
  hasClaims,
  onResetAll,
  onSendMessage,
}: ChatPanelProps) {
  const [draft, setDraft] = useState("");
  const [sourceOptionId, setSourceOptionId] = useState<string>("direct");
  const scrollEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, sending]);

  const sourceOpt =
    SOURCE_OPTIONS.find((s) => s.id === sourceOptionId) ?? SOURCE_OPTIONS[0];

  async function submitText(text: string) {
    const clean = text.trim();
    if (!clean || sending) return;
    setDraft("");
    await onSendMessage({
      message: clean,
      sourceId: sourceOpt.sourceId,
      authorityTier: sourceOpt.authorityTier,
      contextFrame: {},
    });
  }

  return (
    <section
      aria-label="Conversation"
      className="flex h-full min-h-0 flex-col bg-[var(--bg-surface)]"
    >
      <div className="workbench-panel-header">
        <h2 className="workbench-panel-title flex items-center gap-2">
          <MessageCircle className="h-5 w-5 text-[var(--accent-primary)]" aria-hidden="true" /> Conversation
        </h2>

        {messages.length > 0 || hasClaims ? (
          <button
            type="button"
            disabled={sending}
            onClick={onResetAll}
            className="workbench-status"
          >
            <RotateCcw className="h-3 w-3" />
            Reset
          </button>
        ) : null}
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-5 sm:px-5" role="log" aria-label="Messages" aria-live="off">
        <div className="mx-auto flex min-h-full max-w-[640px] flex-col">
          {messages.length === 0 ? (
            <div className="my-auto py-8">
              <h3 className="workbench-panel-title">
                {hasClaims ? "Ask about a saved memory" : "Blank memory workspace."}
              </h3>
              <p className="mt-3 max-w-md text-sm leading-relaxed text-[var(--ink-secondary)]">
                {hasClaims ? "Saved claims are available in the graph." :
                  "Save a fact, then tell MemoryMesh what changed. The graph keeps the earlier decision available to inspect."}
              </p>
              {!hasClaims && !sending && (
                <button
                  type="button"
                  className="mt-4 rounded-lg border border-[var(--border-hairline)] px-3 py-2 text-sm text-[var(--accent-primary)] hover:bg-[var(--accent-soft)]"
                  onClick={() => setDraft("Remember that I live in Austin.")}
                >
                  Try “Remember that I live in Austin.”
                </button>
              )}
            </div>
          ) : (
            <div className="space-y-6">
              {messages.map((msg) => {
                const isUser = msg.role === "user";
                if (isUser) {
                  return (
                    <div key={msg.id} className="flex flex-col items-end gap-1">
                      {msg.authorityLabel ? (
                        <span className="text-[11px] text-[var(--ink-muted)]">
                          {msg.authorityLabel}
                        </span>
                      ) : null}
                      <div className="max-w-[91%] whitespace-pre-line rounded-xl border border-[var(--border-hairline)] bg-[var(--accent-soft)] px-4 py-3 text-[15px] leading-relaxed break-words">
                        {msg.content}
                      </div>
                    </div>
                  );
                }

                return (
                  <div key={msg.id} className="space-y-2">
                    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4 py-3 break-words">
                      {msg.streaming && !msg.content ? (
                        <div className="flex items-center gap-2 text-xs text-[var(--ink-muted)]">
                          <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[var(--ink-primary)]" />
                          <span role="status">Checking memory…</span>
                        </div>
                      ) : (
                        <>
                          <MarkdownMessage content={msg.content} />
                          {msg.streaming ? (
                            <span className="mt-1 inline-block h-3.5 w-1.5 animate-pulse rounded-sm bg-[var(--ink-primary)] align-middle" />
                          ) : null}
                        </>
                      )}
                    </div>

                    {msg.toolCalls && msg.toolCalls.length > 0 ? (
                      <MemoryTraceDisclosure toolCalls={msg.toolCalls} />
                    ) : null}
                  </div>
                );
              })}

              {sending && !messages[messages.length - 1]?.streaming ? (
                <div className="flex items-center gap-2 text-xs text-[var(--ink-muted)]">
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[var(--ink-primary)]" />
                  <span role="status">Checking memory…</span>
                </div>
              ) : null}
              <div ref={scrollEndRef} />
            </div>
          )}
        </div>
      </div>

      {/* Minimal Docked Composer */}
      <div className="shrink-0 border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] px-5 py-3">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void submitText(draft);
          }}
          className="mx-auto max-w-[640px] rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 transition-colors focus-within:border-[var(--ink-secondary)]"
        >
          <textarea
            rows={2}
            value={draft}
            disabled={sending}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                void submitText(draft);
              }
            }}
            placeholder="Message MemoryMesh…"
            aria-label="Chat message input"
            className="block w-full resize-y bg-transparent px-1 py-1 text-[15px] text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] outline-none disabled:opacity-50"
          />

          <div className="mt-2 flex items-center justify-between gap-2">
            <label className="flex min-w-0 items-center gap-1.5 text-xs text-[var(--ink-secondary)]">
              <span>Source</span>
              <select
                value={sourceOptionId}
                onChange={(e) => setSourceOptionId(e.target.value)}
                aria-label="Message sender role"
                className="max-w-full cursor-pointer rounded-md bg-[var(--bg-surface)] px-1.5 py-2 text-xs font-medium text-[var(--ink-primary)]"
              >
                {SOURCE_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>

            <button
              type="submit"
              disabled={sending || !draft.trim()}
              aria-label="Send message"
              className="workbench-primary shrink-0"
            >
              <ArrowUp className="h-3.5 w-3.5" />
              Send
            </button>
          </div>
        </form>
      </div>
    </section>
  );
}
