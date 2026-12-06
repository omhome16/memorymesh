"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowUp,
  Ban,
  Check,
  ChevronDown,
  ChevronRight,
  RotateCcw,
} from "lucide-react";
import type { ChatMessage, ChatToolCall } from "@/lib/types";

interface ChatPanelProps {
  messages: ChatMessage[];
  sending: boolean;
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

export function ChatPanel({
  messages,
  sending,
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
      {/* Flush 44px Panel Header */}
      <div className="flex h-11 shrink-0 items-center justify-between border-b border-[var(--border-hairline)] px-5">
        <h2 className="text-[13px] font-medium tracking-[-0.01em] text-[var(--ink-primary)]">
          Conversation
        </h2>

        {messages.length > 0 ? (
          <button
            type="button"
            disabled={sending}
            onClick={onResetAll}
            className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs text-[var(--ink-secondary)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)] disabled:opacity-40"
          >
            <RotateCcw className="h-3 w-3" />
            Reset
          </button>
        ) : null}
      </div>

      {/* Message Stream */}
      <div className="flex-1 overflow-y-auto px-5 py-6">
        <div className="mx-auto flex min-h-full max-w-[640px] flex-col">
          {messages.length === 0 ? (
            <div className="my-auto py-8">
              <h1 className="text-xl font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
                Blank memory workspace.
              </h1>
              <p className="mt-2 max-w-md text-[13px] leading-[1.6] text-[var(--ink-secondary)]">
                Nothing is preloaded. Send your first message below to save facts, ask questions,
                or test rumors and conflicting updates live against the graph.
              </p>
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
                      <div className="max-w-[84%] whitespace-pre-line rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4 py-2.5 text-[14px] leading-[1.55] text-[var(--ink-primary)]">
                        {msg.content}
                      </div>
                    </div>
                  );
                }

                return (
                  <div key={msg.id} className="space-y-2.5">
                    {msg.toolCalls && msg.toolCalls.length > 0 ? (
                      <div className="space-y-1.5">
                        {msg.toolCalls.map((tc) => (
                          <ToolCallRow key={tc.id} tc={tc} />
                        ))}
                      </div>
                    ) : null}

                    <p className="text-[14px] leading-[1.6] text-[var(--ink-primary)]">
                      {msg.content}
                    </p>
                  </div>
                );
              })}

              {sending ? (
                <div className="flex items-center gap-2 text-xs text-[var(--ink-muted)]">
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[var(--ink-primary)]" />
                  <span>Thinking…</span>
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
          <input
            type="text"
            value={draft}
            disabled={sending}
            onChange={(e) => setDraft(e.target.value)}
            placeholder="Message MemoryMesh…"
            aria-label="Chat message input"
            className="w-full bg-transparent text-[14px] text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] outline-none disabled:opacity-50"
          />

          <div className="mt-2 flex items-center justify-between gap-2">
            <label className="flex items-center gap-1.5 text-[11px] text-[var(--ink-muted)]">
              <span>Source</span>
              <select
                value={sourceOptionId}
                onChange={(e) => setSourceOptionId(e.target.value)}
                aria-label="Message sender role"
                className="cursor-pointer bg-transparent text-[11px] font-medium text-[var(--ink-secondary)] outline-none hover:text-[var(--ink-primary)]"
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
              className="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-[var(--ink-primary)] text-[var(--bg-surface)] transition hover:opacity-85 disabled:opacity-30"
            >
              <ArrowUp className="h-3.5 w-3.5" />
            </button>
          </div>
        </form>
      </div>
    </section>
  );
}
