import { AlertCircle, CheckCircle2, CircleDashed } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import type { PlaygroundCopy } from "@/lib/i18n";
import { cn } from "@/lib/utils";
import { scoreCriteriaLabels } from "@/lib/payload";
import type { Answer, BatchRow, PlaygroundQuestion, SystemOneResponse } from "@/types";

interface DecisionViewProps {
  response: SystemOneResponse | null;
  error: string | null;
  isRunning: boolean;
  batchMode: boolean;
  batchRows: BatchRow[];
  questions: PlaygroundQuestion[];
  copy: PlaygroundCopy;
}

function formatPercent(value: number): string {
  return `${(Math.max(0, Math.min(1, value)) * 100).toFixed(1)}%`;
}

function ProbabilityBar({ label, value, best }: { label: string; value: number; best: boolean }) {
  const width = Math.max(1.5, Math.max(0, Math.min(1, value)) * 100);
  return (
    <div className="grid grid-cols-[minmax(74px,128px)_minmax(0,1fr)_52px] items-center gap-3 font-mono text-xs">
      <span
        className={cn("truncate", best ? "font-medium text-foreground" : "text-muted-foreground")}
        title={label}
      >
        {label}
      </span>
      <div className="h-2 overflow-hidden rounded-full bg-stone-200 dark:bg-stone-800">
        <div
          className={cn(
            "h-full origin-left animate-bar-in rounded-full transition-[width] duration-300 ease-out",
            best ? "bg-[#111111] dark:bg-stone-100" : "bg-[#D6D3D1] dark:bg-stone-600",
          )}
          style={{ width: `${width}%` }}
        />
      </div>
      <span className={cn("text-right tabular-nums", best ? "font-medium text-foreground" : "text-muted-foreground")}>
        {formatPercent(value)}
      </span>
    </div>
  );
}

function answerHeadline(answer: Answer, copy: PlaygroundCopy): { value: string; detail: string } {
  if (answer.type === "noul") {
    const yesProbability = answer.noul;
    const isYes = yesProbability >= 0.5;
    return {
      value: isYes ? copy.yes : copy.no,
      detail: `${formatPercent(isYes ? yesProbability : 1 - yesProbability)} ${copy.confidence}`,
    };
  }
  if (answer.type === "choice") {
    return {
      value: answer.choice,
      detail: `${formatPercent(answer.confidence ?? answer.probabilities[answer.choice] ?? 0)} ${copy.confidence}`,
    };
  }
  const maxValue = Math.max(...Object.values(answer.values ?? {}));
  return {
    value: Number.isFinite(maxValue) ? `${answer.score.toFixed(2)} / ${maxValue}` : answer.score.toFixed(2),
    detail: copy.expectedScore,
  };
}

function AnswerCard({
  id,
  answer,
  escalated,
  question,
  copy,
}: {
  id: string;
  answer: Answer;
  escalated: boolean;
  question?: PlaygroundQuestion;
  copy: PlaygroundCopy;
}) {
  const headline = answerHeadline(answer, copy);
  const entries = Object.entries(answer.probabilities ?? {}).sort((a, b) => b[1] - a[1]);
  const bestKey = entries[0]?.[0];
  const scoreLabels = question ? scoreCriteriaLabels(question.criteriaText) : {};

  return (
    <article className="animate-fade-up rounded-lg border border-border bg-card p-4 shadow-sm">
      <div className="mb-3 flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className="font-mono text-xs font-semibold text-foreground">{id}</span>
            {escalated ? (
              <Badge variant="secondary" className="h-5 px-2 font-mono text-[10px] uppercase tracking-wide">
                {copy.escalated}
              </Badge>
            ) : null}
          </div>
          {question?.instructions ? (
            <p className="mt-1 truncate text-xs text-muted-foreground" title={question.instructions}>
              {question.instructions}
            </p>
          ) : null}
        </div>
        <Badge variant="outline" className="h-5 shrink-0 px-2 font-mono text-[10px] font-medium text-muted-foreground">
          {answer.type}
        </Badge>
      </div>

      <div className="mb-4 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <div className="max-w-full truncate text-[30px] font-semibold leading-none tracking-[-0.035em] tabular-nums">
          {headline.value}
        </div>
        <div className="font-mono text-xs text-muted-foreground tabular-nums">{headline.detail}</div>
      </div>

      <div className="space-y-2.5">
        {entries.map(([key, value]) => {
          const label = answer.type === "score" && scoreLabels[key] ? `${key} · ${scoreLabels[key]}` : key;
          return <ProbabilityBar key={key} label={label} value={value} best={key === bestKey} />;
        })}
      </div>
    </article>
  );
}

function EmptyState({ copy }: { copy: PlaygroundCopy }) {
  return (
    <div className="flex min-h-[280px] flex-col items-center justify-center rounded-lg border border-dashed border-border bg-muted/20 px-6 text-center">
      <CircleDashed className="mb-3 h-5 w-5 text-muted-foreground" />
      <div className="text-sm font-medium text-foreground">{copy.noDecisionYet}</div>
      <p className="mt-1 max-w-[280px] text-xs leading-5 text-muted-foreground">
        {copy.emptyDecisionHelp}
      </p>
    </div>
  );
}

function BatchResults({ rows, copy }: { rows: BatchRow[]; copy: PlaygroundCopy }) {
  if (!rows.length) {
    return (
      <div className="flex min-h-[280px] flex-col items-center justify-center rounded-lg border border-dashed border-border bg-muted/20 px-6 text-center">
        <CircleDashed className="mb-3 h-5 w-5 text-muted-foreground" />
        <div className="text-sm font-medium text-foreground">{copy.noBatchResults}</div>
        <p className="mt-1 max-w-[280px] text-xs leading-5 text-muted-foreground">
          {copy.emptyBatchHelp}
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-2">
      {rows.map((row) => (
        <div
          key={`${row.index}-${row.message}`}
          className="flex items-center justify-between gap-3 rounded-lg border border-border bg-card px-3 py-2.5 font-mono text-xs shadow-sm"
        >
          <div className="flex min-w-0 items-center gap-2">
            {row.ok ? (
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-stone-700 dark:text-stone-300" />
            ) : (
              <AlertCircle className="h-3.5 w-3.5 shrink-0 text-destructive" />
            )}
            <span className={cn("truncate", row.ok ? "text-foreground" : "text-destructive")}>{row.message}</span>
          </div>
          <span className="shrink-0 text-muted-foreground tabular-nums">{row.latencyMs.toFixed(1)} ms</span>
        </div>
      ))}
    </div>
  );
}

export function DecisionView({ response, error, isRunning, batchMode, batchRows, questions, copy }: DecisionViewProps) {
  if (batchMode) {
    return <BatchResults rows={batchRows} copy={copy} />;
  }
  if (error) {
    return (
      <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700 dark:border-red-900/60 dark:bg-red-950/30 dark:text-red-300">
        <div className="mb-1 flex items-center gap-2 font-medium">
          <AlertCircle className="h-4 w-4" />
          {copy.requestFailed}
        </div>
        <pre className="whitespace-pre-wrap break-words font-mono text-xs leading-5">{error}</pre>
      </div>
    );
  }
  if (!response) {
    return isRunning ? (
      <div className="flex min-h-[280px] items-center justify-center rounded-lg border border-dashed border-border text-sm text-muted-foreground">
        {copy.evaluatingLocally}
      </div>
    ) : (
      <EmptyState copy={copy} />
    );
  }

  const escalated = new Set(response.usage?.escalated_questions ?? []);
  const entries = Object.entries(response.answers ?? {});
  if (!entries.length) {
    return <EmptyState copy={copy} />;
  }

  return (
    <div className="space-y-3">
      {entries.map(([id, answer]) => (
        <AnswerCard
          key={id}
          id={id}
          answer={answer}
          escalated={escalated.has(id)}
          question={questions.find((question) => question.id === id)}
          copy={copy}
        />
      ))}
    </div>
  );
}
