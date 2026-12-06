import type {
  LayoutMode,
  PlaygroundQuestion,
  RepeatMode,
  SystemOneRequestPayload,
  SystemOneResponse,
} from "@/types";

export function parseState(text: string): unknown {
  const trimmed = text.trim();
  if ((trimmed.startsWith("{") && trimmed.endsWith("}")) || (trimmed.startsWith("[") && trimmed.endsWith("]"))) {
    try {
      return JSON.parse(trimmed) as unknown;
    } catch {
      return text;
    }
  }
  return text;
}

export interface PayloadErrorMessages {
  criteriaEmpty: string;
  criteriaInvalid: string;
  questionIdEmpty: string;
  duplicateQuestionId: (id: string) => string;
  escalationThresholdInvalid: string;
}

export function parseCriteria(text: string, messages: PayloadErrorMessages): unknown {
  const trimmed = text.trim();
  if (!trimmed) {
    throw new Error(messages.criteriaEmpty);
  }
  try {
    return JSON.parse(trimmed) as unknown;
  } catch {
    const entries = trimmed
      .split(/[\n,]/)
      .map((entry) => entry.trim())
      .filter(Boolean);
    if (entries.length < 2) {
      throw new Error(messages.criteriaInvalid);
    }
    return entries;
  }
}

export function buildPayload(options: {
  stateText: string;
  questions: PlaygroundQuestion[];
  layout: LayoutMode;
  repeatMode: RepeatMode;
  escalationThreshold: string;
  errorMessages: PayloadErrorMessages;
}): SystemOneRequestPayload {
  const questionMap: SystemOneRequestPayload["questions"] = {};

  for (const question of options.questions) {
    const id = question.id.trim();
    if (!id) {
      throw new Error(options.errorMessages.questionIdEmpty);
    }
    if (Object.prototype.hasOwnProperty.call(questionMap, id)) {
      throw new Error(options.errorMessages.duplicateQuestionId(id));
    }
    const spec: Record<string, unknown> = {
      type: question.type,
      instructions: question.instructions,
    };
    if (question.type !== "noul") {
      spec.criteria = parseCriteria(question.criteriaText, options.errorMessages);
    }
    questionMap[id] = spec;
  }

  const payload: SystemOneRequestPayload = {
    model: "sav-0.8b",
    state: parseState(options.stateText),
    questions: questionMap,
    layout: options.layout,
    repeat_mode: options.repeatMode,
  };

  const threshold = options.escalationThreshold.trim();
  if (threshold) {
    const value = Number(threshold);
    if (!Number.isFinite(value) || value < 0 || value > 1) {
      throw new Error(options.errorMessages.escalationThresholdInvalid);
    }
    payload.escalation_threshold = value;
  }

  return payload;
}

export async function postSystemOne(payload: unknown): Promise<SystemOneResponse> {
  const response = await fetch("/v1/systemone", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const text = await response.text();
  if (!response.ok) {
    let detail = text;
    try {
      const parsed = JSON.parse(text) as { detail?: unknown };
      detail = typeof parsed.detail === "string" ? parsed.detail : text;
    } catch {
      // Keep the original response body.
    }
    throw new Error(`HTTP ${response.status}: ${detail}`);
  }
  return JSON.parse(text) as SystemOneResponse;
}

export function makeCurl(payload: unknown): string {
  const origin = window.location.origin;
  const body = JSON.stringify(payload, null, 2).replace(/'/g, "'\\''");
  return `curl -sS -X POST "${origin}/v1/systemone" \\\n  -H "Content-Type: application/json" \\\n  -d '${body}'`;
}

export function scoreCriteriaLabels(criteriaText: string): Record<string, string> {
  try {
    const parsed = JSON.parse(criteriaText) as unknown;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return {};
    }
    return Object.fromEntries(
      Object.entries(parsed as Record<string, unknown>).map(([key, value]) => [key, String(value)]),
    );
  } catch {
    return {};
  }
}
