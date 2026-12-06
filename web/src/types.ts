export type Locale = "en" | "ja";
export type QuestionType = "noul" | "choice" | "score";
export type LayoutMode = "header" | "decider";
export type RepeatMode = "auto" | "never" | "always" | "echo";

export interface PlaygroundQuestion {
  id: string;
  type: QuestionType;
  instructions: string;
  criteriaText: string;
}

export interface Preset {
  label: Record<Locale, string>;
  description: Record<Locale, string>;
  state: string;
  questions: PlaygroundQuestion[];
}

export interface NoulAnswer {
  type: "noul";
  noul: number;
  probabilities: Record<string, number>;
}

export interface ChoiceAnswer {
  type: "choice";
  choice: string;
  probabilities: Record<string, number>;
  confidence: number;
}

export interface ScoreAnswer {
  type: "score";
  score: number;
  probabilities: Record<string, number>;
  values: Record<string, number>;
  confidence: number;
}

export type Answer = NoulAnswer | ChoiceAnswer | ScoreAnswer;

export interface UsageInfo {
  input_tokens?: number;
  questions?: number;
  repeated?: boolean;
  latency_ms?: number;
  attention_mode?: string;
  escalated_questions?: string[] | null;
  cascade_threshold?: number | null;
  fast_latency_ms?: number | null;
  heavy_latency_ms?: number | null;
}

export interface SystemOneResponse {
  model: string;
  answers: Record<string, Answer>;
  usage: UsageInfo;
}

export interface SystemOneRequestPayload {
  model: string;
  state: unknown;
  questions: Record<string, Record<string, unknown>>;
  layout: LayoutMode;
  repeat_mode: RepeatMode;
  escalation_threshold?: number;
}

export interface BatchRow {
  index: number;
  ok: boolean;
  latencyMs: number;
  message: string;
  response?: SystemOneResponse;
}

export interface HealthStatus {
  online: boolean;
  backend: string;
  latencyMs: number | null;
}
