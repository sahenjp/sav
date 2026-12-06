import type { Locale } from "@/types";

export interface PlaygroundCopy {
  pageTitle: string;
  headerSubtitle: string;
  languageLabel: string;
  themeLabel: string;
  githubLabel: string;
  huggingFaceLabel: string;
  heroTitle: string;
  heroSubtitle: string;
  presets: string;
  request: string;
  settings: string;
  runSettings: string;
  settingsDescription: string;
  layout: string;
  repeat: string;
  escalationThreshold: string;
  thresholdHelp: string;
  batchJsonl: string;
  batchDescription: string;
  requestsPerLine: string;
  state: string;
  stateCount: (count: number) => string;
  statePlaceholder: string;
  questions: string;
  add: string;
  questionId: string;
  questionType: string;
  removeQuestion: (id: string) => string;
  questionInstructions: string;
  questionInstructionsPlaceholder: string;
  questionCriteria: string;
  questionCriteriaPlaceholder: string;
  connecting: string;
  offline: string;
  criteriaEmpty: string;
  criteriaInvalid: string;
  questionIdEmpty: string;
  duplicateQuestionId: (id: string) => string;
  escalationThresholdInvalid: string;
  statusReady: string;
  statusEvaluating: string;
  runBatch: string;
  run: string;
  decision: string;
  copy: string;
  copied: string;
  noDecisionYet: string;
  emptyDecisionHelp: string;
  noBatchResults: string;
  emptyBatchHelp: string;
  requestFailed: string;
  evaluatingLocally: string;
  escalated: string;
  confidence: string;
  expectedScore: string;
  yes: string;
  no: string;
  latency: string;
  tokens: string;
  model: string;
  batchEmpty: string;
  batchOk: (count: number) => string;
  invalidRequest: string;
  addOneJsonRequest: string;
  invalidFirstJsonlRow: (message: string) => string;
}

export const COPY: Record<Locale, PlaygroundCopy> = {
  en: {
    pageTitle: "Sav-0.8B Local Playground",
    headerSubtitle: "/ playground",
    languageLabel: "Switch language",
    themeLabel: "Toggle theme",
    githubLabel: "Sav on GitHub",
    huggingFaceLabel: "Sav on Hugging Face",
    heroTitle: "Typed decisions in one forward pass.",
    heroSubtitle: "Calibrated probabilities for noul, choice, and score. Local GGUF, zero text generation.",
    presets: "Presets",
    request: "Request",
    settings: "Settings",
    runSettings: "Run settings",
    settingsDescription: "Request shape stays visible here; the canvas remains focused on state and questions.",
    layout: "Layout",
    repeat: "Repeat",
    escalationThreshold: "Escalation threshold",
    thresholdHelp: "Empty inherits the server cascade policy.",
    batchJsonl: "Batch JSONL",
    batchDescription: "Run one request per line.",
    requestsPerLine: "1 request / line",
    state: "State",
    stateCount: (count) => `${count} chars`,
    statePlaceholder: "Enter text or JSON state to evaluate",
    questions: "Questions",
    add: "Add",
    questionId: "Question id",
    questionType: "Question type",
    removeQuestion: (id) => `Remove ${id || "question"}`,
    questionInstructions: "Question instructions",
    questionInstructionsPlaceholder: "What should Sav decide?",
    questionCriteria: "Question criteria",
    questionCriteriaPlaceholder: '{"0":"low","1":"high"}',
    connecting: "connecting",
    offline: "offline",
    criteriaEmpty: "Criteria cannot be empty for choice and score questions",
    criteriaInvalid: "Criteria needs valid JSON or at least two comma-separated options",
    questionIdEmpty: "Question ids must be non-empty",
    duplicateQuestionId: (id) => `Duplicate question id: ${id}`,
    escalationThresholdInvalid: "Escalation threshold must be a number between 0 and 1",
    statusReady: "ready",
    statusEvaluating: "evaluating…",
    runBatch: "Run batch",
    run: "Run",
    decision: "Decision",
    copy: "Copy",
    copied: "Copied",
    noDecisionYet: "No decision yet",
    emptyDecisionHelp: "Choose a preset or press Run to evaluate the current request in one pass.",
    noBatchResults: "No batch results",
    emptyBatchHelp: "Add JSONL rows on the left, then run the batch.",
    requestFailed: "Request failed",
    evaluatingLocally: "Evaluating locally…",
    escalated: "Escalated",
    confidence: "confidence",
    expectedScore: "expected score",
    yes: "Yes",
    no: "No",
    latency: "Latency",
    tokens: "Tokens",
    model: "Model",
    batchEmpty: "Batch JSONL is empty",
    batchOk: (count) => `ok · ${count} answers`,
    invalidRequest: "Invalid request",
    addOneJsonRequest: "# Add one JSON request per line",
    invalidFirstJsonlRow: (message) => `# Invalid first JSONL row: ${message}`,
  },
  ja: {
    pageTitle: "Sav-0.8B ローカルプレイグラウンド",
    headerSubtitle: "/ プレイグラウンド",
    languageLabel: "言語を切り替え",
    themeLabel: "テーマを切り替え",
    githubLabel: "GitHubでSavを開く",
    huggingFaceLabel: "Hugging FaceでSavを開く",
    heroTitle: "1回のフォワードパスで、型付き判断を。",
    heroSubtitle: "noul / choice / score の較正済み確率をローカル GGUF で高速出力。テキスト生成は行いません。",
    presets: "プリセット",
    request: "リクエスト",
    settings: "設定",
    runSettings: "実行設定",
    settingsDescription: "リクエスト設定はここにまとめ、入力画面は state と questions に集中させます。",
    layout: "レイアウト",
    repeat: "繰り返し",
    escalationThreshold: "エスカレーション閾値",
    thresholdHelp: "空欄ならサーバーのカスケードポリシーを使います。",
    batchJsonl: "バッチ JSONL",
    batchDescription: "1行につき1件のリクエストを実行します。",
    requestsPerLine: "1件 / 行",
    state: "状態",
    stateCount: (count) => `${count}文字`,
    statePlaceholder: "評価するテキストまたはJSON stateを入力",
    questions: "質問",
    add: "追加",
    questionId: "質問ID",
    questionType: "質問タイプ",
    removeQuestion: (id) => `${id || "質問"}を削除`,
    questionInstructions: "質問の指示",
    questionInstructionsPlaceholder: "Savに判断させたいことは？",
    questionCriteria: "判定基準",
    questionCriteriaPlaceholder: '{"0":"低","1":"高"}',
    connecting: "接続中",
    offline: "オフライン",
    criteriaEmpty: "choice と score の質問では判定基準を空にできません",
    criteriaInvalid: "判定基準は有効なJSON、または2つ以上のカンマ区切り選択肢で指定してください",
    questionIdEmpty: "質問IDを入力してください",
    duplicateQuestionId: (id) => `質問IDが重複しています: ${id}`,
    escalationThresholdInvalid: "エスカレーション閾値は0から1の数値で指定してください",
    statusReady: "待機中",
    statusEvaluating: "評価中…",
    runBatch: "バッチ実行",
    run: "実行",
    decision: "判定",
    copy: "コピー",
    copied: "コピー済み",
    noDecisionYet: "まだ判定がありません",
    emptyDecisionHelp: "プリセットを選ぶか、実行を押すと、現在のリクエストを1回で評価します。",
    noBatchResults: "バッチ結果はまだありません",
    emptyBatchHelp: "左側にJSONL行を追加して、バッチを実行してください。",
    requestFailed: "リクエストに失敗しました",
    evaluatingLocally: "ローカルで評価中…",
    escalated: "エスカレート済み",
    confidence: "確度",
    expectedScore: "期待スコア",
    yes: "はい",
    no: "いいえ",
    latency: "レイテンシ",
    tokens: "トークン",
    model: "モデル",
    batchEmpty: "バッチJSONLが空です",
    batchOk: (count) => `完了 · ${count}件の回答`,
    invalidRequest: "リクエストが不正です",
    addOneJsonRequest: "# 1行につき1件のJSONリクエストを追加",
    invalidFirstJsonlRow: (message) => `# 最初のJSONL行が不正です: ${message}`,
  },
};
