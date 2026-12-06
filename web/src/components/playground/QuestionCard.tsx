import { Trash2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import type { PlaygroundCopy } from "@/lib/i18n";
import type { PlaygroundQuestion, QuestionType } from "@/types";

interface QuestionCardProps {
  question: PlaygroundQuestion;
  index: number;
  canRemove: boolean;
  copy: PlaygroundCopy;
  onChange: (index: number, patch: Partial<PlaygroundQuestion>) => void;
  onRemove: (index: number) => void;
}

const QUESTION_TYPES: QuestionType[] = ["noul", "choice", "score"];

export function QuestionCard({ question, index, canRemove, copy, onChange, onRemove }: QuestionCardProps) {
  const needsCriteria = question.type !== "noul";

  return (
    <section className="rounded-lg border border-border bg-card p-3 shadow-sm transition-colors focus-within:border-stone-400 dark:focus-within:border-stone-600">
      <div className="grid grid-cols-[minmax(0,1fr)_112px_32px] gap-2">
        <Input
          aria-label={copy.questionId}
          className="h-8 font-mono text-xs"
          value={question.id}
          onChange={(event) => onChange(index, { id: event.target.value })}
          placeholder="question_id"
        />
        <Select
          value={question.type}
          onValueChange={(value) => {
            const type = value as QuestionType;
            const patch: Partial<PlaygroundQuestion> = { type };
            if (type !== "noul" && !question.criteriaText.trim()) {
              patch.criteriaText =
                type === "choice"
                  ? '["option_a","option_b"]'
                  : '{"0":"low","1":"medium","2":"high"}';
            }
            onChange(index, patch);
          }}
        >
          <SelectTrigger aria-label={copy.questionType} className="h-8 px-2.5 font-mono text-xs">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {QUESTION_TYPES.map((type) => (
              <SelectItem key={type} value={type} className="font-mono text-xs">
                {type}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label={copy.removeQuestion(question.id)}
          className="h-8 w-8 text-muted-foreground hover:text-foreground"
          disabled={!canRemove}
          onClick={() => onRemove(index)}
        >
          <Trash2 className="h-3.5 w-3.5" />
        </Button>
      </div>

      <Input
        aria-label={copy.questionInstructions}
        className="mt-2 h-8 text-[13px]"
        value={question.instructions}
        onChange={(event) => onChange(index, { instructions: event.target.value })}
        placeholder={copy.questionInstructionsPlaceholder}
      />

      {needsCriteria ? (
        <Textarea
          aria-label={copy.questionCriteria}
          className="mt-2 min-h-[58px] resize-y font-mono text-xs leading-5"
          value={question.criteriaText}
          onChange={(event) => onChange(index, { criteriaText: event.target.value })}
          placeholder={copy.questionCriteriaPlaceholder}
        />
      ) : null}
    </section>
  );
}
