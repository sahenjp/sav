import { Settings2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import type { PlaygroundCopy } from "@/lib/i18n";
import type { LayoutMode, RepeatMode } from "@/types";

interface SettingsPopoverProps {
  layout: LayoutMode;
  repeatMode: RepeatMode;
  escalationThreshold: string;
  batchMode: boolean;
  copy: PlaygroundCopy;
  onLayoutChange: (value: LayoutMode) => void;
  onRepeatModeChange: (value: RepeatMode) => void;
  onEscalationThresholdChange: (value: string) => void;
  onBatchModeChange: (value: boolean) => void;
}

export function SettingsPopover({
  layout,
  repeatMode,
  escalationThreshold,
  batchMode,
  copy,
  onLayoutChange,
  onRepeatModeChange,
  onEscalationThresholdChange,
  onBatchModeChange,
}: SettingsPopoverProps) {
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button type="button" variant="outline" size="sm" className="h-8 gap-1.5">
          <Settings2 className="h-3.5 w-3.5" />
          {copy.settings}
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-80 rounded-xl p-4">
        <div className="space-y-4">
          <div>
            <div className="text-sm font-medium">{copy.runSettings}</div>
            <p className="mt-1 text-xs leading-5 text-muted-foreground">
              {copy.settingsDescription}
            </p>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <label className="space-y-1.5">
              <span className="text-xs font-medium text-muted-foreground">{copy.layout}</span>
              <Select value={layout} onValueChange={(value) => onLayoutChange(value as LayoutMode)}>
                <SelectTrigger className="h-8 font-mono text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="header" className="font-mono text-xs">header</SelectItem>
                  <SelectItem value="decider" className="font-mono text-xs">decider</SelectItem>
                </SelectContent>
              </Select>
            </label>

            <label className="space-y-1.5">
              <span className="text-xs font-medium text-muted-foreground">{copy.repeat}</span>
              <Select value={repeatMode} onValueChange={(value) => onRepeatModeChange(value as RepeatMode)}>
                <SelectTrigger className="h-8 font-mono text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {(["auto", "never", "always", "echo"] as RepeatMode[]).map((mode) => (
                    <SelectItem key={mode} value={mode} className="font-mono text-xs">
                      {mode}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </label>
          </div>

          <label className="block space-y-1.5">
            <span className="text-xs font-medium text-muted-foreground">{copy.escalationThreshold}</span>
            <Input
              type="number"
              min="0"
              max="1"
              step="0.01"
              inputMode="decimal"
              placeholder="auto"
              className="h-8 font-mono text-xs"
              value={escalationThreshold}
              onChange={(event) => onEscalationThresholdChange(event.target.value)}
            />
            <span className="block text-[11px] leading-4 text-muted-foreground">
              {copy.thresholdHelp}
            </span>
          </label>

          <div className="flex items-center justify-between rounded-lg border border-border bg-muted/40 px-3 py-2.5">
            <div>
              <div className="text-xs font-medium">{copy.batchJsonl}</div>
              <div className="mt-0.5 text-[11px] text-muted-foreground">{copy.batchDescription}</div>
            </div>
            <Switch checked={batchMode} onCheckedChange={onBatchModeChange} aria-label={copy.batchJsonl} />
          </div>
        </div>
      </PopoverContent>
    </Popover>
  );
}
