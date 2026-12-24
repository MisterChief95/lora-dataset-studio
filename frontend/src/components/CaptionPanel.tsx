import { useState } from 'react';
import { Loader2, Replace, Sparkles, Wand2 } from 'lucide-react';
import type {
  BooruModel,
  CaptionMode,
  CaptionRequest,
  CaptionWriteMode,
  FlorenceTask,
  MaskFill,
  NaturalModel,
} from '../types';

interface CaptionPanelProps {
  caption: string;
  onCaptionChange: (value: string) => void;
  config: CaptionRequest;
  onConfigChange: (patch: Partial<CaptionRequest>) => void;
  onGenerateSingle: () => void;
  onGenerateBatch: (overwrite: boolean) => void;
  onFindReplace: (find: string, replace: string, caseSensitive: boolean) => void;
  onSaveAndNext: () => void;
  running: boolean;
}

export function CaptionPanel({
  caption,
  onCaptionChange,
  config,
  onConfigChange,
  onGenerateSingle,
  onGenerateBatch,
  onFindReplace,
  onSaveAndNext,
  running,
}: CaptionPanelProps) {
  const [findText, setFindText] = useState('');
  const [replaceText, setReplaceText] = useState('');
  const [caseSensitive, setCaseSensitive] = useState(false);

  return (
    <div className="space-y-4 text-xs">
      {/* Mode selector */}
      <section className="space-y-2">
        <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px]">
          Caption Mode
        </h3>
        <div className="grid grid-cols-3 gap-1">
          {(
            [
              { id: 'booru', label: 'Booru Tags' },
              { id: 'natural', label: 'Natural VLM' },
              { id: 'combined', label: 'Combined' },
            ] as { id: CaptionMode; label: string }[]
          ).map((m) => (
            <button
              key={m.id}
              onClick={() => onConfigChange({ mode: m.id })}
              className={`py-1.5 rounded-md font-medium transition-colors ${
                config.mode === m.id
                  ? 'bg-indigo-600 text-white'
                  : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
        {config.mode === 'combined' && (
          <p className="text-[10px] text-zinc-400">
            Line 1: Natural language caption · Line 2: Booru tags
          </p>
        )}
      </section>

      {/* Booru model options */}
      {(config.mode === 'booru' || config.mode === 'combined') && (
        <section className="space-y-2 pt-2 border-t border-zinc-800">
          <label className="block space-y-1">
            <span className="text-zinc-400">Booru Tagger Model</span>
            <select
              value={config.booru_model}
              onChange={(e) => onConfigChange({ booru_model: e.target.value as BooruModel })}
              className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-zinc-200 focus:outline-none focus:border-indigo-500"
            >
              <option value="pixai_v1">PixAI Tagger v1.0 (Latest · PyTorch)</option>
              <option value="pixai_v09">PixAI Tagger v0.9 (EVA02 · PyTorch)</option>
              <option value="joytag">JoyTag (Photo / 3D / Anime · ONNX GPU)</option>
              <option value="wd14_eva02">WD14 EVA02-Large v3 (ONNX GPU)</option>
              <option value="wd14_vit_large">WD14 ViT-Large v3 (ONNX GPU)</option>
              <option value="wd14_swinv2">WD14 SwinV2 v3 (ONNX GPU)</option>
              <option value="wd14_convnext">WD14 ConvNeXt v3 (ONNX GPU)</option>
            </select>
          </label>

          <div className="space-y-1">
            <div className="flex justify-between text-zinc-400">
              <span>Confidence Threshold</span>
              <span className="font-mono text-zinc-200">{config.threshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.1}
              max={0.85}
              step={0.05}
              value={config.threshold}
              onChange={(e) => onConfigChange({ threshold: parseFloat(e.target.value) })}
              className="w-full accent-indigo-500"
            />
          </div>

          <label className="flex items-center gap-2 text-zinc-300 cursor-pointer">
            <input
              type="checkbox"
              checked={config.replace_underscores}
              onChange={(e) => onConfigChange({ replace_underscores: e.target.checked })}
              className="accent-indigo-500 rounded"
            />
            Replace underscores with spaces
          </label>
        </section>
      )}

      {/* Natural VLM options */}
      {(config.mode === 'natural' || config.mode === 'combined') && (
        <section className="space-y-2 pt-2 border-t border-zinc-800">
          <label className="block space-y-1">
            <span className="text-zinc-400">Natural Language Model</span>
            <select
              value={config.natural_model}
              onChange={(e) => onConfigChange({ natural_model: e.target.value as NaturalModel })}
              className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-zinc-200 focus:outline-none focus:border-indigo-500"
            >
              <option value="florence2_large">Florence-2 Large (Fast, detail levels)</option>
              <option value="florence2_base">Florence-2 Base (Ultra-fast)</option>
              <option value="joycaption">JoyCaption Alpha 2 (Rich LoRA prose)</option>
              <option value="blip2">BLIP-2 OPT 2.7B (Concise prose)</option>
            </select>
          </label>

          {(config.natural_model === 'florence2_large' ||
            config.natural_model === 'florence2_base') && (
            <label className="block space-y-1">
              <span className="text-zinc-400">Florence-2 Detail Level</span>
              <select
                value={config.florence_task}
                onChange={(e) => onConfigChange({ florence_task: e.target.value as FlorenceTask })}
                className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-zinc-200 focus:outline-none focus:border-indigo-500"
              >
                <option value="<CAPTION>">Short (&lt;CAPTION&gt;)</option>
                <option value="<DETAILED_CAPTION>">Medium (&lt;DETAILED_CAPTION&gt;)</option>
                <option value="<MORE_DETAILED_CAPTION>">Long (&lt;MORE_DETAILED_CAPTION&gt;)</option>
              </select>
            </label>
          )}
        </section>
      )}

      {/* Training mask handling */}
      <section className="space-y-1 pt-2 border-t border-zinc-800">
        <label className="block space-y-1">
          <span className="text-zinc-400">Masked-Out Areas</span>
          <select
            value={config.mask_fill}
            onChange={(e) => onConfigChange({ mask_fill: e.target.value as MaskFill })}
            className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-zinc-200 focus:outline-none focus:border-indigo-500"
          >
            <option value="gray">Hide with gray</option>
            <option value="black">Hide with black</option>
            <option value="white">Hide with white</option>
            <option value="blur">Hide with heavy blur</option>
            <option value="off">Show to the tagger</option>
          </select>
        </label>
        <p className="text-[10px] text-zinc-500">
          Applies to images with a training mask. Areas painted at 25% or more stay visible.
        </p>
      </section>

      {/* Trigger word prefix / suffix */}
      <section className="space-y-2 pt-2 border-t border-zinc-800">
        <div className="grid grid-cols-2 gap-2">
          <label className="space-y-1">
            <span className="text-zinc-400">Prefix (Trigger)</span>
            <input
              type="text"
              value={config.prefix}
              onChange={(e) => onConfigChange({ prefix: e.target.value })}
              placeholder="e.g. ohwx style"
              className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1 text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500"
            />
          </label>
          <label className="space-y-1">
            <span className="text-zinc-400">Suffix</span>
            <input
              type="text"
              value={config.suffix}
              onChange={(e) => onConfigChange({ suffix: e.target.value })}
              placeholder="e.g. masterpiece"
              className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1 text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500"
            />
          </label>
        </div>

        {/* Write mode: replace vs append on new line vs append comma */}
        <div className="space-y-1">
          <span className="text-[11px] text-zinc-400">When Caption Exists</span>
          <div className="grid grid-cols-3 gap-1">
            {(
              [
                { id: 'replace', label: 'Replace' },
                { id: 'append_line', label: 'New Line' },
                { id: 'append_comma', label: 'Append ,' },
              ] as { id: CaptionWriteMode; label: string }[]
            ).map((wm) => (
              <button
                key={wm.id}
                onClick={() => onConfigChange({ write_mode: wm.id })}
                className={`py-1 rounded font-medium text-[11px] transition-colors ${
                  config.write_mode === wm.id
                    ? 'bg-indigo-600 text-white'
                    : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
                }`}
              >
                {wm.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-2 gap-1.5 pt-1">
          <button
            onClick={onGenerateSingle}
            disabled={running}
            className="flex items-center justify-center gap-1.5 py-2 rounded-md bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white font-semibold transition-colors"
          >
            {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
            Auto-Caption
          </button>
          <button
            onClick={() => onGenerateBatch(config.write_mode !== 'replace')}
            disabled={running}
            title={
              config.write_mode === 'replace'
                ? 'Caption all uncaptioned active images in the workspace'
                : 'Append generated caption to all active images in the workspace'
            }
            className="flex items-center justify-center gap-1.5 py-2 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-50 text-zinc-200 font-medium transition-colors"
          >
            <Wand2 className="w-3.5 h-3.5" />
            {config.write_mode === 'replace' ? 'Batch Missing' : 'Batch Append'}
          </button>
        </div>
      </section>

      {/* Caption Editor */}
      <section className="space-y-1.5 pt-2 border-t border-zinc-800">
        <div className="flex items-center justify-between">
          <span className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px]">
            Caption (.txt)
          </span>
          <span className="text-[10px] text-zinc-500">Ctrl+Enter: Save & Next</span>
        </div>
        <textarea
          rows={6}
          value={caption}
          onChange={(e) => onCaptionChange(e.target.value)}
          onKeyDown={(e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
              e.preventDefault();
              onSaveAndNext();
            }
          }}
          placeholder="Write or auto-generate caption..."
          className="w-full bg-zinc-950 border border-zinc-800 rounded-md p-2 text-xs text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500 resize-y leading-relaxed"
        />
      </section>

      {/* Batch Find & Replace */}
      <section className="space-y-2 pt-2 border-t border-zinc-800">
        <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px] flex items-center gap-1.5">
          <Replace className="w-3.5 h-3.5 text-zinc-400" />
          Batch Find & Replace
        </h3>
        <div className="grid grid-cols-2 gap-1.5">
          <input
            type="text"
            value={findText}
            onChange={(e) => setFindText(e.target.value)}
            placeholder="Find..."
            className="bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1 text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500"
          />
          <input
            type="text"
            value={replaceText}
            onChange={(e) => setReplaceText(e.target.value)}
            placeholder="Replace..."
            className="bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1 text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500"
          />
        </div>
        <div className="flex items-center justify-between">
          <label className="flex items-center gap-1.5 text-zinc-400 cursor-pointer text-[11px]">
            <input
              type="checkbox"
              checked={caseSensitive}
              onChange={(e) => setCaseSensitive(e.target.checked)}
              className="accent-indigo-500"
            />
            Case sensitive
          </label>
          <button
            onClick={() => {
              if (findText) onFindReplace(findText, replaceText, caseSensitive);
            }}
            disabled={!findText}
            className="px-2.5 py-1 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 font-medium"
          >
            Replace All
          </button>
        </div>
      </section>
    </div>
  );
}
