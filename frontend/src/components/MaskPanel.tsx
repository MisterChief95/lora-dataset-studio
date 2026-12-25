import {
  Contrast,
  Eye,
  Paintbrush,
  Redo2,
  Sparkles,
  Square,
  Trash2,
  Undo2,
} from 'lucide-react';
import type { ImageEditState } from '../types';

interface MaskPanelProps {
  state: ImageEditState;
  brushSize: number;
  onBrushSizeChange: (size: number) => void;
  brushWeight: number; // 0..100 (0 = exclude/black, 100 = include/white)
  onBrushWeightChange: (weight: number) => void;
  brushSoftness: number; // 0..100
  onBrushSoftnessChange: (softness: number) => void;
  overlayOpacity: number; // 0.1..1.0
  onOverlayOpacityChange: (opacity: number) => void;
  rawPreview: boolean;
  onRawPreviewChange: (raw: boolean) => void;
  maskFeather: number;
  onMaskFeatherChange: (feather: number) => void;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  onFillWhite: () => void;
  onFillBlack: () => void;
  onInvert: () => void;
  onGenerateFromChromaKey: () => void;
  onDeleteMask: () => void;
  saving: boolean;
  busy: boolean;
  exportMaskSuffix: string;
}

const WEIGHT_PRESETS = [
  { label: '0% Exclude', value: 0, activeClass: 'bg-rose-600 text-white' },
  { label: '25%', value: 25, activeClass: 'bg-amber-600 text-white' },
  { label: '50% Half', value: 50, activeClass: 'bg-amber-500 text-zinc-950' },
  { label: '100% Train', value: 100, activeClass: 'bg-emerald-600 text-white' },
] as const;

export function MaskPanel({
  state,
  brushSize,
  onBrushSizeChange,
  brushWeight,
  onBrushWeightChange,
  brushSoftness,
  onBrushSoftnessChange,
  overlayOpacity,
  onOverlayOpacityChange,
  rawPreview,
  onRawPreviewChange,
  maskFeather,
  onMaskFeatherChange,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  onFillWhite,
  onFillBlack,
  onInvert,
  onGenerateFromChromaKey,
  onDeleteMask,
  saving,
  busy,
  exportMaskSuffix,
}: MaskPanelProps) {
  const hasMask = Boolean(state.mask_file);
  const weightByte = Math.round((brushWeight / 100) * 255);
  const chromaEnabled = Boolean(state.chroma_key?.enabled);

  return (
    <div className="space-y-5 text-xs">
      {/* Status Banner */}
      <section className="space-y-2">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px] flex items-center gap-1.5">
            <Contrast className="w-3.5 h-3.5 text-rose-400" />
            Training Mask
          </h3>
          <span
            className={`px-1.5 py-0.5 rounded text-[10px] font-medium border ${
              saving
                ? 'bg-amber-500/15 text-amber-300 border-amber-500/30'
                : hasMask
                  ? 'bg-rose-500/15 text-rose-300 border-rose-500/30'
                  : 'bg-zinc-900 text-zinc-500 border-zinc-800'
            }`}
          >
            {saving ? 'Saving...' : hasMask ? 'Masked' : 'No Mask'}
          </span>
        </div>

        <p className="text-[11px] text-zinc-400 leading-relaxed">
          White (<span className="text-zinc-200 font-mono">100%</span>) trains at full weight; black
          (<span className="text-rose-300 font-mono">0%</span>) ignores loss. Painting on an unmasked
          image starts all-white so you can mask out unwanted areas.
        </p>
      </section>

      {/* Brush Controls */}
      <section className="space-y-3 pt-3 border-t border-zinc-800">
        <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px] flex items-center gap-1.5">
          <Paintbrush className="w-3.5 h-3.5 text-rose-400" />
          Paint Weight & Brush
        </h3>

        <div className="grid grid-cols-2 gap-1.5">
          {WEIGHT_PRESETS.map((preset) => {
            const active = brushWeight === preset.value;
            return (
              <button
                key={preset.value}
                type="button"
                onClick={() => onBrushWeightChange(preset.value)}
                className={`py-1.5 px-2 rounded-md font-medium transition-colors text-[11px] ${
                  active
                    ? preset.activeClass
                    : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
                }`}
              >
                {preset.label}
              </button>
            );
          })}
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-zinc-400">
            <span>Target Weight</span>
            <span className="font-mono text-zinc-200">
              {brushWeight}% ({weightByte})
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={100}
            step={1}
            value={brushWeight}
            onChange={(e) => onBrushWeightChange(Number(e.target.value))}
            className="w-full accent-rose-500"
          />
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-zinc-400">
            <span>Brush Size</span>
            <span className="font-mono text-zinc-200">{brushSize} px</span>
          </div>
          <input
            type="range"
            min={4}
            max={350}
            step={2}
            value={brushSize}
            onChange={(e) => onBrushSizeChange(Number(e.target.value))}
            className="w-full accent-rose-500"
          />
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-zinc-400">
            <span>Brush Softness</span>
            <span className="font-mono text-zinc-200">{brushSoftness}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={100}
            step={5}
            value={brushSoftness}
            onChange={(e) => onBrushSoftnessChange(Number(e.target.value))}
            className="w-full accent-rose-500"
          />
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={onUndo}
            disabled={!canUndo}
            className="flex items-center justify-center gap-1.5 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200"
          >
            <Undo2 className="w-3.5 h-3.5" /> Undo
          </button>
          <button
            type="button"
            onClick={onRedo}
            disabled={!canRedo}
            className="flex items-center justify-center gap-1.5 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200"
          >
            <Redo2 className="w-3.5 h-3.5" /> Redo
          </button>
        </div>
      </section>

      {/* Non-destructive Feather & Quick Operations */}
      <section className="space-y-2.5 pt-3 border-t border-zinc-800">
        <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px]">
          Mask Operations
        </h3>

        <div className="space-y-1">
          <div className="flex justify-between text-zinc-400">
            <span>Edge Feather (Non-Destructive)</span>
            <span className="font-mono text-zinc-200">{maskFeather.toFixed(1)} px</span>
          </div>
          <input
            type="range"
            min={0}
            max={40}
            step={0.5}
            value={maskFeather}
            disabled={!hasMask}
            onChange={(e) => onMaskFeatherChange(Number(e.target.value))}
            className="w-full accent-rose-500 disabled:opacity-40"
          />
        </div>

        <div className="grid grid-cols-3 gap-1.5">
          <button
            type="button"
            onClick={onFillWhite}
            disabled={busy}
            title="Fill entire mask with 100% white (train everything)"
            className="flex items-center justify-center gap-1 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 font-medium"
          >
            <Square className="w-3 h-3 fill-white text-white" /> White
          </button>
          <button
            type="button"
            onClick={onFillBlack}
            disabled={busy}
            title="Fill entire mask with 0% black (exclude everything)"
            className="flex items-center justify-center gap-1 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 font-medium"
          >
            <Square className="w-3 h-3 fill-zinc-950 text-zinc-400" /> Black
          </button>
          <button
            type="button"
            onClick={onInvert}
            disabled={busy}
            title="Invert mask weights (white <-> black)"
            className="flex items-center justify-center gap-1 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 font-medium"
          >
            <Contrast className="w-3 h-3" /> Invert
          </button>
        </div>

        <button
          type="button"
          onClick={onGenerateFromChromaKey}
          disabled={busy || !chromaEnabled}
          title={
            chromaEnabled
              ? 'Generate training mask from the background removal foreground matte'
              : 'Enable Background Removal in the Color tab first'
          }
          className="w-full flex items-center justify-center gap-1.5 py-2 rounded-md bg-emerald-700/80 hover:bg-emerald-600 disabled:opacity-40 text-white font-medium transition-colors"
        >
          <Sparkles className="w-3.5 h-3.5" />
          Generate from Background Removal
        </button>
      </section>

      {/* Overlay Preview */}
      <section className="space-y-2.5 pt-3 border-t border-zinc-800">
        <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px] flex items-center gap-1.5">
          <Eye className="w-3.5 h-3.5 text-zinc-400" />
          Preview Overlay
        </h3>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={() => onRawPreviewChange(false)}
            className={`py-1.5 rounded-md font-medium transition-colors ${
              !rawPreview
                ? 'bg-rose-600 text-white'
                : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
            }`}
          >
            Red Tint
          </button>
          <button
            type="button"
            onClick={() => onRawPreviewChange(true)}
            className={`py-1.5 rounded-md font-medium transition-colors ${
              rawPreview
                ? 'bg-indigo-600 text-white'
                : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
            }`}
          >
            Grayscale
          </button>
        </div>

        {!rawPreview && (
          <div className="space-y-1">
            <div className="flex justify-between text-zinc-400">
              <span>Tint Opacity</span>
              <span className="font-mono text-zinc-200">{Math.round(overlayOpacity * 100)}%</span>
            </div>
            <input
              type="range"
              min={15}
              max={100}
              step={5}
              value={Math.round(overlayOpacity * 100)}
              onChange={(e) => onOverlayOpacityChange(Number(e.target.value) / 100)}
              className="w-full accent-rose-500"
            />
          </div>
        )}
      </section>

      {/* Delete Mask */}
      <section className="space-y-2 pt-3 border-t border-zinc-800">
        {hasMask && (
          <button
            type="button"
            onClick={onDeleteMask}
            disabled={busy}
            className="w-full flex items-center justify-center gap-1.5 py-2 rounded-md bg-zinc-800 hover:bg-red-900/70 disabled:opacity-40 text-zinc-300 hover:text-red-200 font-medium transition-colors"
          >
            <Trash2 className="w-3.5 h-3.5" /> Delete Training Mask
          </button>
        )}

        <p className="text-[10px] text-zinc-500 leading-relaxed">
          Stored in <code className="text-zinc-400">output/.mask_cache/</code> and exported as{' '}
          <code className="text-zinc-400">&lt;stem&gt;{exportMaskSuffix || '_mask'}.png</code>{' '}
          matching crop &amp; resize.
        </p>
      </section>
    </div>
  );
}
