import { useState } from 'react';
import {
  ArrowUpRight,
  Crop,
  Download,
  Eye,
  EyeOff,
  FlipHorizontal,
  FlipVertical,
  RotateCcw,
  RotateCw,
  Trash2,
  Undo2,
  X,
} from 'lucide-react';
import type { ExportMode, ImageEditState, UpscalePreset, UpscalerMode, WorkspaceImage } from '../types';

export const ASPECT_PRESETS: { label: string; ratio: number | null }[] = [
  { label: 'Free', ratio: null },
  { label: '1:1', ratio: 1 },
  { label: '2:3', ratio: 2 / 3 },
  { label: '3:2', ratio: 3 / 2 },
  { label: '3:4', ratio: 3 / 4 },
  { label: '4:3', ratio: 4 / 3 },
  { label: '3:5', ratio: 3 / 5 },
  { label: '5:3', ratio: 5 / 3 },
  { label: '9:16', ratio: 9 / 16 },
  { label: '16:9', ratio: 16 / 9 },
];

const MP_PRESETS: { label: string; value: number | null }[] = [
  { label: 'Orig', value: null },
  { label: '0.25 MP', value: 0.25 },
  { label: '0.5 MP', value: 0.5 },
  { label: '1.0 MP', value: 1.0 },
  { label: '1.5 MP', value: 1.5 },
  { label: '2.0 MP', value: 2.0 },
];

function computeOutputSize(
  img: WorkspaceImage,
  state: ImageEditState,
): {
  width: number;
  height: number;
  mp: number;
  cropW: number;
  cropH: number;
  needsUpscale: boolean;
  scaleFactor: number;
} {
  const swapped = state.rotate90 === 90 || state.rotate90 === 270;
  let cropW = swapped ? img.height : img.width;
  let cropH = swapped ? img.width : img.height;

  if (state.crop) {
    cropW = Math.max(1, Math.round(state.crop.width * cropW));
    cropH = Math.max(1, Math.round(state.crop.height * cropH));
  }

  let w = cropW;
  let h = cropH;

  if (state.target_mp && state.target_mp > 0) {
    const aspect = cropW / Math.max(cropH, 1);
    const targetPixels = state.target_mp * 1_000_000;
    const rawW = Math.sqrt(targetPixels * aspect);
    const rawH = rawW / Math.max(aspect, 1e-6);
    const r = state.round_to;
    w = Math.max(r, Math.round(rawW / r) * r);
    h = Math.max(r, Math.round(rawH / r) * r);
  }

  const needsUpscale = w > cropW || h > cropH;
  const scaleFactor = Math.max(w / Math.max(cropW, 1), h / Math.max(cropH, 1));
  return { width: w, height: h, mp: (w * h) / 1_000_000, cropW, cropH, needsUpscale, scaleFactor };
}

interface TransformPanelProps {
  image: WorkspaceImage;
  state: ImageEditState;
  aspectRatio: number | null;
  onAspectRatioChange: (ratio: number | null) => void;
  onChange: (patch: Partial<ImageEditState>) => void;
  onUndo: () => void;
  canUndo: boolean;
  onReset: () => void;
  onDeleteImage: () => Promise<void>;
  onExportSingle: () => void;
  onExportAll: (mode: ExportMode) => void;
  exportAutoRename: boolean;
  exportPrefix: string;
  onExportRenameChange: (autoRename: boolean, prefix: string) => void;
  exporting: boolean;
}

export function TransformPanel({
  image,
  state,
  aspectRatio,
  onAspectRatioChange,
  onChange,
  onUndo,
  canUndo,
  onReset,
  onDeleteImage,
  onExportSingle,
  onExportAll,
  exportAutoRename,
  exportPrefix,
  onExportRenameChange,
  exporting,
}: TransformPanelProps) {
  const out = computeOutputSize(image, state);
  const sourceStem = (image.name.split('/').pop() ?? image.name).replace(/\.[^.]+$/, '');
  const [customW, setCustomW] = useState('4');
  const [customH, setCustomH] = useState('5');
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);

  const rotateBy = (delta: 90 | 270) => {
    const next = ((state.rotate90 + delta) % 360) as 0 | 90 | 180 | 270;
    onChange({ rotate90: next, crop: null });
  };

  const applyAspectPreset = (ratio: number | null) => {
    onAspectRatioChange(ratio);
    if (ratio === null) return;
    const swapped = state.rotate90 === 90 || state.rotate90 === 270;
    const effW = swapped ? image.height : image.width;
    const effH = swapped ? image.width : image.height;
    const imgAspect = effW / Math.max(effH, 1);

    let cw = 1;
    let ch = 1;
    if (imgAspect > ratio) {
      ch = 1;
      cw = (effH * ratio) / effW;
    } else {
      cw = 1;
      ch = effW / (ratio * effH);
    }
    onChange({
      crop: {
        x: (1 - cw) / 2,
        y: (1 - ch) / 2,
        width: cw,
        height: ch,
      },
    });
  };

  return (
    <div className="space-y-5 text-xs">
      {/* Orientation */}
      <section className="space-y-2.5">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px]">
            Rotate & Flip
          </h3>
          <span className="text-zinc-500">{state.rotate90}°</span>
        </div>

        <div className="grid grid-cols-4 gap-1.5">
          <button
            onClick={() => rotateBy(270)}
            className="flex flex-col items-center justify-center gap-1 py-2 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-200 transition-colors"
            title="Rotate 90° CCW"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span className="text-[10px]">-90°</span>
          </button>
          <button
            onClick={() => rotateBy(90)}
            className="flex flex-col items-center justify-center gap-1 py-2 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-200 transition-colors"
            title="Rotate 90° CW"
          >
            <RotateCw className="w-3.5 h-3.5" />
            <span className="text-[10px]">+90°</span>
          </button>
          <button
            onClick={() => onChange({ flip_h: !state.flip_h })}
            className={`flex flex-col items-center justify-center gap-1 py-2 rounded-md transition-colors ${
              state.flip_h
                ? 'bg-indigo-600 text-white'
                : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-200'
            }`}
            title="Flip Horizontal"
          >
            <FlipHorizontal className="w-3.5 h-3.5" />
            <span className="text-[10px]">Flip H</span>
          </button>
          <button
            onClick={() => onChange({ flip_v: !state.flip_v })}
            className={`flex flex-col items-center justify-center gap-1 py-2 rounded-md transition-colors ${
              state.flip_v
                ? 'bg-indigo-600 text-white'
                : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-200'
            }`}
            title="Flip Vertical"
          >
            <FlipVertical className="w-3.5 h-3.5" />
            <span className="text-[10px]">Flip V</span>
          </button>
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-zinc-400">
            <span>Straighten</span>
            <button
              onClick={() => onChange({ straighten: 0 })}
              className="text-zinc-300 hover:text-indigo-400 font-mono"
              title="Click to reset angle"
            >
              {state.straighten.toFixed(1)}°
            </button>
          </div>
          <input
            type="range"
            min={-45}
            max={45}
            step={0.5}
            value={state.straighten}
            onChange={(e) => onChange({ straighten: parseFloat(e.target.value) })}
            className="w-full accent-indigo-500"
          />
        </div>
      </section>

      {/* Crop */}
      <section className="space-y-2.5 pt-3 border-t border-zinc-800">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px] flex items-center gap-1.5">
            <Crop className="w-3.5 h-3.5 text-indigo-400" />
            Crop Aspect
          </h3>
          {state.crop && (
            <button
              onClick={() => {
                onAspectRatioChange(null);
                onChange({ crop: null });
              }}
              className="text-[11px] text-zinc-400 hover:text-red-400 flex items-center gap-0.5"
            >
              <X className="w-3 h-3" /> Clear
            </button>
          )}
        </div>

        <div className="grid grid-cols-5 gap-1">
          {ASPECT_PRESETS.map((preset) => {
            const active =
              preset.ratio === null
                ? aspectRatio === null && state.crop !== null
                : aspectRatio !== null && Math.abs(aspectRatio - preset.ratio) < 1e-4;
            return (
              <button
                key={preset.label}
                onClick={() => applyAspectPreset(preset.ratio)}
                className={`py-1.5 rounded-md font-medium text-[11px] transition-colors ${
                  active
                    ? 'bg-indigo-600 text-white'
                    : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
                }`}
              >
                {preset.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-1.5 pt-0.5">
          <span className="text-[11px] text-zinc-400 shrink-0">Custom</span>
          <input
            type="number"
            min={0.1}
            step="any"
            value={customW}
            onChange={(e) => setCustomW(e.target.value)}
            aria-label="Custom aspect width"
            className="w-14 bg-zinc-950 border border-zinc-800 rounded px-1.5 py-1 text-center text-zinc-200 focus:outline-none focus:border-indigo-500"
          />
          <span className="text-zinc-500">:</span>
          <input
            type="number"
            min={0.1}
            step="any"
            value={customH}
            onChange={(e) => setCustomH(e.target.value)}
            aria-label="Custom aspect height"
            className="w-14 bg-zinc-950 border border-zinc-800 rounded px-1.5 py-1 text-center text-zinc-200 focus:outline-none focus:border-indigo-500"
          />
          <button
            onClick={() => {
              const w = parseFloat(customW);
              const h = parseFloat(customH);
              if (Number.isFinite(w) && Number.isFinite(h) && w > 0 && h > 0) {
                applyAspectPreset(w / h);
              }
            }}
            className="flex-1 py-1 rounded-md bg-zinc-800 hover:bg-indigo-600 text-zinc-200 hover:text-white font-medium transition-colors"
          >
            Apply
          </button>
        </div>
      </section>

      {/* Scale Normalization */}
      <section className="space-y-2.5 pt-3 border-t border-zinc-800">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px]">
            Megapixel Target
          </h3>
          <span className="font-mono text-[11px] text-indigo-300">
            {out.width}×{out.height} ({out.mp.toFixed(2)} MP)
          </span>
        </div>

        <div className="grid grid-cols-3 gap-1.5">
          {MP_PRESETS.map((preset) => {
            const active = state.target_mp === preset.value;
            return (
              <button
                key={preset.label}
                onClick={() => onChange({ target_mp: preset.value })}
                className={`py-1.5 rounded-md font-medium transition-colors ${
                  active
                    ? 'bg-indigo-600 text-white'
                    : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
                }`}
              >
                {preset.label}
              </button>
            );
          })}
        </div>

        <div className="grid grid-cols-2 gap-2">
          <label className="space-y-1">
            <span className="text-[11px] text-zinc-400">Custom MP</span>
            <input
              type="number"
              min={0.05}
              max={25}
              step={0.05}
              value={state.target_mp ?? ''}
              placeholder="Original"
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                onChange({ target_mp: Number.isFinite(v) && v > 0 ? v : null });
              }}
              className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1 text-zinc-200 focus:outline-none focus:border-indigo-500"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[11px] text-zinc-400">Snap Multiple</span>
            <select
              value={state.round_to}
              onChange={(e) =>
                onChange({ round_to: Number(e.target.value) as 8 | 16 | 32 | 64 })
              }
              className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1 text-zinc-200 focus:outline-none focus:border-indigo-500"
            >
              <option value={64}>64 px</option>
              <option value={32}>32 px</option>
              <option value={16}>16 px</option>
              <option value={8}>8 px</option>
            </select>
          </label>
        </div>

        {/* Upscale warning & Spandrel AI upscaler options */}
        {out.needsUpscale && (
          <div className="flex items-center gap-1.5 px-2 py-1.5 rounded-md bg-amber-500/10 border border-amber-500/30 text-amber-300 text-[11px]">
            <ArrowUpRight className="w-3.5 h-3.5 shrink-0" />
            <span>
              Crop is {out.cropW}×{out.cropH} → upscaling {out.scaleFactor.toFixed(2)}×
            </span>
          </div>
        )}

        <div className="space-y-2 pt-1">
          <label className="block space-y-1">
            <span className="text-[11px] text-zinc-400">Upscaler (when image &lt; target)</span>
            <select
              value={state.upscaler}
              onChange={(e) => onChange({ upscaler: e.target.value as UpscalerMode })}
              className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1 text-zinc-200 focus:outline-none focus:border-indigo-500"
            >
              <option value="lanczos">Lanczos (Fast CPU)</option>
              <option value="spandrel">AI Upscale (Spandrel GPU)</option>
            </select>
          </label>

          {state.upscaler === 'spandrel' && (
            <>
              <label className="block space-y-1">
                <span className="text-[11px] text-zinc-400">Spandrel Model</span>
                <select
                  value={state.upscale_preset}
                  onChange={(e) =>
                    onChange({ upscale_preset: e.target.value as UpscalePreset })
                  }
                  className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1 text-zinc-200 focus:outline-none focus:border-indigo-500"
                >
                  <option value="4x-ultrasharp">4x-UltraSharp (General / Photo)</option>
                  <option value="4x-nmkd-siax">4x-NMKD-Siax (Balanced / Clean)</option>
                  <option value="realesrgan-x4plus">RealESRGAN x4plus</option>
                  <option value="custom">Custom local .pth / .safetensors</option>
                </select>
              </label>

              {state.upscale_preset === 'custom' && (
                <input
                  type="text"
                  value={state.upscale_model_path}
                  onChange={(e) => onChange({ upscale_model_path: e.target.value })}
                  placeholder="Path to .pth or .safetensors weights"
                  className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1 text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500"
                />
              )}
            </>
          )}
        </div>

        <div className="flex items-center justify-between pt-1">
          <span className="text-zinc-400">Export Format</span>
          <div className="flex gap-1">
            {(['png', 'jpg', 'webp'] as const).map((fmt) => (
              <button
                key={fmt}
                onClick={() => onChange({ output_format: fmt })}
                className={`px-2.5 py-1 rounded uppercase text-[10px] font-semibold ${
                  state.output_format === fmt
                    ? 'bg-indigo-600 text-white'
                    : 'bg-zinc-800 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {fmt}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-1">
          <div className="flex items-center justify-between text-zinc-400">
            <span>Export Name</span>
            {state.export_stem && (
              <button
                onClick={() => onChange({ export_stem: null })}
                className="text-[11px] text-zinc-400 hover:text-red-400 flex items-center gap-0.5"
                title="Reset to original filename"
              >
                <X className="w-3 h-3" /> Reset
              </button>
            )}
          </div>
          <div className="flex items-center gap-1">
            <input
              type="text"
              value={state.export_stem ?? ''}
              onChange={(e) => onChange({ export_stem: e.target.value || null })}
              placeholder={sourceStem}
              className="flex-1 min-w-0 bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-xs text-zinc-200 placeholder-zinc-600 focus:outline-none focus:border-indigo-500"
            />
            <span className="text-[11px] text-zinc-500 font-mono">.{state.output_format}</span>
          </div>
        </div>
      </section>

      {/* Actions */}
      <section className="space-y-2 pt-3 border-t border-zinc-800">
        <div className="grid grid-cols-2 gap-1.5">
          <button
            onClick={onUndo}
            disabled={!canUndo}
            className="flex items-center justify-center gap-1.5 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200"
          >
            <Undo2 className="w-3.5 h-3.5" /> Undo
          </button>
          <button
            onClick={onReset}
            className="flex items-center justify-center gap-1.5 py-1.5 rounded-md bg-zinc-800 hover:bg-red-900/60 text-zinc-300 hover:text-red-200"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Reset Edits
          </button>
        </div>

        <button
          onClick={() => onChange({ excluded: !state.excluded })}
          className={`w-full flex items-center justify-center gap-1.5 py-1.5 rounded-md font-medium transition-colors ${
            state.excluded
              ? 'bg-red-600/90 hover:bg-red-500 text-white'
              : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
          }`}
        >
          {state.excluded ? (
            <>
              <Eye className="w-3.5 h-3.5" /> Excluded — Click to Restore
            </>
          ) : (
            <>
              <EyeOff className="w-3.5 h-3.5" /> Exclude from Dataset
            </>
          )}
        </button>

        <button
          onClick={() => setConfirmDelete(true)}
          className="w-full flex items-center justify-center gap-1.5 py-1.5 rounded-md bg-zinc-800/80 hover:bg-red-900/70 text-zinc-400 hover:text-red-200 font-medium transition-colors"
        >
          <Trash2 className="w-3.5 h-3.5" /> Move File to Recycle Bin
        </button>

        {confirmDelete && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-xs p-4">
            <div className="w-full max-w-sm rounded-xl border border-zinc-800 bg-zinc-900 p-4 space-y-3 shadow-2xl text-xs">
              <div className="flex items-start justify-between gap-2">
                <h3 className="text-sm font-semibold text-zinc-100">Move to Recycle Bin?</h3>
                <button
                  onClick={() => setConfirmDelete(false)}
                  className="p-0.5 rounded text-zinc-500 hover:text-zinc-200"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              <p className="text-zinc-300 leading-relaxed">
                Move <code className="text-red-300 break-all">{image.name}</code> to your OS Recycle
                Bin and remove its saved edits, inpaint cache, and exported copy (if any)?
              </p>
              <div className="flex items-center justify-end gap-2 pt-1">
                <button
                  onClick={() => setConfirmDelete(false)}
                  disabled={deleting}
                  className="px-3 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-200"
                >
                  Cancel
                </button>
                <button
                  disabled={deleting}
                  onClick={async () => {
                    setDeleting(true);
                    try {
                      await onDeleteImage();
                      setConfirmDelete(false);
                    } finally {
                      setDeleting(false);
                    }
                  }}
                  className="px-3 py-1.5 rounded-md bg-red-600 hover:bg-red-500 disabled:opacity-50 text-white font-semibold"
                >
                  {deleting ? 'Moving...' : 'Move to Recycle Bin'}
                </button>
              </div>
            </div>
          </div>
        )}

        <button
          onClick={onExportSingle}
          disabled={exporting}
          className="w-full flex items-center justify-center gap-2 py-2 rounded-md bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white font-semibold transition-colors"
        >
          <Download className="w-4 h-4" />
          {exporting ? 'Exporting...' : 'Save & Export Image'}
        </button>

        <div className="rounded-md bg-zinc-950/70 border border-zinc-800 p-2 space-y-1.5">
          <label className="flex items-center justify-between gap-2 text-[11px] text-zinc-300 cursor-pointer">
            <span>Auto-number on Batch Export</span>
            <input
              type="checkbox"
              checked={exportAutoRename}
              onChange={(e) => onExportRenameChange(e.target.checked, exportPrefix)}
              className="accent-emerald-500"
            />
          </label>
          {exportAutoRename && (
            <div className="flex items-center gap-1.5">
              <input
                type="text"
                value={exportPrefix}
                onChange={(e) => onExportRenameChange(true, e.target.value)}
                placeholder="Prefix (optional)"
                className="flex-1 min-w-0 bg-zinc-900 border border-zinc-800 rounded px-2 py-1 text-[11px] text-zinc-200 placeholder-zinc-600 focus:outline-none focus:border-emerald-500"
              />
              <span className="text-[10px] text-zinc-500 font-mono shrink-0">
                {exportPrefix.trim()
                  ? `${exportPrefix.trim().replace(/[\\/:*?"<>|]+/g, '_')}${exportPrefix.trim().endsWith('_') || exportPrefix.trim().endsWith('-') ? '' : '_'}001`
                  : '001'}
              </span>
            </div>
          )}
        </div>

        <button
          onClick={() => onExportAll('all')}
          disabled={exporting}
          title="Export processed images, .txt tags, and training masks"
          className="w-full flex items-center justify-center gap-2 py-2 rounded-md bg-emerald-700 hover:bg-emerald-600 disabled:opacity-50 text-white font-semibold transition-colors"
        >
          <Download className="w-4 h-4" />
          Export All
        </button>
        <div className="grid grid-cols-3 gap-1.5">
          <button
            onClick={() => onExportAll('images')}
            disabled={exporting}
            title="Export processed images and training masks (skip .txt tags)"
            className="py-1.5 rounded-md bg-zinc-900 hover:bg-zinc-800 border border-emerald-700/60 disabled:opacity-50 text-emerald-300 font-medium transition-colors"
          >
            Images
          </button>
          <button
            onClick={() => onExportAll('masks')}
            disabled={exporting}
            title="Export only training mask PNGs"
            className="py-1.5 rounded-md bg-zinc-900 hover:bg-zinc-800 border border-rose-700/60 disabled:opacity-50 text-rose-300 font-medium transition-colors"
          >
            Masks
          </button>
          <button
            onClick={() => onExportAll('tags')}
            disabled={exporting}
            title="Export only .txt tags (skip image processing)"
            className="py-1.5 rounded-md bg-zinc-900 hover:bg-zinc-800 border border-emerald-700/60 disabled:opacity-50 text-emerald-300 font-medium transition-colors"
          >
            Tags
          </button>
        </div>
      </section>
    </div>
  );
}
