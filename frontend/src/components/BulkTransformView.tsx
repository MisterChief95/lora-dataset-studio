import { useMemo, useState } from 'react';
import {
  CheckSquare,
  Crop,
  ExternalLink,
  FlipHorizontal,
  FlipVertical,
  RotateCcw,
  RotateCw,
  Scan,
  Square,
  X,
} from 'lucide-react';
import { api } from '../api';
import type {
  BulkTransformRequest,
  ThumbnailFit,
  UpscalePreset,
  UpscalerMode,
  WorkspaceImage,
} from '../types';
import { ThumbnailSizeSlider } from './ThumbnailSizeSlider';

interface BulkTransformViewProps {
  images: WorkspaceImage[];
  cacheKeys: Record<string, number>;
  thumbSize: number;
  thumbFit: ThumbnailFit;
  onThumbSizeChange: (size: number) => void;
  onBulkTransform: (req: BulkTransformRequest) => Promise<void>;
  onOpenImage: (name: string) => void;
}

export function BulkTransformView({
  images,
  cacheKeys,
  thumbSize,
  thumbFit,
  onThumbSizeChange,
  onBulkTransform,
  onOpenImage,
}: BulkTransformViewProps) {
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [folderFilter, setFolderFilter] = useState<string>('__all__');
  const [showExcluded, setShowExcluded] = useState(false);
  const [busy, setBusy] = useState(false);

  // Border trim controls
  const [trimUnit, setTrimUnit] = useState<'px' | 'pct'>('px');
  const [uniformTrim, setUniformTrim] = useState('8');
  const [trimTop, setTrimTop] = useState('8');
  const [trimRight, setTrimRight] = useState('8');
  const [trimBottom, setTrimBottom] = useState('8');
  const [trimLeft, setTrimLeft] = useState('8');
  const [autoTolerance, setAutoTolerance] = useState(12);

  // Scale / Upscaler / Format controls
  const [targetMp, setTargetMp] = useState<number | null>(1.0);
  const [roundTo, setRoundTo] = useState<8 | 16 | 32 | 64>(64);
  const [upscaler, setUpscaler] = useState<UpscalerMode>('lanczos');
  const [upscalePreset, setUpscalePreset] = useState<UpscalePreset>('4x-ultrasharp');
  const [upscalePath, setUpscalePath] = useState('');
  const [outputFormat, setOutputFormat] = useState<'png' | 'jpg' | 'webp'>('png');

  const folderOf = (name: string) =>
    name.includes('/') ? name.slice(0, name.lastIndexOf('/')) : '(root)';

  const folders = useMemo(() => {
    const set = new Set<string>();
    for (const img of images) set.add(folderOf(img.name));
    return Array.from(set).sort();
  }, [images]);

  const hasSubfolders = folders.some((f) => f !== '(root)');
  const folderScoped = useMemo(
    () =>
      folderFilter === '__all__'
        ? images
        : images.filter((img) => folderOf(img.name) === folderFilter),
    [images, folderFilter],
  );
  const excludedCount = useMemo(
    () => folderScoped.filter((i) => i.state.excluded).length,
    [folderScoped],
  );
  const visibleImages = useMemo(
    () => (showExcluded ? folderScoped : folderScoped.filter((i) => !i.state.excluded)),
    [folderScoped, showExcluded],
  );
  const activeImages = useMemo(
    () => folderScoped.filter((i) => !i.state.excluded),
    [folderScoped],
  );
  const targetNames =
    selected.size > 0
      ? Array.from(selected)
      : folderFilter !== '__all__'
        ? activeImages.map((i) => i.name)
        : null;
  const scopeLabel =
    selected.size > 0
      ? `${selected.size} selected`
      : folderFilter !== '__all__'
        ? `${activeImages.length} in ${folderFilter}`
        : `all ${activeImages.length} active images`;

  const toggleSelect = (name: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });
  };

  const run = async (patch: BulkTransformRequest) => {
    setBusy(true);
    try {
      await onBulkTransform({ ...patch, names: targetNames });
    } finally {
      setBusy(false);
    }
  };

  const applyUniform = (val: string) => {
    setUniformTrim(val);
    setTrimTop(val);
    setTrimRight(val);
    setTrimBottom(val);
    setTrimLeft(val);
  };

  return (
    <div className="flex-1 flex min-h-0 bg-zinc-950">
      {/* Left: Selectable Thumbnail Grid */}
      <div className="flex-1 flex flex-col min-w-0 border-r border-zinc-800">
        <div className="px-4 py-2.5 border-b border-zinc-800 bg-zinc-900/50 flex items-center justify-between text-xs gap-2">
          <div className="flex items-center gap-2">
            <button
              onClick={() =>
                setSelected(
                  selected.size === activeImages.length
                    ? new Set()
                    : new Set(activeImages.map((i) => i.name)),
                )
              }
              className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-zinc-200"
            >
              {selected.size === activeImages.length && activeImages.length > 0 ? (
                <CheckSquare className="w-3.5 h-3.5 text-indigo-400" />
              ) : (
                <Square className="w-3.5 h-3.5 text-zinc-400" />
              )}
              {selected.size === activeImages.length && activeImages.length > 0
                ? 'Clear Selection'
                : 'Select All'}
            </button>
            <span className="text-zinc-400">
              Applying transforms to: <strong className="text-zinc-200">{scopeLabel}</strong>
            </span>
          </div>

          <div className="flex items-center gap-2">
            {hasSubfolders && (
              <select
                value={folderFilter}
                onChange={(e) => {
                  setFolderFilter(e.target.value);
                  setSelected(new Set());
                }}
                title="Filter by subfolder"
                className="bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1 text-xs text-zinc-200 focus:outline-none focus:border-indigo-500 max-w-[180px]"
              >
                <option value="__all__">All folders ({folders.length})</option>
                {folders.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            )}
            {excludedCount > 0 && (
              <button
                onClick={() => setShowExcluded((v) => !v)}
                className={`px-2 py-1 rounded text-[11px] font-medium transition-colors ${
                  showExcluded
                    ? 'bg-red-900/60 text-red-200'
                    : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-400'
                }`}
              >
                {showExcluded ? `Hide excluded (${excludedCount})` : `Show excluded (${excludedCount})`}
              </button>
            )}
            {selected.size > 0 && (
              <button
                onClick={() => setSelected(new Set())}
                className="text-zinc-400 hover:text-zinc-200"
              >
                Deselect ({selected.size})
              </button>
            )}
            <ThumbnailSizeSlider value={thumbSize} onChange={onThumbSizeChange} />
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4">
          <div
            className="grid gap-3"
            style={{ gridTemplateColumns: `repeat(auto-fill, minmax(${thumbSize}px, 1fr))` }}
          >
            {visibleImages.map((img) => {
              const isChecked = selected.has(img.name);
              const isExcluded = img.state.excluded;

              return (
                <div
                  key={img.name}
                  onClick={() => toggleSelect(img.name)}
                  className={`group cursor-pointer rounded-xl overflow-hidden border transition-all flex flex-col ${
                    isChecked
                      ? 'border-indigo-500 ring-2 ring-indigo-500/30 bg-indigo-500/10'
                      : isExcluded
                        ? 'border-red-900/50 bg-zinc-900/40 opacity-50'
                        : 'border-zinc-800 bg-zinc-900/70 hover:border-zinc-600'
                  }`}
                >
                  <div className="aspect-square bg-zinc-950 overflow-hidden relative">
                    <img
                      src={api.thumbnailUrl(img.name, cacheKeys[img.name] ?? 0)}
                      alt={img.name}
                      loading="lazy"
                      className={`w-full h-full ${
                        thumbFit === 'contain' ? 'object-contain' : 'object-cover'
                      } ${isExcluded ? 'grayscale' : ''}`}
                    />
                    <span
                      className={`absolute top-2 left-2 rounded p-0.5 shadow ${
                        isChecked
                          ? 'bg-indigo-600 text-white'
                          : 'bg-zinc-950/75 text-zinc-400 group-hover:text-zinc-200'
                      }`}
                    >
                      {isChecked ? (
                        <CheckSquare className="w-3.5 h-3.5" />
                      ) : (
                        <Square className="w-3.5 h-3.5" />
                      )}
                    </span>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onOpenImage(img.name);
                      }}
                      title="Open in single-image editor"
                      className="absolute top-2 right-2 p-1 rounded bg-zinc-950/75 hover:bg-indigo-600 text-zinc-300 hover:text-white opacity-0 group-hover:opacity-100 transition-opacity"
                    >
                      <ExternalLink className="w-3.5 h-3.5" />
                    </button>
                  </div>

                  <div className="p-2 space-y-1 flex-1">
                    <div className="text-xs font-medium text-zinc-200 truncate" title={img.name}>
                      {img.name}
                    </div>
                    <div className="flex flex-wrap gap-1 text-[10px]">
                      {img.state.rotate90 !== 0 && (
                        <span className="px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-300 font-mono">
                          {img.state.rotate90}°
                        </span>
                      )}
                      {img.state.crop && (
                        <span className="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-300">
                          Cropped
                        </span>
                      )}
                      <span className="px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-400 font-mono">
                        {img.state.target_mp ? `${img.state.target_mp} MP` : 'Orig'}
                      </span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
          {images.length === 0 && (
            <div className="text-center py-16 text-xs text-zinc-500">
              Open a workspace folder first to run bulk transforms.
            </div>
          )}
        </div>
      </div>

      {/* Right: Bulk Transform Controls */}
      <aside className="w-96 shrink-0 bg-zinc-900/60 flex flex-col h-full overflow-y-auto p-4 space-y-5 text-xs">
        {/* Rotate & Flip */}
        <section className="space-y-2">
          <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px]">
            Rotate & Flip ({scopeLabel})
          </h3>
          <div className="grid grid-cols-3 gap-1.5">
            <button
              disabled={busy || images.length === 0}
              onClick={() => run({ rotate_delta: 270 })}
              className="flex items-center justify-center gap-1 py-2 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200"
            >
              <RotateCcw className="w-3.5 h-3.5" /> -90°
            </button>
            <button
              disabled={busy || images.length === 0}
              onClick={() => run({ rotate_delta: 90 })}
              className="flex items-center justify-center gap-1 py-2 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200"
            >
              <RotateCw className="w-3.5 h-3.5" /> +90°
            </button>
            <button
              disabled={busy || images.length === 0}
              onClick={() => run({ rotate_delta: 180 })}
              className="py-2 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200"
            >
              180°
            </button>
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            <button
              disabled={busy || images.length === 0}
              onClick={() => run({ flip_h: true })}
              className="flex items-center justify-center gap-1 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200"
            >
              <FlipHorizontal className="w-3.5 h-3.5" /> Flip H
            </button>
            <button
              disabled={busy || images.length === 0}
              onClick={() => run({ flip_v: true })}
              className="flex items-center justify-center gap-1 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200"
            >
              <FlipVertical className="w-3.5 h-3.5" /> Flip V
            </button>
            <button
              disabled={busy || images.length === 0}
              onClick={() => run({ set_rotate90: 0, flip_h: false, flip_v: false, straighten: 0 })}
              className="py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-400 hover:text-zinc-200"
            >
              Reset
            </button>
          </div>
        </section>

        {/* Border Trim / Inset Crop */}
        <section className="space-y-2.5 pt-3 border-t border-zinc-800">
          <div className="flex items-center justify-between">
            <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px] flex items-center gap-1.5">
              <Crop className="w-3.5 h-3.5 text-amber-400" />
              Border Trim (Inset Crop)
            </h3>
            <div className="flex gap-1">
              {(['px', 'pct'] as const).map((u) => (
                <button
                  key={u}
                  onClick={() => setTrimUnit(u)}
                  className={`px-2 py-0.5 rounded text-[10px] font-semibold ${
                    trimUnit === u ? 'bg-indigo-600 text-white' : 'bg-zinc-800 text-zinc-400'
                  }`}
                >
                  {u === 'px' ? 'px' : '%'}
                </button>
              ))}
            </div>
          </div>

          <label className="flex items-center justify-between gap-2">
            <span className="text-zinc-400">All sides ({trimUnit === 'px' ? 'px' : '%'})</span>
            <input
              type="number"
              min={0}
              step={trimUnit === 'px' ? 1 : 0.5}
              value={uniformTrim}
              onChange={(e) => applyUniform(e.target.value)}
              className="w-24 bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-right text-zinc-200 focus:outline-none focus:border-indigo-500"
            />
          </label>

          <div className="grid grid-cols-4 gap-1.5">
            {(
              [
                ['Top', trimTop, setTrimTop],
                ['Right', trimRight, setTrimRight],
                ['Bottom', trimBottom, setTrimBottom],
                ['Left', trimLeft, setTrimLeft],
              ] as const
            ).map(([label, val, setter]) => (
              <label key={label} className="space-y-0.5">
                <span className="text-[10px] text-zinc-500 block">{label}</span>
                <input
                  type="number"
                  min={0}
                  step={trimUnit === 'px' ? 1 : 0.5}
                  value={val}
                  onChange={(e) => setter(e.target.value)}
                  className="w-full bg-zinc-950 border border-zinc-800 rounded px-1.5 py-1 text-zinc-200 focus:outline-none focus:border-indigo-500"
                />
              </label>
            ))}
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            <button
              disabled={busy || images.length === 0}
              onClick={() =>
                run({
                  border_trim: {
                    top: Math.max(0, parseFloat(trimTop) || 0),
                    right: Math.max(0, parseFloat(trimRight) || 0),
                    bottom: Math.max(0, parseFloat(trimBottom) || 0),
                    left: Math.max(0, parseFloat(trimLeft) || 0),
                    unit: trimUnit,
                  },
                })
              }
              className="py-1.5 rounded-md bg-amber-600 hover:bg-amber-500 disabled:opacity-40 text-white font-semibold"
            >
              Apply Border Trim
            </button>
            <button
              disabled={busy || images.length === 0}
              onClick={() => run({ clear_crop: true })}
              className="flex items-center justify-center gap-1 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-300"
            >
              <X className="w-3.5 h-3.5" /> Clear Crop
            </button>
          </div>

          {/* Auto-Trim Solid Borders */}
          <div className="rounded-lg border border-zinc-800 bg-zinc-950/60 p-2.5 space-y-2">
            <div className="flex items-center justify-between text-[11px]">
              <span className="text-zinc-300 font-medium flex items-center gap-1.5">
                <Scan className="w-3.5 h-3.5 text-indigo-400" />
                Auto-Trim Solid Borders
              </span>
              <span className="font-mono text-zinc-400">tol {autoTolerance}</span>
            </div>
            <input
              type="range"
              min={0}
              max={60}
              step={2}
              value={autoTolerance}
              onChange={(e) => setAutoTolerance(Number(e.target.value))}
              className="w-full accent-indigo-500"
            />
            <button
              disabled={busy || images.length === 0}
              onClick={() =>
                run({ auto_trim_border: true, auto_trim_tolerance: autoTolerance })
              }
              className="w-full py-1.5 rounded-md bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white font-medium"
            >
              {busy ? 'Scanning...' : 'Detect & Trim Solid Borders'}
            </button>
          </div>
        </section>

        {/* Scale, Upscaler & Format */}
        <section className="space-y-2.5 pt-3 border-t border-zinc-800">
          <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px]">
            Target Scale & Format
          </h3>
          <div className="grid grid-cols-3 gap-1">
            {[
              { label: 'Orig', v: null },
              { label: '0.25 MP', v: 0.25 },
              { label: '0.5 MP', v: 0.5 },
              { label: '1.0 MP', v: 1.0 },
              { label: '1.5 MP', v: 1.5 },
              { label: '2.0 MP', v: 2.0 },
            ].map((p) => (
              <button
                key={p.label}
                onClick={() => setTargetMp(p.v)}
                className={`py-1 rounded font-medium ${
                  targetMp === p.v
                    ? 'bg-indigo-600 text-white'
                    : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-2 gap-2">
            <label className="space-y-1">
              <span className="text-[11px] text-zinc-400">Snap Multiple</span>
              <select
                value={roundTo}
                onChange={(e) => setRoundTo(Number(e.target.value) as 8 | 16 | 32 | 64)}
                className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-zinc-200"
              >
                <option value={64}>64 px</option>
                <option value={32}>32 px</option>
                <option value={16}>16 px</option>
                <option value={8}>8 px</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-[11px] text-zinc-400">Format</span>
              <select
                value={outputFormat}
                onChange={(e) => setOutputFormat(e.target.value as 'png' | 'jpg' | 'webp')}
                className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-zinc-200 uppercase"
              >
                <option value="png">PNG</option>
                <option value="jpg">JPG</option>
                <option value="webp">WEBP</option>
              </select>
            </label>
          </div>

          <label className="block space-y-1">
            <span className="text-[11px] text-zinc-400">Upscaler</span>
            <select
              value={upscaler}
              onChange={(e) => setUpscaler(e.target.value as UpscalerMode)}
              className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-zinc-200"
            >
              <option value="lanczos">Lanczos (Fast CPU)</option>
              <option value="spandrel">AI Upscale (Spandrel GPU)</option>
            </select>
          </label>

          {upscaler === 'spandrel' && (
            <>
              <select
                value={upscalePreset}
                onChange={(e) => setUpscalePreset(e.target.value as UpscalePreset)}
                className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-zinc-200"
              >
                <option value="4x-ultrasharp">4x-UltraSharp</option>
                <option value="4x-nmkd-siax">4x-NMKD-Siax</option>
                <option value="realesrgan-x4plus">RealESRGAN x4plus</option>
                <option value="custom">Custom .pth / .safetensors</option>
              </select>
              {upscalePreset === 'custom' && (
                <input
                  type="text"
                  value={upscalePath}
                  onChange={(e) => setUpscalePath(e.target.value)}
                  placeholder="Path to .pth or .safetensors"
                  className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-zinc-200"
                />
              )}
            </>
          )}

          <button
            disabled={busy || images.length === 0}
            onClick={() =>
              run({
                apply_target_mp: true,
                target_mp: targetMp,
                round_to: roundTo,
                upscaler,
                upscale_preset: upscalePreset,
                upscale_model_path: upscalePath,
                output_format: outputFormat,
              })
            }
            className="w-full py-2 rounded-md bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white font-semibold"
          >
            Apply Scale, Upscaler & Format
          </button>
        </section>

        {/* Reset */}
        <section className="pt-3 border-t border-zinc-800">
          <button
            disabled={busy || images.length === 0}
            onClick={() => run({ reset_transforms: true })}
            className="w-full flex items-center justify-center gap-1.5 py-1.5 rounded-md bg-zinc-800 hover:bg-red-900/60 disabled:opacity-40 text-zinc-300 hover:text-red-200"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Reset Transforms ({scopeLabel})
          </button>
        </section>
      </aside>
    </div>
  );
}
