import { useEffect, useRef, useState } from 'react';
import {
  Eye,
  Move,
  Pipette,
  RotateCcw,
  Sparkles,
  Sun,
  Trash2,
  Upload,
} from 'lucide-react';
import { api } from '../api';
import {
  DEFAULT_CHROMA_KEY,
  DEFAULT_COLOR_ADJUST,
  type BackgroundItem,
  type ChromaKeySettings,
  type MatteModel,
  type ColorAdjustments,
  type ImageEditState,
} from '../types';

interface ColorPanelProps {
  state: ImageEditState;
  backgrounds: BackgroundItem[];
  matting: boolean;
  eyedropperActive: boolean;
  onToggleEyedropper: () => void;
  bgAdjustActive: boolean;
  onToggleBgAdjust: () => void;
  showOriginalPreview: boolean;
  onToggleOriginalPreview: (show: boolean) => void;
  onChange: (patch: Partial<ImageEditState>) => void;
  onUploadBackground: (file: File) => Promise<void>;
  onDeleteBackground: (path: string) => Promise<void>;
}

const KEY_COLOR_PRESETS = [
  { label: 'Green', color: '#00ff00' },
  { label: 'Blue', color: '#0000ff' },
  { label: 'Magenta', color: '#ff00ff' },
  { label: 'Grey', color: '#808080' },
  { label: 'White', color: '#ffffff' },
  { label: 'Black', color: '#000000' },
];

const MATTE_MODELS: { id: MatteModel; label: string }[] = [
  { id: 'birefnet-general', label: 'BiRefNet (general)' },
  { id: 'birefnet-portrait', label: 'BiRefNet (portrait)' },
  { id: 'isnet-general-use', label: 'rembg: ISNet (general)' },
  { id: 'isnet-anime', label: 'rembg: ISNet (anime)' },
  { id: 'u2net', label: 'rembg: U2Net' },
];

const BG_COLOR_PRESETS = [
  { label: 'Slate', color: '#52525b' },
  { label: 'Charcoal', color: '#27272a' },
  { label: 'Cool Blue', color: '#475569' },
  { label: 'Soft Purple', color: '#4c3d5e' },
  { label: 'Off-White', color: '#e4e4e7' },
  { label: 'Warm Sand', color: '#78716c' },
];

interface SliderRowProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  format?: (v: number) => string;
  accent?: string;
  trackGradient?: string;
  onChange: (v: number) => void;
}

function SliderRow({
  label,
  value,
  min,
  max,
  step,
  defaultValue,
  format,
  accent = 'accent-indigo-500',
  trackGradient,
  onChange,
}: SliderRowProps) {
  const modified = Math.abs(value - defaultValue) > 1e-4;
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-zinc-400">
        <span className={modified ? 'text-zinc-200' : ''}>{label}</span>
        <button
          type="button"
          onClick={() => onChange(defaultValue)}
          className={`font-mono transition-colors ${
            modified ? 'text-indigo-300 hover:text-indigo-200' : 'text-zinc-400 hover:text-zinc-200'
          }`}
          title={`Click to reset (${defaultValue})`}
        >
          {format ? format(value) : value.toFixed(2)}
        </button>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        style={trackGradient ? { background: trackGradient } : undefined}
        className={trackGradient ? 'w-full slider-gradient' : `w-full ${accent}`}
      />
    </div>
  );
}

export function ColorPanel({
  state,
  backgrounds,
  matting,
  eyedropperActive,
  onToggleEyedropper,
  bgAdjustActive,
  onToggleBgAdjust,
  showOriginalPreview,
  onToggleOriginalPreview,
  onChange,
  onUploadBackground,
  onDeleteBackground,
}: ColorPanelProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState(false);
  const [relightTarget, setRelightTarget] = useState<'main' | 'bg'>('main');

  const ck: ChromaKeySettings = { ...DEFAULT_CHROMA_KEY, ...(state.chroma_key ?? {}) };
  const ca: ColorAdjustments = { ...DEFAULT_COLOR_ADJUST, ...(state.color_adjust ?? {}) };
  const bgCa: ColorAdjustments = { ...DEFAULT_COLOR_ADJUST, ...(ck.bg_color_adjust ?? {}) };
  const bgEnabled = ck.bg_enabled ?? false;
  const removal = !ck.enabled ? 'none' : (ck.source ?? 'chroma');
  const relightScopeActive = ck.enabled || bgEnabled;
  const bgImageActive = bgEnabled && ck.bg_mode === 'image';
  useEffect(() => {
    if (!bgImageActive) setRelightTarget('main');
  }, [bgImageActive]);
  const editingBgColor = bgImageActive && relightTarget === 'bg';
  const activeCa = editingBgColor ? bgCa : ca;

  const isColorModified = (adj: ColorAdjustments) =>
    Math.abs(adj.exposure) > 1e-4 ||
    Math.abs(adj.contrast) > 1e-4 ||
    Math.abs(adj.gamma - 1) > 1e-4 ||
    Math.abs(adj.highlights) > 1e-4 ||
    Math.abs(adj.midtones) > 1e-4 ||
    Math.abs(adj.shadows) > 1e-4 ||
    Math.abs(adj.saturation) > 1e-4 ||
    Math.abs(adj.temperature) > 1e-4 ||
    Math.abs(adj.tint) > 1e-4;

  const mainColorModified = isColorModified(ca);
  const bgColorModified = isColorModified(bgCa);
  const colorModified = editingBgColor ? bgColorModified : mainColorModified;

  const bgScale = ck.bg_scale ?? 1;
  const bgOffsetX = ck.bg_offset_x ?? 0;
  const bgOffsetY = ck.bg_offset_y ?? 0;
  const bgRotate = ck.bg_rotate ?? 0;
  const bgTransformModified =
    Math.abs(bgScale - 1) > 1e-3 ||
    Math.abs(bgOffsetX) > 1e-4 ||
    Math.abs(bgOffsetY) > 1e-4 ||
    Math.abs(bgRotate) > 1e-3;

  const patchChroma = (patch: Partial<ChromaKeySettings>) => {
    onChange({ chroma_key: { ...ck, ...patch } });
  };

  const patchColor = (patch: Partial<ColorAdjustments>) => {
    if (editingBgColor) {
      patchChroma({ bg_color_adjust: { ...bgCa, ...patch } });
    } else {
      onChange({ color_adjust: { ...ca, ...patch } });
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    try {
      await onUploadBackground(file);
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  return (
    <div className="space-y-5 text-xs">
      {/* Before / After toggle */}
      <div className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-md bg-zinc-950/70 border border-zinc-800">
        <span className="text-[11px] text-zinc-400">Preview Mode</span>
        <button
          type="button"
          onClick={() => onToggleOriginalPreview(!showOriginalPreview)}
          className={`flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-medium transition-colors ${
            showOriginalPreview
              ? 'bg-amber-600/90 text-white'
              : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
          }`}
          title="Toggle between raw image and processed preview"
        >
          <Eye className="w-3 h-3" />
          {showOriginalPreview ? 'Showing Original' : 'Show Original'}
        </button>
      </div>

      {/* Relighting & Color */}
      <section className="space-y-2.5">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px] flex items-center gap-1.5">
            <Sun className="w-3.5 h-3.5 text-amber-400" />
            Relighting & Color
          </h3>
          {colorModified && (
            <button
              type="button"
              onClick={() => {
                if (editingBgColor) {
                  patchChroma({ bg_color_adjust: { ...DEFAULT_COLOR_ADJUST } });
                } else {
                  onChange({ color_adjust: { ...DEFAULT_COLOR_ADJUST, apply_to: ca.apply_to } });
                }
              }}
              className="text-[11px] text-zinc-400 hover:text-red-400 flex items-center gap-0.5"
            >
              <RotateCcw className="w-3 h-3" /> Reset
            </button>
          )}
        </div>

        {bgImageActive ? (
          <div className="grid grid-cols-3 gap-1 bg-zinc-950 p-0.5 rounded-md border border-zinc-800">
            <button
              type="button"
              onClick={() => {
                setRelightTarget('main');
                onChange({ color_adjust: { ...ca, apply_to: 'foreground' } });
              }}
              className={`py-1 rounded text-[11px] font-medium transition-colors flex items-center justify-center gap-1 ${
                !editingBgColor && ca.apply_to === 'foreground'
                  ? 'bg-indigo-600 text-white'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
              title="Relight only the keyed subject"
            >
              Foreground
              {mainColorModified && ca.apply_to === 'foreground' && (
                <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />
              )}
            </button>
            <button
              type="button"
              onClick={() => setRelightTarget('bg')}
              className={`py-1 rounded text-[11px] font-medium transition-colors flex items-center justify-center gap-1 ${
                editingBgColor
                  ? 'bg-emerald-600 text-white'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
              title="Relight only the replacement background image"
            >
              Background
              {bgColorModified && <span className="w-1.5 h-1.5 rounded-full bg-emerald-300" />}
            </button>
            <button
              type="button"
              onClick={() => {
                setRelightTarget('main');
                onChange({ color_adjust: { ...ca, apply_to: 'all' } });
              }}
              className={`py-1 rounded text-[11px] font-medium transition-colors flex items-center justify-center gap-1 ${
                !editingBgColor && ca.apply_to === 'all'
                  ? 'bg-indigo-600 text-white'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
              title="Apply color adjustments to the entire composited image"
            >
              Whole
              {mainColorModified && ca.apply_to === 'all' && (
                <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />
              )}
            </button>
          </div>
        ) : relightScopeActive ? (
          <div className="grid grid-cols-2 gap-1 bg-zinc-950 p-0.5 rounded-md border border-zinc-800">
            {(
              [
                { id: 'foreground', label: 'Foreground Only' },
                { id: 'all', label: 'Whole Image' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onChange({ color_adjust: { ...ca, apply_to: opt.id } })}
                className={`py-1 rounded text-[11px] font-medium transition-colors ${
                  ca.apply_to === opt.id
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
                title={
                  opt.id === 'foreground'
                    ? 'Relight only the keyed character to match the replacement background'
                    : 'Apply color adjustments to the entire composited image'
                }
              >
                {opt.label}
              </button>
            ))}
          </div>
        ) : null}

        <SliderRow
          label="Exposure"
          value={activeCa.exposure}
          min={-2}
          max={2}
          step={0.05}
          defaultValue={0}
          format={(v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)} EV`}
          onChange={(v) => patchColor({ exposure: v })}
        />
        <SliderRow
          label="Contrast"
          value={activeCa.contrast}
          min={-1}
          max={1}
          step={0.02}
          defaultValue={0}
          format={(v) => `${v >= 0 ? '+' : ''}${Math.round(v * 100)}%`}
          onChange={(v) => patchColor({ contrast: v })}
        />
        <SliderRow
          label="Gamma"
          value={activeCa.gamma}
          min={0.2}
          max={3}
          step={0.05}
          defaultValue={1}
          format={(v) => v.toFixed(2)}
          onChange={(v) => patchColor({ gamma: v })}
        />
        <SliderRow
          label="Highlights"
          value={activeCa.highlights}
          min={-1}
          max={1}
          step={0.02}
          defaultValue={0}
          format={(v) => `${v >= 0 ? '+' : ''}${Math.round(v * 100)}%`}
          onChange={(v) => patchColor({ highlights: v })}
        />
        <SliderRow
          label="Midtones"
          value={activeCa.midtones ?? 0}
          min={-1}
          max={1}
          step={0.02}
          defaultValue={0}
          format={(v) => `${v >= 0 ? '+' : ''}${Math.round(v * 100)}%`}
          onChange={(v) => patchColor({ midtones: v })}
        />
        <SliderRow
          label="Shadows"
          value={activeCa.shadows}
          min={-1}
          max={1}
          step={0.02}
          defaultValue={0}
          format={(v) => `${v >= 0 ? '+' : ''}${Math.round(v * 100)}%`}
          onChange={(v) => patchColor({ shadows: v })}
        />
        <SliderRow
          label="Saturation"
          value={activeCa.saturation}
          min={-1}
          max={1}
          step={0.02}
          defaultValue={0}
          format={(v) => `${v >= 0 ? '+' : ''}${Math.round(v * 100)}%`}
          onChange={(v) => patchColor({ saturation: v })}
        />
        <SliderRow
          label="Temperature"
          value={activeCa.temperature}
          min={-1}
          max={1}
          step={0.02}
          defaultValue={0}
          format={(v) => `${v >= 0 ? '+' : ''}${Math.round(v * 100)}`}
          trackGradient="linear-gradient(to right, #3b82f6, #a1a1aa, #f59e0b)"
          onChange={(v) => patchColor({ temperature: v })}
        />
        <SliderRow
          label="Tint"
          value={activeCa.tint}
          min={-1}
          max={1}
          step={0.02}
          defaultValue={0}
          format={(v) => `${v >= 0 ? '+' : ''}${Math.round(v * 100)}`}
          trackGradient="linear-gradient(to right, #22c55e, #a1a1aa, #e879f9)"
          onChange={(v) => patchColor({ tint: v })}
        />
      </section>

      {/* Background Removal */}
      <section className="space-y-3 pt-3 border-t border-zinc-800">
        <div className="flex items-center justify-between gap-2">
          <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px] flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
            Background Removal
          </h3>
          <select
            value={removal}
            onChange={(e) => {
              const next = e.target.value;
              patchChroma(
                next === 'none' ? { enabled: false } : { enabled: true, source: next as 'chroma' | 'model' },
              );
            }}
            aria-label="Background removal method"
            className="bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1 text-[11px] text-zinc-200"
          >
            <option value="none">None</option>
            <option value="chroma">Chroma Key</option>
            <option value="model">Model</option>
          </select>
        </div>

        {removal === 'model' && (
          <div className="space-y-1.5">
            <select
              value={ck.model}
              onChange={(e) => patchChroma({ model: e.target.value as MatteModel })}
              aria-label="Background removal model"
              className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-zinc-200"
            >
              {MATTE_MODELS.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
            <p className="text-zinc-500" role="status">
              {matting ? 'Removing background...' : 'The first use of a model downloads its weights.'}
            </p>
          </div>
        )}

        {removal === 'chroma' && (
          <div className="space-y-3">
            {/* Key Color */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-zinc-400">
                <span>Key Color</span>
                <span className="font-mono text-zinc-300 uppercase">{ck.key_color}</span>
              </div>
              <div className="flex items-center gap-1.5">
                <input
                  type="color"
                  value={ck.key_color}
                  onChange={(e) => patchChroma({ key_color: e.target.value })}
                  className="w-8 h-7 rounded bg-zinc-950 border border-zinc-700 cursor-pointer p-0.5"
                  title="Pick key color"
                />
                <button
                  type="button"
                  onClick={onToggleEyedropper}
                  className={`flex items-center gap-1 px-2 py-1 rounded text-[11px] font-medium transition-colors ${
                    eyedropperActive
                      ? 'bg-emerald-600 text-white'
                      : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-200'
                  }`}
                  title="Click on the image to sample the background color"
                >
                  <Pipette className="w-3 h-3" />
                  {eyedropperActive ? 'Click Image...' : 'Eyedropper'}
                </button>
                <div className="flex items-center gap-1 ml-auto">
                  {KEY_COLOR_PRESETS.map((p) => (
                    <button
                      key={p.label}
                      type="button"
                      onClick={() => patchChroma({ key_color: p.color })}
                      className={`w-4 h-4 rounded-sm border ${
                        ck.key_color.toLowerCase() === p.color
                          ? 'border-white scale-110'
                          : 'border-zinc-600'
                      }`}
                      style={{ backgroundColor: p.color }}
                      title={p.label}
                    />
                  ))}
                </div>
              </div>
            </div>

            <SliderRow
              label="Similarity"
              value={ck.similarity}
              min={0.01}
              max={0.85}
              step={0.01}
              defaultValue={DEFAULT_CHROMA_KEY.similarity}
              format={(v) => `${Math.round(v * 100)}%`}
              accent="accent-emerald-500"
              onChange={(v) => patchChroma({ similarity: v })}
            />
            <SliderRow
              label="Edge Smoothness"
              value={ck.smoothness}
              min={0.01}
              max={0.5}
              step={0.01}
              defaultValue={DEFAULT_CHROMA_KEY.smoothness}
              format={(v) => `${Math.round(v * 100)}%`}
              accent="accent-emerald-500"
              onChange={(v) => patchChroma({ smoothness: v })}
            />
            <SliderRow
              label="Despill"
              value={ck.despill}
              min={0}
              max={1}
              step={0.02}
              defaultValue={DEFAULT_CHROMA_KEY.despill}
              format={(v) => `${Math.round(v * 100)}%`}
              accent="accent-emerald-500"
              onChange={(v) => patchChroma({ despill: v })}
            />

            <button
              type="button"
              onClick={() =>
                patchChroma({
                  enabled: false,
                  key_color: DEFAULT_CHROMA_KEY.key_color,
                  similarity: DEFAULT_CHROMA_KEY.similarity,
                  smoothness: DEFAULT_CHROMA_KEY.smoothness,
                  despill: DEFAULT_CHROMA_KEY.despill,
                })
              }
              className="w-full flex items-center justify-center gap-1.5 py-1.5 rounded-md bg-zinc-800 hover:bg-red-900/60 text-zinc-300 hover:text-red-200 transition-colors"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Reset Chroma Key
            </button>
          </div>
        )}
      </section>

      {/* Replacement Background (independent of chroma key for transparent PNGs) */}
      <section className="space-y-3 pt-3 border-t border-zinc-800">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px] flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-indigo-400" />
            Replacement Background
          </h3>
          <label className="flex items-center gap-1.5 cursor-pointer text-[11px] text-zinc-300">
            <input
              type="checkbox"
              checked={bgEnabled}
              onChange={(e) => patchChroma({ bg_enabled: e.target.checked })}
              className="accent-indigo-500"
            />
            Enable
          </label>
        </div>

        {bgEnabled && (
          <div className="space-y-2">
            <div className="grid grid-cols-3 gap-1 bg-zinc-950 p-0.5 rounded-md border border-zinc-800">
              {(
                [
                  { id: 'color', label: 'Solid Color' },
                  { id: 'image', label: 'Image' },
                  { id: 'transparent', label: 'Transparent' },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => patchChroma({ bg_mode: m.id })}
                  className={`py-1 rounded text-[11px] font-medium transition-colors ${
                    ck.bg_mode === m.id
                      ? 'bg-indigo-600 text-white'
                      : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>

            {ck.bg_mode === 'color' && (
              <div className="flex items-center gap-2 pt-1">
                <input
                  type="color"
                  value={ck.bg_color}
                  onChange={(e) => patchChroma({ bg_color: e.target.value })}
                  className="w-8 h-7 rounded bg-zinc-950 border border-zinc-700 cursor-pointer p-0.5"
                />
                <div className="flex items-center gap-1.5 flex-wrap">
                  {BG_COLOR_PRESETS.map((p) => (
                    <button
                      key={p.label}
                      type="button"
                      onClick={() => patchChroma({ bg_color: p.color })}
                      className={`w-5 h-5 rounded border ${
                        ck.bg_color.toLowerCase() === p.color
                          ? 'border-white scale-110'
                          : 'border-zinc-600'
                      }`}
                      style={{ backgroundColor: p.color }}
                      title={p.label}
                    />
                  ))}
                </div>
              </div>
            )}

            {ck.bg_mode === 'image' && (
              <div className="space-y-2 pt-1">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  className="hidden"
                />
                <button
                  type="button"
                  disabled={uploading}
                  onClick={() => fileInputRef.current?.click()}
                  className="w-full flex items-center justify-center gap-1.5 py-1.5 rounded-md bg-zinc-800 hover:bg-indigo-600 disabled:opacity-40 text-zinc-200 hover:text-white font-medium transition-colors"
                >
                  <Upload className="w-3.5 h-3.5" />
                  {uploading ? 'Uploading...' : 'Upload Background Image'}
                </button>

                {backgrounds.length > 0 && (
                  <div className="grid grid-cols-3 gap-1.5 max-h-36 overflow-y-auto pr-0.5">
                    {backgrounds.map((bg) => {
                      const selected = ck.bg_image === bg.path;
                      return (
                        <div
                          key={bg.path}
                          className={`relative group rounded overflow-hidden border cursor-pointer aspect-video bg-zinc-950 ${
                            selected ? 'border-indigo-400 ring-1 ring-indigo-400' : 'border-zinc-800 hover:border-zinc-600'
                          }`}
                          onClick={() => patchChroma({ bg_image: bg.path })}
                          title={bg.name}
                        >
                          <img
                            src={api.backgroundUrl(bg.path)}
                            alt={bg.name}
                            className="w-full h-full object-cover"
                          />
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onDeleteBackground(bg.path);
                            }}
                            className="absolute top-0.5 right-0.5 p-0.5 rounded bg-black/70 text-zinc-300 hover:text-red-400 opacity-0 group-hover:opacity-100 transition-opacity"
                            title="Remove saved background"
                          >
                            <Trash2 className="w-2.5 h-2.5" />
                          </button>
                        </div>
                      );
                    })}
                  </div>
                )}

                <div className="flex items-center justify-between gap-2">
                  <span className="text-zinc-400">BG Fit</span>
                  <div className="flex gap-1">
                    {(['cover', 'contain', 'stretch'] as const).map((fit) => (
                      <button
                        key={fit}
                        type="button"
                        onClick={() => patchChroma({ bg_fit: fit })}
                        className={`px-2 py-0.5 rounded text-[10px] capitalize font-medium ${
                          ck.bg_fit === fit
                            ? 'bg-indigo-600 text-white'
                            : 'bg-zinc-800 text-zinc-400 hover:text-zinc-200'
                        }`}
                      >
                        {fit}
                      </button>
                    ))}
                  </div>
                </div>

                <button
                  type="button"
                  onClick={onToggleBgAdjust}
                  className={`w-full flex items-center justify-center gap-1.5 py-1.5 rounded-md font-medium transition-colors ${
                    bgAdjustActive
                      ? 'bg-emerald-600 text-white'
                      : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-200'
                  }`}
                  title="Drag to pan · Scroll to scale · Ctrl+Scroll for fine scale · Alt+Drag/Scroll to rotate · Arrow keys to nudge"
                >
                  <Move className="w-3.5 h-3.5" />
                  {bgAdjustActive ? 'Adjusting BG on Canvas (Active)' : 'Adjust BG on Canvas'}
                </button>

                <SliderRow
                  label="BG Zoom"
                  value={bgScale}
                  min={0.1}
                  max={5}
                  step={0.05}
                  defaultValue={1}
                  format={(v) => `${Math.round(v * 100)}%`}
                  accent="accent-indigo-500"
                  onChange={(v) => patchChroma({ bg_scale: v })}
                />
                <SliderRow
                  label="BG Pan X"
                  value={bgOffsetX}
                  min={-1}
                  max={1}
                  step={0.01}
                  defaultValue={0}
                  format={(v) => `${v >= 0 ? '+' : ''}${Math.round(v * 100)}%`}
                  accent="accent-indigo-500"
                  onChange={(v) => patchChroma({ bg_offset_x: v })}
                />
                <SliderRow
                  label="BG Pan Y"
                  value={bgOffsetY}
                  min={-1}
                  max={1}
                  step={0.01}
                  defaultValue={0}
                  format={(v) => `${v >= 0 ? '+' : ''}${Math.round(v * 100)}%`}
                  accent="accent-indigo-500"
                  onChange={(v) => patchChroma({ bg_offset_y: v })}
                />
                <SliderRow
                  label="BG Rotation"
                  value={bgRotate}
                  min={-180}
                  max={180}
                  step={1}
                  defaultValue={0}
                  format={(v) => `${v >= 0 ? '+' : ''}${Math.round(v)}°`}
                  accent="accent-indigo-500"
                  onChange={(v) => patchChroma({ bg_rotate: v })}
                />
                {bgTransformModified && (
                  <button
                    type="button"
                    onClick={() =>
                      patchChroma({
                        bg_scale: 1,
                        bg_offset_x: 0,
                        bg_offset_y: 0,
                        bg_rotate: 0,
                      })
                    }
                    className="w-full flex items-center justify-center gap-1 py-1 rounded bg-zinc-800/80 hover:bg-zinc-700 text-[11px] text-zinc-300"
                  >
                    <RotateCcw className="w-3 h-3" /> Reset BG Transform
                  </button>
                )}

                <SliderRow
                  label="BG Blur (Depth of Field)"
                  value={ck.bg_blur}
                  min={0}
                  max={30}
                  step={0.5}
                  defaultValue={0}
                  format={(v) => `${v.toFixed(1)} px`}
                  accent="accent-indigo-500"
                  onChange={(v) => patchChroma({ bg_blur: v })}
                />
              </div>
            )}

            {ck.bg_mode === 'transparent' && (
              <p className="text-[10px] text-zinc-500 leading-relaxed">
                Exports with alpha channel when output format is <code className="text-zinc-400">PNG</code> or <code className="text-zinc-400">WEBP</code>.
              </p>
            )}

            <button
              type="button"
              onClick={() =>
                patchChroma({
                  bg_enabled: false,
                  bg_mode: DEFAULT_CHROMA_KEY.bg_mode,
                  bg_color: DEFAULT_CHROMA_KEY.bg_color,
                  bg_image: DEFAULT_CHROMA_KEY.bg_image,
                  bg_blur: DEFAULT_CHROMA_KEY.bg_blur,
                  bg_fit: DEFAULT_CHROMA_KEY.bg_fit,
                  bg_scale: DEFAULT_CHROMA_KEY.bg_scale,
                  bg_offset_x: DEFAULT_CHROMA_KEY.bg_offset_x,
                  bg_offset_y: DEFAULT_CHROMA_KEY.bg_offset_y,
                  bg_rotate: DEFAULT_CHROMA_KEY.bg_rotate,
                  bg_color_adjust: { ...DEFAULT_COLOR_ADJUST },
                })
              }
              className="w-full flex items-center justify-center gap-1.5 py-1.5 rounded-md bg-zinc-800 hover:bg-red-900/60 text-zinc-300 hover:text-red-200 transition-colors"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Reset Background
            </button>
          </div>
        )}
      </section>
    </div>
  );
}
