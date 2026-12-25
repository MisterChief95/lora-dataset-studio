import { useEffect, useRef, useState } from 'react';
import { Download, Save, ShieldBan, Trash2, Type, Upload } from 'lucide-react';
import type { AppSettings, GenBackend, UpscalerMode } from '../types';

interface SettingsViewProps {
  settings: AppSettings;
  /** False until the saved settings have arrived: saving before then would overwrite them with defaults. */
  loaded: boolean;
  hasWorkspace: boolean;
  orphanCount: number;
  onSave: (next: AppSettings) => Promise<void>;
  onStripBannedFromWorkspace: () => Promise<void>;
  onPurgeThumbCache: () => Promise<void>;
  onPruneOrphans: () => Promise<void>;
}

function parseTagFile(text: string): string[] {
  return text
    .split(/[\r\n,]+/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && !line.startsWith('#'));
}

export function SettingsView({
  settings,
  loaded,
  hasWorkspace,
  orphanCount,
  onSave,
  onStripBannedFromWorkspace,
  onPurgeThumbCache,
  onPruneOrphans,
}: SettingsViewProps) {
  const [draft, setDraft] = useState<AppSettings>(settings);
  const [bannedText, setBannedText] = useState(settings.banned_tags.join('\n'));
  const [saving, setSaving] = useState(false);
  const [stripping, setStripping] = useState(false);
  const [purging, setPurging] = useState(false);
  const [pruning, setPruning] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setDraft(settings);
    setBannedText(settings.banned_tags.join('\n'));
  }, [settings]);

  // Live preview of font scale while adjusting on the Settings page
  useEffect(() => {
    document.documentElement.style.fontSize = `${draft.ui_font_scale ?? 100}%`;
    return () => {
      document.documentElement.style.fontSize = `${settings.ui_font_scale ?? 100}%`;
    };
  }, [draft.ui_font_scale, settings.ui_font_scale]);

  const parsedBanned = parseTagFile(bannedText);

  const handleSave = async () => {
    setSaving(true);
    try {
      await onSave({ ...draft, banned_tags: parsedBanned });
    } finally {
      setSaving(false);
    }
  };

  const handleImportTxt = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const content = await file.text();
    const imported = parseTagFile(content);
    const merged = Array.from(
      new Set([...parsedBanned, ...imported].map((t) => t.trim()).filter(Boolean)),
    );
    setBannedText(merged.join('\n'));
    e.target.value = '';
  };

  const handleExportTxt = () => {
    const blob = new Blob([parsedBanned.join('\n') + '\n'], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'banned_tags.txt';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex-1 overflow-y-auto bg-zinc-950 p-6">
      <div className="max-w-3xl mx-auto space-y-6 text-xs">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-base font-semibold text-zinc-100">Studio Settings</h1>
            <p className="text-zinc-500 mt-0.5">
              Saved globally across all datasets (~/.lora-dataset-studio-settings.json).
            </p>
          </div>
          <button
            onClick={handleSave}
            disabled={saving || !loaded}
            className="flex items-center gap-1.5 px-4 py-2 rounded-md bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white font-semibold"
          >
            <Save className="w-3.5 h-3.5" />
            {saving ? 'Saving...' : 'Save Settings'}
          </button>
        </div>

        {/* Appearance / Font Size */}
        <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-zinc-200 flex items-center gap-1.5">
                <Type className="w-4 h-4 text-indigo-400" />
                Interface Font Size
              </h2>
              <p className="text-[11px] text-zinc-400 mt-0.5">
                Scales text and controls across the whole app (saved globally).
              </p>
            </div>
            <span className="font-mono text-sm font-semibold text-indigo-300">
              {draft.ui_font_scale ?? 100}%
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <input
              type="range"
              min={80}
              max={150}
              step={5}
              value={draft.ui_font_scale ?? 100}
              onChange={(e) => setDraft({ ...draft, ui_font_scale: Number(e.target.value) })}
              className="flex-1 min-w-[180px] accent-indigo-500"
            />
            <div className="flex gap-1.5">
              {[85, 100, 115, 130].map((pct) => (
                <button
                  key={pct}
                  onClick={() => setDraft({ ...draft, ui_font_scale: pct })}
                  className={`px-2.5 py-1 rounded-md font-medium transition-colors ${
                    (draft.ui_font_scale ?? 100) === pct
                      ? 'bg-indigo-600 text-white'
                      : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
                  }`}
                >
                  {pct}%
                </button>
              ))}
            </div>
          </div>

          <div className="pt-3 border-t border-zinc-800/80 flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-zinc-200 font-medium">Thumbnail Display</div>
              <div className="text-[11px] text-zinc-400">
                Choose whether gallery & bulk thumbnails zoom-to-fill the square or fit the entire
                edited image.
              </div>
            </div>
            <div className="flex gap-1.5">
              {(
                [
                  { id: 'cover', label: 'Zoom to Fill' },
                  { id: 'contain', label: 'Fit Image' },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  onClick={() => setDraft({ ...draft, thumbnail_fit: opt.id })}
                  className={`px-3 py-1.5 rounded-md font-medium transition-colors ${
                    (draft.thumbnail_fit ?? 'cover') === opt.id
                      ? 'bg-indigo-600 text-white'
                      : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {hasWorkspace && (
            <div className="pt-3 border-t border-zinc-800/80 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="text-zinc-200 font-medium">Project Thumbnail Cache</div>
                  <div className="text-[11px] text-zinc-400">
                    Clear cached preview JPEGs in <code className="text-zinc-300">output/.thumb_cache/</code>{' '}
                    so all thumbnails regenerate fresh.
                  </div>
                </div>
                <button
                  disabled={purging}
                  onClick={async () => {
                    setPurging(true);
                    try {
                      await onPurgeThumbCache();
                    } finally {
                      setPurging(false);
                    }
                  }}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-zinc-800 hover:bg-red-900/70 disabled:opacity-40 text-zinc-200 hover:text-red-200 font-medium transition-colors"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  {purging ? 'Purging...' : 'Purge Thumbnail Cache'}
                </button>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-3 border-t border-zinc-800/60">
                <div>
                  <div className="text-zinc-200 font-medium">
                    Orphaned Project Data{orphanCount > 0 ? ` (${orphanCount} deleted)` : ''}
                  </div>
                  <div className="text-[11px] text-zinc-400">
                    Remove manifest entries, inpaint/mask caches, and exports for source images that
                    were deleted outside the app.
                  </div>
                </div>
                <button
                  disabled={pruning}
                  onClick={async () => {
                    setPruning(true);
                    try {
                      await onPruneOrphans();
                    } finally {
                      setPruning(false);
                    }
                  }}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-zinc-800 hover:bg-amber-700/80 disabled:opacity-40 text-zinc-200 hover:text-white font-medium transition-colors"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  {pruning ? 'Pruning...' : 'Prune Deleted Files'}
                </button>
              </div>
            </div>
          )}
        </section>

        {/* Global Banned / Deprecated Tag List */}
        <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-zinc-200 flex items-center gap-1.5">
                <ShieldBan className="w-4 h-4 text-amber-400" />
                Global Banned / Deprecated Tags ({parsedBanned.length})
              </h2>
              <p className="text-[11px] text-zinc-400 mt-0.5">
                One tag per line or comma-separated. Matching is case-insensitive and treats
                underscores and spaces as equivalent. Lines starting with <code className="text-zinc-300">#</code> are ignored.
              </p>
            </div>
            <div className="flex items-center gap-1.5">
              <input
                ref={fileInputRef}
                type="file"
                accept=".txt,text/plain"
                onChange={handleImportTxt}
                className="hidden"
              />
              <button
                onClick={() => fileInputRef.current?.click()}
                className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-200 font-medium"
              >
                <Upload className="w-3.5 h-3.5 text-indigo-400" />
                Import .txt
              </button>
              <button
                onClick={handleExportTxt}
                disabled={parsedBanned.length === 0}
                className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 font-medium"
              >
                <Download className="w-3.5 h-3.5" />
                Export .txt
              </button>
            </div>
          </div>

          <textarea
            rows={10}
            value={bannedText}
            onChange={(e) => setBannedText(e.target.value)}
            placeholder={'# Deprecated or unwanted tags\nwatermark\nartist name\nlowres\nbad_anatomy'}
            className="w-full bg-zinc-950 border border-zinc-800 rounded-md p-3 font-mono text-xs text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500 resize-y"
          />

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <label className="flex items-center gap-2 text-zinc-300 cursor-pointer">
              <input
                type="checkbox"
                checked={draft.auto_filter_banned}
                onChange={(e) => setDraft({ ...draft, auto_filter_banned: e.target.checked })}
                className="accent-indigo-500"
              />
              Automatically filter banned tags during auto-captioning
            </label>

            {hasWorkspace && (
              <button
                disabled={stripping || parsedBanned.length === 0}
                onClick={async () => {
                  setStripping(true);
                  try {
                    await onSave({ ...draft, banned_tags: parsedBanned });
                    await onStripBannedFromWorkspace();
                  } finally {
                    setStripping(false);
                  }
                }}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-amber-600/90 hover:bg-amber-500 disabled:opacity-40 text-white font-medium"
              >
                <ShieldBan className="w-3.5 h-3.5" />
                {stripping ? 'Stripping...' : 'Save & Strip from Open Workspace'}
              </button>
            )}
          </div>
        </section>

        {/* Default Export / Resize Settings */}
        <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-zinc-200">Default New-Image Settings</h2>
            <p className="text-[11px] text-zinc-400 mt-0.5">
              Applied to images that don't yet have saved edits in a workspace manifest.
            </p>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
            <label className="space-y-1">
              <span className="text-zinc-400">Default Target MP</span>
              <input
                type="number"
                min={0.05}
                max={25}
                step={0.05}
                value={draft.default_target_mp ?? ''}
                placeholder="Original"
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  setDraft({
                    ...draft,
                    default_target_mp: Number.isFinite(v) && v > 0 ? v : null,
                  });
                }}
                className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-zinc-200 focus:outline-none focus:border-indigo-500"
              />
            </label>

            <label className="space-y-1">
              <span className="text-zinc-400">Snap Multiple</span>
              <select
                value={draft.default_round_to}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    default_round_to: Number(e.target.value) as 8 | 16 | 32 | 64,
                  })
                }
                className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-zinc-200 focus:outline-none focus:border-indigo-500"
              >
                <option value={64}>64 px</option>
                <option value={32}>32 px</option>
                <option value={16}>16 px</option>
                <option value={8}>8 px</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-zinc-400">Export Format (new projects)</span>
              <select
                value={draft.default_output_format}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    default_output_format: e.target.value as 'png' | 'jpg' | 'webp',
                  })
                }
                className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-zinc-200 focus:outline-none focus:border-indigo-500"
              >
                <option value="png">PNG</option>
                <option value="jpg">JPG</option>
                <option value="webp">WEBP</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-zinc-400">Default Upscaler</span>
              <select
                value={draft.default_upscaler}
                onChange={(e) =>
                  setDraft({ ...draft, default_upscaler: e.target.value as UpscalerMode })
                }
                className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-zinc-200 focus:outline-none focus:border-indigo-500"
              >
                <option value="lanczos">Lanczos (CPU)</option>
                <option value="spandrel">Spandrel (GPU)</option>
              </select>
            </label>

            <label className="space-y-1" title="For new projects. Use -masklabel for Fizgig or OneTrainer">
              <span className="text-zinc-400">Default Mask Suffix</span>
              <input
                type="text"
                value={draft.default_mask_suffix ?? '_mask'}
                placeholder="_mask"
                onChange={(e) =>
                  setDraft({ ...draft, default_mask_suffix: e.target.value })
                }
                className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 font-mono text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500"
              />
            </label>
          </div>
        </section>

        {/* Generative backend */}
        <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-zinc-200">Generative Backend</h2>
            <p className="text-[11px] text-zinc-400 mt-0.5">
              Runs SDXL inpainting, Qwen image editing and prompt enhancement. Can only be changed on the computer running the app, except for the backend choice.
            </p>
          </div>

          <label className="block space-y-1">
            <span className="text-zinc-400">Backend</span>
            <select
              value={draft.gen_backend}
              onChange={(e) => setDraft({ ...draft, gen_backend: e.target.value as GenBackend })}
              className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-zinc-200 focus:outline-none focus:border-indigo-500"
            >
              <option value="diffusers">Built-in (diffusers)</option>
              <option value="comfyui">ComfyUI</option>
            </select>
          </label>

          {(draft.gen_backend === 'comfyui'
            ? ([
                ['comfyui_url', 'ComfyUI URL (localhost or private IP)', 'http://127.0.0.1:8188'],
                ['comfyui_sdxl_checkpoint', 'SDXL inpaint checkpoint (name as ComfyUI lists it)', 'sdxl_inpaint.safetensors'],
                ['comfyui_inpaint_workflow', 'Custom inpaint workflow, API format (optional)', 'Bundled workflow'],
                ['comfyui_qwen_unet', 'Qwen diffusion model (diffusion_models)', 'qwen_image_2.1_int8_convrot.safetensors'],
                ['comfyui_qwen_clip', 'Qwen text encoder (text_encoders)', 'qwen3vl_8b_int8_convrot.safetensors'],
                ['comfyui_qwen_vae', 'Qwen VAE (vae)', 'qwen_image_2.1_vae_bf16.safetensors'],
                ['comfyui_qwen_lora', 'Qwen edit LoRA (loras, optional)', 'No LoRA'],
                ['comfyui_edit_workflow', 'Custom edit workflow, API format (optional)', 'Bundled workflow'],
                ['comfyui_pe_clip', 'Prompt enhancer text encoder (text_encoders)', 'qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors'],
                ['comfyui_pe_workflow', 'Custom enhance workflow, API format (optional)', 'Bundled workflow'],
                ['qwen_pe_model', 'Prompt enhancer repo or folder (only system_prompt.txt is read)', 'Qwen/Qwen-Image-2.1-PE-I2I'],
              ] as const)
            : ([
                ['sdxl_model', 'SDXL inpaint model (Hugging Face id or diffusers folder)', ''],
                ['qwen_model', 'Qwen edit model (Hugging Face id or diffusers folder)', 'Qwen/Qwen-Image-2.1'],
                ['qwen_lora', 'Qwen edit LoRA file (optional)', 'No LoRA'],
                ['qwen_pe_model', 'Prompt enhancer model (Hugging Face id or folder)', 'Qwen/Qwen-Image-2.1-PE-I2I'],
              ] as const)
          ).map(([key, label, placeholder]) => (
            <label key={key} className="block space-y-1">
              <span className="text-zinc-400">{label}</span>
              <input
                type="text"
                value={draft[key]}
                placeholder={placeholder}
                onChange={(e) => setDraft({ ...draft, [key]: e.target.value })}
                className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 font-mono text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500"
              />
            </label>
          ))}
        </section>
      </div>
    </div>
  );
}
