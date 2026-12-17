import { useMemo, useState } from 'react';
import {
  CheckSquare,
  ExternalLink,
  Loader2,
  MinusCircle,
  PlusCircle,
  Replace,
  ShieldBan,
  Sparkles,
  Square,
  Tag,
} from 'lucide-react';
import { api } from '../api';
import type {
  BooruModel,
  BulkTagAction,
  CaptionMode,
  CaptionRequest,
  CaptionWriteMode,
  FlorenceTask,
  NaturalModel,
  ThumbnailFit,
  WorkspaceImage,
} from '../types';
import { ThumbnailSizeSlider } from './ThumbnailSizeSlider';

interface BulkTagsViewProps {
  images: WorkspaceImage[];
  cacheKeys: Record<string, number>;
  bannedTagCount: number;
  thumbSize: number;
  thumbFit: ThumbnailFit;
  onThumbSizeChange: (size: number) => void;
  captionCfg: CaptionRequest;
  onCaptionCfgChange: (patch: Partial<CaptionRequest>) => void;
  captioning: boolean;
  onBatchCaption: (overwrite: boolean, names: string[] | null) => Promise<void>;
  onBulkAction: (action: BulkTagAction, tags: string[], names: string[] | null) => Promise<void>;
  onFindReplace: (
    find: string,
    replace: string,
    caseSensitive: boolean,
    names: string[] | null,
  ) => Promise<void>;
  onOpenImage: (name: string) => void;
}

function parseTagInput(raw: string): string[] {
  return raw
    .split(/[,\n]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

export function BulkTagsView({
  images,
  cacheKeys,
  bannedTagCount,
  thumbSize,
  thumbFit,
  onThumbSizeChange,
  captionCfg,
  onCaptionCfgChange,
  captioning,
  onBatchCaption,
  onBulkAction,
  onFindReplace,
  onOpenImage,
}: BulkTagsViewProps) {
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [overwriteExisting, setOverwriteExisting] = useState(false);
  const [addTagsInput, setAddTagsInput] = useState('');
  const [removeTagsInput, setRemoveTagsInput] = useState('');
  const [findText, setFindText] = useState('');
  const [replaceText, setReplaceText] = useState('');
  const [caseSensitive, setCaseSensitive] = useState(false);
  const [tagFilter, setTagFilter] = useState('');
  const [folderFilter, setFolderFilter] = useState<string>('__all__');
  const [showExcluded, setShowExcluded] = useState(false);
  const [busy, setBusy] = useState(false);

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

  // Compute tag frequency across target images
  const tagCounts = useMemo(() => {
    const map = new Map<string, number>();
    const subset = selected.size > 0 ? images.filter((i) => selected.has(i.name)) : activeImages;
    for (const img of subset) {
      const seenInImage = new Set<string>();
      for (const line of img.state.caption.split('\n')) {
        for (const raw of line.split(',')) {
          const t = raw.trim();
          if (!t) continue;
          const key = t.toLowerCase();
          if (!seenInImage.has(key)) {
            seenInImage.add(key);
            map.set(t, (map.get(t) ?? 0) + 1);
          }
        }
      }
    }
    const q = tagFilter.trim().toLowerCase();
    return Array.from(map.entries())
      .filter(([tag]) => !q || tag.toLowerCase().includes(q))
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  }, [images, selected, tagFilter]);

  const toggleSelect = (name: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });
  };

  const runAction = async (fn: () => Promise<void>) => {
    setBusy(true);
    try {
      await fn();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex-1 flex min-h-0 bg-zinc-950">
      {/* Left: Image selection & captions preview */}
      <div className="flex-1 flex flex-col min-w-0 border-r border-zinc-800">
        <div className="px-4 py-2.5 border-b border-zinc-800 bg-zinc-900/50 flex items-center justify-between text-xs">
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
              Applying edits to: <strong className="text-zinc-200">{scopeLabel}</strong>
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
                    <p
                      className="text-[11px] text-zinc-400 line-clamp-2 whitespace-pre-wrap break-words"
                      title={img.state.caption}
                    >
                      {img.state.caption.trim() || (
                        <span className="italic text-zinc-600">No caption</span>
                      )}
                    </p>
                  </div>
                </div>
              );
            })}
          </div>
          {images.length === 0 && (
            <div className="text-center py-16 text-xs text-zinc-500">
              Open a workspace folder first to edit tags in bulk.
            </div>
          )}
        </div>
      </div>

      {/* Right: Bulk Auto-Caption + Bulk Operations + Tag Frequency */}
      <aside className="w-96 shrink-0 bg-zinc-900/60 flex flex-col h-full overflow-y-auto p-4 space-y-5 text-xs">
        {/* Bulk Auto-Caption */}
        <section className="space-y-2 pb-3 border-b border-zinc-800">
          <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px] flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-indigo-400" />
            Bulk Auto-Caption ({scopeLabel})
          </h3>

          <div className="grid grid-cols-3 gap-1">
            {(
              [
                { id: 'booru', label: 'Booru' },
                { id: 'natural', label: 'Natural' },
                { id: 'combined', label: 'Combined' },
              ] as { id: CaptionMode; label: string }[]
            ).map((m) => (
              <button
                key={m.id}
                onClick={() => onCaptionCfgChange({ mode: m.id })}
                className={`py-1 rounded font-medium text-[11px] transition-colors ${
                  captionCfg.mode === m.id
                    ? 'bg-indigo-600 text-white'
                    : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          {(captionCfg.mode === 'booru' || captionCfg.mode === 'combined') && (
            <div className="space-y-1.5">
              <select
                value={captionCfg.booru_model}
                onChange={(e) => onCaptionCfgChange({ booru_model: e.target.value as BooruModel })}
                className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-zinc-200 focus:outline-none focus:border-indigo-500"
              >
                <option value="pixai_v1">PixAI Tagger v1.0 (Latest)</option>
                <option value="pixai_v09">PixAI Tagger v0.9</option>
                <option value="joytag">JoyTag (Photo / 3D / Anime)</option>
                <option value="wd14_eva02">WD14 EVA02-Large v3</option>
                <option value="wd14_vit_large">WD14 ViT-Large v3</option>
                <option value="wd14_swinv2">WD14 SwinV2 v3</option>
                <option value="wd14_convnext">WD14 ConvNeXt v3</option>
              </select>
              <div className="flex items-center gap-2 text-[11px] text-zinc-400">
                <span className="shrink-0">Thresh {captionCfg.threshold.toFixed(2)}</span>
                <input
                  type="range"
                  min={0.1}
                  max={0.85}
                  step={0.05}
                  value={captionCfg.threshold}
                  onChange={(e) => onCaptionCfgChange({ threshold: parseFloat(e.target.value) })}
                  className="flex-1 accent-indigo-500"
                />
              </div>
            </div>
          )}

          {(captionCfg.mode === 'natural' || captionCfg.mode === 'combined') && (
            <div className="space-y-1.5">
              <select
                value={captionCfg.natural_model}
                onChange={(e) =>
                  onCaptionCfgChange({ natural_model: e.target.value as NaturalModel })
                }
                className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-zinc-200 focus:outline-none focus:border-indigo-500"
              >
                <option value="florence2_large">Florence-2 Large</option>
                <option value="florence2_base">Florence-2 Base</option>
                <option value="joycaption">JoyCaption Alpha 2</option>
                <option value="blip2">BLIP-2 OPT 2.7B</option>
              </select>
              {(captionCfg.natural_model === 'florence2_large' ||
                captionCfg.natural_model === 'florence2_base') && (
                <select
                  value={captionCfg.florence_task}
                  onChange={(e) =>
                    onCaptionCfgChange({ florence_task: e.target.value as FlorenceTask })
                  }
                  className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-zinc-200 focus:outline-none focus:border-indigo-500"
                >
                  <option value="<CAPTION>">Short (&lt;CAPTION&gt;)</option>
                  <option value="<DETAILED_CAPTION>">Medium (&lt;DETAILED_CAPTION&gt;)</option>
                  <option value="<MORE_DETAILED_CAPTION>">Long (&lt;MORE_DETAILED_CAPTION&gt;)</option>
                </select>
              )}
            </div>
          )}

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
                onClick={() => onCaptionCfgChange({ write_mode: wm.id })}
                className={`py-1 rounded font-medium text-[11px] transition-colors ${
                  captionCfg.write_mode === wm.id
                    ? 'bg-indigo-600 text-white'
                    : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
                }`}
              >
                {wm.label}
              </button>
            ))}
          </div>

          {captionCfg.write_mode === 'replace' && (
            <label className="flex items-center gap-1.5 text-[11px] text-zinc-400 cursor-pointer">
              <input
                type="checkbox"
                checked={overwriteExisting}
                onChange={(e) => setOverwriteExisting(e.target.checked)}
                className="accent-indigo-500"
              />
              Overwrite images that already have captions
            </label>
          )}

          <button
            disabled={busy || captioning || activeImages.length === 0}
            onClick={() =>
              runAction(() =>
                onBatchCaption(
                  captionCfg.write_mode !== 'replace' || overwriteExisting,
                  targetNames,
                ),
              )
            }
            className="w-full flex items-center justify-center gap-1.5 py-2 rounded-md bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white font-semibold transition-colors"
          >
            {captioning ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Sparkles className="w-3.5 h-3.5" />
            )}
            {captioning ? 'Captioning...' : `Auto-Caption (${scopeLabel})`}
          </button>
        </section>

        {/* Add tags */}
        <section className="space-y-2">
          <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px] flex items-center gap-1.5">
            <PlusCircle className="w-3.5 h-3.5 text-emerald-400" />
            Add Tags ({scopeLabel})
          </h3>
          <input
            type="text"
            value={addTagsInput}
            onChange={(e) => setAddTagsInput(e.target.value)}
            placeholder="e.g. ohwx style, detailed lighting"
            className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2.5 py-1.5 text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500"
          />
          <div className="grid grid-cols-2 gap-1.5">
            <button
              disabled={busy || !addTagsInput.trim() || images.length === 0}
              onClick={() =>
                runAction(async () => {
                  await onBulkAction('add_prefix', parseTagInput(addTagsInput), targetNames);
                  setAddTagsInput('');
                })
              }
              className="py-1.5 rounded-md bg-emerald-700 hover:bg-emerald-600 disabled:opacity-40 text-white font-medium"
            >
              Prepend (Start)
            </button>
            <button
              disabled={busy || !addTagsInput.trim() || images.length === 0}
              onClick={() =>
                runAction(async () => {
                  await onBulkAction('add_suffix', parseTagInput(addTagsInput), targetNames);
                  setAddTagsInput('');
                })
              }
              className="py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 font-medium"
            >
              Append (End)
            </button>
          </div>
        </section>

        {/* Remove tags */}
        <section className="space-y-2 pt-3 border-t border-zinc-800">
          <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px] flex items-center gap-1.5">
            <MinusCircle className="w-3.5 h-3.5 text-red-400" />
            Remove Tags ({scopeLabel})
          </h3>
          <input
            type="text"
            value={removeTagsInput}
            onChange={(e) => setRemoveTagsInput(e.target.value)}
            placeholder="Comma-separated tags to remove..."
            className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2.5 py-1.5 text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500"
          />
          <div className="grid grid-cols-2 gap-1.5">
            <button
              disabled={busy || !removeTagsInput.trim() || images.length === 0}
              onClick={() =>
                runAction(async () => {
                  await onBulkAction('remove_tags', parseTagInput(removeTagsInput), targetNames);
                  setRemoveTagsInput('');
                })
              }
              className="py-1.5 rounded-md bg-red-700/90 hover:bg-red-600 disabled:opacity-40 text-white font-medium"
            >
              Remove Listed
            </button>
            <button
              disabled={busy || bannedTagCount === 0 || images.length === 0}
              onClick={() =>
                runAction(() => onBulkAction('strip_banned', [], targetNames))
              }
              className="flex items-center justify-center gap-1 py-1.5 rounded-md bg-zinc-800 hover:bg-amber-700/80 disabled:opacity-40 text-zinc-200 font-medium"
              title="Remove all tags in your global banned list"
            >
              <ShieldBan className="w-3.5 h-3.5 text-amber-400" />
              Strip Banned ({bannedTagCount})
            </button>
          </div>
        </section>

        {/* Find & Replace */}
        <section className="space-y-2 pt-3 border-t border-zinc-800">
          <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px] flex items-center gap-1.5">
            <Replace className="w-3.5 h-3.5 text-indigo-400" />
            Find & Replace
          </h3>
          <div className="grid grid-cols-2 gap-1.5">
            <input
              type="text"
              value={findText}
              onChange={(e) => setFindText(e.target.value)}
              placeholder="Find..."
              className="bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500"
            />
            <input
              type="text"
              value={replaceText}
              onChange={(e) => setReplaceText(e.target.value)}
              placeholder="Replace with..."
              className="bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500"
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
              disabled={busy || !findText || images.length === 0}
              onClick={() =>
                runAction(() => onFindReplace(findText, replaceText, caseSensitive, targetNames))
              }
              className="px-3 py-1 rounded bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white font-medium"
            >
              Replace
            </button>
          </div>
        </section>

        {/* Tag Frequency Explorer */}
        <section className="space-y-2 pt-3 border-t border-zinc-800 flex-1 flex flex-col min-h-[180px]">
          <div className="flex items-center justify-between">
            <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px] flex items-center gap-1.5">
              <Tag className="w-3.5 h-3.5 text-sky-400" />
              Tag Frequency ({tagCounts.length})
            </h3>
            <span className="text-[10px] text-zinc-500">Click to remove</span>
          </div>
          <input
            type="text"
            value={tagFilter}
            onChange={(e) => setTagFilter(e.target.value)}
            placeholder="Filter tags..."
            className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1 text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500"
          />
          <div className="flex-1 overflow-y-auto flex flex-wrap gap-1.5 content-start pt-1">
            {tagCounts.slice(0, 150).map(([tag, count]) => (
              <button
                key={tag}
                disabled={busy}
                onClick={() => runAction(() => onBulkAction('remove_tags', [tag], targetNames))}
                title={`Click to remove "${tag}" from ${scopeLabel}`}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-zinc-800 hover:bg-red-900/70 hover:text-red-200 text-zinc-300 text-[11px] transition-colors"
              >
                <span>{tag}</span>
                <span className="text-[10px] text-zinc-500 font-mono">{count}</span>
              </button>
            ))}
            {tagCounts.length === 0 && (
              <span className="text-zinc-600 text-[11px]">No tags found in current scope.</span>
            )}
          </div>
        </section>
      </aside>
    </div>
  );
}
