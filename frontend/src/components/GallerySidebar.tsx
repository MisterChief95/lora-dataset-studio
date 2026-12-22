import { useEffect, useMemo, useRef } from 'react';
import { CheckCircle2, Contrast, EyeOff, FileText, RefreshCw, Search, Sparkles } from 'lucide-react';
import { api } from '../api';
import type { ThumbnailFit, WorkspaceImage } from '../types';

const STATUS_CHIPS = [
  { id: 'captioned', label: 'captioned', Icon: FileText, on: 'bg-sky-600/90' },
  { id: 'masked', label: 'masked', Icon: Contrast, on: 'bg-rose-600/90' },
  { id: 'inpainted', label: 'inpainted', Icon: Sparkles, on: 'bg-violet-600/90' },
  { id: 'exported', label: 'exported', Icon: CheckCircle2, on: 'bg-emerald-600/90' },
  { id: 'excluded', label: 'excluded', Icon: EyeOff, on: 'bg-red-600/90' },
] as const;

type Status = (typeof STATUS_CHIPS)[number]['id'];

export interface SidebarFilter {
  query: string;
  folder: string | null; // null = all folders
  status: Partial<Record<Status, 'only' | 'not'>>; // absent = any
}

export const DEFAULT_SIDEBAR_FILTER: SidebarFilter = {
  query: '',
  folder: null,
  status: { excluded: 'not' },
};

const folderOf = (name: string) =>
  name.includes('/') ? name.slice(0, name.lastIndexOf('/')) : '(root)';

/** Every chip set to 'only' or 'not' must match. The selected image
 *  always stays listed, so editing it never makes it vanish before you move on. */
export function filterImages(
  images: WorkspaceImage[],
  { query, folder, status }: SidebarFilter,
  selectedName: string | null,
) {
  const q = query.trim().toLowerCase();
  // A rescan can remove the chosen folder; fall back to all folders then.
  const inFolder = images.some((i) => folderOf(i.name) === folder) ? folder : null;
  return images.filter((img) => {
    if (img.name === selectedName) return true;
    const has: Record<Status, boolean> = {
      captioned: img.state.caption.trim().length > 0,
      masked: Boolean(img.state.mask_file),
      inpainted: Boolean(img.state.inpainted_file),
      exported: img.state.exported,
      excluded: img.state.excluded,
    };
    return (
      (inFolder === null || folderOf(img.name) === inFolder) &&
      STATUS_CHIPS.every(({ id }) => !status[id] || has[id] === (status[id] === 'only')) &&
      (!q ||
        img.name.toLowerCase().includes(q) ||
        img.state.caption.toLowerCase().includes(q))
    );
  });
}

interface GallerySidebarProps {
  images: WorkspaceImage[];
  visibleImages: WorkspaceImage[];
  filter: SidebarFilter;
  onFilterChange: (filter: SidebarFilter) => void;
  selectedName: string | null;
  onSelect: (name: string) => void;
  cacheKeys: Record<string, number>;
  thumbFit: ThumbnailFit;
}

export function GallerySidebar({
  images,
  visibleImages,
  filter,
  onFilterChange,
  selectedName,
  onSelect,
  cacheKeys,
  thumbFit,
}: GallerySidebarProps) {
  const selectedRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    selectedRef.current?.scrollIntoView({ block: 'nearest' });
  }, [selectedName, filter]);

  const folders = useMemo(
    () => Array.from(new Set(images.map((i) => folderOf(i.name)))).sort(),
    [images],
  );

  const exportedCount = images.filter((i) => i.state.exported).length;
  const captionedCount = images.filter((i) => i.state.caption.trim().length > 0).length;
  const maskedCount = images.filter((i) => Boolean(i.state.mask_file)).length;

  return (
    <aside className="w-64 shrink-0 border-r border-zinc-800 bg-zinc-900/70 flex flex-col h-full">
      <div className="p-2.5 border-b border-zinc-800 space-y-2">
        <div className="relative">
          <Search className="w-3.5 h-3.5 text-zinc-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={filter.query}
            onChange={(e) => onFilterChange({ ...filter, query: e.target.value })}
            placeholder="Filter images or captions..."
            className="w-full bg-zinc-950 border border-zinc-800 rounded-md pl-8 pr-2.5 py-1.5 text-xs text-zinc-200 placeholder:text-zinc-500 focus:outline-none focus:border-indigo-500"
          />
        </div>
        <select
          value={filter.folder !== null && folders.includes(filter.folder) ? filter.folder : ''}
          onChange={(e) => {
            onFilterChange({ ...filter, folder: e.target.value || null });
            e.target.blur(); // otherwise Left/Right keep changing the folder, not the image
          }}
          disabled={folders.length <= 1}
          aria-label="Filter by subfolder"
          className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-xs text-zinc-200 focus:outline-none focus:border-indigo-500 disabled:opacity-50"
        >
          <option value="">All folders</option>
          {folders.map((f) => (
            <option key={f} value={f}>
              {f}
            </option>
          ))}
        </select>
        <div className="flex gap-1">
          {STATUS_CHIPS.map(({ id, label, Icon, on }) => {
            const mode = filter.status[id];
            const next = mode === undefined ? 'only' : mode === 'only' ? 'not' : undefined;
            const describe = (m: typeof mode) =>
              m === 'only' ? `only ${label}` : m === 'not' ? `not ${label}` : `any (${label} or not)`;
            const title = `Showing ${describe(mode)}. Click for ${describe(next)}.`;
            return (
              <button
                key={id}
                type="button"
                title={title}
                aria-label={title}
                onClick={() =>
                  onFilterChange({ ...filter, status: { ...filter.status, [id]: next } })
                }
                className={`relative flex-1 flex justify-center rounded border py-1 ${
                  mode === 'only'
                    ? `${on} border-transparent text-white`
                    : mode === 'not'
                      ? 'border-red-500 text-red-400'
                      : 'border-transparent bg-zinc-800 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {mode === 'not' && (
                  <span className="absolute left-1/2 top-1/2 h-px w-5 -translate-x-1/2 -rotate-45 bg-red-400" />
                )}
              </button>
            );
          })}
          <button
            type="button"
            title="Reset filters"
            aria-label="Reset filters"
            onClick={() => onFilterChange(DEFAULT_SIDEBAR_FILTER)}
            className="shrink-0 px-1 text-zinc-400 hover:text-zinc-200"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        </div>
        <div className="flex items-center justify-between text-[11px] text-zinc-400 px-0.5">
          <span>
            {visibleImages.length === images.length
              ? `${images.length} images`
              : `${visibleImages.length} of ${images.length}`}
          </span>
          <span>
            {captionedCount} cap · {maskedCount} mask · {exportedCount} out
          </span>
        </div>
      </div>

      <div className="flex-1 min-h-0 overflow-y-auto [scrollbar-gutter:stable] p-2 grid grid-cols-2 auto-rows-max gap-2 content-start">
        {visibleImages.map((img) => {
          const isSelected = img.name === selectedName;
          const hasCaption = img.state.caption.trim().length > 0;
          const hasInpaint = Boolean(img.state.inpainted_file);
          const hasMask = Boolean(img.state.mask_file);
          const isExcluded = img.state.excluded;
          return (
            <button
              key={img.name}
              ref={isSelected ? selectedRef : undefined}
              onClick={() => onSelect(img.name)}
              className={`group relative scroll-my-2 rounded-lg overflow-hidden border text-left transition-all ${
                isSelected
                  ? 'border-indigo-500 ring-2 ring-indigo-500 bg-zinc-800'
                  : 'border-zinc-800 hover:border-zinc-600 bg-zinc-950'
              } ${isExcluded ? 'opacity-50' : ''}`}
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
                <div className="absolute top-1 right-1 flex gap-1">
                  {isExcluded && (
                    <span title="Excluded" className="bg-red-600/90 text-white rounded p-0.5">
                      <EyeOff className="w-3 h-3" />
                    </span>
                  )}
                  {img.state.exported && (
                    <span title="Exported" className="bg-emerald-600/90 text-white rounded p-0.5">
                      <CheckCircle2 className="w-3 h-3" />
                    </span>
                  )}
                  {hasMask && (
                    <span title="Has training mask" className="bg-rose-600/90 text-white rounded p-0.5">
                      <Contrast className="w-3 h-3" />
                    </span>
                  )}
                  {hasInpaint && (
                    <span title="Inpainted" className="bg-violet-600/90 text-white rounded p-0.5">
                      <Sparkles className="w-3 h-3" />
                    </span>
                  )}
                  {hasCaption && (
                    <span title="Has caption" className="bg-sky-600/90 text-white rounded p-0.5">
                      <FileText className="w-3 h-3" />
                    </span>
                  )}
                </div>
              </div>
              <div className="px-1.5 py-1 bg-zinc-900/95">
                <div className="text-[11px] font-medium text-zinc-200 truncate" title={img.name}>
                  {img.name}
                </div>
                <div className="text-[10px] text-zinc-500">
                  {img.width}×{img.height}
                </div>
              </div>
            </button>
          );
        })}

        {visibleImages.length === 0 && (
          <div className="col-span-2 text-center py-8 text-xs text-zinc-500">
            No matching images
          </div>
        )}
      </div>
    </aside>
  );
}
