import { useMemo } from 'react';
import {
  CheckCircle2,
  Contrast,
  Crop,
  EyeOff,
  FileText,
  RefreshCw,
  Search,
  Sparkles,
} from 'lucide-react';
import { DEFAULT_IMAGE_FILTER, activeFolder, folderOf, statusOf, type ImageFilter } from '../imageFilter';
import type { WorkspaceImage } from '../types';

const STATUS_CHIPS = [
  { id: 'captioned', label: 'Captioned', Icon: FileText, on: 'bg-sky-600/90' },
  { id: 'masked', label: 'Masked', Icon: Contrast, on: 'bg-rose-600/90' },
  { id: 'inpainted', label: 'Inpainted', Icon: Sparkles, on: 'bg-violet-600/90' },
  { id: 'cropped', label: 'Cropped', Icon: Crop, on: 'bg-amber-600/90' },
  { id: 'exported', label: 'Exported', Icon: CheckCircle2, on: 'bg-emerald-600/90' },
  { id: 'excluded', label: 'Excluded', Icon: EyeOff, on: 'bg-red-600/90' },
] as const;

interface FilterBarProps {
  images: WorkspaceImage[];
  filter: ImageFilter;
  onChange: (filter: ImageFilter) => void;
  /** Stacked, icon-only layout for the editor sidebar. */
  compact?: boolean;
}

export function FilterBar({ images, filter, onChange, compact = false }: FilterBarProps) {
  const folders = useMemo(
    () => Array.from(new Set(images.map((i) => folderOf(i.name)))).sort(),
    [images],
  );
  const folder = activeFolder(images, filter.folder);
  const inFolder = images.filter((i) => folder === null || folderOf(i.name) === folder).map(statusOf);

  return (
    <div className={compact ? 'space-y-2' : 'flex flex-wrap items-center gap-2'}>
      <div className={compact ? 'relative' : 'relative w-56'}>
        <Search className="w-3.5 h-3.5 text-zinc-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
        <input
          type="text"
          value={filter.query}
          onChange={(e) => onChange({ ...filter, query: e.target.value })}
          placeholder="Search filename or tags..."
          className="w-full bg-zinc-950 border border-zinc-800 rounded-md pl-8 pr-2.5 py-1.5 text-xs text-zinc-200 placeholder:text-zinc-500 focus:outline-none focus:border-indigo-500"
        />
      </div>
      <select
        value={folder ?? ''}
        onChange={(e) => {
          onChange({ ...filter, folder: e.target.value || null });
          e.target.blur(); // otherwise Left/Right keep changing the folder
        }}
        disabled={folders.length <= 1}
        aria-label="Filter by subfolder"
        className={`${compact ? 'w-full' : 'max-w-[200px]'} bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-xs text-zinc-200 focus:outline-none focus:border-indigo-500 disabled:opacity-50`}
      >
        <option value="">All folders</option>
        {folders.map((f) => (
          <option key={f} value={f}>
            {f}
          </option>
        ))}
      </select>
      {filter.tag && (
        <button
          type="button"
          onClick={() => onChange({ ...filter, tag: null })}
          title="Stop filtering by this tag"
          className="max-w-full truncate rounded-full border border-sky-600 px-2 py-0.5 text-[11px] text-sky-300 hover:bg-sky-600/20"
        >
          Tag: {filter.tag} ✕
        </button>
      )}
      <div className={compact ? 'flex gap-1' : 'flex flex-wrap items-center gap-1'}>
        {STATUS_CHIPS.map(({ id, label, Icon, on }) => {
          const mode = filter.status[id];
          const next = mode === undefined ? 'only' : mode === 'only' ? 'not' : undefined;
          const name = label.toLowerCase();
          const describe = (m: typeof mode) =>
            m === 'only' ? `only ${name}` : m === 'not' ? `not ${name}` : `any (${name} or not)`;
          const title = `Showing ${describe(mode)}. Click for ${describe(next)}.`;
          // Excluded images only count towards their own chip.
          const count = inFolder.filter((s) => s[id] && (id === 'excluded' || !s.excluded)).length;
          return (
            <button
              key={id}
              type="button"
              title={title}
              aria-label={title}
              onClick={() => onChange({ ...filter, status: { ...filter.status, [id]: next } })}
              className={`flex items-center justify-center gap-1 rounded border py-1 text-[11px] font-medium ${
                compact ? 'flex-1' : 'px-2'
              } ${
                mode === 'only'
                  ? `${on} border-transparent text-white`
                  : mode === 'not'
                    ? 'border-red-500 text-red-400'
                    : 'border-transparent bg-zinc-800 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              <span className="relative flex">
                <Icon className="w-3.5 h-3.5" />
                {mode === 'not' && (
                  <span className="absolute left-1/2 top-1/2 h-px w-5 -translate-x-1/2 -rotate-45 bg-red-400" />
                )}
              </span>
              {!compact && (
                <>
                  {label} <span className="opacity-75">{count}</span>
                </>
              )}
            </button>
          );
        })}
        <button
          type="button"
          title="Reset filters"
          aria-label="Reset filters"
          onClick={() => onChange(DEFAULT_IMAGE_FILTER)}
          className="shrink-0 px-1 text-zinc-400 hover:text-zinc-200"
        >
          <RefreshCw className="w-3.5 h-3.5" />
        </button>
      </div>
    </div>
  );
}
