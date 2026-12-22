import { useEffect, useMemo, useRef, useState } from 'react';
import { CheckCircle2, Contrast, EyeOff, FileText, Search, Sparkles } from 'lucide-react';
import { api } from '../api';
import type { ThumbnailFit, WorkspaceImage } from '../types';

interface GallerySidebarProps {
  images: WorkspaceImage[];
  selectedName: string | null;
  onSelect: (name: string) => void;
  cacheKeys: Record<string, number>;
  thumbFit: ThumbnailFit;
}

export function GallerySidebar({
  images,
  selectedName,
  onSelect,
  cacheKeys,
  thumbFit,
}: GallerySidebarProps) {
  const [query, setQuery] = useState('');
  const selectedRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    selectedRef.current?.scrollIntoView({ block: 'nearest' });
  }, [selectedName]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return images;
    return images.filter(
      (img) =>
        img.name.toLowerCase().includes(q) ||
        img.state.caption.toLowerCase().includes(q),
    );
  }, [images, query]);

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
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter images or captions..."
            className="w-full bg-zinc-950 border border-zinc-800 rounded-md pl-8 pr-2.5 py-1.5 text-xs text-zinc-200 placeholder:text-zinc-500 focus:outline-none focus:border-indigo-500"
          />
        </div>
        <div className="flex items-center justify-between text-[11px] text-zinc-400 px-0.5">
          <span>{images.length} images</span>
          <span>
            {captionedCount} cap · {maskedCount} mask · {exportedCount} out
          </span>
        </div>
      </div>

      <div className="flex-1 min-h-0 overflow-y-auto [scrollbar-gutter:stable] p-2 grid grid-cols-2 auto-rows-max gap-2 content-start">
        {filtered.map((img) => {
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

        {filtered.length === 0 && (
          <div className="col-span-2 text-center py-8 text-xs text-zinc-500">
            No matching images
          </div>
        )}
      </div>
    </aside>
  );
}
