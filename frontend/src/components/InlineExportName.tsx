import { useEffect, useRef, useState } from 'react';
import { Pencil } from 'lucide-react';

interface InlineExportNameProps {
  sourceName: string;
  exportStem?: string | null;
  outputFormat: string;
  onCommit: (nextStem: string | null) => void;
  excluded?: boolean;
  compact?: boolean;
}

export function InlineExportName({
  sourceName,
  exportStem,
  outputFormat,
  onCommit,
  excluded = false,
  compact = false,
}: InlineExportNameProps) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState('');
  const inputRef = useRef<HTMLInputElement>(null);

  const sourceStem = (sourceName.split('/').pop() ?? sourceName).replace(/\.[^.]+$/, '');

  useEffect(() => {
    setEditing(false);
  }, [sourceName]);

  useEffect(() => {
    if (editing) {
      inputRef.current?.focus();
      inputRef.current?.select();
    }
  }, [editing]);

  const startEdit = (e: React.MouseEvent) => {
    e.stopPropagation();
    setDraft(exportStem ?? '');
    setEditing(true);
  };

  const commit = () => {
    setEditing(false);
    const trimmed = draft.trim();
    const next = trimmed ? trimmed : null;
    if (next !== (exportStem ?? null)) {
      onCommit(next);
    }
  };

  if (editing) {
    return (
      <div
        className="flex items-center gap-1"
        onClick={(e) => e.stopPropagation()}
      >
        <input
          ref={inputRef}
          type="text"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault();
              commit();
            } else if (e.key === 'Escape') {
              e.preventDefault();
              setEditing(false);
            }
          }}
          placeholder={sourceStem}
          aria-label="Rename export filename"
          className={`min-w-0 bg-zinc-950 border border-indigo-500 rounded px-1.5 py-0.5 text-zinc-100 placeholder-zinc-600 focus:outline-none font-mono ${
            compact ? 'w-36 text-[11px]' : 'w-full text-xs'
          }`}
        />
        <span className="text-[10px] text-zinc-500 font-mono shrink-0">.{outputFormat}</span>
      </div>
    );
  }

  return (
    <button
      type="button"
      onClick={startEdit}
      title={
        exportStem
          ? `${sourceName} → exports as ${exportStem}.${outputFormat} (click to rename)`
          : `${sourceName} (click to set custom export name)`
      }
      className={`group/name inline-flex items-center gap-1 max-w-full text-left rounded hover:bg-zinc-800/80 px-1 -mx-1 py-0.5 transition-colors ${
        compact ? 'text-xs' : 'text-xs w-full'
      }`}
    >
      <span
        className={`truncate font-medium ${
          excluded
            ? 'text-zinc-500 line-through'
            : exportStem
              ? 'text-emerald-300 font-mono'
              : 'text-zinc-200'
        }`}
      >
        {exportStem ? `${exportStem}.${outputFormat}` : sourceName}
      </span>
      <Pencil className="w-2.5 h-2.5 text-zinc-500 opacity-0 group-hover/name:opacity-100 shrink-0" />
    </button>
  );
}
