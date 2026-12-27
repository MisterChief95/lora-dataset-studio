import { RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { api } from '../api';
import type { CurationImage, CurationReport, WorkspaceImage } from '../types';
import { ConsistencySection } from './ConsistencySection';
import { ShotSection } from './ShotSection';

interface Props {
  cacheKeys: Record<string, number>;
  images: WorkspaceImage[];
  onScan: (distance: number) => Promise<CurationReport>;
  onSetExcluded: (names: string[], excluded: boolean) => Promise<void>;
  onOpenImage: (name: string) => void;
}

const MATCHING = [
  { distance: 2, label: 'Strict (copies and resizes)' },
  { distance: 8, label: 'Normal' },
  { distance: 14, label: 'Loose (similar shots)' },
];
const buttonClass =
  'flex items-center gap-1.5 rounded-md bg-zinc-800 px-3 py-1.5 font-medium text-zinc-200 hover:bg-zinc-700 disabled:opacity-40';
const inputClass =
  'rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 text-zinc-100 focus:border-indigo-500 focus:outline-none';

function stored(key: string, fallback: number): number {
  const value = Number(localStorage.getItem(`lds.curation.${key}`) ?? Number.NaN);
  return Number.isFinite(value) ? value : fallback;
}

/** Flags near-duplicate, blurry and small images. Nothing changes until a button is pressed. */
export function CurationView({ cacheKeys, images, onScan, onSetExcluded, onOpenImage }: Props) {
  const [report, setReport] = useState<CurationReport | null>(null);
  const [scanning, setScanning] = useState(false);
  const [error, setError] = useState('');
  const [distance, setDistance] = useState(() => stored('distance', 8));
  const [minSide, setMinSide] = useState(() => stored('minSide', 768));
  const [minSharpness, setMinSharpness] = useState(() => stored('minSharpness', 100));

  const scan = useCallback(async () => {
    setScanning(true);
    setError('');
    try {
      setReport(await onScan(distance));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setScanning(false);
    }
  }, [onScan, distance]);

  // Once per matching strength; "Scan again" picks up edits made since
  // biome-ignore lint/correctness/useExhaustiveDependencies: onScan is rebuilt on every render
  useEffect(() => {
    void scan();
  }, [distance]);

  const remember = (key: string, value: number, set: (value: number) => void) => {
    localStorage.setItem(`lds.curation.${key}`, String(value));
    set(value);
  };

  // Exclusion comes from the live image list, so it updates without another scan
  const excluded = new Set(images.filter((i) => i.state.excluded).map((i) => i.name));
  const present = new Set(images.map((i) => i.name));
  const measured = (report?.images ?? []).filter((i) => present.has(i.name));
  const byName = new Map(measured.map((i) => [i.name, i]));
  const active = measured.filter((i) => !excluded.has(i.name));
  const small = active.filter((i) => i.width * i.height < minSide * minSide);
  const blurry = active
    .filter((i) => i.sharpness < minSharpness)
    .sort((a, b) => a.sharpness - b.sharpness);
  const groups = (report?.duplicates ?? [])
    .map((group) => group.filter((name) => byName.has(name) && !excluded.has(name)))
    .filter((group) => group.length > 1);

  const card = (item: CurationImage, note?: string) => (
    <div key={item.name} className="w-44 rounded-lg border border-zinc-800 bg-zinc-950 p-2">
      <button
        type="button"
        onClick={() => onOpenImage(item.name)}
        title={`Open ${item.name} in the editor`}
        className="block h-36 w-full"
      >
        <img
          src={api.thumbnailUrl(item.name, cacheKeys[item.name] ?? 0)}
          alt={item.name}
          loading="lazy"
          className="h-full w-full object-contain"
        />
      </button>
      <p className="mt-1 truncate text-zinc-300" title={item.name}>
        {item.name}
      </p>
      <p className="text-zinc-500">
        {item.width}×{item.height} · sharpness {Math.round(item.sharpness)}
      </p>
      {note && <p className="text-emerald-400">{note}</p>}
      <button
        type="button"
        className={`${buttonClass} mt-1 w-full justify-center`}
        onClick={() => void onSetExcluded([item.name], true)}
      >
        Exclude
      </button>
    </div>
  );

  const flagged = (title: string, items: CurationImage[], empty: string) => (
    <section className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-sm font-semibold text-zinc-200">
          {title} ({items.length})
        </h2>
        {items.length > 0 && (
          <button
            type="button"
            className={buttonClass}
            onClick={() =>
              void onSetExcluded(
                items.map((i) => i.name),
                true,
              )
            }
          >
            Exclude all {items.length}
          </button>
        )}
      </div>
      {items.length === 0 ? (
        <p className="text-zinc-500">{empty}</p>
      ) : (
        <div className="flex flex-wrap gap-3">{items.map((item) => card(item))}</div>
      )}
    </section>
  );

  return (
    <div className="flex-1 space-y-4 overflow-y-auto p-6 text-xs">
      <div className="flex flex-wrap items-end gap-4">
        <label className="space-y-1">
          <span className="block text-zinc-400">Duplicate matching</span>
          <select
            className={inputClass}
            value={distance}
            onChange={(e) => remember('distance', Number(e.target.value), setDistance)}
          >
            {MATCHING.map((m) => (
              <option key={m.distance} value={m.distance}>
                {m.label}
              </option>
            ))}
          </select>
        </label>
        <label className="space-y-1">
          <span className="block text-zinc-400">Small: fewer pixels than a square of</span>
          <input
            type="number"
            min={0}
            step={64}
            className={`${inputClass} w-28`}
            value={minSide}
            onChange={(e) => remember('minSide', Number(e.target.value), setMinSide)}
          />
        </label>
        <label className="space-y-1">
          <span className="block text-zinc-400">Blurry: sharpness under</span>
          <input
            type="number"
            min={0}
            step={10}
            className={`${inputClass} w-28`}
            value={minSharpness}
            onChange={(e) => remember('minSharpness', Number(e.target.value), setMinSharpness)}
          />
        </label>
        <button
          type="button"
          className={buttonClass}
          disabled={scanning}
          onClick={() => void scan()}
        >
          <RefreshCw className={`h-3.5 w-3.5 ${scanning ? 'animate-spin' : ''}`} />
          {scanning ? 'Scanning…' : 'Scan again'}
        </button>
      </div>
      <p className="text-zinc-500">
        Excluded images stay on disk and are left out of export and training. Undo with the button
        in the bottom bar, or restore an image in the editor.
      </p>
      {error && <p className="text-red-400">{error}</p>}
      {report && report.unreadable.length > 0 && (
        <p className="text-amber-400">Could not read: {report.unreadable.join(', ')}</p>
      )}
      <ShotSection cacheKeys={cacheKeys} images={images} onOpenImage={onOpenImage} />
      <ConsistencySection
        cacheKeys={cacheKeys}
        images={images}
        onSetExcluded={onSetExcluded}
        onOpenImage={onOpenImage}
      />
      {report && (
        <>
          <section className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
            <h2 className="text-sm font-semibold text-zinc-200">
              Near-duplicates ({groups.length} {groups.length === 1 ? 'group' : 'groups'})
            </h2>
            {groups.length === 0 && <p className="text-zinc-500">No look-alike images found.</p>}
            {groups.map((group) => (
              <div key={group[0]} className="space-y-2 border-t border-zinc-800 pt-3">
                <button
                  type="button"
                  className={buttonClass}
                  onClick={() => void onSetExcluded(group.slice(1), true)}
                >
                  Keep the first, exclude {group.length - 1}
                </button>
                <div className="flex flex-wrap gap-3">
                  {group.map((name, index) => {
                    const item = byName.get(name);
                    return item && card(item, index === 0 ? 'Best of the group' : undefined);
                  })}
                </div>
              </div>
            ))}
          </section>
          {flagged('Blurry', blurry, 'Nothing is under the sharpness limit.')}
          {flagged('Small', small, 'Every image is large enough.')}
        </>
      )}
    </div>
  );
}
