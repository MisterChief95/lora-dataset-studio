import { useEffect, useState } from 'react';
import { api, curationApi } from '../api';
import type { ConsistencyReport, WorkspaceImage } from '../types';

interface Props {
  cacheKeys: Record<string, number>;
  images: WorkspaceImage[];
  onSetExcluded: (names: string[], excluded: boolean) => Promise<void>;
  onOpenImage: (name: string) => void;
}

const POLL_MS = 1500;
const SHOWN = 12;
const buttonClass =
  'flex items-center justify-center gap-1.5 rounded-md bg-zinc-800 px-3 py-1.5 font-medium text-zinc-200 hover:bg-zinc-700 disabled:opacity-40';

const median = (sorted: number[]) => sorted[Math.floor(sorted.length / 2)] ?? 0;

/** Scores well below what is usual for this set; the scale differs too much between sets for a fixed limit. */
function outlierLimit(scores: number[]): number {
  const sorted = [...scores].sort((a, b) => a - b);
  const middle = median(sorted);
  const spread = median(sorted.map((s) => Math.abs(s - middle)).sort((a, b) => a - b));
  return middle - 2 * Math.max(spread, 0.02);
}

/** Ranks images by how unlike the rest of the set (or the chosen references) they look. */
export function ConsistencySection({
  cacheKeys,
  images,
  onSetExcluded,
  onOpenImage,
}: Props) {
  const [report, setReport] = useState<ConsistencyReport | null>(null);
  const [references, setReferences] = useState<string[]>([]);
  const [jobId, setJobId] = useState<string | null>(null);
  const [progress, setProgress] = useState('');
  const [error, setError] = useState('');
  const [showAll, setShowAll] = useState(false);

  const fail = (err: unknown) => setError(err instanceof Error ? err.message : String(err));
  const excluded = images
    .filter((i) => i.state.excluded)
    .map((i) => i.name)
    .join('\n');

  // Scores depend on the references and on which images are left in
  // biome-ignore lint/correctness/useExhaustiveDependencies: `excluded` and `jobId` trigger the refetch
  useEffect(() => {
    curationApi.consistency(references).then(setReport).catch(fail);
  }, [references, excluded, jobId]);

  useEffect(() => {
    if (!jobId) return;
    const timer = window.setInterval(async () => {
      try {
        const { job } = await curationApi.job(jobId);
        if (job.status === 'queued' || job.status === 'running') {
          const { done, total } = job.progress as { done?: number; total?: number };
          setProgress(job.status === 'queued' ? 'Waiting for the GPU…' : `${done ?? 0}/${total ?? '?'}`);
          return;
        }
        if (job.status === 'failed') setError(job.error ?? 'The comparison failed.');
        setJobId(null);
      } catch (err) {
        fail(err);
        setJobId(null);
      }
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [jobId]);

  const start = async () => {
    setError('');
    setProgress('Starting…');
    try {
      setJobId((await curationApi.startConsistency()).job_id);
    } catch (err) {
      fail(err);
    }
  };

  const scores = report?.scores ?? {};
  const ranked = images
    .filter((i) => !i.state.excluded && scores[i.name] !== undefined)
    .sort((a, b) => scores[a.name] - scores[b.name]);
  const limit = outlierLimit(ranked.map((i) => scores[i.name]));
  const isReference = (name: string) => references.includes(name);

  return (
    <section className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-sm font-semibold text-zinc-200">Character consistency</h2>
        <div className="flex gap-2">
          {references.length > 0 && (
            <button type="button" className={buttonClass} onClick={() => setReferences([])}>
              Clear {references.length} reference{references.length === 1 ? '' : 's'}
            </button>
          )}
          <button type="button" className={buttonClass} disabled={!!jobId} onClick={() => void start()}>
            {jobId ? progress : ranked.length ? 'Compare again' : 'Compare images'}
          </button>
        </div>
      </div>
      <p className="text-zinc-500">
        Ranks images by overall look (subject, style and background, not face identity), least alike
        first. Mark a few good images as references to compare against those instead. Uses the DINOv2
        model, downloaded on first use.
      </p>
      {error && <p className="text-red-400">{error}</p>}
      {!!ranked.length && !!report?.missing && (
        <p className="text-amber-400">{report.missing} new or changed images are not compared yet.</p>
      )}
      <div className="flex flex-wrap gap-3">
        {(showAll ? ranked : ranked.slice(0, SHOWN)).map((item) => (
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
            <p className="text-zinc-500">similarity {Math.round(scores[item.name] * 100)}</p>
            {isReference(item.name) ? (
              <p className="text-emerald-400">Reference</p>
            ) : (
              scores[item.name] < limit && <p className="text-amber-400">Stands out</p>
            )}
            <button
              type="button"
              className={`${buttonClass} mt-1 w-full`}
              onClick={() =>
                setReferences((list) =>
                  list.includes(item.name)
                    ? list.filter((n) => n !== item.name)
                    : [...list, item.name],
                )
              }
            >
              {isReference(item.name) ? 'Remove reference' : 'Use as reference'}
            </button>
            <button
              type="button"
              className={`${buttonClass} mt-1 w-full`}
              onClick={() => void onSetExcluded([item.name], true)}
            >
              Exclude
            </button>
          </div>
        ))}
      </div>
      {ranked.length > SHOWN && (
        <button type="button" className={buttonClass} onClick={() => setShowAll(!showAll)}>
          {showAll ? `Show the ${SHOWN} least alike` : `Show all ${ranked.length}`}
        </button>
      )}
    </section>
  );
}
