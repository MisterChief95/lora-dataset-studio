import { ListChecks, X } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '../api';
import type { Job, JobLogLine, JobStatus } from '../types';

const POLL_MS = 3000;
const RECONNECT_MS = 2000;
const MAX_LINES = 5000;

const STATUS_COLOR: Record<JobStatus, string> = {
  queued: 'text-zinc-400',
  running: 'text-indigo-400',
  succeeded: 'text-emerald-400',
  failed: 'text-red-400',
  cancelled: 'text-amber-400',
};

const isActive = (job: Job) => job.status === 'queued' || job.status === 'running';

/** A progress bar rewrites its own line, so a new line replaces a transient one. */
function appendLines(log: JobLogLine[], incoming: JobLogLine[]): JobLogLine[] {
  const next = [...log];
  for (const line of incoming) {
    if (next.at(-1)?.transient) next.pop();
    next.push(line);
  }
  return next.slice(-MAX_LINES);
}

/** Follows one job's log, resuming from the last line seen if the connection drops. */
function useJobStream(id: string | null, onUpdate: (job: Job) => void) {
  const [lines, setLines] = useState<JobLogLine[]>([]);

  useEffect(() => {
    setLines([]);
    if (!id) return;
    let socket: WebSocket;
    let retry: number | undefined;
    let since = 0;
    let done = false;
    const connect = () => {
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      socket = new WebSocket(`${proto}//${window.location.host}/api/ws/jobs/${id}?since=${since}`);
      socket.onmessage = (event) => {
        const message = JSON.parse(event.data);
        if (message.type !== 'update') {
          done = true;
          return;
        }
        const incoming: JobLogLine[] = message.lines;
        since = incoming.at(-1)?.seq ?? since;
        if (incoming.length) setLines((log) => appendLines(log, incoming));
        onUpdate(message.job);
        done = !isActive(message.job);
      };
      socket.onclose = () => {
        if (!done) retry = window.setTimeout(connect, RECONNECT_MS);
      };
    };
    connect();
    return () => {
      done = true;
      window.clearTimeout(retry);
      socket.close();
    };
  }, [id, onUpdate]);

  return lines;
}

/** Header button and dialog for background jobs. Hidden until there is a job. */
export function Jobs() {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [open, setOpen] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const logRef = useRef<HTMLPreElement>(null);
  const followLog = useRef(true);

  const refresh = useCallback(async () => {
    try {
      setJobs((await api.listJobs()).jobs);
    } catch {
      // The server is restarting or unreachable; the next poll tries again
    }
  }, []);

  useEffect(() => {
    refresh();
    const timer = window.setInterval(refresh, POLL_MS);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const onUpdate = useCallback((job: Job) => {
    setJobs((all) => all.map((old) => (old.id === job.id ? job : old)));
  }, []);

  // Newest first; show an active job unless another was picked
  const ordered = [...jobs].reverse();
  const selected =
    ordered.find((job) => job.id === selectedId) ??
    ordered.find((job) => job.status === 'running') ??
    ordered[0];
  const lines = useJobStream(open ? (selected?.id ?? null) : null, onUpdate);

  // Stay at the bottom unless the user has scrolled up to read
  // biome-ignore lint/correctness/useExhaustiveDependencies: new lines are what should scroll
  useEffect(() => {
    const log = logRef.current;
    if (log && followLog.current) log.scrollTop = log.scrollHeight;
  }, [lines]);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      // Keep the editor's shortcuts (delete, exclude…) from acting behind the dialog
      event.stopImmediatePropagation();
      if (event.key === 'Escape') setOpen(false);
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [open]);

  const act = async (action: Promise<unknown>) => {
    setError(null);
    try {
      await action;
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
    await refresh();
  };

  if (!jobs.length) return null;
  const active = jobs.filter(isActive).length;
  const { step, total } = selected?.progress ?? {};

  return (
    <>
      <button
        type="button"
        onClick={() => {
          // Pinned, so the dialog does not jump to the next job when this one finishes
          setSelectedId(selected?.id ?? null);
          setOpen(true);
        }}
        className="flex items-center gap-1 px-2 py-1 rounded-md bg-zinc-800 hover:bg-zinc-700 text-[11px] text-zinc-300"
      >
        <ListChecks className="w-3 h-3" /> Jobs
        {active > 0 && (
          <span className="rounded-full bg-indigo-600 px-1.5 text-white">{active}</span>
        )}
      </button>

      {open && selected && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div
            role="dialog"
            aria-modal="true"
            aria-label="Jobs"
            className="flex h-[80vh] w-full max-w-4xl flex-col rounded-lg border border-zinc-800 bg-zinc-900"
          >
            <div className="flex items-center justify-between border-b border-zinc-800 px-3 py-2">
              <span className="text-sm font-semibold">Jobs</span>
              <button type="button" onClick={() => setOpen(false)} aria-label="Close">
                <X className="w-4 h-4 text-zinc-400 hover:text-zinc-100" />
              </button>
            </div>
            <div className="flex min-h-0 flex-1">
              <ul className="w-56 shrink-0 overflow-y-auto border-r border-zinc-800">
                {ordered.map((job) => (
                  <li key={job.id}>
                    <button
                      type="button"
                      onClick={() => setSelectedId(job.id)}
                      className={`w-full px-3 py-2 text-left text-xs hover:bg-zinc-800 ${
                        job.id === selected.id ? 'bg-zinc-800' : ''
                      }`}
                    >
                      <span className="block truncate text-zinc-100">{job.title}</span>
                      <span className={STATUS_COLOR[job.status]}>
                        {job.cancelling ? 'cancelling' : job.status}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
              <div className="flex min-w-0 flex-1 flex-col gap-2 p-3">
                <div className="flex items-center gap-3 text-xs">
                  <span className="truncate font-semibold">{selected.title}</span>
                  {step !== undefined && total !== undefined && (
                    <span className="shrink-0 text-zinc-400">
                      Step {step} of {total}
                    </span>
                  )}
                  <button
                    type="button"
                    disabled={selected.cancelling}
                    onClick={() =>
                      act(
                        isActive(selected)
                          ? api.cancelJob(selected.id)
                          : api.removeJob(selected.id),
                      )
                    }
                    className="ml-auto shrink-0 rounded bg-zinc-800 px-2 py-1 hover:bg-zinc-700 disabled:opacity-40"
                  >
                    {isActive(selected) ? 'Cancel job' : 'Remove'}
                  </button>
                </div>
                {(error ?? selected.error) && (
                  <p className="text-xs text-red-400">{error ?? selected.error}</p>
                )}
                <pre
                  ref={logRef}
                  onScroll={(event) => {
                    const log = event.currentTarget;
                    followLog.current = log.scrollHeight - log.scrollTop - log.clientHeight < 24;
                  }}
                  className="min-h-0 flex-1 overflow-auto whitespace-pre-wrap rounded bg-zinc-950 p-2 font-mono text-[11px] text-zinc-300"
                >
                  {lines.map((line) => line.text).join('\n')}
                </pre>
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
