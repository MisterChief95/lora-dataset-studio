import { FolderOpen, Pause, Play, Save, Trash2 } from 'lucide-react';
import { type ReactNode, useCallback, useEffect, useState } from 'react';
import { api, trainingApi } from '../api';
import type {
  ModelField,
  NamedPreset,
  Optimizer,
  TrainingConfig,
  TrainingPreset,
  TrainingRequest,
  TrainingRun,
  TrainingSetup,
} from '../types';

const POLL_MS = 3000;
const SHOWN_SAMPLES = 12;
const OPTIMIZERS: Optimizer[] = [
  'adamw8bit',
  'adamw',
  'automagic3',
  'automagic4',
  'prodigy',
  'prodigyplus',
  'muon',
];
const FILE_LABELS: Record<ModelField, string> = {
  dit: 'Model (diffusion model, or the SDXL checkpoint)',
  vae: 'VAE',
  text_encoder: 'Text encoder',
  training_adapter: 'Training adapter',
  speed_lora: 'Speed LoRA for previews',
  preview_checkpoint: 'Preview model',
};
const NUMBERS: [keyof TrainingPreset, string][] = [
  ['rank', 'Rank'],
  ['alpha', 'Alpha'],
  ['learning_rate', 'Learning rate'],
  ['adaptive_lr_min', 'Adaptive LR min (optional)'],
  ['adaptive_lr_max', 'Adaptive LR max (optional)'],
  ['epochs', 'Epochs'],
  ['save_every', 'Save every N epochs'],
  ['resolution', 'Resolution (bucket area)'],
  ['batch_size', 'Batch size'],
  ['num_repeats', 'Repeats per image'],
  ['ema_decay', 'EMA decay (0 = off)'],
  ['mask_floor', 'Weight outside masks'],
  ['seed', 'Seed'],
];
const FLAGS: [keyof TrainingPreset, string][] = [
  ['enable_bucket', 'Aspect-ratio buckets'],
  ['bucket_no_upscale', 'Never upscale small images'],
  ['masked_training', 'Use training masks'],
];
const OPTIONAL_NUMBERS = new Set<keyof TrainingPreset>(['adaptive_lr_min', 'adaptive_lr_max']);

const inputClass =
  'w-full rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 text-zinc-100 focus:border-indigo-500 focus:outline-none';
const buttonClass =
  'flex items-center gap-1.5 rounded-md bg-zinc-800 px-3 py-1.5 font-medium text-zinc-200 hover:bg-zinc-700 disabled:opacity-40';

function Card({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
      <h2 className="text-sm font-semibold text-zinc-200">{title}</h2>
      {children}
    </section>
  );
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    // biome-ignore lint/a11y/noLabelWithoutControl: the control is the child
    <label className="block space-y-1">
      <span className="text-zinc-400">{label}</span>
      {children}
    </label>
  );
}

/** Keeps what was typed (such as "1e-") until it parses; the server checks ranges. */
function NumberInput({
  value,
  optional,
  onChange,
}: {
  value: number | null;
  optional: boolean;
  onChange: (value: number | null) => void;
}) {
  const [text, setText] = useState(value === null ? '' : String(value));

  useEffect(() => {
    setText((old) => (Number(old) === value && old !== '' ? old : (value?.toString() ?? '')));
  }, [value]);

  return (
    <input
      className={inputClass}
      inputMode="decimal"
      value={text}
      onChange={(event) => {
        setText(event.target.value);
        const parsed = Number(event.target.value);
        if (event.target.value.trim() === '') {
          if (optional) onChange(null);
        } else if (Number.isFinite(parsed)) onChange(parsed);
      }}
      onBlur={() => setText(value?.toString() ?? '')}
    />
  );
}

/** The form survives switching views; it is not saved to disk until it is saved as a preset. */
let remembered: { request: TrainingRequest; presetName: string } | null = null;

export function TrainingView() {
  const [setup, setSetup] = useState<TrainingSetup | null>(null);
  const [config, setConfig] = useState<TrainingConfig | null>(null);
  const [presets, setPresets] = useState<NamedPreset[]>([]);
  const [request, setRequest] = useState(remembered?.request ?? null);
  const [presetName, setPresetName] = useState(remembered?.presetName ?? '');
  const [newPresetName, setNewPresetName] = useState('');
  const [runs, setRuns] = useState<TrainingRun[]>([]);
  const [problems, setProblems] = useState<{ errors: string[]; warnings: string[] }>({
    errors: [],
    warnings: [],
  });
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (request) remembered = { request, presetName };

  const refreshRuns = useCallback(async () => {
    try {
      setRuns((await trainingApi.runs()).runs);
    } catch {
      // The next poll tries again
    }
  }, []);

  const attempt = async (action: () => Promise<void>) => {
    setBusy(true);
    setMessage(null);
    try {
      await action();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : String(error));
    }
    setBusy(false);
  };

  useEffect(() => {
    Promise.all([trainingApi.setup(), trainingApi.presets()])
      .then(([loaded, list]) => {
        setSetup(loaded);
        setConfig(loaded.config);
        setPresets(list.presets);
        const first = list.presets[0];
        setPresetName((old) => old || first.name);
        setRequest(
          (old) =>
            old ?? { name: 'my-lora', preset: first.preset, sample_prompts: [], sample_every: 1 },
        );
      })
      .catch((error) => setMessage(error.message));
  }, []);

  useEffect(() => {
    refreshRuns();
    const timer = window.setInterval(refreshRuns, POLL_MS);
    return () => window.clearInterval(timer);
  }, [refreshRuns]);

  if (!setup || !config || !request) {
    return (
      <div className="flex-1 bg-zinc-950 p-6 text-xs text-zinc-400">{message ?? 'Loading…'}</div>
    );
  }

  const { preset } = request;
  const family = setup.families[preset.family];
  const files = config.models[preset.family] ?? {};
  const selected = presets.find((entry) => entry.name === presetName);
  const unsavedSetup = JSON.stringify(config) !== JSON.stringify(setup.config);

  const update = (changes: Partial<TrainingRequest>) => {
    setRequest({ ...request, ...changes });
    setProblems({ errors: [], warnings: [] });
  };
  const updatePreset = (changes: Partial<TrainingPreset>) =>
    update({ preset: { ...preset, ...changes } });
  const setFile = (field: ModelField, value: string) =>
    setConfig({
      ...config,
      models: { ...config.models, [preset.family]: { ...files, [field]: value } },
    });

  const saveSetup = () =>
    attempt(async () => {
      const saved = await trainingApi.saveSetup(config);
      setSetup(saved);
      setConfig(saved.config);
    });

  const check = () =>
    attempt(async () => {
      const result = await trainingApi.check(request);
      setProblems(result);
      if (!result.errors.length) setMessage(`Ready to train on ${result.images} images.`);
    });

  const start = () =>
    attempt(async () => {
      const result = await trainingApi.check(request);
      setProblems(result);
      if (result.errors.length) return;
      await trainingApi.start(request);
      setMessage('Training started. The Jobs button at the top shows the log.');
      await refreshRuns();
    });

  return (
    <div className="flex-1 overflow-y-auto bg-zinc-950 p-6">
      <div className="mx-auto max-w-4xl space-y-6 text-xs">
        <div>
          <h1 className="text-base font-semibold text-zinc-100">Train a LoRA</h1>
          <p className="mt-0.5 text-zinc-500">
            Runs your own Fizgig install on a copy of this project's images, captions and masks.
            Excluded images are left out.
          </p>
        </div>

        <Card title="Settings">
          <div className="grid gap-3 sm:grid-cols-3">
            <Field label="Preset">
              <select
                className={inputClass}
                value={presetName}
                onChange={(event) => {
                  const next = presets.find((entry) => entry.name === event.target.value);
                  if (!next) return;
                  setPresetName(next.name);
                  update({ preset: next.preset });
                }}
              >
                {presets.map((entry) => (
                  <option key={entry.name} value={entry.name}>
                    {entry.name}
                    {entry.builtin ? '' : ' (yours)'}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="LoRA name">
              <input
                className={inputClass}
                value={request.name}
                onChange={(event) => update({ name: event.target.value })}
              />
            </Field>
            <Field label="Optimizer">
              <select
                className={inputClass}
                value={preset.optimizer}
                onChange={(event) => updatePreset({ optimizer: event.target.value as Optimizer })}
              >
                {OPTIMIZERS.map((name) => (
                  <option key={name}>{name}</option>
                ))}
              </select>
            </Field>
            {NUMBERS.map(([key, label]) => (
              <Field key={key} label={label}>
                <NumberInput
                  value={preset[key] as number | null}
                  optional={OPTIONAL_NUMBERS.has(key)}
                  onChange={(value) => updatePreset({ [key]: value })}
                />
              </Field>
            ))}
          </div>
          <div className="flex flex-wrap gap-4">
            {FLAGS.map(([key, label]) => (
              <label key={key} className="flex items-center gap-1.5 text-zinc-300">
                <input
                  type="checkbox"
                  checked={preset[key] as boolean}
                  onChange={(event) => updatePreset({ [key]: event.target.checked })}
                />
                {label}
              </label>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-2 border-t border-zinc-800 pt-3">
            <input
              className={`${inputClass} max-w-56`}
              placeholder="New preset name"
              value={newPresetName}
              onChange={(event) => setNewPresetName(event.target.value)}
            />
            <button
              type="button"
              className={buttonClass}
              disabled={busy || !newPresetName.trim()}
              onClick={() =>
                attempt(async () => {
                  const name = newPresetName.trim();
                  setPresets((await trainingApi.savePreset(name, preset)).presets);
                  setPresetName(name);
                  setNewPresetName('');
                })
              }
            >
              <Save className="h-3.5 w-3.5" /> Save preset
            </button>
            {selected && !selected.builtin && (
              <button
                type="button"
                className={buttonClass}
                disabled={busy}
                onClick={() =>
                  attempt(async () => {
                    const list = (await trainingApi.deletePreset(selected.name)).presets;
                    setPresets(list);
                    setPresetName(list[0].name);
                  })
                }
              >
                <Trash2 className="h-3.5 w-3.5" /> Delete "{selected.name}"
              </button>
            )}
          </div>
        </Card>

        <Card title={`Fizgig and ${family.label} files`}>
          <Field label="Fizgig folder">
            <div className="flex gap-2">
              <input
                className={inputClass}
                value={config.fizgig_dir}
                onChange={(event) => setConfig({ ...config, fizgig_dir: event.target.value })}
              />
              <button
                type="button"
                className={buttonClass}
                onClick={() =>
                  attempt(async () => {
                    const { path } = await api.pickFolder('Fizgig folder', config.fizgig_dir);
                    if (path) setConfig({ ...config, fizgig_dir: path });
                  })
                }
              >
                <FolderOpen className="h-3.5 w-3.5" /> Browse
              </button>
            </div>
          </Field>
          <Field label="Fizgig's Python (leave empty to use the venv in its folder)">
            <input
              className={inputClass}
              placeholder={setup.python}
              value={config.fizgig_python}
              onChange={(event) => setConfig({ ...config, fizgig_python: event.target.value })}
            />
          </Field>
          {[...family.required, ...family.optional].map((field) => (
            <Field
              key={field}
              label={`${FILE_LABELS[field]}${family.required.includes(field) ? '' : ' (optional)'}`}
            >
              <input
                className={inputClass}
                placeholder="Full path to the file"
                value={files[field] ?? ''}
                onChange={(event) => setFile(field, event.target.value)}
              />
            </Field>
          ))}
          <button
            type="button"
            className={buttonClass}
            disabled={busy || !unsavedSetup}
            onClick={saveSetup}
          >
            <Save className="h-3.5 w-3.5" /> Save paths
          </button>
        </Card>

        <Card title="Previews and start">
          <Field label="Preview prompts, one per line (empty = no previews)">
            <textarea
              className={`${inputClass} h-20`}
              value={request.sample_prompts.join('\n')}
              onChange={(event) => update({ sample_prompts: event.target.value.split('\n') })}
            />
          </Field>
          <div className="max-w-56">
            <Field label="Preview every N epochs">
              <NumberInput
                value={request.sample_every}
                optional={false}
                onChange={(value) => update({ sample_every: value ?? 1 })}
              />
            </Field>
          </div>
          {problems.errors.map((error) => (
            <p key={error} className="text-red-400">
              {error}
            </p>
          ))}
          {problems.warnings.map((warning) => (
            <p key={warning} className="text-amber-400">
              {warning}
            </p>
          ))}
          {message && <p className="text-zinc-300">{message}</p>}
          {unsavedSetup && <p className="text-amber-400">Save the paths before starting.</p>}
          <div className="flex gap-2">
            <button type="button" className={buttonClass} disabled={busy} onClick={check}>
              Check
            </button>
            <button
              type="button"
              className={`${buttonClass} !bg-indigo-600 hover:!bg-indigo-500 !text-white`}
              disabled={busy || unsavedSetup}
              onClick={start}
            >
              <Play className="h-3.5 w-3.5" /> Start training
            </button>
          </div>
        </Card>

        {runs.map((run) => {
          const job = run.job;
          const active = job?.status === 'running' || job?.status === 'queued';
          const progress = job?.progress;
          return (
            <Card key={run.run} title={run.run}>
              <div className="flex flex-wrap items-center gap-3 text-zinc-400">
                <span>{setup.families[run.family]?.label ?? run.family}</span>
                {job && <span>{progress?.paused && !active ? 'paused' : job.status}</span>}
                {active && progress?.stage && <span>{progress.stage}</span>}
                {progress?.epoch !== undefined && (
                  <span>
                    Epoch {progress.epoch} of {progress.epochs}
                  </span>
                )}
                {active && !!progress?.total && (
                  <span>
                    Step {progress.step} of {progress.total}
                  </span>
                )}
                {progress?.loss !== undefined && <span>Loss {progress.loss}</span>}
                <span className="ml-auto flex gap-2">
                  {job?.status === 'running' && progress?.stage === 'Training' && (
                    <button
                      type="button"
                      className={buttonClass}
                      title="Stops after the current epoch, keeping a state to resume from"
                      disabled={busy}
                      onClick={() =>
                        attempt(async () => {
                          await trainingApi.pause(run.run);
                          setMessage('Pausing at the end of this epoch.');
                        })
                      }
                    >
                      <Pause className="h-3.5 w-3.5" /> Pause
                    </button>
                  )}
                  {!active && run.resumable && (
                    <button
                      type="button"
                      className={buttonClass}
                      disabled={busy}
                      onClick={() =>
                        attempt(async () => {
                          await trainingApi.resume(run.run);
                          await refreshRuns();
                        })
                      }
                    >
                      <Play className="h-3.5 w-3.5" /> Resume
                    </button>
                  )}
                </span>
              </div>
              {job?.error && <p className="text-red-400">{job.error}</p>}
              {run.loras.length > 0 && (
                <p className="break-all text-zinc-500">
                  {run.loras.length} LoRA file(s) in {run.folder}: {run.loras.join(', ')}
                </p>
              )}
              {run.samples.length > 0 && (
                <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
                  {run.samples.slice(-SHOWN_SAMPLES).map((file) => (
                    <a
                      key={file}
                      href={trainingApi.sampleUrl(run.run, file)}
                      target="_blank"
                      rel="noreferrer"
                      title={file}
                    >
                      <img
                        src={trainingApi.sampleUrl(run.run, file)}
                        alt={file}
                        className="aspect-square w-full rounded border border-zinc-800 object-cover"
                      />
                    </a>
                  ))}
                </div>
              )}
            </Card>
          );
        })}
      </div>
    </div>
  );
}
