import { ImagePlus, Sparkles, X } from 'lucide-react';

export interface EditReference {
  url: string; // object URL for the thumbnail
  blob: Blob;
}

const MAX_REFERENCES = 9;
const REFERENCE_AREA = 1024 * 1024;

/** Downscaled in the browser (the server would anyway), so nine camera photos still fit in one request. */
export async function toReference(file: File): Promise<EditReference> {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, Math.sqrt(REFERENCE_AREA / (bitmap.width * bitmap.height)));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  canvas.getContext('2d')!.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
  if (!blob) throw new Error(`Cannot read ${file.name}`);
  return { url: URL.createObjectURL(blob), blob };
}

interface QwenEditProps {
  prompt: string;
  onPromptChange: (p: string) => void;
  onEnhance: () => void;
  enhancing: boolean;
  onUndoEnhance?: () => void;
  references: EditReference[];
  onAddReferences: (files: File[]) => void;
  onRemoveReference: (index: number) => void;
  loraName: string;
  loraStrength: number;
  onLoraStrengthChange: (s: number) => void;
  onRun: () => void;
  running: boolean;
}

export function QwenEdit({
  prompt,
  onPromptChange,
  onEnhance,
  enhancing,
  onUndoEnhance,
  references,
  onAddReferences,
  onRemoveReference,
  loraName,
  loraStrength,
  onLoraStrengthChange,
  onRun,
  running,
}: QwenEditProps) {
  return (
    <div className="space-y-3 pt-1">
      <div>
        <button type="button" popoverTarget="qwen-license" className="text-[10px] underline text-zinc-400 hover:text-zinc-200">
          Licensing
        </button>
        <div
          id="qwen-license"
          popover="auto"
          className="m-auto max-w-sm rounded-lg border border-zinc-700 bg-zinc-900 p-4 text-xs text-zinc-300 space-y-2 leading-relaxed"
        >
          <h4 className="font-semibold text-zinc-100">Qwen Research License Agreement</h4>
          <p>Covers Qwen-Image-2.1 and its prompt enhancer (the Enhance button).</p>
          <p>Research or evaluation use only. Commercial use needs a separate license from Qwen.</p>
          <p>
            If you distribute a model created, trained or improved with its outputs, show “Built with Qwen” or
            “Improved using Qwen” in its documentation.
          </p>
          <a
            href="https://huggingface.co/Qwen/Qwen-Image-2.1/raw/main/LICENSE"
            target="_blank"
            rel="noreferrer"
            className="underline text-indigo-300"
          >
            Read the full license
          </a>
        </div>
      </div>

      <label className="block space-y-1">
        <span className="text-zinc-400">Edit Prompt</span>
        <textarea
          rows={4}
          maxLength={8000}
          value={prompt}
          readOnly={enhancing} // the result replaces the box
          onChange={(e) => onPromptChange(e.target.value)}
          placeholder="e.g. Dress the person in image 1 in the jacket shown in image 2"
          className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2.5 py-1.5 text-zinc-200 placeholder:text-zinc-500 focus:outline-none focus:border-indigo-500"
        />
      </label>
      <div className="flex justify-end gap-3">
        {onUndoEnhance && (
          <button type="button" onClick={onUndoEnhance} disabled={running} className="text-zinc-400 underline hover:text-zinc-200 disabled:opacity-40">
            Undo enhance
          </button>
        )}
        <button
          type="button"
          onClick={onEnhance}
          disabled={!prompt.trim() || running}
          title="Rewrite the prompt with Qwen's enhancer, using the image and references"
          className="flex items-center gap-1 px-2 py-1 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-200 disabled:opacity-40"
        >
          <Sparkles className="w-3 h-3" />
          {enhancing ? 'Enhancing...' : 'Enhance'}
        </button>
      </div>

      <div className="space-y-1">
        <span className="text-zinc-400">
          Reference images ({references.length}/{MAX_REFERENCES}), not saved
        </span>
        <div className="grid grid-cols-5 gap-1">
          {references.map((ref, i) => (
            <div key={ref.url} className="relative aspect-square">
              <img src={ref.url} alt={`image ${i + 2}`} className="w-full h-full object-cover rounded" />
              <span className="absolute bottom-0 left-0 bg-black/70 px-1 text-[9px] text-zinc-200">{i + 2}</span>
              <button
                type="button"
                onClick={() => onRemoveReference(i)}
                aria-label={`Remove image ${i + 2}`}
                className="absolute top-0 right-0 bg-black/70 rounded text-zinc-200 hover:text-red-300"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
          ))}
          {references.length < MAX_REFERENCES && (
            <label className="aspect-square flex items-center justify-center rounded border border-dashed border-zinc-700 hover:border-indigo-500 text-zinc-400 cursor-pointer focus-within:border-indigo-500">
              <ImagePlus className="w-4 h-4" />
              <input
                type="file"
                accept="image/*"
                multiple
                aria-label="Add reference images"
                className="sr-only"
                onChange={(e) => {
                  onAddReferences(Array.from(e.target.files ?? []).slice(0, MAX_REFERENCES - references.length));
                  e.target.value = '';
                }}
              />
            </label>
          )}
        </div>
        <p className="text-[10px] text-zinc-500">The image being edited is image 1.</p>
      </div>

      {loraName ? (
        <div className="space-y-1">
          <div className="flex justify-between text-zinc-400 gap-2">
            <span className="truncate" title={loraName}>
              LoRA: {loraName.split(/[\\/]/).pop()}
            </span>
            <span className="font-mono text-zinc-200">{loraStrength.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0}
            max={2}
            step={0.05}
            value={loraStrength}
            aria-label="LoRA strength (0 disables)"
            onChange={(e) => onLoraStrengthChange(Number(e.target.value))}
            className="w-full accent-indigo-500"
          />
        </div>
      ) : (
        <p className="text-[10px] text-zinc-500">No LoRA set (optional, choose one in Settings).</p>
      )}

      <button
        onClick={onRun}
        disabled={!prompt.trim() || running}
        className="w-full flex items-center justify-center gap-2 py-2 rounded-md bg-violet-600 hover:bg-violet-500 disabled:opacity-40 text-white font-semibold transition-colors"
      >
        <Sparkles className="w-4 h-4" />
        {running ? 'Working...' : 'Generate Edit'}
      </button>
      <p className="text-[10px] text-zinc-500">A painted mask limits the edit to that area. Nothing changes until you accept.</p>
    </div>
  );
}

interface EditPreviewProps {
  candidateId: string;
  name: string;
  busy: boolean;
  onDiscard: () => void;
  onApply: (mode: 'replace' | 'new') => void;
}

export function EditPreview({ candidateId, name, busy, onDiscard, onApply }: EditPreviewProps) {
  const button = 'px-3 py-1.5 rounded-md text-xs font-medium disabled:opacity-40';
  return (
    <div role="dialog" aria-modal="true" aria-label="Edit preview" className="fixed inset-0 z-50 bg-black/85 flex flex-col items-center justify-center gap-3 p-6">
      <p className="text-xs text-zinc-300">Edit of {name}</p>
      <img src={`/api/edit-candidate/${candidateId}`} alt="Edit result" className="min-h-0 max-w-full object-contain" />
      <div className="flex gap-2">
        <button autoFocus disabled={busy} onClick={onDiscard} className={`${button} bg-zinc-800 hover:bg-zinc-700 text-zinc-200`}>
          Discard
        </button>
        <button disabled={busy} onClick={() => onApply('replace')} className={`${button} bg-zinc-800 hover:bg-zinc-700 text-zinc-200`}>
          Replace base (revertible)
        </button>
        <button disabled={busy} onClick={() => onApply('new')} className={`${button} bg-violet-600 hover:bg-violet-500 text-white`}>
          Save as new image
        </button>
      </div>
    </div>
  );
}
