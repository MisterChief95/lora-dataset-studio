import { Eraser, Paintbrush, RotateCcw, Sparkles, Trash2, Undo2 } from 'lucide-react';
import type { ComponentProps } from 'react';
import type { ImageEditState, PanelMethod } from '../types';
import { QwenEdit } from './QwenEdit';

interface InpaintPanelProps {
  state: ImageEditState;
  brushSize: number;
  onBrushSizeChange: (size: number) => void;
  eraser: boolean;
  onEraserChange: (eraser: boolean) => void;
  hasStrokes: boolean;
  onUndoStroke: () => void;
  onClearMask: () => void;
  method: PanelMethod;
  onMethodChange: (method: PanelMethod) => void;
  qwen: ComponentProps<typeof QwenEdit>;
  radius: number;
  onRadiusChange: (r: number) => void;
  prompt: string;
  onPromptChange: (p: string) => void;
  onRunInpaint: () => void;
  onRevertInpaint: () => void;
  running: boolean;
}

export function InpaintPanel({
  state,
  brushSize,
  onBrushSizeChange,
  eraser,
  onEraserChange,
  hasStrokes,
  onUndoStroke,
  onClearMask,
  method,
  onMethodChange,
  radius,
  onRadiusChange,
  prompt,
  onPromptChange,
  onRunInpaint,
  onRevertInpaint,
  running,
  qwen,
}: InpaintPanelProps) {
  return (
    <div className="space-y-5 text-xs">
      {/* Brush controls */}
      <section className="space-y-2.5">
        <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px]">
          Mask Brush
        </h3>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            onClick={() => onEraserChange(false)}
            className={`flex items-center justify-center gap-1.5 py-2 rounded-md font-medium transition-colors ${
              !eraser ? 'bg-red-600 text-white' : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
            }`}
          >
            <Paintbrush className="w-3.5 h-3.5" /> Paint Mask
          </button>
          <button
            onClick={() => onEraserChange(true)}
            className={`flex items-center justify-center gap-1.5 py-2 rounded-md font-medium transition-colors ${
              eraser ? 'bg-indigo-600 text-white' : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
            }`}
          >
            <Eraser className="w-3.5 h-3.5" /> Eraser
          </button>
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-zinc-400">
            <span>Brush Size</span>
            <span className="font-mono text-zinc-200">{brushSize} px</span>
          </div>
          <input
            type="range"
            min={6}
            max={250}
            step={2}
            value={brushSize}
            onChange={(e) => onBrushSizeChange(Number(e.target.value))}
            className="w-full accent-red-500"
          />
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            onClick={onUndoStroke}
            disabled={!hasStrokes}
            className="flex items-center justify-center gap-1.5 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200"
          >
            <Undo2 className="w-3.5 h-3.5" /> Undo Stroke
          </button>
          <button
            onClick={onClearMask}
            disabled={!hasStrokes}
            className="flex items-center justify-center gap-1.5 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200"
          >
            <Trash2 className="w-3.5 h-3.5" /> Clear Mask
          </button>
        </div>
      </section>

      {/* Pipeline */}
      <section className="space-y-2.5 pt-3 border-t border-zinc-800">
        <h3 className="font-semibold text-zinc-300 uppercase tracking-wider text-[11px]">
          Pipeline
        </h3>

        <div className="space-y-1.5">
          {(
            [
              {
                id: 'opencv_telea',
                label: 'Content-Aware (OpenCV Telea)',
                desc: 'Instant CPU fill for watermarks & small blemishes',
              },
              {
                id: 'opencv_ns',
                label: 'Content-Aware (OpenCV NS)',
                desc: 'Navier-Stokes fluid fill for smooth gradients',
              },
              {
                id: 'lama',
                label: 'AI Object Removal (LaMa GPU)',
                desc: 'Fast neural removal (<1s on RTX 5090)',
              },
              {
                id: 'sdxl',
                label: 'Generative Inpaint (SDXL GPU)',
                desc: 'Diffusion inpainting for complex elements',
              },
              {
                id: 'qwen',
                label: 'Image Edit (Qwen)',
                desc: 'Instruction edits with reference images',
              },
            ] as const
          ).map((opt) => (
            <button
              key={opt.id}
              onClick={() => onMethodChange(opt.id)}
              className={`w-full text-left p-2 rounded-md border transition-colors ${
                method === opt.id
                  ? 'border-indigo-500 bg-indigo-500/15 text-zinc-100'
                  : 'border-zinc-800 bg-zinc-900 hover:border-zinc-700 text-zinc-300'
              }`}
            >
              <div className="font-medium">{opt.label}</div>
              <div className="text-[10px] text-zinc-400 mt-0.5">{opt.desc}</div>
            </button>
          ))}
        </div>

        {(method === 'opencv_telea' || method === 'opencv_ns') && (
          <div className="space-y-1 pt-1">
            <div className="flex justify-between text-zinc-400">
              <span>Inpaint Radius</span>
              <span className="font-mono text-zinc-200">{radius} px</span>
            </div>
            <input
              type="range"
              min={1}
              max={25}
              step={1}
              value={radius}
              onChange={(e) => onRadiusChange(Number(e.target.value))}
              className="w-full accent-indigo-500"
            />
          </div>
        )}

        {method === 'sdxl' && (
          <label className="block space-y-1 pt-1">
            <span className="text-zinc-400">Inpaint Prompt (optional)</span>
            <input
              type="text"
              value={prompt}
              onChange={(e) => onPromptChange(e.target.value)}
              placeholder="e.g. clean wooden table, soft bokeh"
              className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2.5 py-1.5 text-zinc-200 placeholder:text-zinc-500 focus:outline-none focus:border-indigo-500"
            />
          </label>
        )}

        {method === 'qwen' && <QwenEdit {...qwen} />}
      </section>

      {/* Run / Revert */}
      <section className="space-y-2 pt-3 border-t border-zinc-800">
        {method !== 'qwen' && (
          <button
            onClick={onRunInpaint}
            disabled={!hasStrokes || running}
            className="w-full flex items-center justify-center gap-2 py-2 rounded-md bg-violet-600 hover:bg-violet-500 disabled:opacity-40 text-white font-semibold transition-colors"
          >
            <Sparkles className="w-4 h-4" />
            {running ? 'Inpainting...' : 'Apply Inpaint (Non-Destructive)'}
          </button>
        )}

        {state.inpainted_file && (
          <button
            onClick={onRevertInpaint}
            disabled={running}
            className="w-full flex items-center justify-center gap-1.5 py-1.5 rounded-md bg-zinc-800 hover:bg-red-900/60 text-zinc-300 hover:text-red-200 transition-colors"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Revert to Original Image
          </button>
        )}

        <p className="text-[10px] text-zinc-500 leading-relaxed">
          Inpaint results are stored in <code className="text-zinc-400">output/.inpaint_cache/</code>.
          Source files are never modified.
        </p>
      </section>
    </div>
  );
}
