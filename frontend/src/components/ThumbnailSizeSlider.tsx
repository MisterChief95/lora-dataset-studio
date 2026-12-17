import { Grid2X2, LayoutGrid } from 'lucide-react';

interface ThumbnailSizeSliderProps {
  value: number;
  onChange: (size: number) => void;
  min?: number;
  max?: number;
}

export function ThumbnailSizeSlider({
  value,
  onChange,
  min = 120,
  max = 340,
}: ThumbnailSizeSliderProps) {
  return (
    <div
      className="flex items-center gap-1.5 px-2 py-1 rounded-md bg-zinc-950 border border-zinc-800 text-[11px] text-zinc-400 shrink-0"
      title="Thumbnail size"
    >
      <LayoutGrid className="w-3 h-3 text-zinc-500" />
      <input
        type="range"
        min={min}
        max={max}
        step={10}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        aria-label="Thumbnail size"
        className="w-20 accent-indigo-500 cursor-pointer"
      />
      <Grid2X2 className="w-3.5 h-3.5 text-zinc-400" />
    </div>
  );
}
