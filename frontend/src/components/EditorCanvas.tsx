import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { Group, Image as KonvaImage, Layer, Line, Rect, Stage, Transformer } from 'react-konva';
import type Konva from 'konva';
import type { CropBox, EditorTool, ImageEditState, MaskStroke } from '../types';

export interface EditorCanvasHandle {
  exportMaskPng: () => string | null;
}

interface EditorCanvasProps {
  imageUrl: string;
  state: ImageEditState;
  tool: EditorTool;
  aspectRatio: number | null;
  brushSize: number; // in natural pixels
  eraser: boolean;
  strokes: MaskStroke[];
  onStrokesChange: (strokes: MaskStroke[]) => void;
  onCropChange: (crop: CropBox) => void;
}

export const EditorCanvas = forwardRef<EditorCanvasHandle, EditorCanvasProps>(
  function EditorCanvas(
    {
      imageUrl,
      state,
      tool,
      aspectRatio,
      brushSize,
      eraser,
      strokes,
      onStrokesChange,
      onCropChange,
    },
    ref,
  ) {
    const containerRef = useRef<HTMLDivElement>(null);
    const [stageSize, setStageSize] = useState({ width: 800, height: 600 });
    const [imgEl, setImgEl] = useState<HTMLImageElement | null>(null);
    const [drawing, setDrawing] = useState(false);
    const [liveCropPx, setLiveCropPx] = useState<{ w: number; h: number } | null>(null);

    const cropRectRef = useRef<Konva.Rect>(null);
    const transformerRef = useRef<Konva.Transformer>(null);

    // Track container resize
    useEffect(() => {
      const el = containerRef.current;
      if (!el) return;
      const obs = new ResizeObserver((entries) => {
        for (const entry of entries) {
          setStageSize({
            width: Math.max(200, Math.floor(entry.contentRect.width)),
            height: Math.max(200, Math.floor(entry.contentRect.height)),
          });
        }
      });
      obs.observe(el);
      return () => obs.disconnect();
    }, []);

    // Load HTMLImageElement
    useEffect(() => {
      let cancelled = false;
      const img = new window.Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        if (!cancelled) setImgEl(img);
      };
      img.src = imageUrl;
      return () => {
        cancelled = true;
      };
    }, [imageUrl]);

    const natW = imgEl?.naturalWidth ?? 1;
    const natH = imgEl?.naturalHeight ?? 1;
    const swapped = state.rotate90 === 90 || state.rotate90 === 270;
    const effW = swapped ? natH : natW;
    const effH = swapped ? natW : natH;

    // Fit effective image into stage with padding
    const pad = 28;
    const availW = Math.max(100, stageSize.width - pad * 2);
    const availH = Math.max(100, stageSize.height - pad * 2);
    const scale = Math.min(availW / effW, availH / effH);
    const dispW = effW * scale;
    const dispH = effH * scale;
    const offsetX = (stageSize.width - dispW) / 2;
    const offsetY = (stageSize.height - dispH) / 2;

    // Attach Konva Transformer to crop rect when crop tool is active
    useEffect(() => {
      const tr = transformerRef.current;
      const rect = cropRectRef.current;
      if (!tr) return;
      if (tool === 'crop' && rect) {
        tr.nodes([rect]);
        tr.getLayer()?.batchDraw();
      } else {
        tr.nodes([]);
        tr.getLayer()?.batchDraw();
      }
    }, [tool, state.crop, imgEl, aspectRatio]);

    // Export binary white-on-black mask PNG at exact natural post-orientation resolution (effW x effH)
    useImperativeHandle(
      ref,
      () => ({
        exportMaskPng: () => {
          if (!imgEl || strokes.length === 0) return null;
          const canvas = document.createElement('canvas');
          canvas.width = effW;
          canvas.height = effH;
          const ctx = canvas.getContext('2d');
          if (!ctx) return null;

          ctx.fillStyle = '#000000';
          ctx.fillRect(0, 0, effW, effH);
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';

          for (const stroke of strokes) {
            if (stroke.points.length < 2) continue;
            ctx.beginPath();
            ctx.strokeStyle = stroke.eraser ? '#000000' : '#ffffff';
            ctx.lineWidth = stroke.size;
            ctx.moveTo(stroke.points[0] * effW, stroke.points[1] * effH);
            if (stroke.points.length === 2) {
              ctx.lineTo(stroke.points[0] * effW + 0.1, stroke.points[1] * effH + 0.1);
            } else {
              for (let i = 2; i < stroke.points.length; i += 2) {
                ctx.lineTo(stroke.points[i] * effW, stroke.points[i + 1] * effH);
              }
            }
            ctx.stroke();
          }

          return canvas.toDataURL('image/png');
        },
      }),
      [imgEl, strokes, effW, effH],
    );

    const cropBox: CropBox = state.crop ?? { x: 0, y: 0, width: 1, height: 1 };
    const cropDisp = {
      x: cropBox.x * dispW,
      y: cropBox.y * dispH,
      width: cropBox.width * dispW,
      height: cropBox.height * dispH,
    };

    const commitCropFromDisplay = (x: number, y: number, w: number, h: number) => {
      const clampedW = Math.max(16, Math.min(dispW, w));
      const clampedH = Math.max(16, Math.min(dispH, h));
      const clampedX = Math.max(0, Math.min(dispW - clampedW, x));
      const clampedY = Math.max(0, Math.min(dispH - clampedH, y));
      onCropChange({
        x: clampedX / dispW,
        y: clampedY / dispH,
        width: clampedW / dispW,
        height: clampedH / dispH,
      });
    };

    // Mask drawing pointer handlers (normalized to [0..1] in post-orientation space)
    const getNormalizedPointer = (stage: Konva.Stage | null) => {
      const pos = stage?.getPointerPosition();
      if (!pos) return null;
      const nx = (pos.x - offsetX) / dispW;
      const ny = (pos.y - offsetY) / dispH;
      if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return null;
      return { nx, ny };
    };

    const handlePointerDown = (e: Konva.KonvaEventObject<MouseEvent | TouchEvent>) => {
      if (tool !== 'mask') return;
      const pt = getNormalizedPointer(e.target.getStage());
      if (!pt) return;
      setDrawing(true);
      onStrokesChange([
        ...strokes,
        { points: [pt.nx, pt.ny], size: brushSize, eraser },
      ]);
    };

    const handlePointerMove = (e: Konva.KonvaEventObject<MouseEvent | TouchEvent>) => {
      if (!drawing || tool !== 'mask') return;
      const pt = getNormalizedPointer(e.target.getStage());
      if (!pt) return;
      const next = [...strokes];
      const last = next[next.length - 1];
      if (!last) return;
      next[next.length - 1] = {
        ...last,
        points: [...last.points, pt.nx, pt.ny],
      };
      onStrokesChange(next);
    };

    const handlePointerUp = () => {
      if (drawing) setDrawing(false);
    };

    return (
      <div
        ref={containerRef}
        className={`flex-1 h-full bg-zinc-950 relative overflow-hidden select-none ${
          tool === 'mask' ? 'cursor-crosshair' : 'cursor-default'
        }`}
      >
        {/* Subtle checkerboard backdrop */}
        <Stage
          width={stageSize.width}
          height={stageSize.height}
          onMouseDown={handlePointerDown}
          onMouseMove={handlePointerMove}
          onMouseUp={handlePointerUp}
          onMouseLeave={handlePointerUp}
          onTouchStart={handlePointerDown}
          onTouchMove={handlePointerMove}
          onTouchEnd={handlePointerUp}
        >
          {/* Image layer */}
          <Layer>
            {imgEl && (
              <Group
                x={offsetX}
                y={offsetY}
                clipX={0}
                clipY={0}
                clipWidth={dispW}
                clipHeight={dispH}
              >
                <Rect x={0} y={0} width={dispW} height={dispH} fill="#18181b" />
                {/* Matches backend order: rotate90 -> flip_h/flip_v -> straighten */}
                <Group
                  x={dispW / 2}
                  y={dispH / 2}
                  scaleX={state.flip_h ? -1 : 1}
                  scaleY={state.flip_v ? -1 : 1}
                  rotation={state.straighten}
                >
                  <KonvaImage
                    image={imgEl}
                    width={natW * scale}
                    height={natH * scale}
                    offsetX={(natW * scale) / 2}
                    offsetY={(natH * scale) / 2}
                    rotation={state.rotate90}
                  />
                </Group>
              </Group>
            )}
          </Layer>

          {/* Mask strokes layer */}
          {imgEl && strokes.length > 0 && (
            <Layer listening={false}>
              <Group
                x={offsetX}
                y={offsetY}
                clipX={0}
                clipY={0}
                clipWidth={dispW}
                clipHeight={dispH}
              >
                {strokes.map((stroke, idx) => (
                  <Line
                    key={idx}
                    points={stroke.points.map((v, i) => (i % 2 === 0 ? v * dispW : v * dispH))}
                    stroke={stroke.eraser ? '#000000' : 'rgba(239, 68, 68, 0.7)'}
                    strokeWidth={stroke.size * scale}
                    tension={0.2}
                    lineCap="round"
                    lineJoin="round"
                    globalCompositeOperation={stroke.eraser ? 'destination-out' : 'source-over'}
                  />
                ))}
              </Group>
            </Layer>
          )}

          {/* Crop overlay layer */}
          {imgEl && (tool === 'crop' || state.crop !== null) && (
            <Layer>
              <Group x={offsetX} y={offsetY}>
                {/* Dimmed outside regions */}
                <Rect x={0} y={0} width={dispW} height={cropDisp.y} fill="rgba(0,0,0,0.55)" listening={false} />
                <Rect
                  x={0}
                  y={cropDisp.y + cropDisp.height}
                  width={dispW}
                  height={Math.max(0, dispH - (cropDisp.y + cropDisp.height))}
                  fill="rgba(0,0,0,0.55)"
                  listening={false}
                />
                <Rect
                  x={0}
                  y={cropDisp.y}
                  width={cropDisp.x}
                  height={cropDisp.height}
                  fill="rgba(0,0,0,0.55)"
                  listening={false}
                />
                <Rect
                  x={cropDisp.x + cropDisp.width}
                  y={cropDisp.y}
                  width={Math.max(0, dispW - (cropDisp.x + cropDisp.width))}
                  height={cropDisp.height}
                  fill="rgba(0,0,0,0.55)"
                  listening={false}
                />

                {/* Rule of thirds guides */}
                {[1 / 3, 2 / 3].map((f) => (
                  <Line
                    key={`v-${f}`}
                    points={[
                      cropDisp.x + cropDisp.width * f,
                      cropDisp.y,
                      cropDisp.x + cropDisp.width * f,
                      cropDisp.y + cropDisp.height,
                    ]}
                    stroke="rgba(255,255,255,0.22)"
                    strokeWidth={1}
                    listening={false}
                  />
                ))}
                {[1 / 3, 2 / 3].map((f) => (
                  <Line
                    key={`h-${f}`}
                    points={[
                      cropDisp.x,
                      cropDisp.y + cropDisp.height * f,
                      cropDisp.x + cropDisp.width,
                      cropDisp.y + cropDisp.height * f,
                    ]}
                    stroke="rgba(255,255,255,0.22)"
                    strokeWidth={1}
                    listening={false}
                  />
                ))}

                {/* Interactive crop rect */}
                <Rect
                  ref={cropRectRef}
                  x={cropDisp.x}
                  y={cropDisp.y}
                  width={cropDisp.width}
                  height={cropDisp.height}
                  stroke={tool === 'crop' ? '#818cf8' : 'rgba(129, 140, 248, 0.5)'}
                  strokeWidth={1.5}
                  draggable={tool === 'crop'}
                  listening={tool === 'crop'}
                  dragBoundFunc={(pos) => {
                    const localX = pos.x - offsetX;
                    const localY = pos.y - offsetY;
                    return {
                      x: offsetX + Math.max(0, Math.min(dispW - cropDisp.width, localX)),
                      y: offsetY + Math.max(0, Math.min(dispH - cropDisp.height, localY)),
                    };
                  }}
                  onDragEnd={(e) => {
                    commitCropFromDisplay(e.target.x(), e.target.y(), cropDisp.width, cropDisp.height);
                  }}
                  onTransform={(e) => {
                    const node = e.target as Konva.Rect;
                    const w = Math.max(1, Math.round((node.width() * node.scaleX()) / scale));
                    const h = Math.max(1, Math.round((node.height() * node.scaleY()) / scale));
                    setLiveCropPx({ w, h });
                  }}
                  onTransformEnd={(e) => {
                    const node = e.target as Konva.Rect;
                    const newW = node.width() * node.scaleX();
                    const newH = node.height() * node.scaleY();
                    node.scaleX(1);
                    node.scaleY(1);
                    setLiveCropPx(null);
                    commitCropFromDisplay(node.x(), node.y(), newW, newH);
                  }}
                />

                <Transformer
                  ref={transformerRef}
                  rotateEnabled={false}
                  keepRatio={aspectRatio !== null}
                  anchorSize={9}
                  anchorCornerRadius={2}
                  anchorStroke="#818cf8"
                  anchorFill="#18181b"
                  borderStroke="#818cf8"
                  boundBoxFunc={(oldBox, newBox) => {
                    const minSize = 20;
                    const maxX = offsetX + dispW;
                    const maxY = offsetY + dispH;
                    let box = { ...newBox };

                    if (aspectRatio !== null) {
                      const dW = Math.abs(newBox.width - oldBox.width);
                      const dH = Math.abs(newBox.height - oldBox.height);

                      if (dH > 0.5 && dW < 0.5) {
                        // Top or bottom edge handle: scale width symmetrically around horizontal center
                        const targetW = newBox.height * aspectRatio;
                        if (targetW < minSize || targetW > dispW + 1) return oldBox;
                        const cx = oldBox.x + oldBox.width / 2;
                        box.width = targetW;
                        box.x = Math.max(offsetX, Math.min(maxX - targetW, cx - targetW / 2));
                      } else if (dW > 0.5 && dH < 0.5) {
                        // Left or right edge handle: scale height symmetrically around vertical center
                        const targetH = newBox.width / aspectRatio;
                        if (targetH < minSize || targetH > dispH + 1) return oldBox;
                        const cy = oldBox.y + oldBox.height / 2;
                        box.height = targetH;
                        box.y = Math.max(offsetY, Math.min(maxY - targetH, cy - targetH / 2));
                      }
                    }

                    if (box.width < minSize || box.height < minSize) return oldBox;
                    if (
                      box.x < offsetX - 1 ||
                      box.y < offsetY - 1 ||
                      box.x + box.width > maxX + 1 ||
                      box.y + box.height > maxY + 1
                    ) {
                      return oldBox;
                    }
                    return box;
                  }}
                />
              </Group>
            </Layer>
          )}
        </Stage>

        {/* Bottom HUD */}
        {imgEl && (
          <div className="absolute bottom-3 left-1/2 -translate-x-1/2 px-3 py-1 rounded-full bg-zinc-900/85 border border-zinc-800 text-[11px] text-zinc-400 flex items-center gap-3 pointer-events-none">
            <span>
              Natural: <strong className="text-zinc-200">{effW}×{effH}</strong>
            </span>
            {(liveCropPx || state.crop) && (
              <>
                <span>·</span>
                <span>
                  Crop:{' '}
                  <strong className="text-indigo-300">
                    {liveCropPx
                      ? `${liveCropPx.w}×${liveCropPx.h}`
                      : `${Math.max(1, Math.round((state.crop?.width ?? 1) * effW))}×${Math.max(
                          1,
                          Math.round((state.crop?.height ?? 1) * effH),
                        )}`}
                  </strong>
                </span>
              </>
            )}
            <span>·</span>
            <span>
              Zoom: <strong className="text-zinc-200">{Math.round(scale * 100)}%</strong>
            </span>
            {state.inpainted_file && (
              <>
                <span>·</span>
                <span className="text-violet-400 font-medium">Inpaint active</span>
              </>
            )}
          </div>
        )}
      </div>
    );
  },
);
