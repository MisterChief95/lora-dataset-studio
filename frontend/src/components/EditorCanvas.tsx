import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { Circle, Group, Image as KonvaImage, Layer, Line, Rect, Stage, Transformer } from 'react-konva';
import type Konva from 'konva';
import { Maximize2, Minus, Plus } from 'lucide-react';
import type { ChromaKeySettings, CropBox, EditorTool, ImageEditState, MaskStroke } from '../types';

export interface EditorCanvasHandle {
  exportMaskPng: () => string | null;
  fillTrainingMask: (value: number) => void;
  invertTrainingMask: () => void;
  undoTrainingMask: () => void;
  redoTrainingMask: () => void;
  flushTrainingMask: () => Promise<void>;
  cancelPendingTrainingMaskSave: () => void;
}

const NON_TEXT_INPUTS = ['button', 'checkbox', 'color', 'file', 'image', 'radio', 'range', 'reset', 'submit'];

/** Whether a focused element takes typing, so keyboard shortcuts must leave its keys alone. */
export const isTextEntry = (el: HTMLElement) =>
  el.tagName === 'TEXTAREA' ||
  el.tagName === 'SELECT' ||
  el.isContentEditable ||
  (el instanceof HTMLInputElement && !NON_TEXT_INPUTS.includes(el.type));

export function screenDeltaToBgOffsetDelta(
  dx: number,
  dy: number,
  width: number,
  height: number,
  state: Pick<ImageEditState, 'rotate90' | 'straighten' | 'flip_h' | 'flip_v'>,
): { dOffsetX: number; dOffsetY: number } {
  // Inverse of EditorCanvas order: straighten -> flip -> rotate90
  const sRad = (-state.straighten * Math.PI) / 180;
  let vx = dx * Math.cos(sRad) - dy * Math.sin(sRad);
  let vy = dx * Math.sin(sRad) + dy * Math.cos(sRad);

  if (state.flip_h) vx = -vx;
  if (state.flip_v) vy = -vy;

  const rRad = (-state.rotate90 * Math.PI) / 180;
  const rx = vx * Math.cos(rRad) - vy * Math.sin(rRad);
  const ry = vx * Math.sin(rRad) + vy * Math.cos(rRad);

  return {
    dOffsetX: rx / Math.max(width, 1),
    dOffsetY: ry / Math.max(height, 1),
  };
}

function wrapDegrees(deg: number): number {
  const wrapped = ((((deg + 180) % 360) + 360) % 360) - 180;
  return Math.round(wrapped * 10) / 10;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

interface EditorCanvasProps {
  imageName: string;
  imageUrl: string;
  rawImageUrl?: string;
  state: ImageEditState;
  tool: EditorTool;
  aspectRatio: number | null;
  brushSize: number; // in natural pixels
  onBrushSizeChange?: (size: number) => void;
  eraser: boolean;
  strokes: MaskStroke[];
  onStrokesChange: (strokes: MaskStroke[]) => void;
  // Training mask painting props
  showTrainingMask?: boolean;
  trainingMaskUrl?: string | null;
  trainingMaskVersion?: number;
  trainingMaskSyncing?: boolean;
  trainBrushSize?: number;
  onTrainBrushSizeChange?: (size: number) => void;
  trainBrushWeight?: number; // 0..100
  trainBrushSoftness?: number; // 0..100
  trainMaskOpacity?: number; // 0.1..1.0
  trainMaskRawPreview?: boolean;
  onTrainingMaskCommit?: (imageName: string, maskPngDataUrl: string) => Promise<void> | void;
  onTrainingMaskHistoryChange?: (canUndo: boolean, canRedo: boolean) => void;
  onTrainingMaskLoadingChange?: (loading: boolean) => void;
  onCropChange: (crop: CropBox) => void;
  onPickColor?: (hex: string) => void;
  onBgTransformChange?: (
    patch: Partial<Pick<ChromaKeySettings, 'bg_scale' | 'bg_offset_x' | 'bg_offset_y' | 'bg_rotate'>>,
  ) => void;
}

const MIN_ZOOM = 0.05;
const MAX_ZOOM = 16;
// Per undo/redo stack; a 12 MP mask snapshot is ~48 MB.
const MASK_HISTORY_BYTES = 256 * 1024 * 1024;

function pushSnapshot(stack: ImageData[], snap: ImageData): ImageData[] {
  const limit = Math.max(1, Math.min(20, Math.floor(MASK_HISTORY_BYTES / snap.data.byteLength)));
  return [...stack, snap].slice(-limit);
}

function rgbToHex(r: number, g: number, b: number): string {
  const toHex = (n: number) => Math.max(0, Math.min(255, n)).toString(16).padStart(2, '0');
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

export const EditorCanvas = forwardRef<EditorCanvasHandle, EditorCanvasProps>(
  function EditorCanvas(
    {
      imageName,
      imageUrl,
      rawImageUrl,
      state,
      tool,
      aspectRatio,
      brushSize,
      onBrushSizeChange,
      eraser,
      strokes,
      onStrokesChange,
      showTrainingMask = false,
      trainingMaskUrl = null,
      trainingMaskVersion = 0,
      trainingMaskSyncing = false,
      trainBrushSize = 64,
      onTrainBrushSizeChange,
      trainBrushWeight = 0,
      trainBrushSoftness = 15,
      trainMaskOpacity = 0.6,
      trainMaskRawPreview = false,
      onTrainingMaskCommit,
      onTrainingMaskHistoryChange,
      onTrainingMaskLoadingChange,
      onCropChange,
      onPickColor,
      onBgTransformChange,
    },
    ref,
  ) {
    const containerRef = useRef<HTMLDivElement>(null);
    const [stageSize, setStageSize] = useState({ width: 800, height: 600 });
    const [imgEl, setImgEl] = useState<HTMLImageElement | null>(null);
    const [imgElName, setImgElName] = useState<string | null>(null);
    const [rawImgEl, setRawImgEl] = useState<HTMLImageElement | null>(null);
    const [drawing, setDrawing] = useState(false);
    const [liveCropPx, setLiveCropPx] = useState<{ w: number; h: number } | null>(null);

    // Zoom & pan state
    const [zoomMode, setZoomMode] = useState<'fit' | 'custom'>('fit');
    const [customScale, setCustomScale] = useState(1);
    const [pan, setPan] = useState({ x: 0, y: 0 });
    const [spaceHeld, setSpaceHeld] = useState(false);
    const [altHeld, setAltHeld] = useState(false);
    const [panning, setPanning] = useState<{
      startX: number;
      startY: number;
      origPanX: number;
      origPanY: number;
    } | null>(null);
    const [bgDragging, setBgDragging] = useState<{
      mode: 'pan' | 'rotate';
      startX: number;
      startY: number;
      origOffsetX: number;
      origOffsetY: number;
      origRotate: number;
    } | null>(null);

    // Live cursor position on stage (for brush radius circle)
    const [cursorPos, setCursorPos] = useState<{ x: number; y: number } | null>(null);

    const cropRectRef = useRef<Konva.Rect>(null);
    const transformerRef = useRef<Konva.Transformer>(null);

    // Offscreen raster training mask canvases & undo/redo history
    const maskDataCanvasRef = useRef<HTMLCanvasElement | null>(null);
    const maskOverlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
    const maskBlurCanvasRef = useRef<HTMLCanvasElement | null>(null);
    const maskKonvaImgRef = useRef<Konva.Image>(null);
    const [hasLocalTrainMask, setHasLocalTrainMask] = useState(false);
    const [maskRenderVersion, setMaskRenderVersion] = useState(0);
    const trainDrawingRef = useRef(false);
    const lastTrainPtRef = useRef<{ x: number; y: number } | null>(null);
    const trainUndoRef = useRef<ImageData[]>([]);
    const trainRedoRef = useRef<ImageData[]>([]);
    const maskSaveTimerRef = useRef<number | null>(null);
    const maskPendingCommitRef = useRef<string | null>(null); // stores imageName pending save
    const localPaintedKeyRef = useRef<string | null>(null);
    const loadedCanvasOwnerRef = useRef<string | null>(null);
    const maskReadyRef = useRef(false);
    const onTrainingMaskCommitRef = useRef(onTrainingMaskCommit);
    onTrainingMaskCommitRef.current = onTrainingMaskCommit;
    const onTrainingMaskHistoryRef = useRef(onTrainingMaskHistoryChange);
    onTrainingMaskHistoryRef.current = onTrainingMaskHistoryChange;
    const onTrainingMaskLoadingRef = useRef(onTrainingMaskLoadingChange);
    onTrainingMaskLoadingRef.current = onTrainingMaskLoadingChange;

    // Reset zoom, pan, and cross-image mask state when switching to a different image
    useEffect(() => {
      setZoomMode('fit');
      setPan({ x: 0, y: 0 });
      setPanning(null);
      localPaintedKeyRef.current = null;
      loadedCanvasOwnerRef.current = null;
      maskReadyRef.current = false;
      setHasLocalTrainMask(false);
      onTrainingMaskLoadingRef.current?.(true);
    }, [imageName]);

    // Track Spacebar for temporary hand-pan and Alt for BG rotate hint
    useEffect(() => {
      // Read at focus time: Chromium turns :focus-visible on for a clicked element before keydown fires
      let keyboardFocus = false;
      const onFocusIn = (e: FocusEvent) => {
        keyboardFocus = (e.target as HTMLElement).matches(':focus-visible');
      };
      const onKeyDown = (e: KeyboardEvent) => {
        if (e.key === 'Alt') {
          setAltHeld(true);
          return;
        }
        if (e.code !== 'Space') return;
        const el = e.target as HTMLElement;
        // A control reached by keyboard still needs Space; one that was merely clicked does not
        if (
          isTextEntry(el) ||
          ((el instanceof HTMLButtonElement || (el instanceof HTMLInputElement && el.type !== 'range')) &&
            keyboardFocus)
        )
          return;
        e.preventDefault();
        setSpaceHeld(true);
      };
      const onKeyUp = (e: KeyboardEvent) => {
        if (e.key === 'Alt') setAltHeld(false);
        if (e.code === 'Space') setSpaceHeld(false);
      };
      const onBlur = () => {
        setSpaceHeld(false);
        setAltHeld(false);
      };
      window.addEventListener('focusin', onFocusIn);
      window.addEventListener('keydown', onKeyDown);
      window.addEventListener('keyup', onKeyUp);
      window.addEventListener('blur', onBlur);
      return () => {
        window.removeEventListener('focusin', onFocusIn);
        window.removeEventListener('keydown', onKeyDown);
        window.removeEventListener('keyup', onKeyUp);
        window.removeEventListener('blur', onBlur);
      };
    }, []);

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
        if (!cancelled) {
          setImgEl(img);
          setImgElName(imageName);
        }
      };
      img.src = imageUrl;
      return () => {
        cancelled = true;
      };
    }, [imageUrl, imageName]);

    // Lazily load raw un-effected image when eyedropper is active so we sample the true source pixel
    useEffect(() => {
      if (tool !== 'eyedropper' || !rawImageUrl) {
        setRawImgEl(null);
        return;
      }
      let cancelled = false;
      const img = new window.Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        if (!cancelled) setRawImgEl(img);
      };
      img.src = rawImageUrl;
      return () => {
        cancelled = true;
      };
    }, [tool, rawImageUrl]);

    const natW = imgEl?.naturalWidth ?? 1;
    const natH = imgEl?.naturalHeight ?? 1;
    const swapped = state.rotate90 === 90 || state.rotate90 === 270;
    const effW = swapped ? natH : natW;
    const effH = swapped ? natW : natH;
    const maskFeather = state.mask_feather ?? 0;

    const notifyHistory = useCallback(() => {
      onTrainingMaskHistoryRef.current?.(
        trainUndoRef.current.length > 0,
        trainRedoRef.current.length > 0,
      );
    }, []);

    const ensureTrainCanvases = useCallback(
      (w: number, h: number) => {
        if (!maskDataCanvasRef.current) {
          maskDataCanvasRef.current = document.createElement('canvas');
        }
        if (!maskOverlayCanvasRef.current) {
          maskOverlayCanvasRef.current = document.createElement('canvas');
        }
        if (!maskBlurCanvasRef.current) {
          maskBlurCanvasRef.current = document.createElement('canvas');
        }
        const dataCanvas = maskDataCanvasRef.current;
        const overlayCanvas = maskOverlayCanvasRef.current;
        const blurCanvas = maskBlurCanvasRef.current;
        if (dataCanvas.width !== w || dataCanvas.height !== h) {
          dataCanvas.width = w;
          dataCanvas.height = h;
          overlayCanvas.width = w;
          overlayCanvas.height = h;
          blurCanvas.width = w;
          blurCanvas.height = h;
        }
        return { dataCanvas, overlayCanvas, blurCanvas };
      },
      [],
    );

    const refreshMaskOverlay = useCallback(
      (dirtyRect?: { x: number; y: number; w: number; h: number }) => {
        const dataCanvas = maskDataCanvasRef.current;
        const overlayCanvas = maskOverlayCanvasRef.current;
        const blurCanvas = maskBlurCanvasRef.current;
        if (!dataCanvas || !overlayCanvas || !blurCanvas) return;
        const W = dataCanvas.width;
        const H = dataCanvas.height;
        if (W <= 0 || H <= 0) return;

        const oCtx = overlayCanvas.getContext('2d');
        if (!oCtx) return;

        const useFeather = maskFeather > 0.05;
        let sourceCanvas: HTMLCanvasElement = dataCanvas;
        if (useFeather) {
          const bCtx = blurCanvas.getContext('2d');
          if (bCtx) {
            bCtx.save();
            bCtx.clearRect(0, 0, W, H);
            bCtx.filter = `blur(${maskFeather}px)`;
            bCtx.drawImage(dataCanvas, 0, 0);
            bCtx.restore();
            sourceCanvas = blurCanvas;
          }
        }

        if (trainMaskRawPreview) {
          oCtx.clearRect(0, 0, W, H);
          oCtx.drawImage(sourceCanvas, 0, 0);
          maskKonvaImgRef.current?.getLayer()?.batchDraw();
          return;
        }

        const rx = dirtyRect && !useFeather ? Math.max(0, Math.floor(dirtyRect.x)) : 0;
        const ry = dirtyRect && !useFeather ? Math.max(0, Math.floor(dirtyRect.y)) : 0;
        const rw =
          dirtyRect && !useFeather ? Math.min(W - rx, Math.ceil(dirtyRect.w)) : W;
        const rh =
          dirtyRect && !useFeather ? Math.min(H - ry, Math.ceil(dirtyRect.h)) : H;
        if (rw <= 0 || rh <= 0) return;

        const sCtx = sourceCanvas.getContext('2d', { willReadFrequently: true });
        if (!sCtx) return;
        const srcImg = sCtx.getImageData(rx, ry, rw, rh);
        const dstImg = oCtx.createImageData(rw, rh);
        const src = srcImg.data;
        const dst = dstImg.data;
        const op = trainMaskOpacity;

        for (let i = 0; i < src.length; i += 4) {
          const gray = src[i];
          const a = Math.round((255 - gray) * op);
          dst[i] = 239;
          dst[i + 1] = 68;
          dst[i + 2] = 68;
          dst[i + 3] = a;
        }
        oCtx.putImageData(dstImg, rx, ry);
        maskKonvaImgRef.current?.getLayer()?.batchDraw();
      },
      [maskFeather, trainMaskOpacity, trainMaskRawPreview],
    );

    const orientKey = `${imageName}|${trainingMaskVersion}|${state.rotate90}|${state.flip_h ? 1 : 0}|${state.flip_v ? 1 : 0}|${state.straighten}`;
    const imgMatchesCurrent = imgEl !== null && imgElName === imageName;

    const cancelPendingMaskSave = useCallback(() => {
      if (maskSaveTimerRef.current !== null) {
        window.clearTimeout(maskSaveTimerRef.current);
        maskSaveTimerRef.current = null;
      }
      maskPendingCommitRef.current = null;
      localPaintedKeyRef.current = null;
    }, []);

    const flushPendingMaskSave = useCallback(async () => {
      if (maskSaveTimerRef.current !== null) {
        window.clearTimeout(maskSaveTimerRef.current);
        maskSaveTimerRef.current = null;
      }
      const targetName = maskPendingCommitRef.current;
      if (!targetName) return;
      maskPendingCommitRef.current = null;
      const dataCanvas = maskDataCanvasRef.current;
      if (dataCanvas && dataCanvas.width > 0 && dataCanvas.height > 0) {
        await onTrainingMaskCommitRef.current?.(targetName, dataCanvas.toDataURL('image/png'));
      }
    }, []);

    const scheduleMaskSave = useCallback(() => {
      localPaintedKeyRef.current = orientKey;
      loadedCanvasOwnerRef.current = imageName;
      maskPendingCommitRef.current = imageName;
      if (maskSaveTimerRef.current !== null) {
        window.clearTimeout(maskSaveTimerRef.current);
      }
      const targetName = imageName;
      maskSaveTimerRef.current = window.setTimeout(() => {
        maskSaveTimerRef.current = null;
        if (maskPendingCommitRef.current !== targetName) return;
        maskPendingCommitRef.current = null;
        const dataCanvas = maskDataCanvasRef.current;
        if (dataCanvas && dataCanvas.width > 0 && dataCanvas.height > 0) {
          void onTrainingMaskCommitRef.current?.(targetName, dataCanvas.toDataURL('image/png'));
        }
      }, 350);
    }, [imageName, orientKey]);

    // Flush pending mask save on unmount or image switch
    useEffect(() => {
      return () => {
        void flushPendingMaskSave();
      };
    }, [imageName, flushPendingMaskSave]);

    // Load saved training mask from server when image, orientation, or external mask version changes
    useEffect(() => {
      if (!imgMatchesCurrent) {
        maskReadyRef.current = false;
        onTrainingMaskLoadingRef.current?.(true);
        return;
      }

      if (trainingMaskSyncing) {
        // Orientation save is in flight; block editing and wait until server has updated orientation
        localPaintedKeyRef.current = null;
        maskReadyRef.current = false;
        onTrainingMaskLoadingRef.current?.(true);
        return;
      }

      if (!trainingMaskUrl) {
        localPaintedKeyRef.current = null;
        loadedCanvasOwnerRef.current = null;
        trainUndoRef.current = [];
        trainRedoRef.current = [];
        notifyHistory();
        setHasLocalTrainMask(false);
        maskReadyRef.current = true;
        onTrainingMaskLoadingRef.current?.(false);
        return;
      }

      // Skip server reload only if this exact orientKey AND canvas owner were just painted locally
      if (localPaintedKeyRef.current === orientKey && loadedCanvasOwnerRef.current === imageName) {
        maskReadyRef.current = true;
        onTrainingMaskLoadingRef.current?.(false);
        return;
      }

      // Clear local paint cache and block painting until the server mask finishes loading
      localPaintedKeyRef.current = null;
      loadedCanvasOwnerRef.current = null;
      maskReadyRef.current = false;
      onTrainingMaskLoadingRef.current?.(true);
      trainUndoRef.current = [];
      trainRedoRef.current = [];
      notifyHistory();

      let cancelled = false;
      const mImg = new window.Image();
      mImg.crossOrigin = 'anonymous';
      mImg.onload = () => {
        if (cancelled) return;
        const { dataCanvas } = ensureTrainCanvases(effW, effH);
        const ctx = dataCanvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) return;
        ctx.clearRect(0, 0, effW, effH);
        ctx.drawImage(mImg, 0, 0, effW, effH);
        loadedCanvasOwnerRef.current = imageName;
        maskReadyRef.current = true;
        setHasLocalTrainMask(true);
        refreshMaskOverlay();
        setMaskRenderVersion((v) => v + 1);
        onTrainingMaskLoadingRef.current?.(false);
      };
      mImg.onerror = () => {
        if (!cancelled) {
          // Keep maskReadyRef false on load failure so a click cannot overwrite the saved mask
          maskReadyRef.current = false;
          setHasLocalTrainMask(false);
          onTrainingMaskLoadingRef.current?.(false);
        }
      };
      mImg.src = trainingMaskUrl;
      return () => {
        cancelled = true;
      };
    }, [
      imgMatchesCurrent,
      imageName,
      trainingMaskUrl,
      trainingMaskSyncing,
      orientKey,
      effW,
      effH,
      ensureTrainCanvases,
      notifyHistory,
    ]);

    // Re-render overlay whenever display parameters change
    useEffect(() => {
      if (hasLocalTrainMask && showTrainingMask) {
        refreshMaskOverlay();
        setMaskRenderVersion((v) => v + 1);
      }
    }, [hasLocalTrainMask, showTrainingMask, maskFeather, trainMaskOpacity, trainMaskRawPreview, refreshMaskOverlay]);

    const pushTrainUndoSnapshot = useCallback(() => {
      const dataCanvas = maskDataCanvasRef.current;
      if (!dataCanvas) return;
      const ctx = dataCanvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return;
      const snap = ctx.getImageData(0, 0, dataCanvas.width, dataCanvas.height);
      trainUndoRef.current = pushSnapshot(trainUndoRef.current, snap);
      trainRedoRef.current = [];
      notifyHistory();
    }, [notifyHistory]);

    const initWhiteMaskIfNeeded = useCallback(() => {
      if (!maskReadyRef.current || !imgMatchesCurrent) return null;
      const { dataCanvas } = ensureTrainCanvases(effW, effH);
      const ctx = dataCanvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return null;
      if (!hasLocalTrainMask || loadedCanvasOwnerRef.current !== imageName) {
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, effW, effH);
        loadedCanvasOwnerRef.current = imageName;
        setHasLocalTrainMask(true);
        refreshMaskOverlay();
        setMaskRenderVersion((v) => v + 1);
      }
      return ctx;
    }, [effW, effH, imageName, imgMatchesCurrent, hasLocalTrainMask, ensureTrainCanvases, refreshMaskOverlay]);

    const paintTrainDab = useCallback(
      (ctx: CanvasRenderingContext2D, cx: number, cy: number) => {
        const radius = Math.max(1, trainBrushSize / 2);
        const byteVal = Math.round((trainBrushWeight / 100) * 255);
        const soft = Math.max(0, Math.min(1, trainBrushSoftness / 100));

        ctx.save();
        if (soft < 0.02) {
          ctx.fillStyle = `rgb(${byteVal},${byteVal},${byteVal})`;
          ctx.beginPath();
          ctx.arc(cx, cy, radius, 0, Math.PI * 2);
          ctx.fill();
        } else {
          const innerR = Math.max(0, radius * (1 - soft));
          const grad = ctx.createRadialGradient(cx, cy, innerR, cx, cy, radius);
          grad.addColorStop(0, `rgba(${byteVal},${byteVal},${byteVal},1)`);
          grad.addColorStop(1, `rgba(${byteVal},${byteVal},${byteVal},0)`);
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(cx, cy, radius, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      },
      [trainBrushSize, trainBrushWeight, trainBrushSoftness],
    );

    const paintTrainSegment = useCallback(
      (x0: number, y0: number, x1: number, y1: number) => {
        const dataCanvas = maskDataCanvasRef.current;
        if (!dataCanvas) return;
        const ctx = dataCanvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) return;

        const dx = x1 - x0;
        const dy = y1 - y0;
        const dist = Math.hypot(dx, dy);
        const radius = Math.max(1, trainBrushSize / 2);
        const step = Math.max(1, radius * 0.22);
        const steps = Math.max(1, Math.ceil(dist / step));

        for (let i = 0; i <= steps; i++) {
          const t = steps === 0 ? 0 : i / steps;
          paintTrainDab(ctx, x0 + dx * t, y0 + dy * t);
        }

        const padPx = radius + 4;
        const minX = Math.min(x0, x1) - padPx;
        const minY = Math.min(y0, y1) - padPx;
        const maxX = Math.max(x0, x1) + padPx;
        const maxY = Math.max(y0, y1) + padPx;
        refreshMaskOverlay({ x: minX, y: minY, w: maxX - minX, h: maxY - minY });
      },
      [trainBrushSize, paintTrainDab, refreshMaskOverlay],
    );

    // Fit effective image into stage with padding
    const pad = 32;
    const availW = Math.max(100, stageSize.width - pad * 2);
    const availH = Math.max(100, stageSize.height - pad * 2);
    const fitScale = Math.min(availW / effW, availH / effH);
    const scale = zoomMode === 'fit' ? fitScale : customScale;
    const dispW = effW * scale;
    const dispH = effH * scale;
    const offsetX = (stageSize.width - dispW) / 2 + pan.x;
    const offsetY = (stageSize.height - dispH) / 2 + pan.y;

    const zoomToFit = useCallback(() => {
      setZoomMode('fit');
      setPan({ x: 0, y: 0 });
    }, []);

    const zoomToScale = useCallback(
      (targetScale: number, anchor?: { x: number; y: number }) => {
        const clamped = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, targetScale));
        const ax = anchor?.x ?? stageSize.width / 2;
        const ay = anchor?.y ?? stageSize.height / 2;

        // Keep the image point under (ax, ay) stationary
        const curDispW = effW * scale;
        const curDispH = effH * scale;
        const curOffX = (stageSize.width - curDispW) / 2 + pan.x;
        const curOffY = (stageSize.height - curDispH) / 2 + pan.y;
        const imgX = (ax - curOffX) / scale;
        const imgY = (ay - curOffY) / scale;

        const nextDispW = effW * clamped;
        const nextDispH = effH * clamped;
        const nextOffX = ax - imgX * clamped;
        const nextOffY = ay - imgY * clamped;

        setZoomMode('custom');
        setCustomScale(clamped);
        setPan({
          x: nextOffX - (stageSize.width - nextDispW) / 2,
          y: nextOffY - (stageSize.height - nextDispH) / 2,
        });
      },
      [effW, effH, scale, pan.x, pan.y, stageSize.width, stageSize.height],
    );

    // Attach Konva Transformer to crop rect when crop tool is active
    useEffect(() => {
      const tr = transformerRef.current;
      const rect = cropRectRef.current;
      if (!tr) return;
      if (tool === 'crop' && rect && !spaceHeld) {
        tr.nodes([rect]);
        tr.getLayer()?.batchDraw();
      } else {
        tr.nodes([]);
        tr.getLayer()?.batchDraw();
      }
    }, [tool, state.crop, imgEl, aspectRatio, spaceHeld, scale, pan.x, pan.y]);

    // Export masks & expose training mask operations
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
        fillTrainingMask: (value: number) => {
          if (!imgMatchesCurrent || !maskReadyRef.current) return;
          const ctx = initWhiteMaskIfNeeded();
          if (!ctx) return;
          pushTrainUndoSnapshot();
          const v = Math.max(0, Math.min(255, Math.round(value)));
          ctx.fillStyle = `rgb(${v},${v},${v})`;
          ctx.fillRect(0, 0, effW, effH);
          refreshMaskOverlay();
          setMaskRenderVersion((n) => n + 1);
          scheduleMaskSave();
        },
        invertTrainingMask: () => {
          if (!imgMatchesCurrent || !maskReadyRef.current) return;
          const ctx = initWhiteMaskIfNeeded();
          if (!ctx) return;
          pushTrainUndoSnapshot();
          const imgData = ctx.getImageData(0, 0, effW, effH);
          const d = imgData.data;
          for (let i = 0; i < d.length; i += 4) {
            const inv = 255 - d[i];
            d[i] = inv;
            d[i + 1] = inv;
            d[i + 2] = inv;
            d[i + 3] = 255;
          }
          ctx.putImageData(imgData, 0, 0);
          refreshMaskOverlay();
          setMaskRenderVersion((n) => n + 1);
          scheduleMaskSave();
        },
        undoTrainingMask: () => {
          const dataCanvas = maskDataCanvasRef.current;
          if (!dataCanvas || !maskReadyRef.current || trainUndoRef.current.length === 0) return;
          const ctx = dataCanvas.getContext('2d', { willReadFrequently: true });
          if (!ctx) return;
          const cur = ctx.getImageData(0, 0, dataCanvas.width, dataCanvas.height);
          const prev = trainUndoRef.current[trainUndoRef.current.length - 1];
          trainUndoRef.current = trainUndoRef.current.slice(0, -1);
          trainRedoRef.current = pushSnapshot(trainRedoRef.current, cur);
          ctx.putImageData(prev, 0, 0);
          notifyHistory();
          refreshMaskOverlay();
          setMaskRenderVersion((n) => n + 1);
          scheduleMaskSave();
        },
        redoTrainingMask: () => {
          const dataCanvas = maskDataCanvasRef.current;
          if (!dataCanvas || !maskReadyRef.current || trainRedoRef.current.length === 0) return;
          const ctx = dataCanvas.getContext('2d', { willReadFrequently: true });
          if (!ctx) return;
          const cur = ctx.getImageData(0, 0, dataCanvas.width, dataCanvas.height);
          const next = trainRedoRef.current[trainRedoRef.current.length - 1];
          trainRedoRef.current = trainRedoRef.current.slice(0, -1);
          trainUndoRef.current = pushSnapshot(trainUndoRef.current, cur);
          ctx.putImageData(next, 0, 0);
          notifyHistory();
          refreshMaskOverlay();
          setMaskRenderVersion((n) => n + 1);
          scheduleMaskSave();
        },
        flushTrainingMask: async () => {
          await flushPendingMaskSave();
        },
        cancelPendingTrainingMaskSave: () => {
          cancelPendingMaskSave();
        },
      }),
      [
        imgEl,
        imgMatchesCurrent,
        strokes,
        effW,
        effH,
        initWhiteMaskIfNeeded,
        pushTrainUndoSnapshot,
        refreshMaskOverlay,
        scheduleMaskSave,
        notifyHistory,
        flushPendingMaskSave,
        cancelPendingMaskSave,
      ],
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

    const getNormalizedPointer = (stage: Konva.Stage | null) => {
      const pos = stage?.getPointerPosition();
      if (!pos) return null;
      const nx = (pos.x - offsetX) / dispW;
      const ny = (pos.y - offsetY) / dispH;
      if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return null;
      return { nx, ny };
    };

    const sampleColorAtNormalized = (nx: number, ny: number): string | null => {
      if (rawImageUrl && !rawImgEl) return null;
      const source = rawImgEl ?? imgEl;
      if (!source) return null;
      const canvas = document.createElement('canvas');
      canvas.width = effW;
      canvas.height = effH;
      const ctx = canvas.getContext('2d');
      if (!ctx) return null;

      ctx.save();
      ctx.translate(effW / 2, effH / 2);
      ctx.scale(state.flip_h ? -1 : 1, state.flip_v ? -1 : 1);
      ctx.rotate(((state.straighten + state.rotate90) * Math.PI) / 180);
      ctx.drawImage(source, -natW / 2, -natH / 2, natW, natH);
      ctx.restore();

      const px = Math.max(0, Math.min(effW - 1, Math.floor(nx * effW)));
      const py = Math.max(0, Math.min(effH - 1, Math.floor(ny * effH)));
      const data = ctx.getImageData(px, py, 1, 1).data;
      return rgbToHex(data[0], data[1], data[2]);
    };

    const handleWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
      e.evt.preventDefault();
      if (!imgEl) return;

      // Ctrl + Scroll adjusts brush size when in mask or train-mask mode
      if (e.evt.ctrlKey && tool === 'mask' && onBrushSizeChange) {
        const delta = Math.max(2, Math.round(brushSize * 0.12));
        const next = e.evt.deltaY < 0 ? brushSize + delta : brushSize - delta;
        onBrushSizeChange(Math.max(6, Math.min(250, next)));
        return;
      }

      if (e.evt.ctrlKey && tool === 'train-mask' && onTrainBrushSizeChange) {
        const delta = Math.max(2, Math.round(trainBrushSize * 0.12));
        const next = e.evt.deltaY < 0 ? trainBrushSize + delta : trainBrushSize - delta;
        onTrainBrushSizeChange(Math.max(4, Math.min(350, next)));
        return;
      }

      // In bg-adjust mode: Scroll scales BG, Ctrl+Scroll fine-scales, Alt+Scroll rotates
      if (tool === 'bg-adjust' && onBgTransformChange && !spaceHeld) {
        const ck = state.chroma_key;
        if (e.evt.altKey) {
          const step = e.evt.ctrlKey ? 1 : 5;
          const curRot = ck?.bg_rotate ?? 0;
          const nextRot = wrapDegrees(curRot + (e.evt.deltaY < 0 ? -step : step));
          onBgTransformChange({ bg_rotate: nextRot });
          return;
        }
        const curScale = ck?.bg_scale ?? 1;
        const factor = e.evt.ctrlKey ? 1.015 : 1.08;
        const nextScale = clamp(
          Math.round((e.evt.deltaY < 0 ? curScale * factor : curScale / factor) * 1000) / 1000,
          0.1,
          5,
        );
        onBgTransformChange({ bg_scale: nextScale });
        return;
      }

      const stage = e.target.getStage();
      const pointer = stage?.getPointerPosition() ?? undefined;
      const factor = e.evt.deltaY < 0 ? 1.15 : 1 / 1.15;
      zoomToScale(scale * factor, pointer);
    };

    const handlePointerDown = (e: Konva.KonvaEventObject<MouseEvent | TouchEvent>) => {
      const stage = e.target.getStage();
      const pos = stage?.getPointerPosition();
      const isMouse = 'button' in e.evt;
      const mouseBtn = isMouse ? (e.evt as MouseEvent).button : 0;

      // Middle-click, Space+drag, or Pan tool initiates canvas panning
      if (mouseBtn === 1 || ((tool === 'pan' || spaceHeld) && mouseBtn === 0)) {
        if (pos) {
          if (isMouse) e.evt.preventDefault();
          setPanning({
            startX: pos.x,
            startY: pos.y,
            origPanX: pan.x,
            origPanY: pan.y,
          });
        }
        return;
      }

      if (mouseBtn !== 0) return;

      if (tool === 'eyedropper' && onPickColor) {
        const pt = getNormalizedPointer(stage);
        if (!pt) return;
        const hex = sampleColorAtNormalized(pt.nx, pt.ny);
        if (hex) onPickColor(hex);
        return;
      }

      if (tool === 'bg-adjust' && onBgTransformChange && pos) {
        const ck = state.chroma_key;
        const isAlt = 'altKey' in e.evt && e.evt.altKey;
        setBgDragging({
          mode: isAlt ? 'rotate' : 'pan',
          startX: pos.x,
          startY: pos.y,
          origOffsetX: ck?.bg_offset_x ?? 0,
          origOffsetY: ck?.bg_offset_y ?? 0,
          origRotate: ck?.bg_rotate ?? 0,
        });
        return;
      }

      if (tool === 'train-mask') {
        const pt = getNormalizedPointer(stage);
        if (!pt || !imgMatchesCurrent || !maskReadyRef.current) return;
        const ctx = initWhiteMaskIfNeeded();
        if (!ctx) return;
        pushTrainUndoSnapshot();
        const px = pt.nx * effW;
        const py = pt.ny * effH;
        trainDrawingRef.current = true;
        lastTrainPtRef.current = { x: px, y: py };
        paintTrainSegment(px, py, px, py);
        return;
      }

      if (tool !== 'mask') return;
      const pt = getNormalizedPointer(stage);
      if (!pt) return;
      setDrawing(true);
      onStrokesChange([
        ...strokes,
        { points: [pt.nx, pt.ny], size: brushSize, eraser },
      ]);
    };

    const handlePointerMove = (e: Konva.KonvaEventObject<MouseEvent | TouchEvent>) => {
      const stage = e.target.getStage();
      const pos = stage?.getPointerPosition();
      if (pos) setCursorPos({ x: pos.x, y: pos.y });

      if (panning && pos) {
        setPan({
          x: panning.origPanX + (pos.x - panning.startX),
          y: panning.origPanY + (pos.y - panning.startY),
        });
        return;
      }

      if (bgDragging && pos && onBgTransformChange) {
        const dx = pos.x - bgDragging.startX;
        const dy = pos.y - bgDragging.startY;
        if (bgDragging.mode === 'rotate') {
          const nextRot = wrapDegrees(bgDragging.origRotate + dx * 0.4);
          onBgTransformChange({ bg_rotate: nextRot });
        } else {
          const { dOffsetX, dOffsetY } = screenDeltaToBgOffsetDelta(
            dx / scale,
            dy / scale,
            natW,
            natH,
            state,
          );
          onBgTransformChange({
            bg_offset_x: Math.round(clamp(bgDragging.origOffsetX + dOffsetX, -1, 1) * 1000) / 1000,
            bg_offset_y: Math.round(clamp(bgDragging.origOffsetY + dOffsetY, -1, 1) * 1000) / 1000,
          });
        }
        return;
      }

      if (trainDrawingRef.current && tool === 'train-mask') {
        const pt = getNormalizedPointer(stage);
        if (!pt) return;
        const px = pt.nx * effW;
        const py = pt.ny * effH;
        const prev = lastTrainPtRef.current ?? { x: px, y: py };
        paintTrainSegment(prev.x, prev.y, px, py);
        lastTrainPtRef.current = { x: px, y: py };
        return;
      }

      if (!drawing || tool !== 'mask') return;
      const pt = getNormalizedPointer(stage);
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
      if (panning) setPanning(null);
      if (bgDragging) setBgDragging(null);
      if (drawing) setDrawing(false);
      if (trainDrawingRef.current) {
        trainDrawingRef.current = false;
        lastTrainPtRef.current = null;
        if (maskFeather > 0.05) {
          refreshMaskOverlay();
        }
        scheduleMaskSave();
      }
    };

    const handlePointerLeave = () => {
      setCursorPos(null);
      handlePointerUp();
    };

    const isPanCursor = panning !== null || tool === 'pan' || spaceHeld;
    const isAnyBrushTool = tool === 'mask' || tool === 'train-mask';
    const showBrushCircle = isAnyBrushTool && !isPanCursor && cursorPos !== null && imgEl !== null;
    const cursorClass = panning || bgDragging?.mode === 'pan'
      ? 'cursor-grabbing'
      : bgDragging?.mode === 'rotate'
        ? 'cursor-ew-resize'
        : isPanCursor
          ? 'cursor-grab'
          : tool === 'bg-adjust'
            ? altHeld
              ? 'cursor-ew-resize'
              : 'cursor-move'
            : tool === 'eyedropper'
              ? 'cursor-crosshair'
              : isAnyBrushTool
                ? 'cursor-none'
                : 'cursor-default';

    const zoomPct = Math.round(scale * 100);
    const activeBrushPx = tool === 'train-mask' ? trainBrushSize : brushSize;
    const brushScreenRadius = Math.max(2, (activeBrushPx * scale) / 2);
    const trainCursorColor =
      trainBrushWeight >= 75 ? '#34d399' : trainBrushWeight >= 25 ? '#fbbf24' : '#fb7185';
    const trainInnerRadius =
      tool === 'train-mask' && trainBrushSoftness > 5
        ? Math.max(1, brushScreenRadius * (1 - trainBrushSoftness / 100))
        : 0;

    return (
      <div
        ref={containerRef}
        className={`flex-1 h-full bg-zinc-950 relative overflow-hidden select-none ${cursorClass}`}
      >
        <Stage
          width={stageSize.width}
          height={stageSize.height}
          onWheel={handleWheel}
          onMouseDown={handlePointerDown}
          onMouseMove={handlePointerMove}
          onMouseUp={handlePointerUp}
          onMouseLeave={handlePointerLeave}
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

          {/* Training mask overlay layer */}
          {imgEl && showTrainingMask && hasLocalTrainMask && maskOverlayCanvasRef.current && (
            <Layer listening={false}>
              <Group
                x={offsetX}
                y={offsetY}
                clipX={0}
                clipY={0}
                clipWidth={dispW}
                clipHeight={dispH}
              >
                <KonvaImage
                  ref={maskKonvaImgRef}
                  key={maskRenderVersion}
                  image={maskOverlayCanvasRef.current}
                  x={0}
                  y={0}
                  width={dispW}
                  height={dispH}
                />
              </Group>
            </Layer>
          )}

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
                  draggable={tool === 'crop' && !spaceHeld}
                  listening={tool === 'crop' && !spaceHeld}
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
                        const targetW = newBox.height * aspectRatio;
                        if (targetW < minSize || targetW > dispW + 1) return oldBox;
                        const cx = oldBox.x + oldBox.width / 2;
                        box.width = targetW;
                        box.x = Math.max(offsetX, Math.min(maxX - targetW, cx - targetW / 2));
                      } else if (dW > 0.5 && dH < 0.5) {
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

          {/* Brush radius cursor preview layer */}
          {showBrushCircle && cursorPos && (
            <Layer listening={false}>
              <Group x={cursorPos.x} y={cursorPos.y}>
                <Circle
                  radius={brushScreenRadius}
                  stroke="rgba(0, 0, 0, 0.8)"
                  strokeWidth={2.5}
                />
                <Circle
                  radius={brushScreenRadius}
                  stroke={
                    tool === 'train-mask'
                      ? trainCursorColor
                      : eraser
                        ? '#818cf8'
                        : '#f87171'
                  }
                  strokeWidth={1.5}
                  dash={tool === 'mask' && eraser ? [4, 3] : undefined}
                />
                {trainInnerRadius > 2 && (
                  <Circle
                    radius={trainInnerRadius}
                    stroke={trainCursorColor}
                    strokeWidth={1}
                    dash={[3, 3]}
                    opacity={0.75}
                  />
                )}
                <Circle radius={1.5} fill="#ffffff" stroke="rgba(0,0,0,0.8)" strokeWidth={0.75} />
              </Group>
            </Layer>
          )}
        </Stage>

        {/* Bottom HUD & Zoom Controls */}
        {imgEl && (
          <div className="absolute bottom-3 left-1/2 -translate-x-1/2 px-2.5 py-1 rounded-full bg-zinc-900/90 border border-zinc-800 text-[11px] text-zinc-400 flex items-center gap-2.5 shadow-lg backdrop-blur-sm max-w-[95%]">
            <span className="hidden sm:inline shrink-0">
              <strong className="text-zinc-200">{effW}×{effH}</strong>
            </span>
            {(liveCropPx || state.crop) && (
              <>
                <span className="hidden sm:inline text-zinc-600">·</span>
                <span className="shrink-0">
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

            <span className="text-zinc-700">|</span>

            {/* Zoom Controls */}
            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={() => zoomToScale(scale / 1.25)}
                className="p-0.5 rounded hover:bg-zinc-800 text-zinc-300 hover:text-white"
                title="Zoom Out"
              >
                <Minus className="w-3.5 h-3.5" />
              </button>
              <span className="font-mono text-zinc-200 w-10 text-center">{zoomPct}%</span>
              <button
                type="button"
                onClick={() => zoomToScale(scale * 1.25)}
                className="p-0.5 rounded hover:bg-zinc-800 text-zinc-300 hover:text-white"
                title="Zoom In"
              >
                <Plus className="w-3.5 h-3.5" />
              </button>

              <button
                type="button"
                onClick={zoomToFit}
                className={`px-1.5 py-0.5 rounded text-[10px] font-medium flex items-center gap-0.5 transition-colors ${
                  zoomMode === 'fit'
                    ? 'bg-indigo-600 text-white'
                    : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
                }`}
                title="Zoom to Fit"
              >
                <Maximize2 className="w-2.5 h-2.5" /> Fit
              </button>
              {[0.5, 1, 2].map((preset) => {
                const active = zoomMode === 'custom' && Math.abs(scale - preset) < 0.02;
                return (
                  <button
                    key={preset}
                    type="button"
                    onClick={() => zoomToScale(preset)}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-medium transition-colors ${
                      active
                        ? 'bg-indigo-600 text-white'
                        : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-300'
                    }`}
                    title={`Zoom to ${preset * 100}%`}
                  >
                    {preset * 100}%
                  </button>
                );
              })}
            </div>

            {tool === 'mask' && (
              <>
                <span className="hidden md:inline text-zinc-700">|</span>
                <span className="hidden md:inline text-zinc-400 shrink-0">
                  Brush: <strong className="text-red-300">{brushSize}px</strong> (Ctrl+Scroll)
                </span>
              </>
            )}

            {tool === 'train-mask' && (
              <>
                <span className="hidden md:inline text-zinc-700">|</span>
                <span className="hidden md:inline text-zinc-400 shrink-0">
                  Weight: <strong className="text-rose-300">{trainBrushWeight}%</strong> · Brush:{' '}
                  <strong className="text-rose-300">{trainBrushSize}px</strong> (Ctrl+Scroll)
                </span>
              </>
            )}

            {tool === 'bg-adjust' && (
              <>
                <span className="text-zinc-700">|</span>
                <span className="text-emerald-400 font-medium shrink-0">
                  Drag: Pan · Scroll: Scale · Ctrl: Fine · Alt: Rotate · Arrows: Nudge
                </span>
              </>
            )}

            {tool === 'eyedropper' && (
              <>
                <span className="text-zinc-700">|</span>
                <span className="text-emerald-400 font-medium shrink-0">
                  Click image to sample key color
                </span>
              </>
            )}

            {state.inpainted_file && (
              <>
                <span className="hidden lg:inline text-zinc-700">|</span>
                <span className="hidden lg:inline text-violet-400 font-medium shrink-0">
                  Inpaint active
                </span>
              </>
            )}
          </div>
        )}
      </div>
    );
  },
);
