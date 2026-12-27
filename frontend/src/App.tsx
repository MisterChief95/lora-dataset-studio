import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Contrast,
  Cpu,
  Crop,
  FolderOpen,
  Hand,
  Image as ImageIcon,
  LayoutGrid,
  Move,
  Paintbrush,
  Palette,
  RefreshCw,
  Settings,
  ScanSearch,
  SlidersHorizontal,
  Sparkles,
  Tags,
  Trash2,
  Dumbbell,
} from 'lucide-react';
import { api, ApiError, curationApi } from './api';
import { BulkTagsView } from './components/BulkTagsView';
import { BulkTransformView } from './components/BulkTransformView';
import { CurationView } from './components/CurationView';
import { CaptionPanel } from './components/CaptionPanel';
import { ColorPanel } from './components/ColorPanel';
import {
  EditorCanvas,
  isTextEntry,
  screenDeltaToBgOffsetDelta,
  type EditorCanvasHandle,
} from './components/EditorCanvas';
import { GalleryLanding } from './components/GalleryLanding';
import { GallerySidebar } from './components/GallerySidebar';
import { DEFAULT_IMAGE_FILTER, filterImages } from './imageFilter';
import { InlineExportName } from './components/InlineExportName';
import { InpaintPanel } from './components/InpaintPanel';
import { Jobs } from './components/Jobs';
import { EditPreview, toReference, type EditReference } from './components/QwenEdit';
import { MaskPanel } from './components/MaskPanel';
import { SettingsView } from './components/SettingsView';
import { TrainingView } from './components/TrainingView';
import { TransformPanel } from './components/TransformPanel';
import {
  DEFAULT_CHROMA_KEY,
  DEFAULT_COLOR_ADJUST,
  DEFAULT_EDIT_STATE,
  type AppSettings,
  type AppView,
  type BackgroundItem,
  type BulkTagAction,
  type BulkTransformRequest,
  type CaptionRequest,
  type ChromaKeySettings,
  type ExportMode,
  type EditorTool,
  type HealthInfo,
  type ImageEditState,
  type PanelMethod,
  type MaskStroke,
  type ProjectRecord,
  type RightTab,
  type WorkspaceImage,
  type WorkspaceInfo,
} from './types';

// The server will never accept these, so retrying would block everything that waits for saves
const isRejected = (err: unknown) => err instanceof ApiError && [403, 404, 422].includes(err.status);

const DEFAULT_CAPTION_CFG: CaptionRequest = {
  mode: 'booru',
  booru_model: 'pixai_v1',
  natural_model: 'florence2_large',
  florence_task: '<DETAILED_CAPTION>',
  threshold: 0.35,
  replace_underscores: true,
  prefix: '',
  suffix: '',
  use_edited: true,
  mask_fill: 'gray',
  write_mode: 'replace',
};

const DEFAULT_SETTINGS: AppSettings = {
  banned_tags: [],
  auto_filter_banned: true,
  default_target_mp: 1.0,
  default_round_to: 64,
  default_output_format: 'png',
  default_upscaler: 'lanczos',
  default_mask_suffix: '_mask',
  ui_font_scale: 100,
  thumbnail_fit: 'cover',
  gen_backend: 'diffusers',
  comfyui_url: 'http://127.0.0.1:8188',
  sdxl_model: 'diffusers/stable-diffusion-xl-1.0-inpainting-0.1',
  comfyui_sdxl_checkpoint: '',
  comfyui_inpaint_workflow: '',
  qwen_model: 'Qwen/Qwen-Image-2.1',
  qwen_lora: '',
  comfyui_qwen_unet: '',
  comfyui_qwen_clip: '',
  comfyui_qwen_vae: '',
  comfyui_qwen_lora: '',
  comfyui_edit_workflow: '',
  qwen_pe_model: 'Qwen/Qwen-Image-2.1-PE-I2I',
  comfyui_pe_clip: '',
  comfyui_pe_workflow: '',
};

function captionSyncNote(count?: number) {
  return count
    ? `. Warning: ${count} exported image(s) have a missing or outdated caption. Run "Export All" with captions to resync`
    : '';
}

export default function App() {
  const [projectName, setProjectName] = useState<string | null>(null);
  const [workspaceDir, setWorkspaceDir] = useState<string | null>(null);
  const [outputDir, setOutputDir] = useState<string | null>(null);
  const [orphanCount, setOrphanCount] = useState(0);
  const [images, setImages] = useState<WorkspaceImage[]>([]);
  const [selectedName, setSelectedName] = useState<string | null>(null);
  const [sidebarFilter, setSidebarFilter] = useState(DEFAULT_IMAGE_FILTER);
  // Shared by the Gallery and the bulk pages; the editor sidebar keeps its own.
  const [pageFilter, setPageFilter] = useState(DEFAULT_IMAGE_FILTER);
  const [cacheKeys, setCacheKeys] = useState<Record<string, number>>({});
  const [view, setView] = useState<AppView>('gallery');
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [settingsLoaded, setSettingsLoaded] = useState(false);
  const [recentProjects, setRecentProjects] = useState<ProjectRecord[]>([]);
  const [thumbSize, setThumbSize] = useState(190);
  const [exportAutoRename, setExportAutoRename] = useState(false);
  const [exportPrefix, setExportPrefix] = useState('');
  const [exportMaskSuffix, setExportMaskSuffix] = useState('_mask');
  const [exportMaskFolder, setExportMaskFolder] = useState(false);
  const [exportFormat, setExportFormat] = useState<'png' | 'jpg' | 'webp'>('png');

  // Editor state
  const [rightTab, setRightTab] = useState<RightTab>('transform');
  const [tool, setTool] = useState<EditorTool>('crop');
  const [aspectRatio, setAspectRatio] = useState<number | null>(null);
  const [undoStack, setUndoStack] = useState<Record<string, Partial<ImageEditState>[]>>({});
  const [redoStack, setRedoStack] = useState<Record<string, Partial<ImageEditState>[]>>({});
  const [backgrounds, setBackgrounds] = useState<BackgroundItem[]>([]);
  const [showOriginalPreview, setShowOriginalPreview] = useState(false);

  // Inpaint state
  const canvasRef = useRef<EditorCanvasHandle>(null);
  const [strokes, setStrokes] = useState<MaskStroke[]>([]);
  const [brushSize, setBrushSize] = useState(48);
  const [eraser, setEraser] = useState(false);
  const [inpaintMethod, setInpaintMethod] = useState<PanelMethod>('opencv_telea');
  const [inpaintRadius, setInpaintRadius] = useState(5);
  const [inpaintPrompt, setInpaintPrompt] = useState('');
  const [inpainting, setInpainting] = useState(false);
  const [editPrompt, setEditPrompt] = useState('');
  const [enhancing, setEnhancing] = useState(false);
  const [promptBeforeEnhance, setPromptBeforeEnhance] = useState<string | null>(null);
  const [editReferences, setEditReferences] = useState<EditReference[]>([]); // memory only
  const [loraStrength, setLoraStrength] = useState(1);
  const [editCandidate, setEditCandidate] = useState<{ candidate_id: string; name: string } | null>(null);

  // Training mask state
  const [maskCacheKeys, setMaskCacheKeys] = useState<Record<string, number>>({});
  const [trainBrushSize, setTrainBrushSize] = useState(64);
  const [trainBrushWeight, setTrainBrushWeight] = useState(0); // 0 = exclude/black
  const [trainBrushSoftness, setTrainBrushSoftness] = useState(15);
  const [trainMaskOpacity, setTrainMaskOpacity] = useState(0.6);
  const [trainMaskRawPreview, setTrainMaskRawPreview] = useState(false);
  const [trainMaskCanUndo, setTrainMaskCanUndo] = useState(false);
  const [trainMaskCanRedo, setTrainMaskCanRedo] = useState(false);
  const [savingMask, setSavingMask] = useState(false);
  const [maskBusy, setMaskBusy] = useState(false);
  const [mattingName, setMattingName] = useState<string | null>(null);
  const [maskLoading, setMaskLoading] = useState(false);
  const [maskSyncingImage, setMaskSyncingImage] = useState<string | null>(null);
  const maskOpSeqRef = useRef<Record<string, number>>({}); // per image
  const pendingStateSavesRef = useRef<
    Record<string, { timer: number; reload: boolean; refresh: boolean; resolve: () => void; fire: () => void }>
  >({});
  // Changed fields not yet accepted by the server, per image; a failed save stays here to be retried
  const unsentRef = useRef<Record<string, Partial<ImageEditState>>>({});
  const failedMasksRef = useRef<Record<string, string>>({});
  const maskInFlightRef = useRef(0);
  const editCountRef = useRef(0); // bumped by every local edit; an external reload that raced one is stale
  const projectRef = useRef<{ id: string | null; revision: number }>({ id: null, revision: 0 });
  const resyncRef = useRef<(h: HealthInfo) => void>(() => {});
  const settingsLoadedRef = useRef(false);
  const maskSaveQueueRef = useRef<Promise<void>>(Promise.resolve());
  const stateSavePromiseRef = useRef<Promise<void>>(Promise.resolve());
  const imageSaveChainsRef = useRef<Record<string, Promise<void>>>({});
  const maskSyncSeqRef = useRef(0);

  // Caption state
  const [captionCfg, setCaptionCfg] = useState<CaptionRequest>(DEFAULT_CAPTION_CFG);
  const [captioning, setCaptioning] = useState(false);
  const [batchProgress, setBatchProgress] = useState<{
    label: string;
    done: number;
    total: number;
    current: string;
    cancelling: boolean;
  } | null>(null);
  const activeWsRef = useRef<WebSocket | null>(null);

  // Misc UI state
  const [exportTriggerFolders, setExportTriggerFolders] = useState('');
  const [exporting, setExporting] = useState(false);
  const [opening, setOpening] = useState(false);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const prefsTimerRef = useRef<number | null>(null);
  const pendingPrefsRef = useRef<(() => Promise<unknown>) | null>(null);
  const allStateSavesRef = useRef<Promise<unknown>>(Promise.resolve());
  const imagesRef = useRef(images);
  imagesRef.current = images;
  const selectedNameRef = useRef(selectedName);
  selectedNameRef.current = selectedName;

  const persistProjectPrefsDebounced = useCallback(
    (
      nextCfg: CaptionRequest,
      nextThumbSize: number,
      nextAutoRename: boolean,
      nextPrefix: string,
      nextMaskSuffix: string,
    ) => {
      if (!workspaceDir) return;
      if (prefsTimerRef.current) window.clearTimeout(prefsTimerRef.current);
      const save = () => {
        pendingPrefsRef.current = null;
        return api
          .saveProjectPreferences({
            caption_config: nextCfg,
            thumb_size: nextThumbSize,
            export_auto_rename: nextAutoRename,
            export_prefix: nextPrefix,
            export_mask_suffix: nextMaskSuffix,
          })
          .catch(() => {});
      };
      pendingPrefsRef.current = save;
      prefsTimerRef.current = window.setTimeout(save, 300);
    },
    [workspaceDir],
  );

  const updateCaptionCfg = useCallback(
    (patch: Partial<CaptionRequest>) => {
      setCaptionCfg((prev) => {
        const next = { ...prev, ...patch };
        persistProjectPrefsDebounced(next, thumbSize, exportAutoRename, exportPrefix, exportMaskSuffix);
        return next;
      });
    },
    [persistProjectPrefsDebounced, thumbSize, exportAutoRename, exportPrefix, exportMaskSuffix],
  );

  const updateThumbSize = useCallback(
    (nextSize: number) => {
      setThumbSize(nextSize);
      persistProjectPrefsDebounced(captionCfg, nextSize, exportAutoRename, exportPrefix, exportMaskSuffix);
    },
    [persistProjectPrefsDebounced, captionCfg, exportAutoRename, exportPrefix, exportMaskSuffix],
  );

  const updateExportRename = useCallback(
    (nextAuto: boolean, nextPrefix: string) => {
      setExportAutoRename(nextAuto);
      setExportPrefix(nextPrefix);
      persistProjectPrefsDebounced(captionCfg, thumbSize, nextAuto, nextPrefix, exportMaskSuffix);
    },
    [persistProjectPrefsDebounced, captionCfg, thumbSize, exportMaskSuffix],
  );

  const updateExportMaskSuffix = useCallback(
    (nextSuffix: string) => {
      setExportMaskSuffix(nextSuffix);
      persistProjectPrefsDebounced(captionCfg, thumbSize, exportAutoRename, exportPrefix, nextSuffix);
    },
    [persistProjectPrefsDebounced, captionCfg, thumbSize, exportAutoRename, exportPrefix],
  );

  // Saved at once, not debounced: exports read these from the project file
  const updateExportMaskFolder = useCallback(async (maskFolder: boolean) => {
    try {
      await api.saveProjectPreferences({ export_mask_folder: maskFolder });
      setExportMaskFolder(maskFolder);
    } catch (err) {
      showError(err);
    }
  }, []);

  const updateExportTriggerFolders = useCallback(async (words: string) => {
    setExportTriggerFolders(words);
    try {
      await api.saveProjectPreferences({ export_trigger_folders: words });
    } catch (err) {
      showError(err);
    }
  }, []);

  const updateExportFormat = useCallback(async (format: 'png' | 'jpg' | 'webp') => {
    try {
      await api.saveProjectPreferences({ export_format: format });
      setExportFormat(format);
      setImages((list) => list.map((item) => ({ ...item, state: { ...item.state, exported: false } })));
    } catch (err) {
      showError(err);
    }
  }, []);

  const loadSettings = useCallback(async () => {
    const loaded = await api.getSettings();
    settingsLoadedRef.current = true;
    setSettings(loaded);
    setSettingsLoaded(true);
  }, []);

  const refreshHealth = useCallback(async () => {
    try {
      const h = await api.health();
      setHealth(h);
      if (!settingsLoadedRef.current) await loadSettings();
      resyncRef.current(h);
    } catch {
      // backend may still be starting
    }
  }, [loadSettings]);

  const refreshProjects = useCallback(async () => {
    try {
      const res = await api.listProjects();
      setRecentProjects(res.projects);
    } catch {
      // ignore if backend starting
    }
  }, []);

  useEffect(() => {
    const scale = settings.ui_font_scale ?? 100;
    document.documentElement.style.fontSize = `${scale}%`;
  }, [settings.ui_font_scale]);

  useEffect(() => {
    refreshHealth();
    refreshProjects();
    const id = window.setInterval(refreshHealth, 5000);
    window.addEventListener('focus', refreshHealth);
    return () => {
      window.clearInterval(id);
      window.removeEventListener('focus', refreshHealth);
    };
  }, [refreshHealth, refreshProjects]);

  const showStatus = (msg: string) => {
    setErrorMsg(null);
    setStatusMsg(msg);
  };

  const showError = (err: unknown) => {
    setErrorMsg(err instanceof Error ? err.message : String(err));
  };

  const selectedIndex = useMemo(
    () => images.findIndex((i) => i.name === selectedName),
    [images, selectedName],
  );
  const selectedImage = selectedIndex >= 0 ? images[selectedIndex] : null;
  // A filter change that rules out the open image drops its pin until the selection moves on.
  const [unpinnedName, setUnpinnedName] = useState<string | null>(null);
  const sidebarImages = useMemo(
    () =>
      filterImages(images, sidebarFilter, selectedName === unpinnedName ? null : selectedName),
    [images, sidebarFilter, selectedName, unpinnedName],
  );
  const sidebarPosition = sidebarImages.findIndex((i) => i.name === selectedName);
  const changeSidebarFilter = (next: typeof sidebarFilter) => {
    const passes = filterImages(images, next, null).some((i) => i.name === selectedName);
    setSidebarFilter(next);
    setUnpinnedName(passes ? null : selectedName);
  };
  const bgImageActive = Boolean(
    selectedImage?.state.chroma_key?.bg_enabled &&
      selectedImage.state.chroma_key.bg_mode === 'image',
  );

  // Clear mask strokes and original preview toggle when switching images
  useEffect(() => {
    setUnpinnedName(null);
    setStrokes([]);
    setShowOriginalPreview(false);
    if (tool === 'eyedropper' || tool === 'bg-adjust') setTool('crop');
  }, [selectedName]);

  // Fall back from bg-adjust if the active image no longer has a replacement background image
  useEffect(() => {
    if (tool === 'bg-adjust' && !bgImageActive) setTool('pan');
  }, [tool, bgImageActive]);

  // Sync canvas tool with active tab
  const selectTab = (tab: RightTab) => {
    setRightTab(tab);
    if (tab === 'inpaint') setTool('mask');
    else if (tab === 'mask') setTool('train-mask');
    else if (tab === 'transform') setTool('crop');
    else if (
      tool === 'mask' ||
      tool === 'train-mask' ||
      tool === 'eyedropper' ||
      tool === 'bg-adjust'
    ) {
      setTool('pan');
    }
  };

  const refreshBackgrounds = useCallback(async () => {
    try {
      const res = await api.listBackgrounds();
      setBackgrounds(res.backgrounds);
    } catch {
      // ignore if no workspace open
    }
  }, []);

  const applyOpenedWorkspace = (data: WorkspaceInfo) => {
    projectRef.current = { id: data.project_id, revision: data.revision };
    api.setProjectId(data.project_id);
    unsentRef.current = {};
    failedMasksRef.current = {};
    imageSaveChainsRef.current = {};
    setProjectName(data.project_name);
    setWorkspaceDir(data.workspace_dir);
    setOutputDir(data.output_dir);
    setOrphanCount(data.orphan_count ?? 0);
    setImages(data.images);
    setSidebarFilter(DEFAULT_IMAGE_FILTER);
    setPageFilter(DEFAULT_IMAGE_FILTER);
    setUnpinnedName(null);
    setSelectedName((data.images.find((i) => !i.state.excluded) ?? data.images[0])?.name ?? null);
    // Project files may hold legacy keys, which the batch caption endpoints reject
    const storedCfg = Object.entries(data.caption_config ?? {}).filter(([k]) => k in DEFAULT_CAPTION_CFG);
    setCaptionCfg({ ...DEFAULT_CAPTION_CFG, ...Object.fromEntries(storedCfg) });
    if (typeof data.thumb_size === 'number') setThumbSize(data.thumb_size);
    setExportAutoRename(Boolean(data.export_auto_rename));
    setExportPrefix(data.export_prefix ?? '');
    setExportMaskSuffix(data.export_mask_suffix ?? '_mask');
    setExportFormat(data.export_format ?? 'png');
    setExportMaskFolder(data.export_mask_folder ?? false);
    setExportTriggerFolders(data.export_trigger_folders ?? '');
    setMaskCacheKeys({});
    setView('gallery');
    setUndoStack({});
    setRedoStack({});
    setStrokes([]);
    refreshProjects();
    refreshBackgrounds();
    showStatus(`Loaded "${data.project_name}" (${data.images.length} images) → ${data.output_dir}`);
    if (data.warnings?.length) showError(data.warnings.join(' '));
  };

  // Background work reports back by image name, so finish it before another project's images load
  const readyToLeaveProject = async (): Promise<boolean> => {
    if (opening || captioning || exporting || inpainting || maskBusy) {
      showError('Wait for the current job to finish (or cancel it) before switching projects.');
      return false;
    }
    if (prefsTimerRef.current) window.clearTimeout(prefsTimerRef.current);
    await pendingPrefsRef.current?.();
    return flushAllOrDiscard();
  };

  const flushAllOrDiscard = async (): Promise<boolean> => {
    try {
      await awaitPendingMaskSaves();
      await flushStateSaves();
    } catch (err) {
      showError(err);
      if (!window.confirm('Some changes could not be saved. Discard them and continue?')) return false;
      unsentRef.current = {};
      failedMasksRef.current = {};
    }
    return true;
  };

  const openProjectFolder = async (wsDir: string, outDir?: string, name?: string) => {
    if (!wsDir.trim() || !(await readyToLeaveProject())) return;
    setOpening(true);
    setErrorMsg(null);
    try {
      const data = await api.openWorkspace(wsDir.trim(), outDir?.trim() || undefined, name?.trim() || undefined);
      applyOpenedWorkspace(data);
    } catch (err) {
      showError(err);
    } finally {
      setOpening(false);
    }
  };

  const handleOpenProjectFile = async (projFile: string) => {
    if (!(await readyToLeaveProject())) return;
    setOpening(true);
    setErrorMsg(null);
    try {
      const data = await api.openProjectFile(projFile);
      applyOpenedWorkspace(data);
    } catch (err) {
      showError(err);
    } finally {
      setOpening(false);
    }
  };

  const handleRemoveRecentProject = async (projFile: string, deleteFiles = false) => {
    try {
      const res = await api.removeRecentProject(projFile, deleteFiles);
      refreshProjects();
      if (deleteFiles && res.deleted_files?.length) {
        showStatus(`Removed project and deleted ${res.deleted_files.length} app-specific item(s)`);
      } else {
        showStatus('Removed project from recent list');
      }
    } catch (err) {
      showError(err);
    }
  };

  const handleRescanWorkspace = async (external = false) => {
    if (!workspaceDir || opening || captioning || exporting || inpainting || maskBusy) return;
    setOpening(true);
    setErrorMsg(null);
    try {
      // After a switch elsewhere, unsaved edits belong to the other project and cannot be written
      const switched = external && resyncTargetRef.current !== projectRef.current.id;
      if (!switched && !(await flushAllOrDiscard())) return;
      const prevCount = images.length;
      const edits = editCountRef.current;
      const data = await api.rescanWorkspace();
      if (data.project_id !== projectRef.current.id) {
        // Drop the old project's debounced writes so they cannot land in the new one
        canvasRef.current?.cancelPendingTrainingMaskSave();
        if (prefsTimerRef.current) window.clearTimeout(prefsTimerRef.current);
        pendingPrefsRef.current = null;
        applyOpenedWorkspace(data);
        showStatus(`Another project was opened outside this window: now showing "${data.project_name}"`);
        return;
      }
      if (external) {
        await canvasRef.current?.flushTrainingMask();
        // Edited while the request ran: this snapshot is older. Keep the revision so the next poll retries.
        if (editCountRef.current !== edits) return;
      }
      projectRef.current.revision = data.revision;
      setCacheKeys((prev) => {
        const next: Record<string, number> = {};
        for (const img of data.images) next[img.name] = (prev[img.name] ?? 0) + 1;
        return next;
      });
      setOrphanCount(data.orphan_count ?? 0);
      setImages(data.images);
      setMaskCacheKeys((prev) => {
        const next: Record<string, number> = {};
        for (const img of data.images) next[img.name] = (prev[img.name] ?? 0) + 1;
        return next;
      });
      if (selectedName && !data.images.some((i) => i.name === selectedName)) {
        const first = filterImages(data.images, sidebarFilter, null)[0] ?? data.images[0];
        setSelectedName(first?.name ?? null);
      }
      refreshProjects();
      const diff = data.images.length - prevCount;
      const diffNote = diff > 0 ? ` (+${diff} new)` : diff < 0 ? ` (${diff} removed)` : ' (no changes)';
      showStatus(
        external
          ? 'Reloaded changes made outside this window'
          : `Rescanned "${data.project_name}": ${data.images.length} images${diffNote}`,
      );
      if (data.warnings?.length) showError(data.warnings.join(' '));
    } catch (err) {
      showError(err);
    } finally {
      setOpening(false);
    }
  };

  const handleCloseProject = async () => {
    if (!(await readyToLeaveProject())) return;
    projectRef.current = { id: null, revision: 0 };
    api.setProjectId('');
    setProjectName(null);
    setWorkspaceDir(null);
    setOutputDir(null);
    setOrphanCount(0);
    setImages([]);
    setSelectedName(null);
    setView('gallery');
    refreshProjects();
  };

  const persistStateDebounced = useCallback(
    (
      name: string,
      patch: Partial<ImageEditState>,
      refreshThumb = false,
      reloadMaskAfterSave = false,
      immediate = false,
    ) => {
      // A newer save for the same image replaces the pending one: settle its promise (mask saves
      // wait on it) and carry over its pending mask reload. Other images' saves still run.
      const superseded = pendingStateSavesRef.current[name];
      if (superseded) {
        window.clearTimeout(superseded.timer);
        delete pendingStateSavesRef.current[name];
        superseded.resolve();
        reloadMaskAfterSave ||= superseded.reload;
        refreshThumb ||= superseded.refresh;
      }
      unsentRef.current[name] = { ...unsentRef.current[name], ...patch };
      editCountRef.current += 1;

      let syncSeq = 0;
      let preFlush: Promise<void> = Promise.resolve();
      if (reloadMaskAfterSave) {
        syncSeq = ++maskSyncSeqRef.current;
        setMaskSyncingImage(name);
        // Synchronously trigger flush BEFORE updating stateSavePromiseRef so flush commits
        // under the previous orientation without deadlocking on the new stateSavePromiseRef.
        // Read the queue right after the flush (which appends synchronously), so later commits
        // that wait on this state save are not part of what it awaits.
        const flushed = canvasRef.current?.flushTrainingMask();
        // A failed mask was painted under the old orientation: last chance to save it, else drop it
        const project = projectRef.current.id;
        const priorSave = stateSavePromiseRef.current;
        maskSaveQueueRef.current = maskSaveQueueRef.current.then(async () => {
          await priorSave;
          const png = failedMasksRef.current[name];
          if (!png || projectRef.current.id !== project) return;
          await api
            .saveTrainingMask(name, png, 'post_orientation')
            .catch((err) => showError(`Unsaved mask strokes for ${name} were discarded: ${err.message}`));
          delete failedMasksRef.current[name];
        });
        const queued = maskSaveQueueRef.current;
        preFlush = (async () => {
          await flushed;
          await queued;
        })();
      }

      const prevImageSave = imageSaveChainsRef.current[name] ?? Promise.resolve();
      const runSave = async (keepalive = false) => {
        const project = projectRef.current.id;
        // Normal saves serialize per image so rapid edits never land out of order; keepalive fires synchronously
        if (!keepalive) {
          if (reloadMaskAfterSave) {
            await preFlush;
          }
          await prevImageSave;
        }
        const body = unsentRef.current[name];
        delete unsentRef.current[name];
        try {
          if (body && projectRef.current.id === project) {
            // A caption generated since this save was queued must not be overwritten with the old one
            if (body.caption !== undefined) {
              body.caption = imagesRef.current.find((i) => i.name === name)?.state.caption ?? body.caption;
            }
            await api.saveState(name, body, keepalive);
          }
          if (refreshThumb) {
            setCacheKeys((k) => ({ ...k, [name]: (k[name] ?? 0) + 1 }));
          }
          if (reloadMaskAfterSave && maskSyncSeqRef.current === syncSeq) {
            setMaskCacheKeys((k) => ({ ...k, [name]: (k[name] ?? 0) + 1 }));
          }
        } catch (err) {
          if (projectRef.current.id === project && !isRejected(err)) {
            unsentRef.current[name] = { ...body, ...unsentRef.current[name] };
          }
          showError(err);
        } finally {
          if (reloadMaskAfterSave && maskSyncSeqRef.current === syncSeq) {
            setMaskSyncingImage((cur) => (cur === name ? null : cur));
          }
        }
      };

      const schedule = new Promise<void>((resolve) => {
        if (immediate) {
          void runSave().finally(resolve);
        } else {
          const fire = (keepalive = false) => {
            delete pendingStateSavesRef.current[name];
            void runSave(keepalive).finally(resolve);
          };
          const timer = window.setTimeout(fire, 250);
          pendingStateSavesRef.current[name] = {
            timer,
            reload: reloadMaskAfterSave,
            refresh: refreshThumb,
            resolve,
            fire: () => {
              window.clearTimeout(timer);
              fire(true);
            },
          };
        }
      });
      imageSaveChainsRef.current[name] = schedule;
      stateSavePromiseRef.current = schedule;
      allStateSavesRef.current = Promise.all([allStateSavesRef.current, schedule]);
    },
    [],
  );

  // Call before anything that reads state on the server. Throws if an edit still cannot be saved.
  const flushStateSaves = useCallback(async () => {
    await allStateSavesRef.current;
    for (const name of Object.keys(unsentRef.current)) {
      // Taken before the await, so edits queued meanwhile are not discarded with it
      const body = unsentRef.current[name];
      if (!body) continue;
      delete unsentRef.current[name];
      const project = projectRef.current.id;
      try {
        await api.saveState(name, body);
      } catch (err) {
        if (projectRef.current.id === project && !isRejected(err)) {
          unsentRef.current[name] = { ...body, ...unsentRef.current[name] };
        }
        throw err;
      }
    }
  }, []);

  useEffect(() => {
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      void canvasRef.current?.flushTrainingMask();
      const pending = Object.values(pendingStateSavesRef.current);
      pending.forEach((entry) => entry.fire());
      void pendingPrefsRef.current?.();
      const unsaved =
        pending.length > 0 ||
        maskInFlightRef.current > 0 ||
        Object.keys(unsentRef.current).length > 0 ||
        Object.keys(failedMasksRef.current).length > 0;
      if (unsaved) e.preventDefault(); // the browser asks before closing, giving saves time to land
    };
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => window.removeEventListener('beforeunload', onBeforeUnload);
  }, []);

  const updateSelectedState = useCallback(
    (patch: Partial<ImageEditState>, pushUndo = true) => {
      if (!selectedImage) return;
      const name = selectedImage.name;
      const prev = selectedImage.state;
      const next: ImageEditState = { ...prev, ...patch, exported: false };
      const visualChanged =
        'crop' in patch ||
        'rotate90' in patch ||
        'straighten' in patch ||
        'flip_h' in patch ||
        'flip_v' in patch ||
        'chroma_key' in patch ||
        'color_adjust' in patch;
      const discreteOrientChanged =
        ('rotate90' in patch && patch.rotate90 !== prev.rotate90) ||
        ('flip_h' in patch && patch.flip_h !== prev.flip_h) ||
        ('flip_v' in patch && patch.flip_v !== prev.flip_v);
      const straightenChanged =
        'straighten' in patch && patch.straighten !== prev.straighten;
      const orientationChanged = discreteOrientChanged || straightenChanged;

      if (pushUndo) {
        // Record only what this edit changed, so Undo leaves captions, inpaints, etc. alone
        const inverse = Object.fromEntries(
          (Object.keys(patch) as (keyof ImageEditState)[]).map((k) => [k, prev[k]]),
        ) as Partial<ImageEditState>;
        setUndoStack((u) => ({
          ...u,
          [name]: [...(u[name] ?? []).slice(-29), inverse],
        }));
      }
      // Any new edit invalidates redo, or Ctrl+Y would restore over it
      setRedoStack((r) => (r[name]?.length ? { ...r, [name]: [] } : r));

      setImages((list) =>
        list.map((item) => (item.name === name ? { ...item, state: next } : item)),
      );
      persistStateDebounced(
        name,
        { ...patch, exported: false },
        visualChanged,
        orientationChanged,
        discreteOrientChanged,
      );
    },
    [selectedImage, persistStateDebounced],
  );

  // Model background removal: compute the matte the preview needs once the choice has been saved
  const matteModel = selectedImage?.state.chroma_key?.model ?? DEFAULT_CHROMA_KEY.model;
  const matteWanted = Boolean(
    selectedImage?.state.chroma_key?.enabled && selectedImage.state.chroma_key.source === 'model',
  );
  // <name>.<model>.<base signature>.png, as the server reads it
  const matteCurrent = selectedImage?.state.matte_file?.split('.').at(-3) === matteModel;
  useEffect(() => {
    if (!selectedName || !matteWanted || matteCurrent) return;
    const name = selectedName;
    const project = projectRef.current.id;
    // A later choice, image or project makes this request's answer (or error) irrelevant
    let cancelled = false;
    const stale = () => cancelled || projectRef.current.id !== project;
    void (async () => {
      setMattingName(name);
      try {
        await flushStateSaves();
        if (stale()) return;
        const res = await api.computeMatte(name);
        if (stale()) return;
        setImages((list) =>
          list.map((item) =>
            item.name === name
              ? { ...item, state: { ...item.state, matte_file: res.state.matte_file } }
              : item,
          ),
        );
        setCacheKeys((k) => ({ ...k, [name]: (k[name] ?? 0) + 1 }));
      } catch (err) {
        if (!stale()) showError(err);
      } finally {
        if (!cancelled) setMattingName(null);
      }
    })();
    return () => {
      cancelled = true;
      setMattingName(null);
    };
  }, [selectedName, matteWanted, matteModel, matteCurrent]);

  // Apply the newest patch of one history and push what it replaced onto the other
  const stepHistory = (
    from: Record<string, Partial<ImageEditState>[]>,
    setFrom: typeof setUndoStack,
    setTo: typeof setUndoStack,
  ) => {
    if (!selectedImage) return;
    const name = selectedImage.name;
    const history = from[name] ?? [];
    if (history.length === 0) return;
    const patch = history[history.length - 1];
    const current = selectedImage.state;
    const replaced = Object.fromEntries(
      (Object.keys(patch) as (keyof ImageEditState)[]).map((k) => [k, current[k]]),
    ) as Partial<ImageEditState>;
    const restored: ImageEditState = { ...current, ...patch, exported: false };
    const orientChanged =
      restored.rotate90 !== current.rotate90 ||
      restored.flip_h !== current.flip_h ||
      restored.flip_v !== current.flip_v ||
      restored.straighten !== current.straighten;
    setFrom((h) => ({ ...h, [name]: history.slice(0, -1) }));
    setTo((h) => ({ ...h, [name]: [...(h[name] ?? []), replaced] }));
    setImages((list) =>
      list.map((item) => (item.name === name ? { ...item, state: restored } : item)),
    );
    persistStateDebounced(name, { ...patch, exported: false }, true, orientChanged, orientChanged);
  };

  const handleUndo = () => stepHistory(undoStack, setUndoStack, setRedoStack);
  const handleRedo = () => stepHistory(redoStack, setRedoStack, setUndoStack);

  const handleResetEdits = () => {
    if (!selectedImage) return;
    setAspectRatio(null);
    // Reset image edits only: not the caption, export name, exclusion, or server-managed files
    const {
      caption,
      export_stem,
      excluded,
      inpainted_file,
      mask_file,
      matte_file,
      mask_feather,
      exported,
      exported_file,
      exported_mask_file,
      ...editDefaults
    } = DEFAULT_EDIT_STATE;
    updateSelectedState(editDefaults);
    showStatus(`Reset transform edits for ${selectedImage.name}`);
  };

  const handleUploadBackground = async (file: File) => {
    if (!selectedImage) return;
    try {
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(new Error('Failed to read background file'));
        reader.readAsDataURL(file);
      });
      const uploaded = await api.uploadBackground(file.name, dataUrl);
      await refreshBackgrounds();
      const prevCk = { ...DEFAULT_CHROMA_KEY, ...(selectedImage.state.chroma_key ?? {}) };
      updateSelectedState({
        chroma_key: {
          ...prevCk,
          bg_enabled: true,
          bg_mode: 'image',
          bg_image: uploaded.path,
        },
      });
      showStatus(`Uploaded background: ${uploaded.name}`);
    } catch (err) {
      showError(err);
    }
  };

  const handleDeleteBackground = async (path: string) => {
    try {
      await flushStateSaves();
      const res = await api.deleteBackground(path).catch((err) => {
        const inUse = err instanceof ApiError && err.status === 409;
        if (!inUse) throw err;
        const ok = window.confirm(`${err.message} Delete it anyway? They will use the background colour instead.`);
        return ok ? api.deleteBackground(path, true) : null;
      });
      if (!res) return;
      await refreshBackgrounds();
      setImages((list) =>
        list.map((item) =>
          res.cleared.includes(item.name) && item.state.chroma_key
            ? {
                ...item,
                state: { ...item.state, chroma_key: { ...item.state.chroma_key, bg_image: null }, exported: false },
              }
            : item,
        ),
      );
      setCacheKeys((k) => {
        const next = { ...k };
        for (const n of res.cleared) next[n] = (next[n] ?? 0) + 1;
        return next;
      });
    } catch (err) {
      showError(err);
    }
  };

  const handlePickColor = (hex: string) => {
    if (!selectedImage) return;
    const prevCk = { ...DEFAULT_CHROMA_KEY, ...(selectedImage.state.chroma_key ?? {}) };
    updateSelectedState({
      chroma_key: {
        ...prevCk,
        enabled: true,
        source: 'chroma',
        key_color: hex,
      },
    });
    setTool('pan');
    showStatus(`Sampled key color: ${hex.toUpperCase()}`);
  };

  const navigate = useCallback(
    (delta: number) => {
      // Step from the current image's place in the full list, even if the filter hides it.
      const others = [...images.slice(selectedIndex + 1), ...images.slice(0, selectedIndex)];
      if (delta < 0) others.reverse();
      const next = others.find((i) => sidebarImages.includes(i));
      if (next) setSelectedName(next.name);
    },
    [images, selectedIndex, sidebarImages],
  );

  const handleBgTransformChange = useCallback(
    (
      patch: Partial<
        Pick<ChromaKeySettings, 'bg_scale' | 'bg_offset_x' | 'bg_offset_y' | 'bg_rotate'>
      >,
    ) => {
      if (!selectedImage) return;
      const prevCk = { ...DEFAULT_CHROMA_KEY, ...(selectedImage.state.chroma_key ?? {}) };
      updateSelectedState({ chroma_key: { ...prevCk, ...patch } }, false);
    },
    [selectedImage, updateSelectedState],
  );

  // Global keyboard shortcuts (arrows navigate images, or nudge BG when bg-adjust is active)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (view !== 'editor' || editCandidate) return; // the preview dialog is modal
      const el = e.target as HTMLElement;
      // Only text entry swallows every shortcut; a slider keeps just its arrow keys
      if (isTextEntry(el)) return;
      if (el instanceof HTMLInputElement && el.type === 'range' && e.key.startsWith('Arrow')) return;

      if (
        tool === 'bg-adjust' &&
        bgImageActive &&
        selectedImage &&
        (e.key === 'ArrowLeft' ||
          e.key === 'ArrowRight' ||
          e.key === 'ArrowUp' ||
          e.key === 'ArrowDown')
      ) {
        e.preventDefault();
        const stepFrac = e.ctrlKey ? 0.001 : e.shiftKey ? 0.02 : 0.005;
        const swapped =
          selectedImage.state.rotate90 === 90 || selectedImage.state.rotate90 === 270;
        const effW = swapped ? selectedImage.height : selectedImage.width;
        const effH = swapped ? selectedImage.width : selectedImage.height;
        const sx = e.key === 'ArrowLeft' ? -stepFrac * effW : e.key === 'ArrowRight' ? stepFrac * effW : 0;
        const sy = e.key === 'ArrowUp' ? -stepFrac * effH : e.key === 'ArrowDown' ? stepFrac * effH : 0;
        const { dOffsetX, dOffsetY } = screenDeltaToBgOffsetDelta(
          sx,
          sy,
          selectedImage.width,
          selectedImage.height,
          selectedImage.state,
        );
        const prevCk = { ...DEFAULT_CHROMA_KEY, ...(selectedImage.state.chroma_key ?? {}) };
        const clamp = (v: number) => Math.round(Math.max(-1, Math.min(1, v)) * 1000) / 1000;
        handleBgTransformChange({
          bg_offset_x: clamp((prevCk.bg_offset_x ?? 0) + dOffsetX),
          bg_offset_y: clamp((prevCk.bg_offset_y ?? 0) + dOffsetY),
        });
        return;
      }

      if (e.key === 'ArrowLeft') navigate(-1);
      else if (e.key === 'ArrowRight') navigate(1);
      else reviewShortcut(e);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }); // no dependency list: the shortcuts need the current handlers

  const awaitPendingMaskSaves = useCallback(async () => {
    await canvasRef.current?.flushTrainingMask();
    await maskSaveQueueRef.current;
    for (const [name, png] of Object.entries(failedMasksRef.current)) {
      try {
        await api.saveTrainingMask(name, png, 'post_orientation');
      } catch (err) {
        if (isRejected(err)) delete failedMasksRef.current[name];
        throw err;
      }
      delete failedMasksRef.current[name];
    }
  }, []);

  const handleExportSingle = async () => {
    if (!selectedImage) return;
    setExporting(true);
    try {
      await awaitPendingMaskSaves();
      await flushStateSaves();
      const res = await api.exportSingle(selectedImage.name);
      setImages((list) =>
        list.map((item) =>
          item.name === selectedImage.name
            ? { ...item, state: { ...item.state, exported: true } }
            : item,
        ),
      );
      const maskNote = res.output_mask ? ' + mask' : '';
      showStatus(
        `Exported ${res.name} (${res.width}×${res.height}${maskNote}) → ${res.output_image}${captionSyncNote(res.captions_out_of_sync)}`,
      );
    } catch (err) {
      showError(err);
    } finally {
      setExporting(false);
    }
  };

  const handleCancelBatch = () => {
    const ws = activeWsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'cancel' }));
      setBatchProgress((p) => (p ? { ...p, cancelling: true } : null));
      showStatus('Cancelling after current image...');
    }
  };

  const handleExportAll = async (mode: ExportMode = 'all') => {
    if (images.length === 0) return;
    try {
      await awaitPendingMaskSaves();
      await flushStateSaves();
    } catch (err) {
      showError(err); // exporting now would write out the old edits
      return;
    }
    const modeLabel =
      mode === 'tags'
        ? 'Exporting tags'
        : mode === 'masks'
          ? 'Exporting masks'
          : mode === 'images'
            ? 'Exporting images'
            : 'Exporting all';
    const unitLabel =
      mode === 'tags'
        ? 'tags'
        : mode === 'masks'
          ? 'masks'
          : mode === 'images'
            ? 'images'
            : 'images + tags';
    return new Promise<void>((resolve) => {
      setExporting(true);
      setErrorMsg(null);
      setBatchProgress({
        label: modeLabel,
        done: 0,
        total: 0,
        current: 'Preparing export...',
        cancelling: false,
      });

      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const ws = new WebSocket(`${proto}//${window.location.host}/api/ws/export-all`);
      activeWsRef.current = ws;

      const finish = () => {
        activeWsRef.current = null;
        setExporting(false);
        setBatchProgress(null);
        refreshHealth();
        resolve();
      };

      ws.onopen = () => {
        ws.send(
          JSON.stringify({
            names: null,
            auto_rename: exportAutoRename,
            rename_prefix: exportPrefix,
            mode,
            mask_suffix: exportMaskSuffix || '_mask',
            trigger_folders: exportTriggerFolders,
            project_id: projectRef.current.id,
          }),
        );
      };

      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'start') {
            setBatchProgress({
              label: modeLabel,
              done: 0,
              total: msg.total,
              current: msg.total > 0 ? 'Starting...' : '',
              cancelling: false,
            });
          } else if (msg.type === 'progress') {
            setBatchProgress((prev) => ({
              label: prev?.label ?? modeLabel,
              done: msg.done,
              total: msg.total,
              current: msg.name ?? '',
              cancelling: prev?.cancelling ?? false,
            }));
            if ((mode === 'all' || mode === 'images') && !msg.error && msg.name) {
              setImages((list) =>
                list.map((item) =>
                  item.name === msg.name
                    ? { ...item, state: { ...item.state, exported: true } }
                    : item,
                ),
              );
            }
          } else if (msg.type === 'done') {
            if (mode === 'all' || mode === 'images') {
              // The server deleted excluded images' earlier exports
              setImages((list) =>
                list.map((item) =>
                  item.state.excluded
                    ? { ...item, state: { ...item.state, exported: false } }
                    : item,
                ),
              );
            }
            const skipNote =
              msg.skipped_excluded && msg.skipped_excluded > 0
                ? `, skipped ${msg.skipped_excluded} excluded`
                : '';
            const maskNote =
              mode !== 'masks' && msg.masks_exported && msg.masks_exported > 0
                ? ` (${msg.masks_exported} masks)`
                : '';
            const errCount = Array.isArray(msg.errors) ? msg.errors.length : 0;
            const errNote = errCount > 0 ? ` (${errCount} errors, first: ${msg.errors[0]})` : '';
            const leftNote =
              msg.excluded_exports_left > 0
                ? `. Note: ${msg.excluded_exports_left} excluded image(s) still have earlier files in the export folder`
                : '';
            const unmatchedNote =
              msg.unmatched_trigger > 0 ? `. ${msg.unmatched_trigger} image(s) matched no trigger word` : '';
            const prefix = msg.cancelled ? 'Cancelled — exported' : 'Batch exported';
            showStatus(
              `${prefix} ${msg.exported_count} ${unitLabel}${maskNote}${skipNote} → ${msg.output_dir}${errNote}${unmatchedNote}${leftNote}${captionSyncNote(msg.captions_out_of_sync)}`,
            );
            finish();
          } else if (msg.type === 'error') {
            showError(msg.detail || 'Batch export failed');
            finish();
          }
        } catch {
          // ignore malformed frame
        }
      };

      ws.onerror = () => {
        showError('WebSocket connection error during batch export');
        finish();
      };

      ws.onclose = () => {
        if (activeWsRef.current !== ws) return; // finished normally
        showError('The connection closed before the job finished');
        finish();
      };
    });
  };

  const handleRunInpaint = async () => {
    if (!selectedImage || inpaintMethod === 'qwen') return;
    const maskPng = canvasRef.current?.exportMaskPng();
    if (!maskPng) return;
    setInpainting(true);
    showStatus(`Running ${inpaintMethod} inpainting on ${selectedImage.name}...`);
    try {
      await flushStateSaves();
      const res = await api.inpaint(
        selectedImage.name,
        maskPng,
        inpaintMethod,
        inpaintRadius,
        inpaintPrompt,
      );
      setImages((list) =>
        list.map((item) =>
          item.name === selectedImage.name
            ? {
                ...item,
                state: {
                  ...item.state,
                  inpainted_file: res.state.inpainted_file,
                  matte_file: res.state.matte_file,
                  exported: false,
                },
              }
            : item,
        ),
      );
      setCacheKeys((k) => ({ ...k, [selectedImage.name]: (k[selectedImage.name] ?? 0) + 1 }));
      setStrokes([]);
      showStatus(`Inpaint applied to ${selectedImage.name}`);
      refreshHealth();
    } catch (err) {
      showError(err);
    } finally {
      setInpainting(false);
    }
  };

  const handleAddReferences = async (files: File[]) => {
    try {
      const added = await Promise.all(files.map(toReference));
      setEditReferences((list) => [...list, ...added].slice(0, 9));
    } catch (err) {
      showError(err);
    }
  };

  const handleRunEdit = async () => {
    if (!selectedImage) return;
    const { name } = selectedImage;
    const maskPng = strokes.length ? canvasRef.current?.exportMaskPng() : null;
    setInpainting(true);
    showStatus(`Editing ${name} with Qwen...`);
    try {
      await flushStateSaves();
      const form = new FormData();
      form.append('prompt', editPrompt);
      form.append('lora_strength', String(loraStrength));
      if (maskPng) form.append('mask', await (await fetch(maskPng)).blob(), 'mask.png');
      editReferences.forEach((ref, i) => form.append('references', ref.blob, `image${i + 2}.png`));
      setEditCandidate(await api.editImage(name, form));
      showStatus(`Edit of ${name} is ready to review`);
      refreshHealth();
    } catch (err) {
      showError(err);
    } finally {
      setInpainting(false);
    }
  };

  const handleEnhancePrompt = async () => {
    if (!selectedImage) return;
    const { name } = selectedImage;
    const original = editPrompt;
    setInpainting(true);
    setEnhancing(true);
    showStatus(`Enhancing the prompt for ${name}...`);
    try {
      await flushStateSaves();
      const form = new FormData();
      form.append('prompt', original);
      editReferences.forEach((ref, i) => form.append('references', ref.blob, `image${i + 2}.png`));
      const { prompt } = await api.enhancePrompt(name, form);
      setEditPrompt(prompt);
      setPromptBeforeEnhance(original);
      showStatus('Prompt enhanced: check it before generating');
      refreshHealth();
    } catch (err) {
      showError(err);
    } finally {
      setInpainting(false);
      setEnhancing(false);
    }
  };

  const handleDiscardEdit = () => {
    if (!editCandidate) return;
    // A preview the server already dropped needs no message
    api.discardEdit(editCandidate.candidate_id).catch(() => {});
    setEditCandidate(null);
  };

  const handleApplyEdit = async (mode: 'replace' | 'new') => {
    if (!editCandidate) return;
    setInpainting(true);
    try {
      const res = await api.applyEdit(editCandidate.candidate_id, mode);
      setEditCandidate(null);
      if (res.state) {
        const { inpainted_file } = res.state;
        setImages((list) =>
          list.map((item) =>
            item.name === res.name
              ? { ...item, state: { ...item.state, inpainted_file, exported: false } }
              : item,
          ),
        );
        setCacheKeys((k) => ({ ...k, [res.name]: (k[res.name] ?? 0) + 1 }));
        setStrokes([]);
        showStatus(`Edit applied to ${res.name}`);
      } else {
        // `inpainting` is still false in this render's closure, so the rescan is not skipped
        await handleRescanWorkspace();
        showStatus(`Saved ${res.name}`);
      }
    } catch (err) {
      showError(err);
    } finally {
      setInpainting(false);
    }
  };

  const handleRevertInpaint = async () => {
    if (!selectedImage) return;
    setInpainting(true);
    try {
      const res = await api.clearInpaint(selectedImage.name);
      setImages((list) =>
        list.map((item) =>
          item.name === selectedImage.name
            ? {
                ...item,
                state: {
                  ...item.state,
                  inpainted_file: res.state.inpainted_file,
                  matte_file: res.state.matte_file,
                  exported: false,
                },
              }
            : item,
        ),
      );
      setCacheKeys((k) => ({ ...k, [selectedImage.name]: (k[selectedImage.name] ?? 0) + 1 }));
      showStatus(`Reverted ${selectedImage.name} to original`);
    } catch (err) {
      showError(err);
    } finally {
      setInpainting(false);
    }
  };

  const handleTrainingMaskCommit = useCallback(
    (targetName: string, maskPngDataUrl: string): Promise<void> => {
      const seq = maskOpSeqRef.current[targetName] ?? 0;
      const cancelled = () => (maskOpSeqRef.current[targetName] ?? 0) !== seq;
      const pendingStateSave = stateSavePromiseRef.current;
      maskInFlightRef.current += 1;
      editCountRef.current += 1;
      const project = projectRef.current.id;
      const switched = () => projectRef.current.id !== project;
      const run = maskSaveQueueRef.current.then(async () => {
        if (cancelled()) return;
        await pendingStateSave;
        if (cancelled() || switched()) return;
        setSavingMask(true);
        try {
          const res = await api.saveTrainingMask(targetName, maskPngDataUrl, 'post_orientation');
          delete failedMasksRef.current[targetName];
          if (cancelled()) return;
          setImages((list) =>
            list.map((item) =>
              item.name === targetName
                ? {
                    ...item,
                    state: {
                      ...item.state,
                      mask_file: res.state.mask_file,
                      exported: false,
                    },
                  }
                : item,
            ),
          );
        } catch (err) {
          if (!cancelled() && !switched() && !isRejected(err)) failedMasksRef.current[targetName] = maskPngDataUrl;
          showError(err);
        } finally {
          setSavingMask(false);
        }
      });
      maskSaveQueueRef.current = run
        .catch(() => {})
        .finally(() => {
          maskInFlightRef.current -= 1;
        });
      return run;
    },
    [],
  );

  const handleGenerateMaskFromChromaKey = async () => {
    if (!selectedImage) return;
    const targetName = selectedImage.name;
    maskOpSeqRef.current[targetName] = (maskOpSeqRef.current[targetName] ?? 0) + 1;
    delete failedMasksRef.current[targetName];
    canvasRef.current?.cancelPendingTrainingMaskSave();
    setMaskBusy(true);
    try {
      await maskSaveQueueRef.current;
      await flushStateSaves();
      const res = await api.createMaskFromChromaKey(targetName);
      setImages((list) =>
        list.map((item) => (item.name === targetName ? { ...item, state: res.state } : item)),
      );
      setMaskCacheKeys((k) => ({ ...k, [targetName]: (k[targetName] ?? 0) + 1 }));
      showStatus(`Generated training mask from background removal for ${targetName}`);
    } catch (err) {
      showError(err);
    } finally {
      setMaskBusy(false);
    }
  };

  const handleDeleteTrainingMask = async () => {
    if (!selectedImage) return;
    const targetName = selectedImage.name;
    maskOpSeqRef.current[targetName] = (maskOpSeqRef.current[targetName] ?? 0) + 1;
    delete failedMasksRef.current[targetName];
    canvasRef.current?.cancelPendingTrainingMaskSave();
    setMaskBusy(true);
    try {
      await maskSaveQueueRef.current;
      const res = await api.deleteTrainingMask(targetName);
      setImages((list) =>
        list.map((item) => (item.name === targetName ? { ...item, state: res.state } : item)),
      );
      setMaskCacheKeys((k) => ({ ...k, [targetName]: (k[targetName] ?? 0) + 1 }));
      showStatus(`Deleted training mask for ${targetName}`);
    } catch (err) {
      showError(err);
    } finally {
      setMaskBusy(false);
    }
  };

  const handleGenerateCaption = async () => {
    if (!selectedImage) return;
    setCaptioning(true);
    showStatus(`Loading model & captioning ${selectedImage.name}...`);
    try {
      await awaitPendingMaskSaves();
      await flushStateSaves();
      const res = await api.caption(selectedImage.name, captionCfg);
      setImages((list) =>
        list.map((item) =>
          item.name === selectedImage.name
            ? { ...item, state: { ...item.state, caption: res.caption } }
            : item,
        ),
      );
      showStatus(`Captioned ${selectedImage.name}`);
      refreshHealth();
    } catch (err) {
      showError(err);
    } finally {
      setCaptioning(false);
    }
  };

  const handleBatchCaption = async (overwrite: boolean, names: string[] | null = null): Promise<void> => {
    if (images.length === 0) return;
    try {
      await awaitPendingMaskSaves();
      await flushStateSaves();
    } catch (err) {
      showError(err);
      return;
    }
    return new Promise((resolve) => {
      setCaptioning(true);
      setErrorMsg(null);
      setBatchProgress({
        label: 'Captioning',
        done: 0,
        total: 0,
        current: 'Loading model...',
        cancelling: false,
      });
      showStatus('Connecting batch caption stream...');

      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const ws = new WebSocket(`${proto}//${window.location.host}/api/ws/caption-batch`);
      activeWsRef.current = ws;

      const finish = () => {
        activeWsRef.current = null;
        setCaptioning(false);
        setBatchProgress(null);
        refreshHealth();
        resolve();
      };

      ws.onopen = () => {
        ws.send(JSON.stringify({ ...captionCfg, overwrite, names, project_id: projectRef.current.id }));
      };

      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'start') {
            setBatchProgress({
              label: 'Captioning',
              done: 0,
              total: msg.total,
              current: msg.total > 0 ? 'Starting...' : '',
              cancelling: false,
            });
            showStatus(`Captioning ${msg.total} image(s)...`);
          } else if (msg.type === 'progress') {
            setBatchProgress((prev) => ({
              label: prev?.label ?? 'Captioning',
              done: msg.done,
              total: msg.total,
              current: msg.name ?? '',
              cancelling: prev?.cancelling ?? false,
            }));
            if (typeof msg.caption === 'string') {
              setImages((list) =>
                list.map((item) =>
                  item.name === msg.name
                    ? { ...item, state: { ...item.state, caption: msg.caption } }
                    : item,
                ),
              );
              if (typeof msg.name === 'string') dropHistory([msg.name]);
            }
          } else if (msg.type === 'done') {
            const errCount = Array.isArray(msg.errors) ? msg.errors.length : 0;
            const prefix = msg.cancelled ? 'Cancelled — captioned' : 'Batch captioned';
            showStatus(`${prefix} ${msg.captioned_count} image(s) (${errCount} errors)`);
            finish();
          } else if (msg.type === 'error') {
            showError(msg.detail || 'Batch captioning failed');
            finish();
          }
        } catch {
          // ignore malformed frame
        }
      };

      ws.onerror = () => {
        showError('WebSocket connection error during batch captioning');
        finish();
      };

      ws.onclose = () => {
        if (activeWsRef.current !== ws) return; // finished normally
        showError('The connection closed before the job finished');
        finish();
      };
    });
  };

  // Images changed by a bulk edit have stale per-image history
  const dropHistory = (names: string[]) => {
    const forget = (h: Record<string, Partial<ImageEditState>[]>) =>
      Object.fromEntries(Object.entries(h).filter(([name]) => !names.includes(name)));
    setUndoStack(forget);
    setRedoStack(forget);
  };

  const applyCaptions = (captions: Record<string, string>) =>
    setImages((list) =>
      list.map((item) =>
        item.name in captions ? { ...item, state: { ...item.state, caption: captions[item.name] } } : item,
      ),
    );

  const handleRenameTag = async (tag: string, replacement: string, names: string[]) => {
    try {
      await flushStateSaves();
      const res = await api.mergeTags({ [tag]: replacement }, names);
      applyCaptions(res.captions);
      dropHistory(Object.keys(res.captions));
      setPageFilter((f) => ({ ...f, tag: replacement || null }));
      showStatus(
        replacement
          ? `Renamed "${tag}" to "${replacement}" in ${res.updated_count} caption(s)`
          : `Removed "${tag}" from ${res.updated_count} caption(s)`,
      );
      await refreshHealth();
    } catch (err) {
      showError(err);
    }
  };

  const handleSetExcluded = async (names: string[], excluded: boolean) => {
    try {
      await flushStateSaves();
      const res = await api.setExcluded(names, excluded);
      setImages((list) =>
        list.map((item) =>
          res.names.includes(item.name) ? { ...item, state: { ...item.state, excluded } } : item,
        ),
      );
      showStatus(`${excluded ? 'Excluded' : 'Restored'} ${res.updated_count} image(s)`);
      await refreshHealth();
    } catch (err) {
      showError(err);
    }
  };

  const handleCopyEffects = async (sourceName: string, names: string[]) => {
    try {
      await flushStateSaves();
      const source = imagesRef.current.find((i) => i.name === sourceName);
      if (!source) return;
      const effects = {
        color_adjust: source.state.color_adjust ?? DEFAULT_COLOR_ADJUST,
        chroma_key: source.state.chroma_key ?? DEFAULT_CHROMA_KEY,
      };
      const res = await api.copyEffects(names, effects);
      setImages((list) =>
        list.map((item) =>
          res.updated_images.includes(item.name)
            ? { ...item, state: { ...item.state, ...effects, exported: false } }
            : item,
        ),
      );
      setCacheKeys((k) => {
        const next = { ...k };
        for (const n of res.updated_images) next[n] = (next[n] ?? 0) + 1;
        return next;
      });
      dropHistory(res.updated_images);
      showStatus(`Copied color & background removal from ${sourceName} to ${res.updated_count} image(s)`);
      await refreshHealth();
    } catch (err) {
      showError(err);
    }
  };

  const handleUndoBulk = async () => {
    try {
      await awaitPendingMaskSaves();
      await flushStateSaves();
      const res = await api.undoBulkEdit();
      const names = Object.keys(res.states);
      setImages((list) =>
        list.map((item) => (item.name in res.states ? { ...item, state: res.states[item.name] } : item)),
      );
      const bump = (k: Record<string, number>) => {
        const next = { ...k };
        for (const n of names) next[n] = (next[n] ?? 0) + 1;
        return next;
      };
      setCacheKeys(bump);
      setMaskCacheKeys(bump);
      dropHistory(names);
      const skipped = res.skipped_count ? ` (${res.skipped_count} changed since and left alone)` : '';
      showStatus(`Undid ${res.label} on ${res.restored_count} image(s)${skipped}`);
      await refreshHealth();
    } catch (err) {
      showError(err);
    }
  };

  const handleFindReplace = async (
    find: string,
    replace: string,
    caseSensitive: boolean,
    names: string[] | null = null,
  ) => {
    try {
      await flushStateSaves();
      const res = await api.batchFindReplace(find, replace, caseSensitive, names);
      setImages((list) =>
        list.map((item) =>
          res.captions[item.name] !== undefined
            ? { ...item, state: { ...item.state, caption: res.captions[item.name] } }
            : item,
        ),
      );
      dropHistory(Object.keys(res.captions));
      showStatus(`Updated captions in ${res.updated_count} images`);
      await refreshHealth();
    } catch (err) {
      showError(err);
    }
  };

  const handleBulkTagAction = async (
    action: BulkTagAction,
    tags: string[],
    names: string[] | null = null,
  ) => {
    try {
      await flushStateSaves();
      const res = await api.bulkEditTags(action, tags, names);
      setImages((list) =>
        list.map((item) =>
          res.captions[item.name] !== undefined
            ? { ...item, state: { ...item.state, caption: res.captions[item.name] } }
            : item,
        ),
      );
      dropHistory(Object.keys(res.captions));
      showStatus(`Bulk tag edit updated ${res.updated_count} image(s)`);
      await refreshHealth();
    } catch (err) {
      showError(err);
    }
  };

  const handleBulkTransform = async (req: BulkTransformRequest) => {
    try {
      await awaitPendingMaskSaves(); // a mask retried after a rotate or flip would be mapped wrongly
      await flushStateSaves();
      const res = await api.bulkTransform(req);
      setImages((list) =>
        list.map((item) =>
          res.states[item.name] !== undefined
            ? { ...item, state: res.states[item.name] }
            : item,
        ),
      );
      const changedNames = Object.keys(res.states);
      if (changedNames.length > 0) {
        setCacheKeys((k) => {
          const next = { ...k };
          for (const n of changedNames) next[n] = (next[n] ?? 0) + 1;
          return next;
        });
      }
      dropHistory(changedNames);
      showStatus(`Bulk transform updated ${res.updated_count} image(s)`);
      await refreshHealth();
    } catch (err) {
      showError(err);
    }
  };

  const handleSaveSettings = async (next: AppSettings) => {
    try {
      const saved = await api.saveSettings(next);
      setSettings(saved);
      showStatus(`Saved global settings (${saved.banned_tags.length} banned tags)`);
    } catch (err) {
      showError(err);
    }
  };

  const handlePurgeThumbCache = async () => {
    try {
      const res = await api.purgeThumbCache();
      setCacheKeys((k) => {
        const next: Record<string, number> = {};
        for (const img of images) next[img.name] = (k[img.name] ?? 0) + 1;
        return next;
      });
      showStatus(`Purged ${res.purged_count} cached thumbnail(s)`);
    } catch (err) {
      showError(err);
    }
  };

  const handleOpenImageInEditor = (name: string) => {
    setUnpinnedName(null);
    setSelectedName(name);
    setView('editor');
  };

  const handleRenameImage = (name: string, exportStem: string | null) => {
    const target = images.find((i) => i.name === name);
    if (!target) return;
    const nextState: ImageEditState = {
      ...target.state,
      export_stem: exportStem,
      exported: false,
    };
    setImages((list) =>
      list.map((item) => (item.name === name ? { ...item, state: nextState } : item)),
    );
    persistStateDebounced(name, { export_stem: exportStem, exported: false }, false, false, true);
    showStatus(exportStem ? `Set export name → ${exportStem}.${exportFormat}` : `Reset export name for ${name}`);
  };

  const handleToggleExclude = (name: string) => {
    const target = images.find((i) => i.name === name);
    if (!target) return;
    const nextState: ImageEditState = {
      ...target.state,
      excluded: !target.state.excluded,
    };
    setImages((list) =>
      list.map((item) => (item.name === name ? { ...item, state: nextState } : item)),
    );
    persistStateDebounced(name, { excluded: nextState.excluded }, false, false, true);
    showStatus(
      nextState.excluded ? `Excluded ${name} from dataset` : `Restored ${name} to dataset`,
    );
  };

  const reviewShortcut = (e: KeyboardEvent) => {
    if (!selectedImage || e.repeat || e.altKey) return;
    const key = e.key.toLowerCase();
    if (e.ctrlKey || e.metaKey) {
      const redo = key === 'y' || (key === 'z' && e.shiftKey);
      if (key !== 'z' && !redo) return;
      e.preventDefault();
      // Undo whatever the active tool edits
      if (tool === 'train-mask') {
        if (redo) canvasRef.current?.redoTrainingMask();
        else canvasRef.current?.undoTrainingMask();
      } else if (tool === 'mask') {
        if (!redo) setStrokes((s) => s.slice(0, -1));
      } else if (redo) handleRedo();
      else handleUndo();
      return;
    }
    const tab = (['transform', 'color', 'inpaint', 'mask', 'caption'] as const)[Number(e.key) - 1];
    if (tab) selectTab(tab);
    else if (key === 'x') handleToggleExclude(selectedImage.name);
    else if (e.key === 'Delete' && window.confirm(`Move ${selectedImage.name} to the Recycle Bin?`)) {
      void handleDeleteImage();
    }
  };

  const handleSaveAndNext = async () => {
    if (!selectedImage) return;
    try {
      await flushStateSaves();
      showStatus(`Saved caption for ${selectedImage.name}`);
      navigate(1);
    } catch (err) {
      showError(err);
    }
  };

  const handleDeleteImage = async () => {
    if (!selectedImage) return;
    const targetName = selectedImage.name;
    try {
      const res = await api.deleteImage(targetName);
      // Nothing left to save to
      const pending = pendingStateSavesRef.current[targetName];
      if (pending) {
        window.clearTimeout(pending.timer);
        delete pendingStateSavesRef.current[targetName];
        pending.resolve();
      }
      delete unsentRef.current[targetName];
      delete imageSaveChainsRef.current[targetName];
      maskOpSeqRef.current[targetName] = (maskOpSeqRef.current[targetName] ?? 0) + 1;
      delete failedMasksRef.current[targetName];
      // The canvas may have moved on, and its pending stroke then belongs to another image
      if (selectedNameRef.current === targetName) canvasRef.current?.cancelPendingTrainingMaskSave();
      const nextList = images.filter((i) => i.name !== targetName);
      setImages(nextList);
      if (nextList.length === 0) {
        setSelectedName(null);
        setView('gallery');
      } else {
        const visible = filterImages(nextList, sidebarFilter, null);
        const next =
          images.slice(selectedIndex + 1).find((i) => visible.includes(i)) ??
          visible[visible.length - 1] ??
          nextList[Math.min(selectedIndex, nextList.length - 1)];
        setSelectedName(next.name);
      }
      const extra =
        res.deleted_artifacts.length > 0
          ? ` and cleaned ${res.deleted_artifacts.length} project file(s)`
          : '';
      showStatus(`Moved ${targetName} to Recycle Bin${extra}`);
      refreshProjects();
    } catch (err) {
      showError(err);
    }
  };

  const handlePruneOrphans = async () => {
    const question =
      'Delete the saved edits, masks, inpaints and exported files of images that are no longer in the source folder?';
    if (!window.confirm(question)) return;
    try {
      const res = await api.pruneOrphans(true);
      setOrphanCount(0);
      if (res.pruned_count === 0 && res.deleted_files.length === 0) {
        showStatus('No orphaned project data found');
      } else {
        showStatus(
          `Pruned ${res.pruned_count} deleted file entry(ies) and ${res.deleted_files.length} leftover artifact(s)`,
        );
      }
    } catch (err) {
      showError(err);
    }
  };

  const resyncTargetRef = useRef<string | null>(null);
  resyncRef.current = (h) => {
    const current = projectRef.current;
    if (!current.id || !h.project_id) return;
    if (h.project_id === current.id && h.revision === current.revision) return;
    // Wait for local work to settle; the next poll tries again
    if (captioning || exporting || inpainting || maskBusy || savingMask) return;
    if (Object.keys(pendingStateSavesRef.current).length > 0) return;
    // Don't reload over unsaved edits of this project (after a switch they have nowhere to go)
    const unsaved = Object.keys(unsentRef.current).length + Object.keys(failedMasksRef.current).length;
    if (h.project_id === current.id && unsaved > 0) return;
    resyncTargetRef.current = h.project_id;
    void handleRescanWorkspace(true);
  };

  const handleUnloadVram = async () => {
    try {
      const res = await api.unloadModels();
      showStatus(
        res.unloaded.length > 0
          ? `Unloaded ${res.unloaded.length} model(s) · VRAM: ${res.vram_allocated_mb} MB`
          : 'No models currently loaded in VRAM',
      );
      refreshHealth();
    } catch (err) {
      showError(err);
    }
  };

  return (
    <div className="h-screen w-screen flex flex-col bg-zinc-950 text-zinc-100 overflow-hidden">
      {/* Top Bar */}
      <header className="h-12 shrink-0 border-b border-zinc-800 bg-zinc-900 px-3 flex items-center gap-3">
        <div className="flex items-center gap-2 shrink-0">
          <div className="w-7 h-7 rounded-md bg-indigo-600 flex items-center justify-center font-bold text-xs">
            LS
          </div>
          <span className="font-semibold text-sm tracking-tight hidden sm:inline">
            LoRA Dataset Studio
          </span>
        </div>

        {workspaceDir && (
          <div className="flex items-center gap-2 px-2.5 py-1 rounded-md bg-zinc-950/70 border border-zinc-800 min-w-0">
            <span
              className="text-xs font-semibold text-zinc-100 max-w-[180px] truncate"
              title={outputDir ? `${workspaceDir} → ${outputDir}` : workspaceDir}
            >
              {projectName || 'Project'}
            </span>
            <button
              onClick={() => handleRescanWorkspace()}
              disabled={opening || captioning || exporting || inpainting || maskBusy}
              className="flex items-center gap-1 px-2 py-0.5 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-[11px] text-zinc-300 shrink-0"
              title="Rescan folder for newly added or removed images"
            >
              <RefreshCw className={`w-3 h-3 ${opening ? 'animate-spin' : ''}`} />
              Rescan
            </button>
            <button
              onClick={handleCloseProject}
              disabled={opening}
              className="px-2 py-0.5 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-[11px] text-zinc-300 shrink-0"
              title="Return to Projects Home"
            >
              Switch
            </button>
          </div>
        )}

        {/* View Switcher */}
        <nav className="flex items-center gap-1 bg-zinc-950 p-0.5 rounded-md border border-zinc-800 shrink-0">
          {(
            [
              { id: 'gallery', label: 'Gallery', icon: LayoutGrid },
              { id: 'editor', label: 'Editor', icon: ImageIcon },
              { id: 'bulk-transform', label: 'Bulk Transform', icon: SlidersHorizontal },
              { id: 'bulk-tags', label: 'Bulk Tags', icon: Tags },
              { id: 'review', label: 'Review', icon: ScanSearch },
              { id: 'training', label: 'Training', icon: Dumbbell },
              { id: 'settings', label: 'Settings', icon: Settings },
            ] as const
          ).map(({ id, label, icon: Icon }) => {
            const requiresProject = id !== 'gallery';
            const disabled = requiresProject && !workspaceDir;
            return (
              <button
                key={id}
                disabled={disabled}
                onClick={() => setView(id)}
                title={disabled ? 'Open a project first' : undefined}
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-medium transition-colors ${
                  view === id
                    ? 'bg-indigo-600 text-white'
                    : disabled
                      ? 'text-zinc-600 cursor-not-allowed'
                      : 'text-zinc-400 hover:text-zinc-200 hover:bg-zinc-900'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span className="hidden md:inline">{label}</span>
              </button>
            );
          })}
        </nav>

        {/* GPU / VRAM */}
        <div className="ml-auto flex items-center gap-2 shrink-0">
          <Jobs />
          {health && (
            <div className="hidden md:flex items-center gap-1.5 px-2 py-1 rounded bg-zinc-950 border border-zinc-800 text-[11px] text-zinc-400">
              <Cpu className={`w-3.5 h-3.5 ${health.cuda_available ? 'text-emerald-400' : 'text-amber-400'}`} />
              <span>{health.gpu_name ? health.gpu_name.replace('NVIDIA GeForce ', '') : 'CPU'}</span>
              {health.cuda_available && (
                <span className="text-zinc-500">· {health.vram_allocated_mb} MB</span>
              )}
              {health.loaded_models.length > 0 && (
                <span className="text-indigo-400 font-medium">
                  ({health.loaded_models.length} loaded)
                </span>
              )}
            </div>
          )}
          <button
            onClick={handleUnloadVram}
            title="Unload AI models from VRAM"
            className="flex items-center gap-1 px-2 py-1 rounded-md bg-zinc-800 hover:bg-zinc-700 text-[11px] text-zinc-300"
          >
            <Trash2 className="w-3 h-3" /> Unload VRAM
          </button>
        </div>
      </header>

      {/* Main Body */}
      {view === 'gallery' ? (
        <GalleryLanding
          filter={pageFilter}
          onFilterChange={setPageFilter}
          workspaceDir={workspaceDir}
          outputDir={outputDir}
          images={images}
          cacheKeys={cacheKeys}
          recentProjects={recentProjects}
          thumbSize={thumbSize}
          thumbFit={settings.thumbnail_fit ?? 'cover'}
          onThumbSizeChange={updateThumbSize}
          exporting={exporting}
          opening={opening}
          onOpenImage={handleOpenImageInEditor}
          onToggleExclude={handleToggleExclude}
          onRenameImage={handleRenameImage}
          onExportAll={handleExportAll}
          exportAutoRename={exportAutoRename}
          exportPrefix={exportPrefix}
          exportMaskSuffix={exportMaskSuffix}
          exportMaskFolder={exportMaskFolder}
          onExportMaskFolderChange={updateExportMaskFolder}
          onExportRenameChange={updateExportRename}
          exportFormat={exportFormat}
          onExportFormatChange={updateExportFormat}
          exportTriggerFolders={exportTriggerFolders}
          onExportTriggerFoldersChange={updateExportTriggerFolders}
          onExportMaskSuffixChange={updateExportMaskSuffix}
          onCreateOrOpenProject={openProjectFolder}
          onOpenRecentProject={(p) => openProjectFolder(p.workspace_dir, p.output_dir, p.name)}
          onOpenProjectFile={handleOpenProjectFile}
          onRemoveRecentProject={handleRemoveRecentProject}
          orphanCount={orphanCount}
          onPruneOrphans={handlePruneOrphans}
        />
      ) : view === 'bulk-transform' ? (
        <BulkTransformView
          filter={pageFilter}
          onFilterChange={setPageFilter}
          images={images}
          cacheKeys={cacheKeys}
          thumbSize={thumbSize}
          thumbFit={settings.thumbnail_fit ?? 'cover'}
          onThumbSizeChange={updateThumbSize}
          onBulkTransform={handleBulkTransform}
          onSetExcluded={handleSetExcluded}
          onCopyEffects={handleCopyEffects}
          onOpenImage={handleOpenImageInEditor}
        />
      ) : view === 'bulk-tags' ? (
        <BulkTagsView
          filter={pageFilter}
          onFilterChange={setPageFilter}
          images={images}
          cacheKeys={cacheKeys}
          bannedTagCount={settings.banned_tags.length}
          thumbSize={thumbSize}
          thumbFit={settings.thumbnail_fit ?? 'cover'}
          onThumbSizeChange={updateThumbSize}
          captionCfg={captionCfg}
          onCaptionCfgChange={updateCaptionCfg}
          captioning={captioning}
          onBatchCaption={handleBatchCaption}
          onBulkAction={handleBulkTagAction}
          onRenameTag={handleRenameTag}
          onFindReplace={handleFindReplace}
          onOpenImage={handleOpenImageInEditor}
        />
      ) : view === 'review' ? (
        <CurationView
          key={`${workspaceDir}|${outputDir}`}
          images={images}
          cacheKeys={cacheKeys}
          onScan={async (distance) => {
            await flushStateSaves();
            return curationApi.scan(distance);
          }}
          onSetExcluded={handleSetExcluded}
          onOpenImage={handleOpenImageInEditor}
        />
      ) : view === 'training' ? (
        <TrainingView key={`${workspaceDir}|${outputDir}`} />
      ) : view === 'settings' ? (
        <SettingsView
          settings={settings}
          loaded={settingsLoaded}
          hasWorkspace={images.length > 0}
          orphanCount={orphanCount}
          onSave={handleSaveSettings}
          onStripBannedFromWorkspace={() => handleBulkTagAction('strip_banned', [], null)}
          onPurgeThumbCache={handlePurgeThumbCache}
          onPruneOrphans={handlePruneOrphans}
        />
      ) : (
        <div className="flex-1 flex min-h-0">
        {/* Left Gallery */}
        <GallerySidebar
          images={images}
          visibleImages={sidebarImages}
          filter={sidebarFilter}
          onFilterChange={changeSidebarFilter}
          selectedName={selectedName}
          onSelect={setSelectedName}
          cacheKeys={cacheKeys}
          thumbFit={settings.thumbnail_fit ?? 'cover'}
        />

        {/* Center Canvas */}
        <main className="flex-1 flex flex-col min-w-0 bg-zinc-950">
          {/* Canvas toolbar */}
          <div className="h-10 shrink-0 border-b border-zinc-800/80 bg-zinc-900/40 px-3 flex items-center justify-between">
            <div className="flex items-center gap-1">
              <button
                onClick={() => {
                  setTool('crop');
                  if (rightTab === 'inpaint' || rightTab === 'mask') setRightTab('transform');
                }}
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium ${
                  tool === 'crop'
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800'
                }`}
              >
                <Crop className="w-3.5 h-3.5" /> Crop
              </button>
              <button
                onClick={() => setTool('pan')}
                title="Pan canvas (or hold Space / Middle-Click from any tool)"
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium ${
                  tool === 'pan'
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800'
                }`}
              >
                <Hand className="w-3.5 h-3.5" /> Pan
              </button>
              <button
                onClick={() => {
                  setTool('mask');
                  setRightTab('inpaint');
                }}
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium ${
                  tool === 'mask'
                    ? 'bg-red-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800'
                }`}
              >
                <Paintbrush className="w-3.5 h-3.5" /> Inpaint
              </button>
              <button
                onClick={() => {
                  setTool('train-mask');
                  setRightTab('mask');
                }}
                title="Paint grayscale training mask for masked loss training"
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium ${
                  tool === 'train-mask'
                    ? 'bg-rose-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800'
                }`}
              >
                <Contrast className="w-3.5 h-3.5" /> Train Mask
              </button>
              {bgImageActive && (
                <button
                  onClick={() => {
                    setTool(tool === 'bg-adjust' ? 'pan' : 'bg-adjust');
                    setRightTab('color');
                  }}
                  title="Adjust background placement on canvas (Drag: pan, Scroll: scale, Ctrl: fine, Alt: rotate, Arrows: nudge)"
                  className={`flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium ${
                    tool === 'bg-adjust'
                      ? 'bg-emerald-600 text-white'
                      : 'text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800'
                  }`}
                >
                  <Move className="w-3.5 h-3.5" /> Move BG
                </button>
              )}
            </div>

            {selectedImage && (
              <div className="flex items-center gap-2 text-xs text-zinc-400">
                <button
                  onClick={() => handleToggleExclude(selectedImage.name)}
                  title="Exclude from / restore to the dataset (X)"
                  className={`px-2 py-0.5 rounded font-medium ${
                    selectedImage.state.excluded
                      ? 'bg-red-600/90 text-white hover:bg-red-500'
                      : 'bg-zinc-800 text-zinc-300 hover:bg-zinc-700'
                  }`}
                >
                  {selectedImage.state.excluded ? 'Excluded' : 'Exclude'}
                </button>
                <button
                  onClick={() => navigate(-1)}
                  className="p-1 rounded hover:bg-zinc-800 text-zinc-300"
                  title="Previous image (←)"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <div className="flex items-center gap-1.5 font-mono text-zinc-400 max-w-sm">
                  <span className="shrink-0">
                    {sidebarPosition < 0 ? '–' : sidebarPosition + 1}/{sidebarImages.length} ·
                  </span>
                  <InlineExportName
                    sourceName={selectedImage.name}
                    exportStem={selectedImage.state.export_stem}
                    outputFormat={exportFormat}
                    excluded={selectedImage.state.excluded}
                    compact
                    onCommit={(nextStem) => updateSelectedState({ export_stem: nextStem })}
                  />
                  {selectedImage.state.mask_file && (
                    <button
                      type="button"
                      onClick={() => selectTab('mask')}
                      title="This image has a training mask (click to edit)"
                      className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-rose-500/15 text-rose-300 border border-rose-500/30 text-[10px] font-sans font-medium shrink-0 hover:bg-rose-500/25"
                    >
                      <Contrast className="w-2.5 h-2.5" /> Masked
                    </button>
                  )}
                </div>
                <button
                  onClick={() => navigate(1)}
                  className="p-1 rounded hover:bg-zinc-800 text-zinc-300"
                  title="Next image (→)"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
              </div>
            )}

            <div className="text-[11px] text-zinc-500 hidden xl:block truncate max-w-xs">
              {outputDir ? `Out: ${outputDir}` : 'Non-destructive workspace'}
            </div>
          </div>

          {selectedImage ? (
            <EditorCanvas
              ref={canvasRef}
              imageName={selectedImage.name}
              imageUrl={api.imageUrl(
                selectedImage.name,
                cacheKeys[selectedImage.name] ?? 0,
                true,
                !showOriginalPreview,
              )}
              rawImageUrl={api.imageUrl(
                selectedImage.name,
                cacheKeys[selectedImage.name] ?? 0,
                true,
                false,
              )}
              state={selectedImage.state}
              tool={tool}
              aspectRatio={aspectRatio}
              brushSize={brushSize}
              onBrushSizeChange={setBrushSize}
              eraser={eraser}
              strokes={strokes}
              onStrokesChange={setStrokes}
              showTrainingMask={rightTab === 'mask' || tool === 'train-mask'}
              trainingMaskUrl={
                selectedImage.state.mask_file
                  ? api.trainingMaskUrl(
                      selectedImage.name,
                      maskCacheKeys[selectedImage.name] ?? 0,
                      true,
                      false,
                      `${selectedImage.state.rotate90}_${selectedImage.state.flip_h ? 1 : 0}_${selectedImage.state.flip_v ? 1 : 0}_${selectedImage.state.straighten}`,
                    )
                  : null
              }
              trainingMaskVersion={maskCacheKeys[selectedImage.name] ?? 0}
              trainingMaskSyncing={maskSyncingImage === selectedImage.name}
              trainBrushSize={trainBrushSize}
              onTrainBrushSizeChange={setTrainBrushSize}
              trainBrushWeight={trainBrushWeight}
              trainBrushSoftness={trainBrushSoftness}
              trainMaskOpacity={trainMaskOpacity}
              trainMaskRawPreview={trainMaskRawPreview}
              onTrainingMaskCommit={handleTrainingMaskCommit}
              onTrainingMaskHistoryChange={(u, r) => {
                setTrainMaskCanUndo(u);
                setTrainMaskCanRedo(r);
              }}
              onTrainingMaskLoadingChange={setMaskLoading}
              onCropChange={(crop) => updateSelectedState({ crop })}
              onPickColor={handlePickColor}
              onBgTransformChange={handleBgTransformChange}
            />
          ) : (
            <div className="flex-1 flex flex-col items-center justify-center text-zinc-500 gap-3 p-6 text-center">
              <FolderOpen className="w-12 h-12 text-zinc-700" />
              <div className="space-y-1">
                <p className="text-sm font-medium text-zinc-300">Open a dataset folder to begin</p>
                <p className="text-xs text-zinc-500 max-w-md">
                  Open or create a project from the Gallery tab. Originals are never
                  overwritten—processed images and <code className="text-zinc-400">.txt</code>{' '}
                  captions export to <code className="text-zinc-400">/output</code>.
                </p>
              </div>
            </div>
          )}
        </main>

        {/* Right Inspector */}
        <aside className="w-80 shrink-0 border-l border-zinc-800 bg-zinc-900/70 flex flex-col h-full">
          <div className="grid grid-cols-5 border-b border-zinc-800 shrink-0">
            {(
              [
                { id: 'transform', label: 'Transform', icon: SlidersHorizontal },
                { id: 'color', label: 'Color', icon: Palette },
                { id: 'inpaint', label: 'Inpaint', icon: Paintbrush },
                { id: 'mask', label: 'Mask', icon: Contrast },
                { id: 'caption', label: 'Caption', icon: Sparkles },
              ] as const
            ).map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                onClick={() => selectTab(id)}
                className={`flex flex-col items-center justify-center gap-0.5 py-2 text-[10px] font-medium border-b-2 transition-colors ${
                  rightTab === id
                    ? id === 'mask'
                      ? 'border-rose-500 text-rose-300 bg-zinc-900'
                      : 'border-indigo-500 text-indigo-300 bg-zinc-900'
                    : 'border-transparent text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </button>
            ))}
          </div>

          <div className="flex-1 overflow-y-auto p-3.5">
            {!selectedImage ? (
              <div className="text-xs text-zinc-500 text-center py-10">
                Select an image to edit
              </div>
            ) : rightTab === 'transform' ? (
              <TransformPanel
                image={selectedImage}
                state={selectedImage.state}
                aspectRatio={aspectRatio}
                onAspectRatioChange={setAspectRatio}
                onChange={(patch) => updateSelectedState(patch)}
                onUndo={handleUndo}
                canUndo={(undoStack[selectedImage.name]?.length ?? 0) > 0}
                onReset={handleResetEdits}
                onDeleteImage={handleDeleteImage}
                onExportSingle={handleExportSingle}
                onExportAll={handleExportAll}
                exportAutoRename={exportAutoRename}
                exportPrefix={exportPrefix}
                onExportRenameChange={updateExportRename}
                exportFormat={exportFormat}
                exporting={exporting}
              />
            ) : rightTab === 'color' ? (
              <ColorPanel
                state={selectedImage.state}
                backgrounds={backgrounds}
                matting={mattingName === selectedImage.name}
                eyedropperActive={tool === 'eyedropper'}
                onToggleEyedropper={() => setTool(tool === 'eyedropper' ? 'pan' : 'eyedropper')}
                bgAdjustActive={tool === 'bg-adjust'}
                onToggleBgAdjust={() => setTool(tool === 'bg-adjust' ? 'pan' : 'bg-adjust')}
                showOriginalPreview={showOriginalPreview}
                onToggleOriginalPreview={setShowOriginalPreview}
                onChange={(patch) => updateSelectedState(patch)}
                onUploadBackground={handleUploadBackground}
                onDeleteBackground={handleDeleteBackground}
              />
            ) : rightTab === 'inpaint' ? (
              <InpaintPanel
                state={selectedImage.state}
                brushSize={brushSize}
                onBrushSizeChange={setBrushSize}
                eraser={eraser}
                onEraserChange={setEraser}
                hasStrokes={strokes.length > 0}
                onUndoStroke={() => setStrokes((s) => s.slice(0, -1))}
                onClearMask={() => setStrokes([])}
                method={inpaintMethod}
                onMethodChange={setInpaintMethod}
                radius={inpaintRadius}
                onRadiusChange={setInpaintRadius}
                prompt={inpaintPrompt}
                onPromptChange={setInpaintPrompt}
                onRunInpaint={handleRunInpaint}
                onRevertInpaint={handleRevertInpaint}
                running={inpainting}
                qwen={{
                  prompt: editPrompt,
                  onPromptChange: setEditPrompt,
                  onEnhance: handleEnhancePrompt,
                  enhancing,
                  onUndoEnhance:
                    promptBeforeEnhance === null
                      ? undefined
                      : () => {
                          setEditPrompt(promptBeforeEnhance);
                          setPromptBeforeEnhance(null);
                        },
                  references: editReferences,
                  onAddReferences: handleAddReferences,
                  onRemoveReference: (index) => {
                    URL.revokeObjectURL(editReferences[index].url);
                    setEditReferences((list) => list.filter((_, i) => i !== index));
                  },
                  loraName:
                    settings.gen_backend === 'comfyui' ? settings.comfyui_qwen_lora : settings.qwen_lora,
                  loraStrength,
                  onLoraStrengthChange: setLoraStrength,
                  onRun: handleRunEdit,
                  running: inpainting,
                }}
              />
            ) : rightTab === 'mask' ? (
              <MaskPanel
                state={selectedImage.state}
                brushSize={trainBrushSize}
                onBrushSizeChange={setTrainBrushSize}
                brushWeight={trainBrushWeight}
                onBrushWeightChange={setTrainBrushWeight}
                brushSoftness={trainBrushSoftness}
                onBrushSoftnessChange={setTrainBrushSoftness}
                overlayOpacity={trainMaskOpacity}
                onOverlayOpacityChange={setTrainMaskOpacity}
                rawPreview={trainMaskRawPreview}
                onRawPreviewChange={setTrainMaskRawPreview}
                maskFeather={selectedImage.state.mask_feather ?? 0}
                onMaskFeatherChange={(mask_feather) => updateSelectedState({ mask_feather }, false)}
                canUndo={trainMaskCanUndo}
                canRedo={trainMaskCanRedo}
                onUndo={() => canvasRef.current?.undoTrainingMask()}
                onRedo={() => canvasRef.current?.redoTrainingMask()}
                onFillWhite={() => canvasRef.current?.fillTrainingMask(255)}
                onFillBlack={() => canvasRef.current?.fillTrainingMask(0)}
                onInvert={() => canvasRef.current?.invertTrainingMask()}
                onGenerateFromChromaKey={handleGenerateMaskFromChromaKey}
                onDeleteMask={handleDeleteTrainingMask}
                saving={savingMask}
                busy={maskBusy || maskLoading || maskSyncingImage === selectedImage.name}
                exportMaskSuffix={exportMaskSuffix}
              />
            ) : (
              <CaptionPanel
                caption={selectedImage.state.caption}
                onCaptionChange={(caption) => updateSelectedState({ caption }, false)}
                config={captionCfg}
                onConfigChange={updateCaptionCfg}
                onGenerateSingle={handleGenerateCaption}
                onGenerateBatch={handleBatchCaption}
                onFindReplace={handleFindReplace}
                onSaveAndNext={handleSaveAndNext}
                running={captioning}
              />
            )}
          </div>
        </aside>
      </div>
      )}

      {/* Status Footer */}
      {(statusMsg || errorMsg || workspaceDir || batchProgress) && (
        <footer className="h-8 shrink-0 border-t border-zinc-800 bg-zinc-900 px-3 flex items-center justify-between gap-4 text-[11px]">
          {batchProgress ? (
            <div className="flex-1 flex items-center gap-3 min-w-0">
              <span className="text-indigo-300 font-medium shrink-0">
                {batchProgress.cancelling
                  ? 'Cancelling...'
                  : batchProgress.total > 0
                    ? `${batchProgress.label} ${batchProgress.done}/${batchProgress.total}`
                    : `Preparing ${batchProgress.label.toLowerCase()}...`}
              </span>
              <div className="flex-1 max-w-md h-2 bg-zinc-800 rounded-full overflow-hidden">
                <div
                  className="h-full bg-indigo-500 transition-all duration-200"
                  style={{
                    width: `${
                      batchProgress.total > 0
                        ? Math.round((batchProgress.done / batchProgress.total) * 100)
                        : 15
                    }%`,
                  }}
                />
              </div>
              {batchProgress.current && (
                <span className="text-zinc-400 truncate max-w-xs">{batchProgress.current}</span>
              )}
              <button
                onClick={handleCancelBatch}
                disabled={batchProgress.cancelling}
                className="px-2.5 py-0.5 rounded bg-red-600/90 hover:bg-red-500 disabled:opacity-40 text-white font-medium shrink-0"
              >
                Cancel
              </button>
            </div>
          ) : (
            <div className="truncate">
              {errorMsg ? (
                <span className="text-red-400 font-medium">Error: {errorMsg}</span>
              ) : statusMsg ? (
                <span className="text-zinc-300">{statusMsg}</span>
              ) : (
                <span className="text-zinc-500">Workspace: {workspaceDir}</span>
              )}
            </div>
          )}
          {health?.undo_label && (
            <button
              onClick={handleUndoBulk}
              disabled={captioning || exporting}
              title="Revert the last bulk edit, including ones made through MCP"
              className="shrink-0 px-2 py-0.5 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200"
            >
              Undo {health.undo_label}
            </button>
          )}
          <span className="text-zinc-500 shrink-0 hidden sm:inline">
            ←/→ Navigate · X Exclude · Del Delete · Ctrl+Z/Y Undo · 1–5 Tabs · Ctrl+Enter Save Caption
          </span>
        </footer>
      )}

      {editCandidate && (
        <EditPreview
          candidateId={editCandidate.candidate_id}
          name={editCandidate.name}
          busy={inpainting}
          onDiscard={handleDiscardEdit}
          onApply={handleApplyEdit}
        />
      )}
    </div>
  );
}
