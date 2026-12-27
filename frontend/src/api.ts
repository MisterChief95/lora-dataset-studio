import type {
  ConsistencyReport,
  CurationReport,
  AppSettings,
  BackgroundItem,
  BulkTagAction,
  BulkTransformRequest,
  CaptionRequest,
  ExportMode,
  HealthInfo,
  ImageEditState,
  InpaintMethod,
  Job,
  NamedPreset,
  MaskStats,
  ProjectRecord,
  TrainingConfig,
  TrainingPreset,
  TrainingRequest,
  TrainingRun,
  TrainingSetup,
  WorkspaceInfo,
} from './types';

function encodeRelPath(name: string): string {
  return name.split('/').map(encodeURIComponent).join('/');
}

// Sent with every request, so the server can refuse writes aimed at a project that is no longer open
let projectId = '';

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: { ...(init?.headers as Record<string, string> | undefined), 'X-Project-Id': projectId },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch {
      // ignore parse error
    }
    throw new ApiError(detail || `HTTP ${res.status}`, res.status);
  }
  return res.json() as Promise<T>;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});

export const curationApi = {
  consistency: (references: string[]) => {
    const query = references.map((n) => `reference=${encodeURIComponent(n)}`).join('&');
    return request<ConsistencyReport>(`/api/curation/consistency?${query}`);
  },

  startConsistency: () =>
    request<{ job_id: string }>('/api/curation/consistency', { method: 'POST' }),

  job: (id: string) => request<{ job: Job }>(`/api/jobs/${id}`),

  scan: (distance: number) => request<CurationReport>(`/api/curation/scan?distance=${distance}`),
};

export const trainingApi = {
  setup: () => request<TrainingSetup>('/api/training/config'),

  saveSetup: (config: TrainingConfig) =>
    request<TrainingSetup>('/api/training/config', json('PUT', config)),

  presets: () => request<{ presets: NamedPreset[] }>('/api/training/presets'),

  savePreset: (name: string, preset: TrainingPreset) =>
    request<{ presets: NamedPreset[] }>('/api/training/presets', json('PUT', { name, preset })),

  deletePreset: (name: string) =>
    request<{ presets: NamedPreset[] }>(`/api/training/presets/${encodeURIComponent(name)}`, {
      method: 'DELETE',
    }),

  check: (body: TrainingRequest) =>
    request<{ errors: string[]; warnings: string[]; images: number }>(
      '/api/training/check',
      json('POST', body),
    ),

  start: (body: TrainingRequest) =>
    request<{ run: string }>('/api/training/start', json('POST', body)),

  runs: () => request<{ runs: TrainingRun[] }>('/api/training/runs'),

  pause: (run: string) =>
    request<unknown>(`/api/training/runs/${encodeURIComponent(run)}/pause`, { method: 'POST' }),

  resume: (run: string) =>
    request<unknown>(`/api/training/runs/${encodeURIComponent(run)}/resume`, { method: 'POST' }),

  sampleUrl: (run: string, file: string) =>
    `/api/training/runs/${encodeURIComponent(run)}/samples/${encodeURIComponent(file)}`,
};

export const api = {
  listJobs: () => request<{ jobs: Job[] }>('/api/jobs'),

  cancelJob: (id: string) => request<{ job: Job }>(`/api/jobs/${id}/cancel`, { method: 'POST' }),

  removeJob: (id: string) => request<{ removed: string }>(`/api/jobs/${id}`, { method: 'DELETE' }),

  undoBulkEdit: () =>
    request<{
      label: string;
      restored_count: number;
      skipped_count: number;
      states: Record<string, ImageEditState>;
    }>('/api/bulk/undo', { method: 'POST' }),

  mergeTags: (mapping: Record<string, string>, names: string[]) =>
    request<{ updated_count: number; captions: Record<string, string> }>('/api/captions/merge-tags', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mapping, names }),
    }),

  setExcluded: (names: string[], excluded: boolean) =>
    request<{ updated_count: number; names: string[] }>('/api/images/exclude', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ names, excluded }),
    }),

  copyEffects: (names: string[], source: Pick<ImageEditState, 'color_adjust' | 'chroma_key'>) =>
    request<{ updated_count: number; updated_images: string[] }>('/api/effects/bulk', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ names, ...source }),
    }),

  setProjectId: (id: string) => {
    projectId = id;
  },

  health: () => request<HealthInfo>('/api/health'),

  openWorkspace: (workspace_dir: string, output_dir?: string, project_name?: string) =>
    request<WorkspaceInfo>('/api/workspace/open', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workspace_dir,
        output_dir: output_dir || null,
        project_name: project_name || null,
      }),
    }),

  rescanWorkspace: () =>
    request<WorkspaceInfo>('/api/workspace/rescan', { method: 'POST' }),

  listProjects: () => request<{ projects: ProjectRecord[] }>('/api/projects'),

  openProjectFile: (project_file: string) =>
    request<WorkspaceInfo>('/api/projects/open-file', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_file }),
    }),

  removeRecentProject: (project_file: string, delete_files = false) =>
    request<{ projects: ProjectRecord[]; deleted_files: string[] }>('/api/projects/remove', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_file, delete_files }),
    }),

  pickFolder: (title?: string, initial_dir?: string) =>
    request<{ path: string | null }>('/api/dialog/pick-folder', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: title || null, initial_dir: initial_dir || null }),
    }),

  pickProjectFile: (title?: string, initial_dir?: string) =>
    request<{ path: string | null }>('/api/dialog/pick-file', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: title || null, initial_dir: initial_dir || null }),
    }),

  saveProjectPreferences: (prefs: {
    caption_config?: Partial<CaptionRequest>;
    thumb_size?: number;
    export_auto_rename?: boolean;
    export_prefix?: string;
    export_mask_suffix?: string;
    export_mask_folder?: boolean;
    export_format?: 'png' | 'jpg' | 'webp';
    export_trigger_folders?: string;
  }) =>
    request<{
      caption_config: Partial<CaptionRequest>;
      thumb_size: number;
      export_auto_rename: boolean;
      export_prefix: string;
      export_mask_suffix: string;
      export_mask_folder: boolean;
      export_trigger_folders: string;
    }>(
      '/api/project/preferences',
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(prefs),
      },
    ),

  purgeThumbCache: () =>
    request<{ purged_count: number }>('/api/project/thumb-cache', { method: 'DELETE' }),

  pruneOrphans: (delete_exports = true) =>
    request<{ pruned_entries: string[]; pruned_count: number; deleted_files: string[] }>(
      '/api/project/prune-orphans',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ delete_exports }),
      },
    ),

  deleteImage: (name: string) =>
    request<{ deleted: string; deleted_artifacts: string[] }>(
      `/api/image/${encodeRelPath(name)}`,
      { method: 'DELETE' },
    ),

  imageUrl: (name: string, cacheKey = 0, useInpaint = true, applyEffects = true) =>
    `/api/image/${encodeRelPath(name)}?use_inpaint=${useInpaint}&apply_effects=${applyEffects}&v=${cacheKey}`,

  thumbnailUrl: (name: string, cacheKey = 0) =>
    `/api/thumbnail/${encodeRelPath(name)}?v=${cacheKey}`,

  listBackgrounds: () => request<{ backgrounds: BackgroundItem[] }>('/api/backgrounds'),

  uploadBackground: (filename: string, data_base64: string) =>
    request<BackgroundItem>('/api/backgrounds/upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename, data_base64 }),
    }),

  backgroundUrl: (rel: string) => `/api/backgrounds/file/${encodeRelPath(rel)}`,

  deleteBackground: (rel: string, force = false) =>
    request<{ deleted: string; cleared: string[] }>(
      `/api/backgrounds/file/${encodeRelPath(rel)}?force=${force}`,
      { method: 'DELETE' },
    ),

  // Only the fields given are changed, so edits made elsewhere to other fields survive
  saveState: (name: string, patch: Partial<ImageEditState>, keepalive = false) =>
    request<{ name: string; state: ImageEditState }>(`/api/state/${encodeRelPath(name)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
      keepalive,
    }),

  exportSingle: (name: string, mode: ExportMode = 'all') =>
    request<{
      name: string;
      mode: ExportMode;
      output_image: string | null;
      output_caption: string | null;
      output_mask: string | null;
      captions_out_of_sync?: number;
      width: number | null;
      height: number | null;
    }>(`/api/export/${encodeRelPath(name)}?mode=${encodeURIComponent(mode)}`, { method: 'POST' }),

  exportAll: (
    names?: string[],
    auto_rename = false,
    rename_prefix = '',
    mode: ExportMode = 'all',
    mask_suffix?: string,
  ) =>
    request<{
      mode: ExportMode;
      exported_count: number;
      masks_exported?: number;
      skipped_excluded?: number;
      errors: string[];
      output_dir: string;
    }>('/api/export-all', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        names: names ?? null,
        auto_rename,
        rename_prefix,
        mode,
        ...(mask_suffix !== undefined ? { mask_suffix } : {}),
      }),
    }),

  trainingMaskUrl: (
    name: string,
    cacheKey = 0,
    orient = true,
    applyFeather = false,
    orientSig = '',
  ) =>
    `/api/mask/${encodeRelPath(name)}?orient=${orient}&apply_feather=${applyFeather}&v=${cacheKey}${orientSig ? `&o=${encodeURIComponent(orientSig)}` : ''}`,

  saveTrainingMask: (
    name: string,
    maskPngBase64: string,
    space: 'post_orientation' | 'post_crop' | 'source' = 'post_orientation',
    maskFeather?: number,
  ) =>
    request<{ name: string; state: ImageEditState; stats: MaskStats }>(
      `/api/mask/${encodeRelPath(name)}`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mask_png_base64: maskPngBase64,
          space,
          ...(maskFeather !== undefined ? { mask_feather: maskFeather } : {}),
        }),
      },
    ),

  computeMatte: (name: string) =>
    request<{ name: string; state: ImageEditState }>(`/api/matte/${encodeRelPath(name)}`, {
      method: 'POST',
    }),

  createMaskFromChromaKey: (name: string) =>
    request<{ name: string; state: ImageEditState; stats: MaskStats }>(
      `/api/mask/${encodeRelPath(name)}/from-chroma-key`,
      { method: 'POST' },
    ),

  deleteTrainingMask: (name: string) =>
    request<{ name: string; state: ImageEditState }>(`/api/mask/${encodeRelPath(name)}`, {
      method: 'DELETE',
    }),

  inpaint: (
    name: string,
    maskPngBase64: string,
    method: InpaintMethod,
    radius: number,
    prompt: string,
  ) =>
    request<{ name: string; state: ImageEditState }>(`/api/inpaint/${encodeRelPath(name)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        mask_png_base64: maskPngBase64,
        method,
        radius,
        prompt,
      }),
    }),

  editImage: (name: string, form: FormData) =>
    request<{ candidate_id: string; name: string }>(`/api/edit/${encodeRelPath(name)}`, {
      method: 'POST',
      body: form,
    }),

  enhancePrompt: (name: string, form: FormData) =>
    request<{ prompt: string }>(`/api/enhance/${encodeRelPath(name)}`, { method: 'POST', body: form }),

  discardEdit: (id: string) => request(`/api/edit-candidate/${id}`, { method: 'DELETE' }),

  applyEdit: (id: string, mode: 'replace' | 'new') =>
    request<{ name: string; state: ImageEditState | null }>(`/api/edit-candidate/${id}/apply`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode }),
    }),

  clearInpaint: (name: string) =>
    request<{ name: string; state: ImageEditState }>(`/api/inpaint/${encodeRelPath(name)}`, {
      method: 'DELETE',
    }),

  caption: (name: string, req: CaptionRequest) =>
    request<{ name: string; caption: string; booru?: string; natural?: string }>(
      `/api/caption/${encodeRelPath(name)}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req),
      },
    ),

  batchCaption: (req: CaptionRequest & { names?: string[] | null; overwrite?: boolean }) =>
    request<{ captioned_count: number; errors: string[]; captions: Record<string, string> }>(
      '/api/caption-batch',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req),
      },
    ),

  batchFindReplace: (
    find: string,
    replace: string,
    case_sensitive = false,
    names?: string[] | null,
  ) =>
    request<{ updated_count: number; captions: Record<string, string> }>('/api/captions/find-replace', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ find, replace, case_sensitive, names: names ?? null }),
    }),

  bulkEditTags: (action: BulkTagAction, tags: string[] = [], names?: string[] | null) =>
    request<{ updated_count: number; captions: Record<string, string> }>('/api/captions/bulk-edit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, tags, names: names ?? null }),
    }),

  bulkTransform: (req: BulkTransformRequest) =>
    request<{ updated_count: number; states: Record<string, ImageEditState> }>(
      '/api/transforms/bulk',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req),
      },
    ),

  getSettings: () => request<AppSettings>('/api/settings'),

  saveSettings: (settings: AppSettings) =>
    request<AppSettings>('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(settings),
    }),

  unloadModels: () =>
    request<{ unloaded: string[]; vram_allocated_mb: number }>('/api/models/unload', {
      method: 'POST',
    }),
};
