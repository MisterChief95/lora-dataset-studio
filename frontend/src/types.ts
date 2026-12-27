export interface CropBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export type UpscalerMode = 'lanczos' | 'spandrel';
export type UpscalePreset = '4x-ultrasharp' | '4x-nmkd-siax' | 'realesrgan-x4plus' | 'custom';
export type ExportMode = 'all' | 'images' | 'tags' | 'masks';

export interface MaskStats {
  mean_weight: number;
  included_fraction: number;
  excluded_fraction: number;
  full_weight_fraction: number;
  zero_weight_fraction: number;
}

export type MatteModel =
  | 'birefnet-general'
  | 'birefnet-portrait'
  | 'isnet-general-use'
  | 'isnet-anime'
  | 'u2net';

/** Background removal (chroma key or model matte) and replacement. */
export interface ChromaKeySettings {
  enabled: boolean;
  source?: 'chroma' | 'model';
  model?: MatteModel;
  key_color: string;
  similarity: number;
  smoothness: number;
  despill: number;
  bg_enabled?: boolean;
  bg_mode: 'transparent' | 'color' | 'image';
  bg_color: string;
  bg_image: string | null;
  bg_blur: number;
  bg_fit: 'cover' | 'contain' | 'stretch';
  bg_scale?: number;
  bg_offset_x?: number;
  bg_offset_y?: number;
  bg_rotate?: number;
  bg_color_adjust?: ColorAdjustments;
}

export interface ColorAdjustments {
  exposure: number;
  contrast: number;
  gamma: number;
  saturation: number;
  temperature: number;
  tint: number;
  highlights: number;
  midtones: number;
  shadows: number;
  apply_to: 'all' | 'foreground';
}

export interface BackgroundItem {
  path: string;
  name: string;
}

export const DEFAULT_COLOR_ADJUST: ColorAdjustments = {
  exposure: 0,
  contrast: 0,
  gamma: 1,
  saturation: 0,
  temperature: 0,
  tint: 0,
  highlights: 0,
  midtones: 0,
  shadows: 0,
  apply_to: 'all',
};

export const DEFAULT_CHROMA_KEY: ChromaKeySettings = {
  enabled: false,
  source: 'chroma',
  model: 'birefnet-general',
  key_color: '#00ff00',
  similarity: 0.28,
  smoothness: 0.1,
  despill: 0.5,
  bg_enabled: false,
  bg_mode: 'color',
  bg_color: '#71717a',
  bg_image: null,
  bg_blur: 0,
  bg_fit: 'cover',
  bg_scale: 1,
  bg_offset_x: 0,
  bg_offset_y: 0,
  bg_rotate: 0,
  bg_color_adjust: { ...DEFAULT_COLOR_ADJUST },
};

export interface ImageEditState {
  crop: CropBox | null;
  rotate90: 0 | 90 | 180 | 270;
  straighten: number;
  flip_h: boolean;
  flip_v: boolean;
  target_mp: number | null;
  round_to: 8 | 16 | 32 | 64;
  upscaler: UpscalerMode;
  upscale_preset: UpscalePreset;
  upscale_model_path: string;
  output_format: 'png' | 'jpg' | 'webp';
  export_stem?: string | null;
  caption: string;
  inpainted_file: string | null;
  mask_file?: string | null;
  matte_file?: string | null;
  mask_feather?: number;
  chroma_key?: ChromaKeySettings;
  color_adjust?: ColorAdjustments;
  exported: boolean;
  exported_file?: string | null;
  exported_mask_file?: string | null;
  excluded: boolean;
}

export interface WorkspaceImage {
  name: string;
  width: number;
  height: number;
  size_bytes: number;
  state: ImageEditState;
}

export interface ProjectRecord {
  name: string;
  workspace_dir: string;
  output_dir: string;
  project_file: string;
  last_opened: string;
  image_count: number;
  exists?: boolean;
}

export interface WorkspaceInfo {
  project_id: string;
  revision: number;
  warnings?: string[];
  project_name: string;
  project_file: string;
  workspace_dir: string;
  output_dir: string;
  orphan_count?: number;
  caption_config?: Partial<CaptionRequest>;
  thumb_size?: number;
  export_auto_rename?: boolean;
  export_prefix?: string;
  export_mask_suffix?: string;
  export_mask_folder?: boolean;
  export_format?: 'png' | 'jpg' | 'webp';
  export_trigger_folders?: string;
  images: WorkspaceImage[];
}

export interface HealthInfo {
  status: string;
  project_id: string | null;
  revision: number;
  undo_label: string | null;
  cuda_available: boolean;
  gpu_name: string | null;
  vram_allocated_mb: number;
  loaded_models: string[];
}

export type EditorTool = 'crop' | 'mask' | 'train-mask' | 'pan' | 'eyedropper' | 'bg-adjust';
export type RightTab = 'transform' | 'color' | 'inpaint' | 'mask' | 'caption';
export type AppView = 'gallery' | 'editor' | 'bulk-transform' | 'bulk-tags' | 'review' | 'training' | 'settings';

export type BulkTagAction = 'add_prefix' | 'add_suffix' | 'remove_tags' | 'strip_banned';

export interface BorderTrimSpec {
  top: number;
  right: number;
  bottom: number;
  left: number;
  unit: 'px' | 'pct';
}

export interface BulkTransformRequest {
  names?: string[] | null;
  rotate_delta?: 0 | 90 | 180 | 270 | null;
  set_rotate90?: 0 | 90 | 180 | 270 | null;
  flip_h?: boolean | null;
  flip_v?: boolean | null;
  straighten?: number | null;
  border_trim?: BorderTrimSpec | null;
  auto_trim_border?: boolean;
  auto_trim_tolerance?: number;
  clear_crop?: boolean;
  copy_crop?: CropBox | null;
  apply_target_mp?: boolean;
  target_mp?: number | null;
  round_to?: 8 | 16 | 32 | 64 | null;
  upscaler?: UpscalerMode | null;
  upscale_preset?: UpscalePreset | null;
  upscale_model_path?: string | null;
  reset_transforms?: boolean;
}

export interface CurationImage {
  name: string;
  width: number;
  height: number;
  sharpness: number;
  excluded: boolean;
}

export interface CurationReport {
  images: CurationImage[];
  /** Groups of look-alike names, the one worth keeping first. */
  duplicates: string[][];
  unreadable: string[];
}

export interface ConsistencyReport {
  /** Cosine similarity per compared image; excluded images are left out. */
  scores: Record<string, number>;
  missing: number;
}

export type ThumbnailFit = 'cover' | 'contain';

export type GenBackend = 'diffusers' | 'comfyui';

export interface AppSettings {
  banned_tags: string[];
  auto_filter_banned: boolean;
  default_target_mp: number | null;
  default_round_to: 8 | 16 | 32 | 64;
  default_output_format: 'png' | 'jpg' | 'webp';
  default_upscaler: UpscalerMode;
  default_mask_suffix?: string;
  ui_font_scale: number;
  thumbnail_fit: ThumbnailFit;
  gen_backend: GenBackend;
  comfyui_url: string;
  sdxl_model: string;
  comfyui_sdxl_checkpoint: string;
  comfyui_inpaint_workflow: string;
  qwen_model: string;
  qwen_lora: string;
  comfyui_qwen_unet: string;
  comfyui_qwen_clip: string;
  comfyui_qwen_vae: string;
  comfyui_qwen_lora: string;
  comfyui_edit_workflow: string;
  qwen_pe_model: string;
  comfyui_pe_clip: string;
  comfyui_pe_workflow: string;
  recent_projects?: ProjectRecord[];
}

export interface MaskStroke {
  points: number[]; // Normalized [0..1] in post-orientation image space: [x0, y0, x1, y1, ...]
  size: number;     // Brush diameter in natural image pixels
  eraser: boolean;
}

export type InpaintMethod = 'opencv_telea' | 'opencv_ns' | 'lama' | 'sdxl';
/** The Inpaint tab's choices; Qwen editing has its own endpoint. */
export type PanelMethod = InpaintMethod | 'qwen';

export type CaptionMode = 'booru' | 'natural' | 'combined';
export type CaptionWriteMode = 'replace' | 'append_line' | 'append_comma';
export type BooruModel =
  | 'pixai_v1'
  | 'pixai_v09'
  | 'joytag'
  | 'wd14_eva02'
  | 'wd14_vit_large'
  | 'wd14_swinv2'
  | 'wd14_convnext';
export type NaturalModel = 'florence2_large' | 'florence2_base' | 'joycaption' | 'blip2';
export type FlorenceTask = '<CAPTION>' | '<DETAILED_CAPTION>' | '<MORE_DETAILED_CAPTION>';

export type MaskFill = 'gray' | 'black' | 'white' | 'blur' | 'off';

export interface CaptionRequest {
  mode: CaptionMode;
  booru_model: BooruModel;
  natural_model: NaturalModel;
  florence_task: FlorenceTask;
  threshold: number;
  replace_underscores: boolean;
  prefix: string;
  suffix: string;
  use_edited: boolean;
  mask_fill: MaskFill;
  write_mode: CaptionWriteMode;
}

export const DEFAULT_EDIT_STATE: ImageEditState = {
  crop: null,
  rotate90: 0,
  straighten: 0,
  flip_h: false,
  flip_v: false,
  target_mp: 1.0,
  round_to: 64,
  upscaler: 'lanczos',
  upscale_preset: '4x-ultrasharp',
  upscale_model_path: '',
  output_format: 'png',
  export_stem: null,
  caption: '',
  inpainted_file: null,
  mask_file: null,
  matte_file: null,
  mask_feather: 0,
  chroma_key: { ...DEFAULT_CHROMA_KEY },
  color_adjust: { ...DEFAULT_COLOR_ADJUST },
  exported: false,
  exported_file: null,
  exported_mask_file: null,
  excluded: false,
};

export type JobStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled';

export interface Job {
  id: string;
  kind: string;
  title: string;
  status: JobStatus;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  error: string | null;
  progress: {
    step?: number;
    total?: number;
    stage?: string;
    epoch?: number;
    epochs?: number;
    loss?: number;
    paused?: boolean;
  };
  cancelling: boolean;
}

export interface JobLogLine {
  seq: number;
  text: string;
  /** A progress bar update: the next line replaces it */
  transient: boolean;
}

export type ModelField =
  | 'dit'
  | 'vae'
  | 'text_encoder'
  | 'training_adapter'
  | 'speed_lora'
  | 'preview_checkpoint';

export type Optimizer =
  | 'adamw8bit'
  | 'adamw'
  | 'automagic3'
  | 'automagic4'
  | 'prodigy'
  | 'prodigyplus'
  | 'muon';

export interface TrainingPreset {
  family: string;
  rank: number;
  alpha: number;
  learning_rate: number;
  optimizer: Optimizer;
  adaptive_lr_min: number | null;
  adaptive_lr_max: number | null;
  epochs: number;
  save_every: number;
  resolution: number;
  batch_size: number;
  num_repeats: number;
  enable_bucket: boolean;
  bucket_no_upscale: boolean;
  ema_decay: number;
  masked_training: boolean;
  mask_floor: number;
  seed: number;
}

export interface NamedPreset {
  name: string;
  preset: TrainingPreset;
  builtin: boolean;
}

export interface TrainingConfig {
  fizgig_dir: string;
  fizgig_python: string;
  models: Record<string, Partial<Record<ModelField, string>>>;
}

export interface TrainingSetup {
  config: TrainingConfig;
  /** The Python that will run Fizgig; empty if none was found */
  python: string;
  families: Record<string, { label: string; required: ModelField[]; optional: ModelField[] }>;
}

export interface TrainingRequest {
  name: string;
  preset: TrainingPreset;
  sample_prompts: string[];
  sample_every: number;
}

export interface TrainingRun {
  run: string;
  name: string;
  family: string;
  created: number;
  folder: string;
  loras: string[];
  samples: string[];
  resumable: boolean;
  job: Job | null;
}
