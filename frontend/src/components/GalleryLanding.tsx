import { useMemo, useState } from 'react';
import {
  CheckCircle2,
  Clock,
  Contrast,
  Crop,
  Download,
  Eye,
  EyeOff,
  FileJson,
  FolderOpen,
  FolderPlus,
  RefreshCw,
  Search,
  Sparkles,
  Tag,
  X,
} from 'lucide-react';
import { api } from '../api';
import type { ExportMode, ProjectRecord, ThumbnailFit, WorkspaceImage } from '../types';
import { InlineExportName } from './InlineExportName';
import { ThumbnailSizeSlider } from './ThumbnailSizeSlider';

type StatusFilter =
  | 'all'
  | 'tagged'
  | 'untagged'
  | 'cropped'
  | 'inpainted'
  | 'masked'
  | 'unmasked'
  | 'exported'
  | 'excluded';

interface GalleryLandingProps {
  projectName: string | null;
  workspaceDir: string | null;
  outputDir: string | null;
  images: WorkspaceImage[];
  cacheKeys: Record<string, number>;
  recentProjects: ProjectRecord[];
  thumbSize: number;
  thumbFit: ThumbnailFit;
  onThumbSizeChange: (size: number) => void;
  exporting: boolean;
  opening: boolean;
  onOpenImage: (name: string) => void;
  onToggleExclude: (name: string) => void;
  onRenameImage: (name: string, exportStem: string | null) => void;
  onRescanWorkspace: () => void;
  onExportAll: (mode: ExportMode) => void;
  exportAutoRename: boolean;
  exportPrefix: string;
  exportMaskSuffix: string;
  exportFormat: 'png' | 'jpg' | 'webp';
  onExportFormatChange: (format: 'png' | 'jpg' | 'webp') => void;
  onExportRenameChange: (autoRename: boolean, prefix: string) => void;
  onExportMaskSuffixChange: (suffix: string) => void;
  onCreateOrOpenProject: (workspaceDir: string, outputDir?: string, projectName?: string) => void;
  onOpenRecentProject: (project: ProjectRecord) => void;
  onOpenProjectFile: (projectFile: string) => void;
  onRemoveRecentProject: (projectFile: string, deleteFiles: boolean) => void;
  onCloseProject: () => void;
  orphanCount: number;
  onPruneOrphans: () => Promise<void>;
}

function formatDate(iso: string): string {
  try {
    return new Date(iso).toLocaleDateString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return '';
  }
}

export function GalleryLanding({
  projectName,
  workspaceDir,
  outputDir,
  images,
  cacheKeys,
  recentProjects,
  thumbSize,
  thumbFit,
  onThumbSizeChange,
  exporting,
  opening,
  onOpenImage,
  onToggleExclude,
  onRenameImage,
  onRescanWorkspace,
  onExportAll,
  exportAutoRename,
  exportPrefix,
  exportMaskSuffix,
  exportFormat,
  onExportFormatChange,
  onExportRenameChange,
  onExportMaskSuffixChange,
  onCreateOrOpenProject,
  onOpenRecentProject,
  onOpenProjectFile,
  onRemoveRecentProject,
  onCloseProject,
  orphanCount,
  onPruneOrphans,
}: GalleryLandingProps) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<StatusFilter>('all');
  const [folderFilter, setFolderFilter] = useState<string>('__all__');
  const [pruningOrphans, setPruningOrphans] = useState(false);

  const folderOf = (name: string) =>
    name.includes('/') ? name.slice(0, name.lastIndexOf('/')) : '(root)';

  const folders = useMemo(() => {
    const set = new Set<string>();
    for (const img of images) set.add(folderOf(img.name));
    return Array.from(set).sort();
  }, [images]);

  const hasSubfolders = folders.some((f) => f !== '(root)');

  const folderScoped = useMemo(
    () =>
      folderFilter === '__all__'
        ? images
        : images.filter((img) => folderOf(img.name) === folderFilter),
    [images, folderFilter],
  );

  // Projects Home form state
  const [newProjName, setNewProjName] = useState('');
  const [newWsDir, setNewWsDir] = useState('');
  const [newOutDir, setNewOutDir] = useState('');
  const [projFileInput, setProjFileInput] = useState('');
  const [pendingRemove, setPendingRemove] = useState<ProjectRecord | null>(null);
  const [deleteProjectFiles, setDeleteProjectFiles] = useState(false);
  const [picking, setPicking] = useState(false);

  const handleBrowseFolder = async (
    target: 'source' | 'output',
    title: string,
    initialDir: string,
  ) => {
    setPicking(true);
    try {
      const res = await api.pickFolder(title, initialDir || undefined);
      if (res.path) {
        if (target === 'source') setNewWsDir(res.path);
        else setNewOutDir(res.path);
      }
    } finally {
      setPicking(false);
    }
  };

  const handleBrowseProjectFile = async () => {
    setPicking(true);
    try {
      const res = await api.pickProjectFile('Select project.loraproj.json', projFileInput || undefined);
      if (res.path) setProjFileInput(res.path);
    } finally {
      setPicking(false);
    }
  };

  const counts = useMemo(() => {
    let tagged = 0;
    let cropped = 0;
    let inpainted = 0;
    let masked = 0;
    let exported = 0;
    let excluded = 0;
    for (const img of folderScoped) {
      if (img.state.excluded) {
        excluded++;
        continue;
      }
      if (img.state.caption.trim()) tagged++;
      if (img.state.crop !== null) cropped++;
      if (img.state.inpainted_file) inpainted++;
      if (img.state.mask_file) masked++;
      if (img.state.exported) exported++;
    }
    const active = folderScoped.length - excluded;
    return {
      all: folderScoped.length,
      tagged,
      untagged: active - tagged,
      cropped,
      inpainted,
      masked,
      unmasked: active - masked,
      exported,
      excluded,
    };
  }, [folderScoped]);

  // Images in one folder that would export under one name, e.g. a.jpg and a.png
  const nameClashes = useMemo(() => {
    const groups = new Map<string, string[]>();
    for (const img of images) {
      if (img.state.excluded) continue;
      const dir = img.name.slice(0, img.name.lastIndexOf('/') + 1);
      // Same cleanup as sanitize_export_stem in backend/image_ops.py
      const custom = img.state.export_stem?.replace(/[\\/:*?"<>|]+/g, '_').replace(/^[. \t\r\n]+|[. \t\r\n]+$/g, '');
      const stem = custom || img.name.slice(dir.length).replace(/\.[^.]*$/, '');
      const key = (dir + stem).toLowerCase();
      groups.set(key, [...(groups.get(key) ?? []), img.name]);
    }
    return [...groups.values()].filter((names) => names.length > 1);
  }, [images]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return folderScoped.filter((img) => {
      const hasTags = img.state.caption.trim().length > 0;
      const isCropped = img.state.crop !== null;
      const isInpainted = Boolean(img.state.inpainted_file);
      const isMasked = Boolean(img.state.mask_file);
      const isExported = img.state.exported;
      const isExcluded = img.state.excluded;

      if (filter === 'excluded') {
        if (!isExcluded) return false;
      } else {
        if (filter === 'tagged' && (!hasTags || isExcluded)) return false;
        if (filter === 'untagged' && (hasTags || isExcluded)) return false;
        if (filter === 'cropped' && (!isCropped || isExcluded)) return false;
        if (filter === 'inpainted' && (!isInpainted || isExcluded)) return false;
        if (filter === 'masked' && (!isMasked || isExcluded)) return false;
        if (filter === 'unmasked' && (isMasked || isExcluded)) return false;
        if (filter === 'exported' && (!isExported || isExcluded)) return false;
      }

      if (!q) return true;
      return (
        img.name.toLowerCase().includes(q) ||
        img.state.caption.toLowerCase().includes(q)
      );
    });
  }, [folderScoped, query, filter]);

  // No project loaded -> Projects Home
  if (!workspaceDir) {
    return (
      <div className="flex-1 overflow-y-auto bg-zinc-950 p-6">
        <div className="max-w-4xl mx-auto space-y-6 text-xs">
          <div className="space-y-1">
            <h1 className="text-lg font-semibold text-zinc-100">Projects</h1>
            <p className="text-zinc-400">
              Reopen a recent dataset project, start from a folder, or load a saved{' '}
              <code className="text-zinc-300">.loraproj.json</code> file.
            </p>
          </div>

          {/* Recent Projects */}
          <section className="space-y-2.5">
            <h2 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              Recent Projects ({recentProjects.length})
            </h2>
            {recentProjects.length === 0 ? (
              <div className="rounded-xl border border-dashed border-zinc-800 bg-zinc-900/30 p-6 text-center text-zinc-500">
                No recent projects yet. Open a dataset folder below to create your first project.
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {recentProjects.map((proj) => (
                  <div
                    key={proj.project_file}
                    className="group relative rounded-xl border border-zinc-800 bg-zinc-900/70 hover:border-indigo-500/70 p-3.5 transition-all flex flex-col justify-between gap-2.5"
                  >
                    <button
                      onClick={() => {
                        setDeleteProjectFiles(false);
                        setPendingRemove(proj);
                      }}
                      title="Remove project"
                      className="absolute top-2.5 right-2.5 p-1 rounded text-zinc-600 hover:text-zinc-200 hover:bg-zinc-800"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>

                    <div className="pr-6 space-y-1">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-semibold text-zinc-100 truncate">
                          {proj.name}
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-zinc-800 text-[10px] text-zinc-300 font-mono shrink-0">
                          {proj.image_count} imgs
                        </span>
                        {proj.exists === false && (
                          <span className="px-1.5 py-0.5 rounded bg-red-500/15 text-red-300 text-[10px] shrink-0">
                            Missing folder
                          </span>
                        )}
                      </div>
                      <div className="text-[11px] text-zinc-400 truncate" title={proj.workspace_dir}>
                        Src: {proj.workspace_dir}
                      </div>
                      <div className="text-[11px] text-zinc-500 truncate" title={proj.output_dir}>
                        Out: {proj.output_dir}
                      </div>
                    </div>

                    <div className="flex items-center justify-between pt-1 border-t border-zinc-800/70">
                      <span className="flex items-center gap-1 text-[10px] text-zinc-500">
                        <Clock className="w-3 h-3" />
                        {formatDate(proj.last_opened)}
                      </span>
                      <button
                        disabled={opening || proj.exists === false}
                        onClick={() => onOpenRecentProject(proj)}
                        className="px-3 py-1 rounded-md bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white font-medium"
                      >
                        Open Project
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>

          {/* New Project & Open Project File */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (newWsDir.trim()) {
                  onCreateOrOpenProject(
                    newWsDir.trim(),
                    newOutDir.trim() || undefined,
                    newProjName.trim() || undefined,
                  );
                }
              }}
              className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-4 space-y-3"
            >
              <h2 className="text-sm font-semibold text-zinc-200 flex items-center gap-1.5">
                <FolderPlus className="w-4 h-4 text-indigo-400" />
                New / Open Dataset Folder
              </h2>
              <input
                type="text"
                value={newProjName}
                onChange={(e) => setNewProjName(e.target.value)}
                placeholder="Project name (optional, defaults to folder name)"
                className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2.5 py-1.5 text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500"
              />
              <div className="flex gap-1.5">
                <input
                  type="text"
                  value={newWsDir}
                  onChange={(e) => setNewWsDir(e.target.value)}
                  placeholder="Source images folder (e.g. G:\datasets\character)"
                  className="flex-1 min-w-0 bg-zinc-950 border border-zinc-700 rounded-md px-2.5 py-1.5 text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-indigo-500"
                />
                <button
                  type="button"
                  disabled={picking}
                  onClick={() => handleBrowseFolder('source', 'Select Source Images Folder', newWsDir)}
                  className="px-2.5 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 font-medium shrink-0"
                  title="Browse for source images folder"
                >
                  Browse...
                </button>
              </div>
              <div className="flex gap-1.5">
                <input
                  type="text"
                  value={newOutDir}
                  onChange={(e) => setNewOutDir(e.target.value)}
                  placeholder="Output folder (optional, default: <source>/output)"
                  className="flex-1 min-w-0 bg-zinc-950 border border-zinc-800 rounded-md px-2.5 py-1.5 text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-indigo-500"
                />
                <button
                  type="button"
                  disabled={picking}
                  onClick={() => handleBrowseFolder('output', 'Select Output Folder', newOutDir || newWsDir)}
                  className="px-2.5 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 font-medium shrink-0"
                  title="Browse for output folder"
                >
                  Browse...
                </button>
              </div>
              <button
                type="submit"
                disabled={opening || !newWsDir.trim()}
                className="w-full flex items-center justify-center gap-1.5 py-2 rounded-md bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white font-semibold"
              >
                <FolderOpen className="w-3.5 h-3.5" />
                {opening ? 'Opening...' : 'Open Folder as Project'}
              </button>
            </form>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (projFileInput.trim()) onOpenProjectFile(projFileInput.trim());
              }}
              className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-4 flex flex-col justify-between gap-3"
            >
              <div className="space-y-3">
                <h2 className="text-sm font-semibold text-zinc-200 flex items-center gap-1.5">
                  <FileJson className="w-4 h-4 text-emerald-400" />
                  Load Project File
                </h2>
                <p className="text-[11px] text-zinc-400 leading-relaxed">
                  Every workspace automatically saves a lightweight{' '}
                  <code className="text-zinc-300">project.loraproj.json</code> in its output folder.
                  Paste its path here to resume prior work.
                </p>
                <div className="flex gap-1.5">
                  <input
                    type="text"
                    value={projFileInput}
                    onChange={(e) => setProjFileInput(e.target.value)}
                    placeholder="Path to project.loraproj.json"
                    className="flex-1 min-w-0 bg-zinc-950 border border-zinc-700 rounded-md px-2.5 py-1.5 text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-indigo-500"
                  />
                  <button
                    type="button"
                    disabled={picking}
                    onClick={handleBrowseProjectFile}
                    className="px-2.5 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 font-medium shrink-0"
                    title="Browse for project.loraproj.json"
                  >
                    Browse...
                  </button>
                </div>
              </div>
              <button
                type="submit"
                disabled={opening || !projFileInput.trim()}
                className="w-full flex items-center justify-center gap-1.5 py-2 rounded-md bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-100 font-semibold"
              >
                <FileJson className="w-3.5 h-3.5 text-emerald-400" />
                Load .loraproj.json
              </button>
            </form>
          </div>
        </div>

        {/* Remove Project Confirmation Modal */}
        {pendingRemove && (
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4"
            onClick={() => setPendingRemove(null)}
          >
            <div
              className="w-full max-w-md rounded-xl border border-zinc-700 bg-zinc-900 p-5 shadow-2xl space-y-4 text-xs"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="space-y-1">
                <h3 className="text-sm font-semibold text-zinc-100">
                  Remove &ldquo;{pendingRemove.name}&rdquo;?
                </h3>
                <p className="text-zinc-400 leading-relaxed">
                  This removes the project from your recent projects list.
                </p>
              </div>

              <label className="flex items-start gap-2.5 p-3 rounded-lg border border-zinc-800 bg-zinc-950/70 cursor-pointer hover:border-zinc-700">
                <input
                  type="checkbox"
                  checked={deleteProjectFiles}
                  onChange={(e) => setDeleteProjectFiles(e.target.checked)}
                  className="mt-0.5 accent-red-500"
                />
                <div className="space-y-1">
                  <span className="font-medium text-zinc-200 block">
                    Also delete app-specific project files
                  </span>
                  <span className="text-[11px] text-zinc-400 block leading-relaxed">
                    Removes <code className="text-zinc-300">project.loraproj.json</code>,{' '}
                    <code className="text-zinc-300">.studio_manifest.json</code>,{' '}
                    <code className="text-zinc-300">.thumb_cache/</code>,{' '}
                    <code className="text-zinc-300">.inpaint_cache/</code>,{' '}
                    <code className="text-zinc-300">.mask_cache/</code>, and{' '}
                    <code className="text-zinc-300">.bg_cache/</code> from{' '}
                    <span className="font-mono text-zinc-300 break-all">{pendingRemove.output_dir}</span>.
                  </span>
                </div>
              </label>

              <p className="text-[11px] text-zinc-500">
                Source images and exported images/captions are never deleted.
              </p>

              <div className="flex items-center justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => setPendingRemove(null)}
                  className="px-3 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-200 font-medium"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const target = pendingRemove.project_file;
                    const shouldDelete = deleteProjectFiles;
                    setPendingRemove(null);
                    setDeleteProjectFiles(false);
                    onRemoveRecentProject(target, shouldDelete);
                  }}
                  className={`px-3 py-1.5 rounded-md text-white font-semibold ${
                    deleteProjectFiles
                      ? 'bg-red-600 hover:bg-red-500'
                      : 'bg-indigo-600 hover:bg-indigo-500'
                  }`}
                >
                  {deleteProjectFiles ? 'Remove & Delete Files' : 'Remove Project'}
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="flex-1 flex flex-col min-h-0 bg-zinc-950">
      {/* Toolbar */}
      <div className="px-5 py-3 border-b border-zinc-800/80 bg-zinc-900/50 flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-2 pr-2 border-r border-zinc-800">
          <span className="text-xs font-semibold text-zinc-100 max-w-[160px] truncate" title={projectName ?? ''}>
            {projectName || 'Project'}
          </span>
          <button
            onClick={onRescanWorkspace}
            disabled={opening}
            className="flex items-center gap-1 px-2 py-0.5 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-[11px] text-zinc-300"
            title="Rescan folder for newly added or removed images"
          >
            <RefreshCw className={`w-3 h-3 ${opening ? 'animate-spin' : ''}`} />
            Rescan
          </button>
          <button
            onClick={onCloseProject}
            className="px-2 py-0.5 rounded bg-zinc-800 hover:bg-zinc-700 text-[11px] text-zinc-300"
            title="Return to Projects Home"
          >
            Switch
          </button>
        </div>

        <div className="relative w-56">
          <Search className="w-3.5 h-3.5 text-zinc-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search filename or tags..."
            className="w-full bg-zinc-950 border border-zinc-800 rounded-md pl-8 pr-2.5 py-1.5 text-xs text-zinc-200 placeholder:text-zinc-500 focus:outline-none focus:border-indigo-500"
          />
        </div>

        {hasSubfolders && (
          <select
            value={folderFilter}
            onChange={(e) => setFolderFilter(e.target.value)}
            title="Filter by subfolder"
            className="bg-zinc-950 border border-zinc-800 rounded-md px-2.5 py-1.5 text-xs text-zinc-200 focus:outline-none focus:border-indigo-500 max-w-[200px]"
          >
            <option value="__all__">All folders ({folders.length})</option>
            {folders.map((f) => (
              <option key={f} value={f}>
                {f}
              </option>
            ))}
          </select>
        )}

        {/* Filter pills */}
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          {(
            [
              { id: 'all', label: 'All', count: counts.all },
              { id: 'tagged', label: 'Tags', count: counts.tagged },
              { id: 'untagged', label: 'No Tags', count: counts.untagged },
              { id: 'cropped', label: 'Cropped', count: counts.cropped },
              { id: 'inpainted', label: 'Inpainted', count: counts.inpainted },
              { id: 'masked', label: 'Masked', count: counts.masked },
              { id: 'unmasked', label: 'Unmasked', count: counts.unmasked },
              { id: 'exported', label: 'Exported', count: counts.exported },
              { id: 'excluded', label: 'Excluded', count: counts.excluded },
            ] as { id: StatusFilter; label: string; count: number }[]
          ).map((f) => (
            <button
              key={f.id}
              onClick={() => setFilter(f.id)}
              className={`px-2.5 py-1 rounded-full text-[11px] font-medium transition-colors ${
                filter === f.id
                  ? 'bg-indigo-600 text-white'
                  : 'bg-zinc-800/90 text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800'
              }`}
            >
              {f.label} <span className="opacity-75 ml-0.5">{f.count}</span>
            </button>
          ))}
        </div>

        <div className="ml-auto flex items-center gap-2">
          <ThumbnailSizeSlider value={thumbSize} onChange={onThumbSizeChange} />
          <div className="flex items-center gap-1.5 bg-zinc-900 border border-zinc-800 rounded-md px-2 py-1">
            <label
              className="flex items-center gap-1.5 text-[11px] text-zinc-300 cursor-pointer select-none"
              title="Auto-rename exported files sequentially (e.g. prefix_001.png)"
            >
              <input
                type="checkbox"
                checked={exportAutoRename}
                onChange={(e) => onExportRenameChange(e.target.checked, exportPrefix)}
                className="accent-emerald-500"
              />
              Auto-number
            </label>
            {exportAutoRename && (
              <input
                type="text"
                value={exportPrefix}
                onChange={(e) => onExportRenameChange(true, e.target.value)}
                placeholder="prefix"
                aria-label="Export filename prefix"
                className="w-24 bg-zinc-950 border border-zinc-800 rounded px-1.5 py-0.5 text-[11px] text-zinc-200 placeholder-zinc-600 focus:outline-none focus:border-emerald-500"
              />
            )}
          </div>
          <label
            className="flex items-center gap-1.5 bg-zinc-900 border border-zinc-800 rounded-md px-2 py-1 text-[11px] text-zinc-400"
            title="Image format for every export in this project"
          >
            <span className="shrink-0">Format</span>
            <select
              value={exportFormat}
              onChange={(e) => onExportFormatChange(e.target.value as 'png' | 'jpg' | 'webp')}
              className="bg-zinc-950 border border-zinc-800 rounded px-1 py-0.5 text-[11px] text-zinc-200 uppercase"
            >
              <option value="png">PNG</option>
              <option value="jpg">JPG</option>
              <option value="webp">WEBP</option>
            </select>
          </label>
          <label
            className="flex items-center gap-1.5 bg-zinc-900 border border-zinc-800 rounded-md px-2 py-1 text-[11px] text-zinc-400"
            title="Filename suffix for exported training masks (e.g. 001_mask.png)"
          >
            <span className="shrink-0">Mask suffix</span>
            <input
              type="text"
              value={exportMaskSuffix}
              onChange={(e) => onExportMaskSuffixChange(e.target.value)}
              placeholder="_mask"
              aria-label="Mask filename suffix"
              className="w-16 bg-zinc-950 border border-zinc-800 rounded px-1.5 py-0.5 font-mono text-[11px] text-zinc-200 placeholder-zinc-600 focus:outline-none focus:border-rose-500"
            />
          </label>
          <div className="inline-flex items-center rounded-md overflow-hidden border border-emerald-700/70 divide-x divide-emerald-800/80">
            <button
              onClick={() => onExportAll('all')}
              disabled={exporting}
              title="Export processed images, .txt tags, and training masks"
              className="flex items-center gap-1.5 px-3 py-1.5 bg-emerald-700 hover:bg-emerald-600 disabled:opacity-50 text-xs font-semibold text-white"
            >
              <Download className="w-3.5 h-3.5" />
              {exporting ? 'Exporting...' : 'Export All'}
            </button>
            <button
              onClick={() => onExportAll('images')}
              disabled={exporting}
              title="Export processed images and training masks (skip .txt tags)"
              className="px-2.5 py-1.5 bg-zinc-900 hover:bg-zinc-800 disabled:opacity-50 text-xs font-medium text-emerald-300"
            >
              Images
            </button>
            <button
              onClick={() => onExportAll('masks')}
              disabled={exporting}
              title="Export only training mask PNGs"
              className="px-2.5 py-1.5 bg-zinc-900 hover:bg-zinc-800 disabled:opacity-50 text-xs font-medium text-rose-300"
            >
              Masks
            </button>
            <button
              onClick={() => onExportAll('tags')}
              disabled={exporting}
              title="Export only .txt tags (skip image processing)"
              className="px-2.5 py-1.5 bg-zinc-900 hover:bg-zinc-800 disabled:opacity-50 text-xs font-medium text-emerald-300"
            >
              Tags
            </button>
          </div>
        </div>
      </div>

      {nameClashes.length > 0 && (
        <div role="alert" className="px-5 py-2 bg-amber-950/50 border-b border-amber-800/60 text-xs text-amber-200">
          <strong>Images share an export name:</strong>{' '}
          {nameClashes
            .slice(0, 3)
            .map((names) => names.join(' + '))
            .join('; ')}
          {nameClashes.length > 3 && ` and ${nameClashes.length - 3} more`}. Extra copies export with their
          extension added (e.g. a_png). To fix, exclude or delete one, or rename it under its thumbnail (the source
          file is not changed).
          {exportAutoRename && ' Auto-number avoids this for batch exports, but not single-image export.'}
        </div>
      )}

      {orphanCount > 0 && (
        <div className="px-5 py-2 bg-amber-950/50 border-b border-amber-800/60 flex flex-wrap items-center justify-between gap-2 text-xs text-amber-200">
          <span>
            {orphanCount} deleted source {orphanCount === 1 ? 'file still has' : 'files still have'}{' '}
            leftover project data (manifest, inpaint cache, or exports).
          </span>
          <button
            disabled={pruningOrphans}
            onClick={async () => {
              setPruningOrphans(true);
              try {
                await onPruneOrphans();
              } finally {
                setPruningOrphans(false);
              }
            }}
            className="px-2.5 py-1 rounded-md bg-amber-600 hover:bg-amber-500 disabled:opacity-50 text-white font-semibold text-[11px]"
          >
            {pruningOrphans ? 'Pruning...' : 'Prune Deleted Data'}
          </button>
        </div>
      )}

      {/* Thumbnail Grid */}
      <div className="flex-1 overflow-y-auto p-5">
        <div
          className="grid gap-4"
          style={{ gridTemplateColumns: `repeat(auto-fill, minmax(${thumbSize}px, 1fr))` }}
        >
          {filtered.map((img) => {
            const hasTags = img.state.caption.trim().length > 0;
            const isCropped = img.state.crop !== null;
            const isInpainted = Boolean(img.state.inpainted_file);
            const isMasked = Boolean(img.state.mask_file);
            const isExported = img.state.exported;
            const isExcluded = img.state.excluded;

            return (
              <div
                key={img.name}
                onClick={() => onOpenImage(img.name)}
                className={`group cursor-pointer text-left rounded-xl overflow-hidden border transition-all flex flex-col ${
                  isExcluded
                    ? 'border-red-900/60 bg-zinc-900/40 opacity-55 hover:opacity-85'
                    : 'border-zinc-800 bg-zinc-900/70 hover:border-indigo-500/80 hover:ring-2 hover:ring-indigo-500/20'
                }`}
              >
                <div className="aspect-square bg-zinc-950 overflow-hidden relative">
                  <img
                    src={api.thumbnailUrl(img.name, cacheKeys[img.name] ?? 0)}
                    alt={img.name}
                    loading="lazy"
                    className={`w-full h-full ${
                      thumbFit === 'contain' ? 'object-contain' : 'object-cover'
                    } group-hover:scale-[1.03] transition-transform duration-200 ${
                      isExcluded ? 'grayscale' : ''
                    }`}
                  />
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onToggleExclude(img.name);
                    }}
                    title={isExcluded ? 'Restore to dataset' : 'Exclude from dataset'}
                    className={`absolute top-2 left-2 p-1 rounded-md shadow transition-opacity ${
                      isExcluded
                        ? 'bg-red-600 text-white opacity-100'
                        : 'bg-zinc-950/75 hover:bg-red-600 text-zinc-300 hover:text-white opacity-0 group-hover:opacity-100'
                    }`}
                  >
                    {isExcluded ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                  </button>
                  {isExcluded ? (
                    <span className="absolute top-2 right-2 flex items-center gap-1 px-1.5 py-0.5 rounded-full bg-red-700/90 text-[10px] font-semibold text-white shadow">
                      Excluded
                    </span>
                  ) : (
                    isExported && (
                      <span
                        title="Exported"
                        className="absolute top-2 right-2 flex items-center gap-1 px-1.5 py-0.5 rounded-full bg-emerald-600/90 text-[10px] font-semibold text-white shadow"
                      >
                        <CheckCircle2 className="w-3 h-3" /> Exported
                      </span>
                    )
                  )}
                </div>

                <div className="p-2.5 space-y-2 flex-1 flex flex-col justify-between">
                  <div>
                    <InlineExportName
                      sourceName={img.name}
                      exportStem={img.state.export_stem}
                      outputFormat={exportFormat}
                      excluded={isExcluded}
                      onCommit={(nextStem) => onRenameImage(img.name, nextStem)}
                    />
                    {img.state.export_stem && (
                      <div className="text-[10px] text-zinc-500 truncate" title={img.name}>
                        src: {img.name}
                      </div>
                    )}
                    <div className="text-[10px] text-zinc-500 mt-0.5">
                      {img.width}×{img.height}
                    </div>
                  </div>

                  {/* Status Chips */}
                  <div className="flex flex-wrap gap-1 pt-0.5">
                    <span
                      className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-medium border ${
                        hasTags
                          ? 'bg-sky-500/15 text-sky-300 border-sky-500/30'
                          : 'bg-zinc-900 text-zinc-600 border-zinc-800'
                      }`}
                    >
                      <Tag className="w-2.5 h-2.5" /> Tags
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-medium border ${
                        isCropped
                          ? 'bg-amber-500/15 text-amber-300 border-amber-500/30'
                          : 'bg-zinc-900 text-zinc-600 border-zinc-800'
                      }`}
                    >
                      <Crop className="w-2.5 h-2.5" /> Cropped
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-medium border ${
                        isInpainted
                          ? 'bg-violet-500/15 text-violet-300 border-violet-500/30'
                          : 'bg-zinc-900 text-zinc-600 border-zinc-800'
                      }`}
                    >
                      <Sparkles className="w-2.5 h-2.5" /> Inpaint
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-medium border ${
                        isMasked
                          ? 'bg-rose-500/15 text-rose-300 border-rose-500/30'
                          : 'bg-zinc-900 text-zinc-600 border-zinc-800'
                      }`}
                    >
                      <Contrast className="w-2.5 h-2.5" /> Mask
                    </span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>

        {filtered.length === 0 && (
          <div className="text-center py-16 text-xs text-zinc-500">
            {images.length === 0
              ? 'No supported images found in this folder.'
              : 'No images match the current filter.'}
          </div>
        )}
      </div>

      {outputDir && (
        <div className="px-5 py-1.5 border-t border-zinc-800/60 bg-zinc-900/30 text-[11px] text-zinc-500 flex justify-between">
          <span>Click any thumbnail to open the single-image editor</span>
          <span className="truncate ml-4">Output: {outputDir}</span>
        </div>
      )}
    </div>
  );
}
