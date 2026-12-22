import { useMemo, useState } from 'react';
import type { WorkspaceImage } from './types';

export type Status = 'captioned' | 'masked' | 'inpainted' | 'cropped' | 'exported' | 'excluded';

export interface ImageFilter {
  query: string;
  folder: string | null; // null = all folders
  status: Partial<Record<Status, 'only' | 'not'>>; // absent = any
  tag?: string | null; // whole-tag match, unlike `query`
}

export const DEFAULT_IMAGE_FILTER: ImageFilter = {
  query: '',
  folder: null,
  status: { excluded: 'not' },
};

export const folderOf = (name: string) =>
  name.includes('/') ? name.slice(0, name.lastIndexOf('/')) : '(root)';

// Same folding as the backend's normalize_tag_key
export const tagKey = (tag: string) => tag.toLowerCase().replace(/_/g, ' ').split(/\s+/).filter(Boolean).join(' ');

export const tagsOf = (caption: string) =>
  caption
    .split(/[\n,]/)
    .map((t) => t.trim())
    .filter(Boolean);

export const statusOf = (img: WorkspaceImage): Record<Status, boolean> => ({
  captioned: img.state.caption.trim().length > 0,
  masked: Boolean(img.state.mask_file),
  inpainted: Boolean(img.state.inpainted_file),
  cropped: img.state.crop !== null,
  exported: img.state.exported,
  excluded: img.state.excluded,
});

// A rescan can remove the chosen folder; fall back to all folders then.
export const activeFolder = (images: WorkspaceImage[], folder: string | null) =>
  images.some((i) => folderOf(i.name) === folder) ? folder : null;

/** Every chip set to 'only' or 'not' must match. `pinnedName` is always listed, so
 *  editing the open image in the editor never makes it vanish before you move on. */
export function filterImages(
  images: WorkspaceImage[],
  { query, folder, status, tag }: ImageFilter,
  pinnedName: string | null = null,
) {
  const q = query.trim().toLowerCase();
  const inFolder = activeFolder(images, folder);
  return images.filter((img) => {
    if (img.name === pinnedName) return true;
    const has = statusOf(img);
    return (
      (inFolder === null || folderOf(img.name) === inFolder) &&
      (Object.keys(status) as Status[]).every(
        (id) => !status[id] || has[id] === (status[id] === 'only'),
      ) &&
      (!tag || tagsOf(img.state.caption).some((t) => tagKey(t) === tagKey(tag))) &&
      (!q ||
        img.name.toLowerCase().includes(q) ||
        img.state.caption.toLowerCase().includes(q))
    );
  });
}

export function isFiltered(images: WorkspaceImage[], { query, folder, status, tag }: ImageFilter) {
  const set = Object.entries(status).filter(([, mode]) => mode);
  return (
    query.trim() !== '' ||
    Boolean(tag) ||
    activeFolder(images, folder) !== null ||
    set.length !== 1 ||
    status.excluded !== 'not'
  );
}

/** Selection for the bulk pages. Actions only ever touch images that are listed:
 *  the listed part of the selection, or every listed non-excluded image. */
export function useBulkSelection(images: WorkspaceImage[], filter: ImageFilter) {
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const visibleImages = useMemo(() => filterImages(images, filter), [images, filter]);
  const selectable = visibleImages.filter((i) => !i.state.excluded);
  const picked = visibleImages.filter((i) => selected.has(i.name));
  const hidden = images.filter((i) => selected.has(i.name)).length - picked.length;
  const hasSelection = picked.length + hidden > 0;
  const targets = hasSelection ? picked : selectable;
  const filtered = isFiltered(images, filter);
  const scopeLabel = hasSelection
    ? `${picked.length} selected${hidden ? `, ${hidden} hidden` : ''}`
    : filtered
      ? `${targets.length} filtered`
      : `all ${targets.length} active images`;
  const allSelected = selectable.length > 0 && selectable.every((i) => selected.has(i.name));

  const toggleSelect = (name: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });
  };
  const toggleSelectAll = () =>
    setSelected(allSelected ? new Set() : new Set(selectable.map((i) => i.name)));

  return {
    selected,
    setSelected,
    toggleSelect,
    toggleSelectAll,
    allSelected,
    selectableCount: selectable.length,
    selectAllLabel: allSelected ? 'Clear Selection' : filtered ? 'Select Filtered' : 'Select All',
    visibleImages,
    targets,
    targetNames: targets.map((i) => i.name),
    scopeLabel,
  };
}
