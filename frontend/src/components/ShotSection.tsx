import { useState } from 'react';
import { api } from '../api';
import { tagKey, tagsOf } from '../imageFilter';
import type { WorkspaceImage } from '../types';

interface Props {
  cacheKeys: Record<string, number>;
  images: WorkspaceImage[];
  onOpenImage: (name: string) => void;
}

/** Booru tags per group, written as tagKey() returns them. */
const GROUPS: { title: string; rows: [string, string[]][] }[] = [
  {
    title: 'Framing',
    rows: [
      ['Close-up', ['close-up', 'portrait']],
      ['Upper body', ['upper body']],
      ['Cowboy shot', ['cowboy shot']],
      ['Lower body', ['lower body']],
      ['Full body', ['full body']],
      ['Wide shot', ['wide shot', 'very wide shot']],
    ],
  },
  {
    title: 'Angle',
    rows: [
      ['Front', ['straight-on', 'from front']],
      ['Side', ['from side', 'profile']],
      ['Behind', ['from behind']],
      ['Above', ['from above']],
      ['Below', ['from below']],
    ],
  },
];

/** How the set is split by shot type and angle, read from the tags in each caption. */
export function ShotSection({ cacheKeys, images, onOpenImage }: Props) {
  const [open, setOpen] = useState<string | null>(null);
  const included = images.filter((i) => !i.state.excluded);
  const tags = new Map(
    included.map((i) => [i.name, new Set(tagsOf(i.state.caption).map(tagKey))]),
  );
  const matching = (wanted: string[]) =>
    included.filter((i) => wanted.some((t) => tags.get(i.name)?.has(t)));

  return (
    <section className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
      <h2 className="text-sm font-semibold text-zinc-200">Shot types and angles</h2>
      <p className="text-zinc-500">
        Counted from booru tags in the captions, so caption with a tagger first. Natural-language
        captions are not read. An image can count in more than one row. Click a row to see its
        images.
      </p>
      <div className="flex flex-wrap items-start gap-8">
        {GROUPS.map((group) => {
          const tagged = matching(group.rows.flatMap(([, wanted]) => wanted));
          const rows: [string, WorkspaceImage[]][] = [
            ...group.rows.map(([label, wanted]): [string, WorkspaceImage[]] => [
              label,
              matching(wanted),
            ]),
            ['Not tagged', included.filter((i) => !tagged.includes(i))],
          ];
          return (
            <div key={group.title} className="w-80 space-y-1">
              <h3 className="font-medium text-zinc-300">{group.title}</h3>
              {rows.map(([label, found]) => {
                const id = `${group.title}/${label}`;
                const share = included.length ? (100 * found.length) / included.length : 0;
                return (
                  <button
                    key={label}
                    type="button"
                    disabled={found.length === 0}
                    aria-expanded={open === id}
                    onClick={() => setOpen(open === id ? null : id)}
                    className="flex w-full items-center gap-2 rounded px-1 py-0.5 text-left hover:bg-zinc-800 disabled:opacity-50"
                  >
                    <span className="w-24 text-zinc-400">{label}</span>
                    <span className="h-2 flex-1 rounded bg-zinc-800">
                      <span className="block h-2 rounded bg-indigo-500" style={{ width: `${share}%` }} />
                    </span>
                    <span className="w-16 text-right text-zinc-300">
                      {found.length} · {Math.round(share)}%
                    </span>
                  </button>
                );
              })}
              {rows.map(
                ([label, found]) =>
                  open === `${group.title}/${label}` && (
                    <div key={label} className="flex flex-wrap gap-2 pt-2">
                      {found.map((item) => (
                        <button
                          key={item.name}
                          type="button"
                          onClick={() => onOpenImage(item.name)}
                          title={`Open ${item.name} in the editor`}
                        >
                          <img
                            src={api.thumbnailUrl(item.name, cacheKeys[item.name] ?? 0)}
                            alt={item.name}
                            loading="lazy"
                            className="h-24 w-24 rounded border border-zinc-800 object-contain"
                          />
                        </button>
                      ))}
                    </div>
                  ),
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}
