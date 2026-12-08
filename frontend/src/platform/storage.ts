import type { EditRecipe } from '../types/recipe';

/**
 * Persistent photo library ("最近编辑"). Metadata + recipe live in one object store,
 * binary blobs (original / proxy / thumbnail) in another so listing the library never
 * touches large blobs. Falls back to an in-memory store when IndexedDB is unavailable.
 */

export type PhotoBlobKind = 'original' | 'proxy' | 'thumb';

export interface PhotoRecord {
  id: string;
  name: string;
  /** Original pixel size (EXIF orientation applied). */
  width: number;
  height: number;
  proxyWidth: number;
  proxyHeight: number;
  mimeType: string;
  createdAt: number;
  updatedAt: number;
  recipe: EditRecipe;
}

export interface PhotoStore {
  list(): Promise<PhotoRecord[]>;
  get(id: string): Promise<PhotoRecord | null>;
  put(record: PhotoRecord): Promise<void>;
  putBlob(id: string, kind: PhotoBlobKind, blob: Blob): Promise<void>;
  getBlob(id: string, kind: PhotoBlobKind): Promise<Blob | null>;
  delete(id: string): Promise<void>;
}

const DB_NAME = 'ceivi-mobile';
const DB_VERSION = 1;
const META = 'photos';
const BLOBS = 'blobs';

function blobKey(id: string, kind: PhotoBlobKind): string {
  return `${id}:${kind}`;
}

function sortRecent(list: PhotoRecord[]): PhotoRecord[] {
  return list.sort((a, b) => b.updatedAt - a.updatedAt);
}

export class MemoryPhotoStore implements PhotoStore {
  private meta = new Map<string, PhotoRecord>();
  private blobs = new Map<string, Blob>();

  async list(): Promise<PhotoRecord[]> {
    return sortRecent(Array.from(this.meta.values()).map((r) => ({ ...r })));
  }
  async get(id: string): Promise<PhotoRecord | null> {
    const r = this.meta.get(id);
    return r ? { ...r } : null;
  }
  async put(record: PhotoRecord): Promise<void> {
    this.meta.set(record.id, { ...record });
  }
  async putBlob(id: string, kind: PhotoBlobKind, blob: Blob): Promise<void> {
    this.blobs.set(blobKey(id, kind), blob);
  }
  async getBlob(id: string, kind: PhotoBlobKind): Promise<Blob | null> {
    return this.blobs.get(blobKey(id, kind)) ?? null;
  }
  async delete(id: string): Promise<void> {
    this.meta.delete(id);
    for (const kind of ['original', 'proxy', 'thumb'] as const) this.blobs.delete(blobKey(id, kind));
  }
}

function promisify<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('IndexedDB request failed'));
  });
}

function txDone(tx: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onabort = () => reject(tx.error ?? new Error('IndexedDB transaction aborted'));
    tx.onerror = () => reject(tx.error ?? new Error('IndexedDB transaction failed'));
  });
}

export class IdbPhotoStore implements PhotoStore {
  private dbPromise: Promise<IDBDatabase> | null = null;

  constructor(private factory: IDBFactory, private dbName = DB_NAME) {}

  private db(): Promise<IDBDatabase> {
    if (!this.dbPromise) {
      this.dbPromise = new Promise((resolve, reject) => {
        const req = this.factory.open(this.dbName, DB_VERSION);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(META)) db.createObjectStore(META, { keyPath: 'id' });
          if (!db.objectStoreNames.contains(BLOBS)) db.createObjectStore(BLOBS);
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB'));
      });
    }
    return this.dbPromise;
  }

  async list(): Promise<PhotoRecord[]> {
    const db = await this.db();
    const tx = db.transaction(META, 'readonly');
    const all = await promisify(tx.objectStore(META).getAll() as IDBRequest<PhotoRecord[]>);
    return sortRecent(all);
  }

  async get(id: string): Promise<PhotoRecord | null> {
    const db = await this.db();
    const tx = db.transaction(META, 'readonly');
    const r = await promisify(tx.objectStore(META).get(id) as IDBRequest<PhotoRecord | undefined>);
    return r ?? null;
  }

  async put(record: PhotoRecord): Promise<void> {
    const db = await this.db();
    const tx = db.transaction(META, 'readwrite');
    tx.objectStore(META).put(record);
    await txDone(tx);
  }

  async putBlob(id: string, kind: PhotoBlobKind, blob: Blob): Promise<void> {
    const db = await this.db();
    const tx = db.transaction(BLOBS, 'readwrite');
    tx.objectStore(BLOBS).put(blob, blobKey(id, kind));
    await txDone(tx);
  }

  async getBlob(id: string, kind: PhotoBlobKind): Promise<Blob | null> {
    const db = await this.db();
    const tx = db.transaction(BLOBS, 'readonly');
    const b = await promisify(tx.objectStore(BLOBS).get(blobKey(id, kind)) as IDBRequest<Blob | undefined>);
    return b ?? null;
  }

  async delete(id: string): Promise<void> {
    const db = await this.db();
    const tx = db.transaction([META, BLOBS], 'readwrite');
    tx.objectStore(META).delete(id);
    for (const kind of ['original', 'proxy', 'thumb'] as const) {
      tx.objectStore(BLOBS).delete(blobKey(id, kind));
    }
    await txDone(tx);
  }
}

/** Wraps an IDB store and permanently falls back to memory if IndexedDB fails (private mode etc.). */
class ResilientPhotoStore implements PhotoStore {
  private fallback: MemoryPhotoStore | null = null;
  constructor(private primary: PhotoStore) {}

  private async run<T>(fn: (s: PhotoStore) => Promise<T>): Promise<T> {
    if (this.fallback) return fn(this.fallback);
    try {
      return await fn(this.primary);
    } catch (err) {
      console.warn('[storage] IndexedDB unavailable, using in-memory library', err);
      this.fallback = new MemoryPhotoStore();
      return fn(this.fallback);
    }
  }

  list() {
    return this.run((s) => s.list());
  }
  get(id: string) {
    return this.run((s) => s.get(id));
  }
  put(record: PhotoRecord) {
    return this.run((s) => s.put(record));
  }
  putBlob(id: string, kind: PhotoBlobKind, blob: Blob) {
    return this.run((s) => s.putBlob(id, kind, blob));
  }
  getBlob(id: string, kind: PhotoBlobKind) {
    return this.run((s) => s.getBlob(id, kind));
  }
  delete(id: string) {
    return this.run((s) => s.delete(id));
  }
}

export function createPhotoStore(factory?: IDBFactory | null): PhotoStore {
  const f = factory === undefined ? (typeof indexedDB !== 'undefined' ? indexedDB : null) : factory;
  if (!f) return new MemoryPhotoStore();
  return new ResilientPhotoStore(new IdbPhotoStore(f));
}
