// Tiny IndexedDB key-value store (random-sound similarity scores etc.).
const DB = "mcsr", STORE = "kv";

function open(): Promise<IDBDatabase | null> {
    if (typeof indexedDB === "undefined") return Promise.resolve(null);
    return new Promise((res) => {
        let r: IDBOpenDBRequest;
        try { r = indexedDB.open(DB, 1); } catch { res(null); return; }      // storage blocked
        r.onupgradeneeded = () => r.result.createObjectStore(STORE);
        r.onsuccess = () => res(r.result);
        r.onerror = () => res(null);
    });
}

export async function kvGetMany<T>(keys: string[]): Promise<Map<string, T>> {
    const db = await open();
    const out = new Map<string, T>();
    if (!db) return out;
    await new Promise<void>((res) => {
        const tx = db.transaction(STORE, "readonly"), st = tx.objectStore(STORE);
        for (const k of keys) { const q = st.get(k); q.onsuccess = () => { if (q.result !== undefined) out.set(k, q.result as T); }; }
        tx.oncomplete = () => res(); tx.onerror = () => res();
    });
    db.close();
    return out;
}

export async function kvPutMany(entries: [string, unknown][]): Promise<void> {
    const db = await open();
    if (!db || !entries.length) return;
    await new Promise<void>((res) => {
        const tx = db.transaction(STORE, "readwrite"), st = tx.objectStore(STORE);
        for (const [k, v] of entries) st.put(v, k);
        tx.oncomplete = () => res(); tx.onerror = () => res();
    });
    db.close();
}

export async function kvClear(): Promise<void> {
    const db = await open();
    if (!db) return;
    await new Promise<void>((res) => { const tx = db.transaction(STORE, "readwrite"); tx.objectStore(STORE).clear(); tx.oncomplete = () => res(); tx.onerror = () => res(); });
    db.close();
}
