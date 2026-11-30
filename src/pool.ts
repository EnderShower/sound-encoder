// Worker pool for the feature jobs (falls back to running in-thread).
import type { HeadResult, WorkerReq } from "./featworker";
import { bandFeatures, FeatureConfig } from "./dsp";

type Pending = { resolve: (v: unknown) => void; reject: (e: unknown) => void };
type Req = WorkerReq extends infer R ? (R extends { id: number } ? Omit<R, "id"> : never) : never;

export class FeaturePool {
    private workers: Worker[] = [];
    private busy: number[] = [];
    private queue: { req: Req; transfer: Transferable[]; p: Pending }[] = [];
    private pending = new Map<number, Pending>();
    private next = 1;
    private owner = new Map<number, number>();
    private dead = new Set<number>();

    constructor(n = Math.max(1, Math.min(12, (globalThis.navigator?.hardwareConcurrency ?? 4) - 1))) {
        if (typeof Worker === "undefined") return;
        for (let i = 0; i < n; i++) {
            const w = new Worker(new URL("./featworker.ts", import.meta.url), { type: "module" });
            w.onmessage = (e) => {
                const { id, ok, result, error } = e.data;
                const p = this.pending.get(id);
                if (!p) return;
                this.pending.delete(id);
                this.owner.delete(id);
                this.busy[i]--;
                ok ? p.resolve(result) : p.reject(new Error(error));
                this.pump();
            };
            // a worker that fails to load or dies would leave its jobs pending forever
            const fail = (msg: string) => {
                for (const [id, p] of [...this.pending]) if (this.owner.get(id) === i) { this.pending.delete(id); this.owner.delete(id); p.reject(new Error(msg)); }
                this.busy[i] = 0;
                this.dead.add(i);
                if (this.dead.size === this.workers.length) for (const job of this.queue.splice(0)) job.p.reject(new Error(msg));
                else this.pump();
            };
            w.onerror = (e) => { e.preventDefault(); fail(`feature worker failed: ${e.message || "could not load the worker script"}`); };
            w.onmessageerror = () => fail("feature worker: message could not be read");
            this.workers.push(w);
            this.busy.push(0);
        }
    }

    get size() { return this.workers.length; }

    private pump() {
        while (this.queue.length) {
            const i = this.busy.findIndex((b, j) => b === 0 && !this.dead.has(j));
            if (i < 0) return;
            const job = this.queue.shift()!;
            const id = this.next++;
            this.pending.set(id, job.p);
            this.owner.set(id, i);
            this.busy[i]++;
            this.workers[i].postMessage({ ...job.req, id }, job.transfer);
        }
    }

    private call<T>(req: Req, transfer: Transferable[] = []): Promise<T> {
        if (!this.workers.length || this.dead.size === this.workers.length) return Promise.reject(new Error("no feature workers"));
        return new Promise<T>((resolve, reject) => {
            this.queue.push({ req, transfer, p: { resolve: resolve as (v: unknown) => void, reject } });
            this.pump();
        });
    }

    heads(x: Float32Array, sr: number, pitches: number[], cfg: FeatureConfig, W: number) {
        return this.call<HeadResult[]>({ type: "heads", x, sr, pitches, cfg, W });
    }
    full(x: Float32Array, sr: number, pitch: number, maxTicks: number, cfg: FeatureConfig) {
        return this.call<Float32Array>({ type: "full", x, sr, pitch, maxTicks, cfg });
    }
    /** Compressed features of one random-sound variant (its audio buffer is transferred). */
    randfeat(variant: { x: Float32Array; sr: number; gainPow: number; pitch: number }, cfg: FeatureConfig, tmax: number) {
        return this.call<Float32Array>({ type: "randfeat", variant, cfg, tmax }, [variant.x.buffer]);
    }
    async features(x: Float32Array, cfg: FeatureConfig, nTicks: number, pre: number): Promise<Float32Array> {
        if (!this.workers.length) return bandFeatures(x, cfg, nTicks, pre);
        return this.call<Float32Array>({ type: "features", x, cfg, nTicks, pre });
    }

    terminate() { this.workers.forEach((w) => w.terminate()); this.workers = []; }
}
