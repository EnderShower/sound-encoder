// A feature worker that fails must reject its jobs instead of leaving them pending.
import { afterEach, describe, expect, it, vi } from "vitest";

class FailingWorker {
    onmessage: ((e: MessageEvent) => void) | null = null;
    onerror: ((e: { message: string; preventDefault(): void }) => void) | null = null;
    onmessageerror: (() => void) | null = null;
    postMessage() { queueMicrotask(() => this.onerror?.({ message: "boom", preventDefault() {} })); }
    terminate() {}
}

describe("FeaturePool", () => {
    afterEach(() => vi.unstubAllGlobals());
    it("rejects pending and queued jobs when its workers die", async () => {
        vi.stubGlobal("Worker", FailingWorker);
        const { FeaturePool } = await import("../src/pool");
        const { featureConfig } = await import("../src/dsp");
        const pool = new FeaturePool(2), cfg = featureConfig(3, 64);
        const jobs = Array.from({ length: 5 }, () => pool.features(new Float32Array(4410), cfg, 2, 0));
        const res = await Promise.allSettled(jobs);
        expect(res.every((r) => r.status === "rejected")).toBe(true);
        expect(String((res[0] as PromiseRejectedResult).reason)).toContain("boom");
        await expect(pool.features(new Float32Array(10), cfg, 1, 0)).rejects.toThrow();
    });
});
