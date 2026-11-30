/** Largest value (-Infinity when empty); no argument spreading, so any length works. */
export function maxOf(xs: ArrayLike<number>): number {
    let m = -Infinity;
    for (let i = 0; i < xs.length; i++) if (xs[i] > m) m = xs[i];
    return m;
}

/** Let the page handle input and paint, then continue.  Not setTimeout: background
 * tabs throttle timers to once a second (or less), which would stall the work. */
export function yieldToPage(): Promise<void> {
    const sch = (globalThis as { scheduler?: { yield?: () => Promise<void> } }).scheduler;
    if (sch?.yield) return sch.yield();
    if (typeof MessageChannel === "undefined") return Promise.resolve();
    return new Promise((r) => { const ch = new MessageChannel(); ch.port1.onmessage = () => { ch.port1.close(); r(); }; ch.port2.postMessage(null); });
}

let lastYield = 0;
/** yieldToPage() once `budget` ms of work went by since the last one (cheap to call often). */
export function yieldIfDue(budget = 30): Promise<void> | undefined {
    const now = performance.now();
    if (now - lastYield < budget) return undefined;
    lastYield = now;
    return yieldToPage().then(() => { lastYield = performance.now(); });
}
