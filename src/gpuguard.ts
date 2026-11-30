// WebGPU failures that would otherwise go unnoticed: a lost device, validation /
// out-of-memory errors outside an error scope (they make reads return zeros) and
// buffers larger than the device allows.
import { t } from "./i18n";

export class GpuError extends Error {
    override name = "GpuError";
}

/** Remembers the first uncaptured error or loss of `dev`; check() throws it. */
export function watchDevice(dev: GPUDevice) {
    let first: string | null = null;
    dev.addEventListener("uncapturederror", (e) => { first ??= (e as GPUUncapturedErrorEvent).error.message; });
    void dev.lost.then((info) => { first ??= t("GPU 장치를 잃었습니다 ({m})", { m: info.message || info.reason || "?" }); });
    return {
        get failed() { return first !== null; },
        check() { if (first !== null) throw new GpuError(`WebGPU: ${first}`); },
    };
}

/** Throws when a storage buffer of `bytes` does not fit the device's limits. */
export function checkSize(dev: GPUDevice, bytes: number) {
    const lim = Math.min(dev.limits.maxStorageBufferBindingSize, dev.limits.maxBufferSize);
    if (bytes > lim)
        throw new GpuError(t("GPU 버퍼 {need}MB가 이 GPU의 한도 {lim}MB를 넘습니다. 대역 수·분석 조각·피치 단계를 줄이거나 계산 장치를 CPU로 바꾸세요.",
            { need: (bytes / 2 ** 20).toFixed(0), lim: (lim / 2 ** 20).toFixed(0) }));
}
