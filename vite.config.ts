import { defineConfig } from "vitest/config";
import type { Plugin } from "vite";
import fs from "node:fs";
import path from "node:path";

// Dev-only local asset mirror: MC_ASSETS_DIR points at a folder with sounds.json
// and sounds/ (an extracted assets folder); open the app with
// ?mirror=/__mirror to read assets from it instead of the CDN.
function localMirror(): Plugin {
    const dir = process.env.MC_ASSETS_DIR;
    return {
        name: "local-asset-mirror",
        configureServer(server) {
            if (!dir) return;
            server.middlewares.use("/__mirror", (req, res, next) => {
                const m = /^\/[^/]+\/assets\/minecraft\/(.+)$/.exec(decodeURIComponent((req.url ?? "").split("?")[0]));
                if (!m) return next();
                const file = path.resolve(dir, m[1]);
                if (!file.startsWith(path.resolve(dir)) || !fs.existsSync(file)) { res.statusCode = 404; res.end(); return; }
                res.setHeader("Content-Type", file.endsWith(".json") ? "application/json" : "audio/ogg");
                fs.createReadStream(file).pipe(res);
            });
        },
    };
}

export default defineConfig({
    base: "./",
    plugins: [localMirror()],
    worker: { format: "es" },
    // third-party licenses of the bundled code (fflate) next to the site
    build: { license: { fileName: "LICENSES.md" } },
    test: { environment: "node" },
});
