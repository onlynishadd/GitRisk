import { readFileSync } from "node:fs";
import path from "node:path";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

function preloadHeadingFontPlugin(): Plugin {
  let isBuild = false;

  return {
    name: "preload-heading-font",
    configResolved(config) {
      isBuild = config.command === "build";
    },
    transformIndexHtml: {
      order: "post",
      handler(html, ctx) {
        if (!isBuild) {
          return {
            html,
            tags: [
              {
                tag: "link",
                attrs: {
                  rel: "preload",
                  as: "font",
                  type: "font/woff2",
                  href: "/node_modules/@fontsource-variable/bricolage-grotesque/files/bricolage-grotesque-latin-wght-normal.woff2",
                  crossorigin: "",
                },
                injectTo: "head",
              },
            ],
          };
        }

        const bundle = ctx.bundle ?? {};
        const headingFontAsset = Object.keys(bundle).find((key) =>
          key.includes("bricolage-grotesque-latin-wght-normal") && key.endsWith(".woff2"),
        );
        if (!headingFontAsset) {
          return html;
        }
        return {
          html,
          tags: [
            {
              tag: "link",
              attrs: {
                rel: "preload",
                as: "font",
                type: "font/woff2",
                href: `/${headingFontAsset}`,
                crossorigin: "",
              },
              injectTo: "head",
            },
          ],
        };
      },
    },
    buildStart() {
      // Touch package file at build start so Vite watches font package path reliably.
      const fontPath = path.resolve(
        import.meta.dirname,
        "node_modules/@fontsource-variable/bricolage-grotesque/files/bricolage-grotesque-latin-wght-normal.woff2",
      );
      readFileSync(fontPath);
    },
  };
}

export default defineConfig({
  plugins: [react(), preloadHeadingFontPlugin()],
  server: {
    proxy: {
      "/health": "http://127.0.0.1:8000",
      "/analyze": "http://127.0.0.1:8000",
      "/jobs": "http://127.0.0.1:8000",
      "/repos": "http://127.0.0.1:8000",
      "/pr-risk": "http://127.0.0.1:8000",
    },
  },
});
