// Serves the GitHub Pages project site (docs/) on a custom domain via a Workers Custom Domain.
// GitHub Pages stays the source of truth: every push to main is live here without redeploying.
const UPSTREAM = "https://arnozeng98.github.io";
const BASE = "/predictive-maintenance";

export default {
  async fetch(request) {
    if (!["GET", "HEAD"].includes(request.method)) {
      return new Response("Method not allowed", { status: 405, headers: { allow: "GET, HEAD" } });
    }
    const url = new URL(request.url);
    // Jekyll pages reference assets with the /predictive-maintenance/ base path; keep those as-is.
    const path = url.pathname === BASE || url.pathname.startsWith(BASE + "/") ? url.pathname : BASE + url.pathname;
    const upstream = await fetch(new URL(path + url.search, UPSTREAM), {
      method: request.method,
      headers: { accept: request.headers.get("accept") || "*/*", "user-agent": "pdm-docs-proxy" },
      redirect: "manual",
      cf: { cacheTtl: 300, cacheEverything: true },
    });

    const headers = new Headers(upstream.headers);
    const location = headers.get("location");
    if (location) {
      const target = new URL(location, UPSTREAM);
      if (target.origin === UPSTREAM && target.pathname.startsWith(BASE)) {
        headers.set("location", url.origin + (target.pathname.slice(BASE.length) || "/") + target.search);
      }
    }
    const response = new Response(upstream.body, { status: upstream.status, headers });
    if (!(headers.get("content-type") || "").includes("text/html")) return response;

    // Rewrite links generated for the github.io base path into clean custom-domain URLs.
    const clean = (value) => {
      if (value.startsWith(UPSTREAM + BASE)) value = value.slice(UPSTREAM.length);
      if (value === BASE || value.startsWith(BASE + "/")) value = value.slice(BASE.length) || "/";
      return value;
    };
    const rewrite = (attr) => ({
      element(el) {
        const v = el.getAttribute(attr);
        if (v) el.setAttribute(attr, clean(v));
      },
    });
    return new HTMLRewriter()
      .on("a[href]", rewrite("href"))
      .on("link[href]", rewrite("href"))
      .on("img[src]", rewrite("src"))
      .on("script[src]", rewrite("src"))
      .transform(response);
  },
};
