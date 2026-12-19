// Starts the vendored Swagger UI on /docs (frontend/docs.html).
//
// A file, not an inline <script>: the page runs under the same
// Content-Security-Policy as the rest of the app (script-src 'self'), which
// refuses inline script. FastAPI's built-in /docs page is switched off
// (docs_url=None in api.py) because it loads its script from a CDN and starts
// it inline.

// "Try it out" sends to the first entry in the schema's `servers`, which names
// localhost on the default port (openapi_doc.py) whatever address this page
// was opened at. Behind a reverse proxy, or on any other port, that is another
// origin: the wrong machine, and refused by connect-src 'self'. The page talks
// to the server it was loaded from.
const sameOriginServer = () => ({
  statePlugins: {
    spec: {
      wrapActions: {
        updateJsonSpec: (original) => (spec) =>
          original({ ...spec, servers: [{ url: window.location.origin }] }),
      },
    },
  },
});

window.SwaggerUIBundle({
  url: '/openapi.json',
  dom_id: '#swagger-ui',
  layout: 'BaseLayout',
  deepLinking: true,
  showExtensions: true,
  showCommonExtensions: true,
  // Left at its default, Swagger UI asks validator.swagger.io for a badge
  // whenever the page is not on localhost, and that request carries this
  // server's address.
  validatorUrl: null,
  plugins: [sameOriginServer],
  presets: [
    window.SwaggerUIBundle.presets.apis,
    window.SwaggerUIBundle.SwaggerUIStandalonePreset,
  ],
});
