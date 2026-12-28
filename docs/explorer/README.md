# Theodolite 60-Layer Census Web Explorer

A standalone, zero-GPU, zero-backend static web application for searching and inspecting all **60 layers (1,290,240 MLP neurons)** of the Gemma-4-31B-it (`google/gemma-4-31B-it-qat-w4a16-ct`) Theodolite Census directly in your browser using **DuckDB-WASM**.

- **L0–L29 (`natural_firing_4c`, kit `nf-2`):** Input-Side Natural-Firing descriptions, scored against 2,048 deranged null faces per layer and spot-checked by 128 counterfactual forward-pass audits per layer (175,156 neurons named at `margin_fdp05`; 185,579 at the looser `emp_q <= 0.05`).
- **L30–L59 (`push`):** Output-Side Push census promoted words, empirical `p`/`q`, `beats_all_controls`, and explicit calibration status across all 30 upper layers.
- **Default Data Source:** Apache-2.0 Tier-1 Parquet files hosted at [`anon135/theodolite-gemma4-31b-census`](https://huggingface.co/datasets/anon135/theodolite-gemma4-31b-census).

Zero build step is required: `docs/explorer/` consists purely of static HTML, CSS, and ES modules (`index.html`, `explorer.css`, `config.js`, `explorer.js`).

## Local Preview (Against Hugging Face or Staged Parquet Files)

Serve `docs/explorer/` with any static HTTP server:

```bash
python3 -m http.server 8080 --directory docs/explorer
```

Then open:

- **Live against Hugging Face:** `http://127.0.0.1:8080/`
- **Against local staged Parquet files:** serve both `docs/explorer/` and the export folder on the same origin (or with CORS + HTTP `Range` support) and pass `?base=`:

```bash
# Quick same-origin preview via a temporary symlink or directory (zero CORS issues):
# Or serve a directory containing both explorer/ and hf_census/, then open:
#   http://127.0.0.1:8080/explorer/?base=/hf_census
```

Or open the explorer and use the **Data Source & Local Files** panel to enter a custom base URL or select local `.parquet` files directly from disk.

### Supported URL Parameters

| Parameter | Description | Example |
|---|---|---|
| `?base=<url>` | Override Parquet base URL (relative path, HTTP/HTTPS URL, or `hf://user/repo`) | `?base=http://127.0.0.1:8081` |
| `?mode=buffer\|http` | Force in-memory buffered load (`buffer`) or HTTP Range mode (`http`) | `?mode=http` |
| `?q=<query>` | Pre-fill full-text concept search (or neuron shortcut `L46 N17966`) | `?q=New+York` |
| `?track=all\|nf\|push` | Filter to all 60 layers, L0–L29 Natural-Firing, or L30–L59 Output Push | `?track=nf` |
| `?lmin=0&lmax=59` | Filter 0-indexed layer range | `?lmin=40&lmax=50` |
| `?layer=46&neuron=17966` | Deep-link directly into the Neuron Inspector drawer | `?layer=46&neuron=17966` |

## Deploying to GitHub Pages

1. In your GitHub repository, open **Settings → Pages**.
2. Under **Build and deployment**, select **Deploy from a branch**, branch `main`, folder `/docs`.
3. Once deployed, the explorer is live at:
   `https://<owner>.github.io/<repo>/explorer/`

(Or deploy `docs/explorer/` directly via the `actions/upload-pages-artifact` workflow with `path: docs/explorer` to serve it at the site root.)

## Deploying to a Hugging Face Static Space

1. Create a new Space on Hugging Face with **SDK: Static** (`sdk: static`).
2. Copy the four static files (`index.html`, `explorer.css`, `config.js`, `explorer.js`) to the root of the Space repository.
3. Add a `README.md` at the root of the Space with the required Hugging Face YAML frontmatter:

```yaml
---
title: Theodolite 60-Layer Census Explorer
emoji: 🧭
colorFrom: yellow
colorTo: red
sdk: static
pinned: false
license: apache-2.0
short_description: Zero-GPU DuckDB-WASM explorer for all 60 layers of Gemma-4-31B-it
---
```

4. Push to the Space repo — Hugging Face serves `index.html` immediately with zero GPU cost, reading Parquet files straight from `https://huggingface.co/datasets/anon135/theodolite-gemma4-31b-census/resolve/main/...`.
