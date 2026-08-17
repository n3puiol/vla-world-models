# Project page

Static academic project page for *Enhancing Vision-Language-Action Policies with
Generative World Models for Action Planning and Refinement*, adapted from the
[paper-website](https://github.com/paper-website/paper-website.github.io)
template (itself based on [Nerfies](https://nerfies.github.io)).

## Layout

```
index.html                       the whole page
build.py                         figure rendering + asset reference check
static/css/index.css             template styles + the project-page styles at the bottom
static/js/index.js               domain tabs + play-on-scroll for the gallery videos
static/images/*_architecture.*   Figures 1 and 2 from the paper (PDF source + PNG render)
static/images/*_prediction_*.png predicted-vs-ground-truth frame strips (copied from ../assets)
static/videos/*.mp4              real-rollout vs world-model-dream clips (copied from ../videos)
```

Font Awesome and the Bulma carousel/slider that ship with the template are not
used here. The three icons are inline SVG, so the only stylesheet besides
`index.css` is Bulma.

## Build

```bash
uv run --no-project --with pymupdf python website/build.py
```

`build.py` re-renders the two architecture figures from their LaTeX-produced
PDFs into the PNGs the page loads, then checks that every local `src`/`href` in
`index.html` resolves to a file that exists. A renamed clip or image fails the
build instead of showing up as a broken tile on the live site.

The 16 rollout clips are the ones listed in [`../videos/README.md`](../videos/README.md),
four per domain. `../videos/` is git-ignored, but `website/static/videos/` is
explicitly re-included in `.gitignore` so the page's copies are versioned.

## Preview locally

```bash
python3 -m http.server 8000 --directory website
# then open http://localhost:8000
```

## Deploy

`.github/workflows/website.yml` builds and publishes the page to GitHub Pages on
every push to `main` that touches `website/`, and can also be started by hand
from the Actions tab. Pull requests run the build and the reference check
without deploying.

One-time setup: in the repository settings, under Pages, set the source to
"GitHub Actions". Nothing else is needed, since the workflow uploads `website/`
as the Pages artifact directly. Any static host works too, in which case serve
the contents of `website/` from the web root.

## Updating the media

```bash
cp assets/*_prediction_vs_groundtruth.png website/static/images/
cp videos/*.mp4                           website/static/videos/
```

New clips also need a `<video>` entry in the matching `.tab-panel` in `index.html`.
