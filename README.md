# EfficientStream project page

Source of https://ahmedheakl.github.io/EfficientStream/, served by GitHub Pages from this `gh-pages` branch.
The code lives on the default branch.

A static page with no build step: `index.html`, `assets/` (styles, scripts, figures, data) and `media/` (the demo video).
To preview it locally, serve the folder with any static server that supports HTTP range requests, since the demo gallery
seeks inside `media/EfficientStream_demo.mp4`.

- `assets/js/demos-data.js`: the request, alert, answer and timing of each demo scene, from the phone's logs.
- `assets/js/results-data.js`: the numbers of the paper's tables used by the charts.
