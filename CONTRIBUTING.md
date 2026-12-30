# Contributing

Thanks for looking. Embedding Playground is a small teaching tool with a narrow job: show that
*meaning is geometry*, honestly, to people meeting the idea for the first time.

## What fits
- Clearer teaching: better explanations, scenarios, or facilitator notes.
- Better word sets: words, analogies, or sense anchors that show an idea more cleanly.
- Accessibility and small-screen fixes.
- Bugs, above all anywhere the picture disagrees with the math.

## What doesn't
- Frameworks, bundlers, math libraries, or any other runtime dependency.
- Analytics, cookies, accounts, a server, or any network call after the page loads.

For anything large, please open an issue first so we can agree on the approach.

## Rules that can't bend
1. **Plain HTML, CSS and JavaScript.** The app runs by opening the file. There is no build step.
2. **Everything is computed in the browser and stays private.** Refreshing resets it all.
3. **The offline file is the same tool.** `dist/embedding-playground.html` is generated. Never edit
   it by hand.

## Keep these true
- **Honesty.** The tool labels its own simplifications: 2D is a flattening of 300 dimensions,
  neighbors within the slice are shown beside the true full-vocabulary ones, and near-ties draw two
  hops, not a fake winner. In "Which meaning wins?", a word's distance from the center is its real
  cosine distance. Only its angle may be adjusted for layout.
- **Accessibility.** Similarity is always shown as a number, never by color alone. Every drag has a
  click or keyboard equivalent. Clickable words are boxed the same way in every mode.
- **Bias is described, not endorsed.** Those examples show what the vectors learned from how words
  co-occur in human writing. No slurs, ethnicities, or religions in the word list.
- **Look.** Cream background, a cream to blue-black similarity scale, serif for the words,
  sans-serif for everything else, no icons.

## Making a change
To try it, open `index.html` in a browser.

After any change to the app, rebuild the offline file (needs only Python 3):

```bash
python3 build/make_dist.py
```

To change the words, analogies, or sense anchors, edit `build/lexicon.py`. Then put
`glove.6B.300d.txt` from [GloVe 6B](https://nlp.stanford.edu/projects/glove/) in `data/`, install
NumPy, and regenerate the data before rebuilding the offline file:

```bash
python3 build/preprocess.py
```

Read `build/build_report.txt` afterwards. Every curated analogy must resolve and every sense anchor
must exist in the slice.

## A good pull request
- Does one thing, and says why.
- Includes the rebuilt `dist/` file, plus the regenerated data and report if the words changed.
- Was checked in all four modes, at phone width and on a desktop.

Contributions are accepted under the project's [MIT license](LICENSE).
