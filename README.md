# Overlooked

A fundraising app for the PetFinder.my - AI Fur Good hackathon. It estimates which pets are likely to wait more than 100 days and shares small gifts by that need. Payments are simulated.

## Run it
Open `index.html` in a browser. There is nothing to install. To host it on GitHub Pages, push this folder and turn on Pages for the main branch.

## Rebuild after retraining
1. Run `notebook/overlooked-training.ipynb` on Kaggle with the competition data attached.
2. Download `overlooked_model.json` and save it as `site/model.json`.
3. Run `cd site && python build.py model.json`, then move `site/index.html` over the `index.html` in this folder.

The Method page checks that the website and the notebook give the same scores.

## Data
The competition data is not in this repository and must not be added to it. All pets and shelters in the app are invented, and the drawings are original. The photos are public domain or CC0 images from Wikimedia Commons, kept in `photos/`; the Method page lists each source.

## Licence
Code: MIT. Written documentation: CC BY 4.0.

## Install
The app can be installed on phones and computers with the Install app button, and it opens offline after the first visit. After changing any file listed in `sw.js`, raise the version number in its `CACHE` name.
