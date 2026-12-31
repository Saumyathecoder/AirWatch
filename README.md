# AirWatch

**[Open AirWatch](https://saumyathecoder.github.io/AirWatch/)** · [Try a batch](https://saumyathecoder.github.io/AirWatch/#batch) · [Explore the model report](https://saumyathecoder.github.io/AirWatch/#report)

AirWatch estimates the concentration of carbon monoxide (CO) in a given hour from eight readings taken during that hour. Choose a recorded day, compare the estimate with the reference instrument, then change a reading to see how the model responds.

![An illustrated hill town above a wooded valley](site/assets/valley.webp)

I built the first version of AirWatch in **July 2025**, during my second year of college. It was my first machine learning project. The [original Flask app](https://github.com/Saumyathecoder/AirWatch/tree/c4cea56ae5c45937fd055a69c6c52e1702e10a2e) served a saved random forest. This version runs a 901-byte regression model in the browser and includes the code to train and evaluate it.

## A first experiment

1. Open the estimator at **10:00 on 15 March 2005**. The model estimates **3.80 mg/m³**. The instrument recorded **4.00 mg/m³**. The signed difference is **−0.20 mg/m³**.
2. Select **Explain estimate** to see each input’s contribution relative to the model baseline. Move the benzene slider. Its paired sensor moves too, because these two inputs are strongly related in the dataset.
3. Select **Reset** to recover the recorded hour. Drag across the chart or use its arrow keys to inspect another hour. The chart always shows the original readings. Export the selected day with **CSV**.
4. Open **Batch analysis** and select **Try sample** to score 24 hours at once.

AirWatch uses historical research data from one Italian monitoring site. It cannot report live air quality, calculate AQI, forecast future conditions or issue safety alerts.

## What changed in the model

The [training script](ml/train.py) compares four models on the same rows. Mean absolute error (MAE) and root mean squared error (RMSE) are in mg/m³. Smaller errors are better. R² is unitless.

| Model | 2004 validation MAE | 2005 MAE | 2005 RMSE | 2005 R² |
| --- | ---: | ---: | ---: | ---: |
| **Log-Huber · deployed** | **0.289** | **0.358** | **0.551** | **0.833** |
| Random forest · 100 trees | 0.301 | 0.413 | 0.642 | 0.773 |
| Ridge | 0.325 | 0.408 | 0.598 | 0.803 |
| Histogram gradient boosting | 0.299 | 0.454 | 0.663 | 0.757 |

Log-Huber reduced average absolute error by **13.3%** compared with a freshly trained random forest on the 2005 readings. The original model’s training split is unknown, so the comparison uses a new forest fit to the same training rows as the other candidates. [See the unrounded scores for each month.](site/assets/report.json)

### How the comparison works

- **Clean the data.** The CSV contains 9,357 timestamped rows. Treat −200 as missing and require a complete target and eight inputs. This leaves 6,941 hours. The target is `CO(GT)`. Neither the target nor the date and time are predictors.
- **Validate forward in time.** For each month from June through December 2004, fit each pipeline on strictly earlier rows and score the next month. Average the seven monthly MAEs with equal weight. Each fit learns its own preprocessing.
- **Compare on later dates.** Refit on all 4,991 eligible 2004 hours and score the 1,950 hours from January through April 2005. The chart shows the 14 days with all 24 hours present. Scores include eligible hours from incomplete days too.
- **Interpret the evidence.** Model choice was revisited after reviewing an earlier comparison on the 2005 period. These results are retrospective. New data from a later period or another location would be needed to measure generalization independently. Sensor drift and missing observations can both affect performance.

### From readings to a prediction

The pipeline applies `log1p` to each input, standardizes it, and fits Huber regression to `log1p(CO)`. The Huber loss limits how strongly large residuals influence the fit. The browser reads the [exported parameters](site/assets/model.json), calculates the weighted sum with its intercept, applies `expm1` and floors the output at zero.

The explanation starts at the average log readings in the training set. It distributes the difference from this baseline in proportion to the additive log-scale terms. Benzene and S2 share one bar. The bars describe how the model uses the inputs and cannot establish causality.

## Bring a CSV

Use the [sample file](site/example.csv) as a template. The app processes files locally in the current tab. Files can contain up to **10,000 data rows** and **3 MB**. Use one record per line, with comma separators and decimal points or semicolon separators and decimal commas. The following headers must each appear once, in any order. Extra columns are ignored.

| Column | Reading |
| --- | --- |
| `PT08.S1(CO)` | S1 sensor response |
| `C6H6(GT)` | Benzene in µg/m³ |
| `PT08.S2(NMHC)` | S2 sensor response |
| `NOx(GT)` | Nitrogen oxides in ppb |
| `PT08.S3(NOx)` | S3 sensor response |
| `NO2(GT)` | Nitrogen dioxide in µg/m³ |
| `PT08.S4(NO2)` | S4 sensor response |
| `PT08.S5(O3)` | S5 sensor response |

The five PT08 values are raw device responses. The model requires three gas concentrations as well. Use comparable equipment and units. The optional slider link uses a cubic curve fitted to the 2004 data. Typed values and CSV readings stay independent.

The export includes the source line number, prediction and status. Invalid or missing readings leave the prediction blank. The app flags unusual benzene/S2 pairs and extrapolations. It suppresses inputs at or above one million and outputs above twice the largest training target. These software limits have no health interpretation.

## Run locally

The [site](site/) uses HTML, CSS, JavaScript modules and SVG. It needs an HTTP server to load the model. No API keys, package installation or build step are required to use the app.

```sh
git clone https://github.com/Saumyathecoder/AirWatch.git
cd AirWatch
python -m http.server 8000 --directory site
```

Open [localhost:8000](http://localhost:8000/). Run `npm test` with Node.js 22 or newer for the offline checks.

### Reproduce the results

Use Python 3.12 and Node.js 22 or newer from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python ml/train.py --output .cache/rebuilt
node tests/parity.mjs .cache/rebuilt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. The script downloads the UCI archive to `.cache/air.zip` and verifies its SHA-256 digest. You can pass `--archive path/to/air.zip` to use a local copy. Omitting `--output` regenerates the assets in `site/`.

The parity check compares all 1,950 scikit-learn predictions with JavaScript and checks for drift from the deployed model. [GitHub Actions](.github/workflows/checks.yml) runs the offline tests on pushes to master and on pull requests. Run **AirWatch checks** manually to include full retraining.

### Publish an update

GitHub Pages serves the root of the `gh-pages` branch. Only the contents of `site/` are deployed. After testing and pushing a clean master commit, run the following from that commit in a POSIX shell.

```sh
set -e
npm test
git fetch origin gh-pages
tree=$(git rev-parse HEAD:site)
release=$(git commit-tree "$tree" -p FETCH_HEAD -m "Publish AirWatch")
git push origin "$release":refs/heads/gh-pages
```

## Data and credits

- **Data** · S. Vito (2008), [Air Quality](https://doi.org/10.24432/C59K5F), UCI Machine Learning Repository. The [dataset page](https://archive.ics.uci.edu/dataset/360/air+quality) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and includes a research-use notice. AirWatch is an educational research demo. It filters missing records, selects columns, converts decimal commas to decimal points and exports a subset of complete days.
- **Original study** · S. De Vito, E. Massera, M. Piga, L. Martinotto and G. Di Francia (2008). *On field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario*. Sensors and Actuators B: Chemical, 129(2), 750–757.
- **Interface** · [DM Sans](site/assets/DM-SANS-LICENSE.txt) and [Lucide icons](site/assets/LUCIDE-LICENSE.txt) are bundled locally. The landscape is illustrative and does not depict the monitoring site.

Built by [Saumya Joshi](https://github.com/Saumyathecoder).
