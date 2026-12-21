# KrishiSahayi — AI-Based Smart Farming Assistant for Kerala

A Streamlit project scaffold based on the supplied three-page project brief. It includes:
- Crop recommendation from seven soil/weather measurements.
- A training workflow comparing Logistic Regression, KNN, Decision Tree, Random Forest and Naive Bayes.
- Separate MobileNetV2 transfer-learning workflows for rice and banana leaf classification.
- English/Malayalam interface text.
- A 60% confidence threshold for leaf predictions.
- A place to add verified bilingual disease advice.

## Important: what is and is not included
This ZIP contains application code and training scripts, **not trained AI models or datasets**. Those must be downloaded from their original sources and trained. The app will clearly tell you when a model is missing; it does not invent predictions. Disease advice is intentionally empty until you add advice verified against the Kerala Agricultural University Package of Practices or another authoritative source.

## 1. Open in VS Code
Extract the ZIP. In VS Code choose **File → Open Folder** and select `KrishiSahayi`.

Open Terminal (PowerShell) in that folder and run:

```powershell
py -m venv venv
```

Activate in PowerShell (current terminal only; does not permanently change policy):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

If you prefer Command Prompt, switch the VS Code terminal profile to **Command Prompt**, then run:

```cmd
venv\Scripts\activate.bat
```

Install dependencies:

```powershell
py -m pip install -r requirements.txt
```

Run the app:

```powershell
py -m streamlit run app.py
```

## 2. Crop recommendation dataset and model
Download the Crop Recommendation dataset (commonly distributed as `Crop_recommendation.csv`) from its original Kaggle dataset page. Check its licence and cite the exact dataset URL and author in your report. Do not create synthetic replacement records.

Put the file here:

```text
data/Crop_recommendation.csv
```

Expected columns (case-insensitive): `N, P, K, temperature, humidity, ph, rainfall, label`.

Train and compare five models:

```powershell
py training/train_crop_model.py
```

The script saves:
- `models/crop_model.joblib` — best model selected by macro F1.
- `models/crop_model_comparison.csv` — accuracy, macro precision, macro recall and macro F1 for all five.
- `models/feature_importance.csv` — if Random Forest is selected.

The application displays the top three class probabilities. They are model scores, not a guarantee of real-world crop success.

## 3. Leaf image datasets and models
The brief names Rice Leaf Disease Image Samples and BananaLSD on Mendeley Data and requests additional healthy rice leaf images. Download datasets from their original publisher pages, read the licences and cite them. Organise each crop dataset into these folders, with one subfolder per class:

```text
data/leaf_images/
  rice/
    train/<class folders>/
    validation/<class folders>/
    test/<class folders>/
  banana/
    train/<class folders>/
    validation/<class folders>/
    test/<class folders>/
```

Use the same class folder names in train, validation and test for each crop. Keep test images separate; do not use them for training or tuning. Split by plant/source where possible to reduce near-duplicate leakage. The class names are read from the folder names.

Train in Google Colab with a GPU if your local machine does not have a suitable GPU. Download or upload this project to Colab, then run:

```bash
python training/train_leaf_model.py rice
python training/train_leaf_model.py banana
```

Each run saves `models/rice_model.keras` or `models/banana_model.keras` and its corresponding `*_classes.json` file. Copy those files back into this project's `models/` folder.

The supplied script reports test accuracy and loss. For the final report, also produce per-class precision/recall, confusion matrices, training/validation accuracy and loss curves, and test with 50–100 independently collected local leaf photos as required by the brief. Do not claim these evaluations until you have actually run them.

## 4. Disease advice
Edit `utils/disease_advice.py`. Add symptom and basic advice entries for every class in both languages. Verify the content with Kerala Agricultural University Package of Practices or another authoritative source, and cite the exact section/page/source. Do not provide chemical instructions without qualified verification. The app's disease result includes the required message:

> Please confirm with your local agricultural officer before using any chemical.

## 5. Weather (optional)
Weather auto-fill is not implemented in this starter version. It can be added using OpenWeatherMap after creating an API key. The crop form remains manually editable as required by the brief.

## 6. Testing checklist
Record actual outcomes in your report; do not mark tests passed without running them.

| ID | Test | Expected result |
|---|---|---|
| T01 | Valid crop measurements after model training | Top 3 crop classes and scores |
| T02 | pH below 3 or above 10 | Input control prevents entry |
| T03 | Empty crop values | Defaults are present; validate any future optional fields |
| T04 | Clear diseased leaf | Disease class and score, if trained model supports it |
| T05 | Healthy leaf | Healthy class, if included in trained labels |
| T06 | Blurry image / confidence below 60% | Ask for clearer photo |
| T07 | Non-leaf photo | Model may misclassify; record result and consider out-of-distribution safeguards |
| T08 | Unsupported file type | Upload control rejects it |
| T09 | Switch to Malayalam | Main interface text changes |
| T10 | Phone-sized browser | Layout remains usable |
| T11 | Missing model file | App explains that model training is required |

Ask 3–5 farmers or agriculture students to try the app and record their feedback with consent.

## 7. Deployment
After local testing, push the project to GitHub. Deploy using Streamlit Community Cloud. Add trained model files using an appropriate hosting strategy if they are too large for Git. Never commit API keys or secrets. Add a `.gitignore` before publishing.

## Limitations
- Dataset performance may be much higher than performance on real farm conditions.
- Leaf models can be wrong, especially for unfamiliar backgrounds, lighting, varieties or diseases.
- A softmax confidence score is not a calibrated probability.
- This app is educational decision support and does not replace an agricultural officer.
