# AI Agent for Multimodal Disaster Intelligence

Fuses a fine-tuned **RoBERTa** model (social media / tweet text) and a fine-tuned
**ViT** model (satellite imagery) into a single "Disaster Intelligence Agent"
with a Streamlit front end.

## Project structure

```
disaster_ai_agent/
├── config.py               # all paths & hyperparameters — edit this first
├── data_prep.py             # dataset loading/preprocessing for both datasets
├── train_text_model.py      # fine-tunes RoBERTa on disaster tweets
├── train_image_model.py     # fine-tunes ViT on satellite hurricane images
├── models/
│   └── fusion_agent.py      # DisasterIntelligenceAgent — combines both models
├── app.py                    # Streamlit UI
├── requirements.txt
└── README.md
```

## 1. Setup in VS Code

```bash
# create & activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

# install dependencies
pip install -r requirements.txt
```

Open the folder in VS Code (`File > Open Folder`) and select the `venv`
interpreter (`Ctrl+Shift+P` → "Python: Select Interpreter").

## 2. Get the datasets

Download from Kaggle and unzip into a `data/` folder in the project root:

1. **Disaster Tweets** — https://www.kaggle.com/datasets/vstepanenko/disaster-tweets
   → unzip so the CSV sits at `data/disaster_tweets/tweets.csv`
2. **Satellite Images of Hurricane Damage** — https://www.kaggle.com/datasets/kmader/satellite-images-of-hurricane
   → unzip into `data/satellite_hurricane/` (keeps its `train_another/`,
   `validation_another/`, `test_another/` subfolders with `damage/` and
   `no_damage/` class folders inside each)

If your unzipped folder/column names differ, just edit the paths at the top
of `config.py` — everything else references that file.

Verify your paths are correct:
```bash
python data_prep.py
```
This prints dataset sizes and flags any missing/misnamed files.

## 3. Train the models

```bash
python train_text_model.py     # fine-tunes RoBERTa (~5-15 min on GPU, longer on CPU)
python train_image_model.py    # fine-tunes ViT (~10-30 min on GPU, longer on CPU)
```

Checkpoints are saved to `checkpoints/roberta_disaster_text/` and
`checkpoints/vit_disaster_image/`. Training will print per-epoch accuracy,
precision, recall, and F1 so you can quote validation accuracy in your
project report.

> You can run the Streamlit app **before** training too — `fusion_agent.py`
> automatically falls back to the untrained base checkpoints so you can test
> the UI end-to-end first, then re-run after training for real accuracy.

## 4. Run the Streamlit app

```bash
streamlit run app.py
```

This opens the app at `http://localhost:8501`. Enter tweet text and/or
upload a satellite image, then click **Run Disaster Intelligence Agent** to
see the text-branch score, image-branch score, and the fused severity score.

## Notes for your project report

- **Model justification**: RoBERTa was chosen over BERT/other text models for
  its strength on informal social-media text; ViT was chosen over CNN
  baselines for its strong transfer-learning performance on image
  classification with limited fine-tuning data. Both are combined via a
  late-fusion layer — this is the "Multimodal Transformer" component, since
  a single end-to-end multimodal model isn't feasible without paired
  image-text training data.
- **Metrics to report**: use the accuracy/precision/recall/F1 printed at the
  end of each training script for your evaluation section.
- CLIP was considered but not used as the primary model, since supervised
  fine-tuning of RoBERTa/ViT on your labeled datasets outperforms CLIP's
  zero-shot classification for this specific task.
