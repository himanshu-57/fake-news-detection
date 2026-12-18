# Fake News Detection (BERT)

Paste a news article and get a prediction of whether it is real or fake. The app runs a BERT model fine-tuned on about 34,000 labelled articles.

**Live demo:** https://fake-news-detection-nvcn7jnblw5bmqqwvbdewx.streamlit.app/

**Model:** https://huggingface.co/himanshu-57/fake-news-bert

## How it works

Article → cleaning → tokenizer (256 tokens) → fine-tuned BERT → real/fake probability

1. The dataset is an ISOT-derived fake/real news set (about 34,000 articles, balanced between classes) loaded from Hugging Face.
2. 2. Cleaning removes URLs, "Reuters" mentions, image-caption leftovers (such as "Featured Image" and "Getty Images") and duplicate articles. This leaves 34,098 articles.
3. The data is split 70/15/15 with a stratified split and a fixed seed: 23,868 train, 5,115 validation, 5,115 test.
4. `bert-base-uncased` is fine-tuned for 2 epochs (learning rate 2e-5, batch size 32, max length 256, fp16) on a Kaggle T4 GPU. The best checkpoint is picked by validation F1.
5. The Streamlit app tokenizes the pasted article, runs the model and shows the predicted label and the model’s confidence.

## Results

On the held-out test set of 5,115 articles: accuracy 99.51%, F1 0.9951.

Of the 2,557 fake articles, 2,535 were caught and 22 were called real. Of the 2,558 real articles, 2,555 were correct and 3 were called fake.

## Avoiding data leakage

Before training, a quick TF-IDF and logistic regression check showed that the dataset contained shortcuts. About 22.5% of real articles mentioned "Reuters" compared with 1.3% of fake ones, and words like "image", "getty" and "pic.twitter.com" appeared mostly in fake articles because of how they were scraped. These were removed so the model has to learn from the writing itself. Duplicates were also dropped so the same article cannot appear in both train and test.

## Tech stack

Python, Streamlit, Hugging Face Transformers, PyTorch, scikit-learn, pandas

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The model is downloaded from Hugging Face on first run.

## Limitations

- The dataset is easy. Fake and real articles differ a lot in writing style, which helps explain the 99.5% score. The model has probably learned the style of professional reporting, not whether the claims are true.
- Accuracy on articles from other outlets, topics or years will likely be lower.
- Only the first 256 tokens of an article are read.
- It does not check facts against any outside source.