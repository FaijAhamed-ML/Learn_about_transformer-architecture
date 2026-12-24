# Learn About Transformer Architecture 

A beginner-friendly introduction to Transformers, using a pre-trained **BERT** model from Hugging Face in both **PyTorch** and **TensorFlow**.

## 📌 What this repo covers

- Loading a pre-trained BERT tokenizer and model (`bert-base-uncased`)
- Turning a sentence into model-ready tensors
- Running a forward pass through the model
- Inspecting the shape of the final hidden states

## 📂 Notebooks

| Notebook | Framework | Model class |
|---|---|---|
| `Learn_transformers.ipynb` | PyTorch | `BertModel` |
| `Learn_transformer2.ipynb` | TensorFlow | `TFBertModel` |

## 🔄 Workflow

```
Sentence → Tokenizer → Token IDs + Attention Mask → BERT → Hidden States
```

The output `last_hidden_state` has the shape `(batch_size, sequence_length, hidden_size)`:

- **batch_size:** number of sentences (1 here)
- **sequence_length:** number of tokens, including `[CLS]` and `[SEP]`
- **hidden_size:** 768 for `bert-base-uncased`

## 🧠 Key concepts

- **Self-attention:** each token looks at the other tokens to understand its context.
- **Multi-head attention:** several attention heads learn different relationships in parallel.
- **Positional embeddings:** give the model information about word order.
- **Encoder-only design:** BERT uses only the encoder part of the Transformer and reads context from both directions.

## Getting started

```bash
git clone https://github.com/FaijAhamed-ML/Learn_about_transformer-architecture.git
cd Learn_about_transformer-architecture
pip install "transformers<5" torch tensorflow tf-keras notebook
jupyter notebook
```

> **Note:** `TFBertModel` was removed in Transformers v5, so install a 4.x version to run the TensorFlow notebook.

The pre-trained model is downloaded automatically on the first run.

## 💻 Quick example (PyTorch)

```python
from transformers import BertTokenizer, BertModel

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")

text = "Transformers are powerful models for NLP tasks"
inputs = tokenizer(text, return_tensors="pt")
outputs = model(**inputs)

print("Hidden States Shape:", outputs.last_hidden_state.shape)
```

## Next steps

- Visualize BERT's attention weights
- Fine-tune BERT for text classification
- Build self-attention and an encoder block from scratch

## 👤 Author

**Faijahamed**: [GitHub](https://github.com/FaijAhamed-ML)
