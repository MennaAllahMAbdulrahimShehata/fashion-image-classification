# Fashion Image Classification

A CNN that recognizes 10 types of clothing in small grayscale images.

## Data
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist): 70,000 images of 28×28 pixels (60,000 train, 10,000 test), balanced across 10 classes. Keras downloads it automatically.

## Results (test set)
| Model | Accuracy |
|---|---|
| Baseline (one hidden dense layer) | 86.9% |
| **CNN** | **91.3%** |

The hardest class is **Shirt** (recall 0.63): it looks like T-shirts, pullovers and coats at 28×28.

![Confusion matrix](assets/confusion_matrix.png)

## Run
```bash
pip install -r requirements.txt
python src/train.py   # trains and saves the model
python app.py         # Gradio interface
```

The model was trained on light items on a black background, so ordinary photos will be classified poorly.

## Structure
- `src/train.py` – baseline, CNN, evaluation
- `app.py` – Gradio app
- `notebooks/fashion_mnist.ipynb` – exploration and error analysis (Colab)

## بالعربي
موديل CNN بيعرف نوع قطعة اللبس من صورة صغيرة أبيض وأسود. دقته حوالي 91% مقارنة بـ87% للموديل البسيط. أصعب فئة هي القميص لأنه شبه التيشيرت والبلوفر والجاكيت.
