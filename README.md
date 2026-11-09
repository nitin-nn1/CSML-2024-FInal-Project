# NVIDIA Stock Price Prediction: Linear Regression vs. LSTM

Final project for **Case Studies in Machine Learning**. This project predicts NVIDIA's (NVDA) next-day closing price from the previous 60 days of closing prices and compares two models:

- **Linear Regression** (scikit-learn), a simple baseline
- **LSTM** (TensorFlow/Keras), a recurrent neural network built for sequence data

## Project Structure

| File | Description |
|------|-------------|
| `Final_Project.ipynb` | Main notebook: data prep, both models, evaluation, and plot |
| `nvidia.csv` | Daily NVDA stock data, 2023-01-03 to 2024-10-14 (448 trading days) |
| `Final_Project.py` | Placeholder script (currently empty) |

### Dataset

`nvidia.csv` has these columns:

```
Date, Open, High, Low, Close, Volume, Adj Close
```

Only the `Close` column is used as the input feature and the prediction target.

## Methodology

1. **Load data:** read `nvidia.csv` with pandas and take the `Close` prices.
2. **Normalize:** scale prices to [0, 1] with `MinMaxScaler`.
3. **Build sequences:** use a sliding window of `time_steps = 60`. Each sample is 60 consecutive closing prices, and the target is the 61st day's price.
4. **Train/test split:** 80/20 split using `train_test_split` (`random_state=42`).
5. **Models:**
   - **Linear Regression:** each 60-day window is a flat 60-feature vector.
   - **LSTM:** input shape `(60, 1)`, one LSTM layer with 50 units, then a `Dense(1)` output. Trained with the Adam optimizer and MSE loss for 10 epochs, batch size 32.
6. **Evaluation:** predictions are converted back to USD and scored with **Root Mean Squared Error (RMSE)**.
7. **Visualization:** actual and predicted prices from both models are plotted on the test set.

## Results

| Model | RMSE (USD) |
|-------|-----------:|
| Linear Regression | **2.76** |
| LSTM | 4.80 |

On this dataset, **Linear Regression beat the LSTM**. Likely reasons:

- The dataset is small (~390 training sequences), which isn't enough for an LSTM to learn much more than a linear model.
- Next-day price is strongly correlated with recent prices, so a linear combination of the last 60 days is already a strong predictor.
- The LSTM was trained for only 10 epochs with no hyperparameter tuning.

> Results can vary slightly between runs because LSTM weight initialization and training are not fully deterministic.

## Getting Started

### Requirements

- Python 3.9+
- numpy
- pandas
- scikit-learn
- matplotlib
- tensorflow

### Installation

```bash
pip install numpy pandas scikit-learn matplotlib tensorflow jupyter
```

### Running

```bash
jupyter notebook Final_Project.ipynb
```

Run all cells. The notebook prints the RMSE table and shows the Actual vs. Predicted plot. Keep `nvidia.csv` in the same directory as the notebook.

## Limitations and Future Work

- **Random train/test split:** `train_test_split` shuffles the data, so the model trains on days that come after some test days. A chronological split (train on the earlier data, test on the later data) would better reflect real forecasting.
- **Scaler fit on the full dataset:** the `MinMaxScaler` is fit before splitting, so information from the test set leaks into training. Fitting it on the training data only would fix this.
- **Single feature:** only `Close` is used. Adding `Open`, `High`, `Low`, `Volume`, or technical indicators (moving averages, RSI, etc.) could help.
- **LSTM tuning:** try more epochs, early stopping, stacked LSTM layers, dropout, and different window sizes.
- **More baselines:** compare against a naive "tomorrow = today" forecast, ARIMA, or gradient-boosted trees.

## Disclaimer

This project is for educational purposes only and is not financial advice.
