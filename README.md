# NVIDIA's Closing Stock Price: AI Model Comparison

**Author:** Nitin Nagavel
**Course:** Case Studies in Machine Learning, College of Natural Sciences, The University of Texas at Austin
**Instructor:** Prof. Junfeng Jiao
**Date:** December 2, 2024

This project compares two models for forecasting NVIDIA's (NVDA) daily closing stock price:

- **Linear Regression** (scikit-learn), a simple baseline
- **Univariate LSTM** (TensorFlow/Keras), a recurrent neural network commonly used for time-series forecasting

NVIDIA's stock has been highly volatile since 2021. For example, it jumped from $109.63 on May 31, 2024 to $131.88 on June 14, 2024. The goal was to see whether an LSTM handles that volatility better than a linear model, ahead of the RTX 5000 series GPU launch in early 2025.

**Main finding:** Linear Regression beat the univariate LSTM on this dataset. This was surprising, since the related work generally favors LSTMs for stock forecasting.

## Repository Contents

| File | Description |
|------|-------------|
| [`FinalReport.pdf`](FinalReport.pdf) | Full written report: introduction, related work, methods, results, conclusion, references |
| [`Final_Project.ipynb`](Final_Project.ipynb) | Notebook with data preprocessing, both models, RMSE evaluation, and a plot |
| [`nvidia.csv`](nvidia.csv) | Daily NVDA price data, 2023-01-03 to 2024-10-14 (448 trading days) |
| `Final_Project.py` | Placeholder script (currently empty) |

## Dataset

The data is [**Nvidia Stocks Historical Data**](http://www.kaggle.com/datasets/samanfatima7/nvidia-stocks-historical-data) by Saman Fatima on Kaggle (Oct 2024), which comes from Yahoo Finance.

| Column | Meaning |
|--------|---------|
| `Date` | Trading day (YYYY-MM-DD) |
| `Open` | Opening price |
| `High` | Highest price during the day |
| `Low` | Lowest price during the day |
| `Close` | Closing price (**the target**) |
| `Volume` | Number of shares traded |
| `Adj Close` | Close adjusted for splits and dividends |

The study uses only the `Close` column, so both models are univariate. It is limited to 2023 to 2024 because of how volatile NVIDIA's earlier history was.

## Methodology

1. **Normalization:** closing prices are scaled to [0, 1] using `MinMaxScaler`.
   X_scaled = (X − X_min) / (X_max − X_min)
2. **Sliding windows:** each input is the previous *N* days of closing prices, and the target is the next day's price.
3. **Train/test split:** 80% training, 20% testing.
4. **Linear Regression:** each *N*-day window is a flat feature vector.
5. **Univariate LSTM:** one LSTM layer (50 units) followed by `Dense(1)`, Adam optimizer, MSE loss, 10 epochs, batch size 32.
6. **Evaluation:** predictions are converted back to USD and scored with **Root Mean Squared Error (RMSE)**. Lower is better.

## Results

The report and the notebook in this repo use slightly different settings, so their numbers differ. In both, Linear Regression wins.

| Setup | Window | Split | Linear Regression RMSE | LSTM RMSE |
|-------|:------:|-------|:----------------------:|:---------:|
| **Final report** (`FinalReport.pdf`, Fig. 7) | 3 days | Chronological: Jan 2023 to Apr 2024 train, rest test | **4.56** | 6.80 |
| **Notebook** (`Final_Project.ipynb`, saved output) | 60 days | Random 80/20 (`random_state=42`) | **2.76** | 4.80 |

The notebook's random split mixes later days into training, which makes the task easier and gives lower errors. The report's chronological split is the more realistic forecasting test. To reproduce the report's numbers, set `time_steps = 3` in the notebook and replace `train_test_split` with a chronological split (first 80% of rows for training, last 20% for testing).

### Why Linear Regression won

- The 3-day window may be too short for an LSTM to find useful longer-term patterns.
- A univariate LSTM with ~450 days of data and only 10 epochs has little to learn from, while recent prices alone already predict the next day well.
- Both models struggled in July 2024, a period of unusual price swings.

## Getting Started

### Requirements

Python 3.9+ with:

```bash
pip install numpy pandas scikit-learn matplotlib tensorflow jupyter
```

### Running

```bash
git clone https://github.com/nitin-nn1/CSML-2024-FInal-Project.git
cd CSML-2024-FInal-Project
jupyter notebook Final_Project.ipynb
```

Run all cells. The notebook prints the RMSE table and plots actual prices against both models' predictions. Keep `nvidia.csv` in the same folder as the notebook.

> LSTM training isn't fully deterministic, so RMSE values can change a little between runs.

## Limitations and Future Work

From the report and a review of the code:

- **Short time span:** only 2023 to 2024 data is used. Testing on a longer history (e.g., from 2021, when NVDA rose about 125%) could change which model wins.
- **No outside factors:** the study ignores market trends, competitors (AMD, Intel), news, and macroeconomic conditions.
- **Univariate only:** a multivariate LSTM using `Open`, `High`, `Low`, and `Volume` could do better.
- **Small window and little tuning:** try longer windows, more epochs with early stopping, stacked layers, and dropout. Optimizing the RNN itself (Bengio et al., 2013) is another option.
- **Scaler fitting:** the `MinMaxScaler` is fit on the full dataset before splitting, so information from the test set leaks into training. Fitting it on the training data only would fix this.
- **More baselines:** compare against a naive "tomorrow = today" forecast, ARIMA, GRU, or gradient-boosted trees.

## References

Selected sources. The full scholarly and non-scholarly reference lists are in [`FinalReport.pdf`](FinalReport.pdf).

- Fatima, S. (2024). *Nvidia Stocks Historical Data*. Kaggle.
- Pan, Y. (2024). Compare of Linear Regression Model and LSTM Neural Network in Machine Learning. *ICDSE 2024*, 218–223.
- Xiao, J., Bi, S., & Deng, T. (2024). Comparative analysis of LSTM, GRU, and Transformer models for stock price prediction. *arXiv:2411.05790*.
- Chlebus, M., Dyczko, M., & Woźniak, M. (2021). NVIDIA's stock returns prediction using machine learning techniques for time series forecasting problem. *Central European Economic Journal*, 8(55).
- Makinde, A. (2024). Optimizing time series forecasting: Adam vs. Nesterov accelerated gradient on LSTM and GRU networks. *arXiv:2410.01843*.
- Mushailov, J. (2021). LSTM Framework for Univariate Time-Series Prediction. *Towards Data Science*.
- Chollet, F., et al. (2015). *Keras*.

## Disclaimer

This is an academic project for educational purposes only and is not financial advice.
