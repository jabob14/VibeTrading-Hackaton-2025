# =========================================================================
# DO NOT EDIT FROM THIS POINT DOWNWARDS
# =========================================================================

import pandas as pd
import numpy as np
import joblib

import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
CURRENT_STRATEGY_PATH = os.path.abspath(__file__)


try:
    from backtest_engine import run_single_stock_analysis
    from data.load_data import load_training_data 
except ImportError:
    print("FATAL ERROR: Could not import backtest_engine.py. Check your directory structure.")
    exit()


print("\n--- LOADING TRAINING DATA ---")
df = load_training_data()
if df.empty:
    print("Cannot proceed without data. Exiting.")
    exit()

SUBMISSION_FOLDER = os.path.join(project_root, 'submissions')

# Ensure the submission directory exists
if not os.path.exists(SUBMISSION_FOLDER):
    os.makedirs(SUBMISSION_FOLDER)

# =========================================================================
# EDIT FROM THIS POINT DOWNWARDS
# =========================================================================

# Import technical indicators library (Close-price based indicators)
from technical_indicators import sma, ema, rsi, macd, bollinger_bands, momentum, roc

# --- CONFIGURATION (Participants can adjust these) ---
TEAM_NAME = "my_team_name"
SUBMISSION_NAME = f'{TEAM_NAME}_submission.joblib'
INITIAL_CAPITAL = 10000.0

# Moving Average Windows
FAST_WINDOW = 10
MEDIUM_WINDOW = 20
SLOW_WINDOW = 50
VERY_SLOW_WINDOW = 100

# Prediction and Signal Parameters
N_DAYS_PREDICT = 5                # Prediction horizon (days)
CONFIDENCE_THRESHOLD = 0.55       # Only trade when model confidence > 55%

# Model Hyperparameters
N_ESTIMATORS = 150                # Number of trees in gradient boosting
MAX_DEPTH = 5                     # Maximum tree depth (prevents overfitting)
LEARNING_RATE = 0.05              # Learning rate for boosting
# ---------------------------------------------------

print("\n--- FEATURE ENGINEERING ---")

# =========================================================================
# SECTION A: COMPREHENSIVE TECHNICAL INDICATORS (Close-based)
# =========================================================================

# ----- TREND FEATURES -----
# Multiple Moving Averages for trend detection at different timeframes
df['SMA_Fast'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: sma(x, period=FAST_WINDOW)
)
df['SMA_Medium'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: sma(x, period=MEDIUM_WINDOW)
)
df['SMA_Slow'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: sma(x, period=SLOW_WINDOW)
)
df['SMA_Very_Slow'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: sma(x, period=VERY_SLOW_WINDOW)
)

# Exponential Moving Averages (more weight on recent prices)
df['EMA_Fast'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: ema(x, period=FAST_WINDOW)
)
df['EMA_Medium'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: ema(x, period=MEDIUM_WINDOW)
)

# Moving Average Differences (trend signals - normalized by price)
df['MA_Diff_Fast_Med'] = (df['SMA_Fast'] - df['SMA_Medium']) / df['Close']
df['MA_Diff_Fast_Slow'] = (df['SMA_Fast'] - df['SMA_Slow']) / df['Close']
df['MA_Diff_Med_Slow'] = (df['SMA_Medium'] - df['SMA_Slow']) / df['Close']
df['MA_Diff_Slow_VSlow'] = (df['SMA_Slow'] - df['SMA_Very_Slow']) / df['Close']

# EMA vs SMA difference (momentum indicator)
df['EMA_SMA_Diff'] = (df['EMA_Fast'] - df['SMA_Fast']) / df['Close']

# Price position relative to moving averages (normalized)
df['Price_vs_SMA_Fast'] = (df['Close'] - df['SMA_Fast']) / df['SMA_Fast']
df['Price_vs_SMA_Medium'] = (df['Close'] - df['SMA_Medium']) / df['SMA_Medium']
df['Price_vs_SMA_Slow'] = (df['Close'] - df['SMA_Slow']) / df['SMA_Slow']
df['Price_vs_SMA_VSlow'] = (df['Close'] - df['SMA_Very_Slow']) / df['SMA_Very_Slow']

# ----- MOMENTUM FEATURES -----
# RSI - Relative Strength Index at different periods
df['RSI_7'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: rsi(x, period=7)
)
df['RSI_14'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: rsi(x, period=14)
)
df['RSI_21'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: rsi(x, period=21)
)

# MACD - Moving Average Convergence Divergence
macd_result = df.groupby(level='Ticker')['Close'].apply(
    lambda x: pd.DataFrame({
        'MACD_Line': macd(x, fast=12, slow=26, signal=9)[0],
        'MACD_Signal': macd(x, fast=12, slow=26, signal=9)[1],
        'MACD_Hist': macd(x, fast=12, slow=26, signal=9)[2]
    }, index=x.index)
)
df['MACD_Line'] = macd_result['MACD_Line'].droplevel(0)
df['MACD_Signal'] = macd_result['MACD_Signal'].droplevel(0)
df['MACD_Hist'] = macd_result['MACD_Hist'].droplevel(0)

# Normalize MACD by price
df['MACD_Line_Norm'] = df['MACD_Line'] / df['Close']
df['MACD_Hist_Norm'] = df['MACD_Hist'] / df['Close']

# Rate of Change - Price momentum at different lookbacks
df['ROC_3'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: roc(x, period=3)
)
df['ROC_5'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: roc(x, period=5)
)
df['ROC_10'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: roc(x, period=10)
)
df['ROC_20'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: roc(x, period=20)
)

# Momentum indicator
df['Momentum_10'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: momentum(x, period=10)
) / df['Close']  # Normalize

df['Momentum_20'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: momentum(x, period=20)
) / df['Close']  # Normalize

# ----- VOLATILITY FEATURES -----
# Bollinger Bands
bb_result = df.groupby(level='Ticker')['Close'].apply(
    lambda x: pd.DataFrame({
        'BB_Upper': bollinger_bands(x, period=20, std_dev=2.0)[0],
        'BB_Middle': bollinger_bands(x, period=20, std_dev=2.0)[1],
        'BB_Lower': bollinger_bands(x, period=20, std_dev=2.0)[2]
    }, index=x.index)
)
df['BB_Upper'] = bb_result['BB_Upper'].droplevel(0)
df['BB_Middle'] = bb_result['BB_Middle'].droplevel(0)
df['BB_Lower'] = bb_result['BB_Lower'].droplevel(0)

# Bollinger Band Width (volatility measure)
df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']

# Price position within Bollinger Bands (0 = lower band, 1 = upper band)
df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])

# Rolling standard deviation of returns (volatility at different windows)
df['Return_Std_5'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: x.pct_change().rolling(window=5).std()
)
df['Return_Std_10'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: x.pct_change().rolling(window=10).std()
)
df['Return_Std_20'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: x.pct_change().rolling(window=20).std()
)

# Volatility ratio (short-term vs long-term)
df['Vol_Ratio'] = df['Return_Std_5'] / df['Return_Std_20']

# Daily returns
df['Daily_Return'] = df.groupby(level='Ticker')['Close'].pct_change()

# =========================================================================
# SECTION B: DERIVED & INTERACTION FEATURES
# =========================================================================

# ----- LAGGED FEATURES (Previous day values) -----
df['RSI_14_Lag1'] = df.groupby(level='Ticker')['RSI_14'].shift(1)
df['RSI_14_Lag2'] = df.groupby(level='Ticker')['RSI_14'].shift(2)
df['MACD_Hist_Lag1'] = df.groupby(level='Ticker')['MACD_Hist'].shift(1)
df['MACD_Hist_Lag2'] = df.groupby(level='Ticker')['MACD_Hist'].shift(2)
df['ROC_5_Lag1'] = df.groupby(level='Ticker')['ROC_5'].shift(1)
df['Daily_Return_Lag1'] = df.groupby(level='Ticker')['Daily_Return'].shift(1)
df['Daily_Return_Lag2'] = df.groupby(level='Ticker')['Daily_Return'].shift(2)

# ----- FEATURE INTERACTIONS -----
# RSI combined with volatility (volatility-adjusted momentum)
df['RSI_Vol_Interaction'] = df['RSI_14'] * df['Return_Std_10']

# RSI change (momentum of momentum)
df['RSI_Change'] = df['RSI_14'] - df['RSI_14_Lag1']

# MACD momentum change (acceleration)
df['MACD_Acceleration'] = df['MACD_Hist'] - df['MACD_Hist_Lag1']

# Price momentum consistency (agreement between timeframes)
df['Momentum_Consistency'] = np.sign(df['ROC_5']) * np.sign(df['ROC_10']) * np.sign(df['ROC_20'])

# Trend alignment score (how many MAs are aligned)
df['Trend_Alignment'] = (
    np.sign(df['MA_Diff_Fast_Med']) + 
    np.sign(df['MA_Diff_Fast_Slow']) + 
    np.sign(df['MA_Diff_Med_Slow'])
) / 3

# Mean reversion indicator (extreme RSI + extreme BB position)
df['Mean_Reversion_Signal'] = (50 - df['RSI_14']) * (0.5 - df['BB_Position'])

# Trend strength (absolute RSI deviation from 50)
df['Trend_Strength'] = np.abs(df['RSI_14'] - 50)

# Cumulative return over past 5 days
df['Cum_Return_5'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: x.pct_change(5)
)

# Distance from 52-week high (approximated with 252 trading days)
df['High_252'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: x.rolling(window=252, min_periods=50).max()
)
df['Dist_From_High'] = (df['Close'] - df['High_252']) / df['High_252']

# =========================================================================
# TARGET VARIABLE DEFINITION (Classification: Up = 1, Down = 0)
# =========================================================================

df['Future_Return'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: x.pct_change(N_DAYS_PREDICT).shift(-N_DAYS_PREDICT)
)

# Binary classification target
df['Future_Return_Class'] = np.where(df['Future_Return'] > 0, 1, 0)

# Drop rows with NaN values (from rolling calculations and future shift)
df.dropna(inplace=True)

# =========================================================================
# FEATURE SELECTION - ALL ENGINEERED FEATURES (Close-based only)
# =========================================================================

FEATURE_COLS = [
    # Trend Features (Moving Averages)
    'MA_Diff_Fast_Med', 'MA_Diff_Fast_Slow', 'MA_Diff_Med_Slow', 'MA_Diff_Slow_VSlow',
    'EMA_SMA_Diff',
    'Price_vs_SMA_Fast', 'Price_vs_SMA_Medium', 'Price_vs_SMA_Slow', 'Price_vs_SMA_VSlow',
    
    # Momentum Features
    'RSI_7', 'RSI_14', 'RSI_21',
    'MACD_Line_Norm', 'MACD_Hist_Norm',
    'ROC_3', 'ROC_5', 'ROC_10', 'ROC_20',
    'Momentum_10', 'Momentum_20',
    
    # Volatility Features
    'BB_Width', 'BB_Position',
    'Return_Std_5', 'Return_Std_10', 'Return_Std_20',
    'Vol_Ratio',
    'Daily_Return',
    
    # Lagged Features
    'RSI_14_Lag1', 'RSI_14_Lag2',
    'MACD_Hist_Lag1', 'MACD_Hist_Lag2',
    'ROC_5_Lag1',
    'Daily_Return_Lag1', 'Daily_Return_Lag2',
    
    # Interaction & Derived Features
    'RSI_Vol_Interaction', 'RSI_Change',
    'MACD_Acceleration', 'Momentum_Consistency',
    'Trend_Alignment', 'Mean_Reversion_Signal', 'Trend_Strength',
    'Cum_Return_5', 'Dist_From_High'
]

print(f"Total features: {len(FEATURE_COLS)}")

# =========================================================================
# MODEL DEFINITION SECTION - GRADIENT BOOSTING CLASSIFIER
# =========================================================================

print(f"\n--- MODEL TRAINING ---")

# Split data (80% train, 20% test)
train_size = int(len(df) * 0.80)

X = df[FEATURE_COLS]
y = df['Future_Return_Class']  # Binary classification target

X_train = X.iloc[:train_size]
y_train = y.iloc[:train_size]
X_test = X.iloc[train_size:]
y_test = y.iloc[train_size:]

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# Scale features for better model performance
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Gradient Boosting Classifier - powerful ensemble method
from sklearn.ensemble import GradientBoostingClassifier

model = GradientBoostingClassifier(
    n_estimators=N_ESTIMATORS,      # Number of boosting stages
    max_depth=MAX_DEPTH,            # Maximum depth of trees
    learning_rate=LEARNING_RATE,    # Shrinks contribution of each tree
    min_samples_split=20,           # Minimum samples to split a node
    min_samples_leaf=10,            # Minimum samples in leaf node
    subsample=0.8,                  # Fraction of samples for each tree
    random_state=42                 # Reproducibility
)

model.fit(X_train_scaled, y_train)

# Print training accuracy
train_accuracy = model.score(X_train_scaled, y_train)
test_accuracy = model.score(X_test_scaled, y_test)
print(f"Training accuracy: {train_accuracy:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")

# Feature importance analysis
feature_importance = pd.DataFrame({
    'feature': FEATURE_COLS,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# =========================================================================
# TRADING SIGNAL GENERATION WITH CONFIDENCE THRESHOLD
# =========================================================================

print("\n--- GENERATING TRADING SIGNALS ---")

df_local_test = df.iloc[train_size:].copy()

# Get probability predictions (confidence scores)
probabilities = model.predict_proba(X_test_scaled)
prob_up = probabilities[:, 1]  # Probability of class 1 (price going up)

df_local_test['Predicted_Prob'] = prob_up
df_local_test['Predicted_Return'] = prob_up  # Store for compatibility

# Signal Generation with Confidence Threshold
# Only buy when model confidence exceeds threshold
df_local_test['Signal'] = np.where(
    df_local_test['Predicted_Prob'] > CONFIDENCE_THRESHOLD, 
    1,  # Buy signal
    0   # Hold/No position
)

# Print signal statistics
total_days = len(df_local_test)
buy_signals = df_local_test['Signal'].sum()
print(f"Total trading days: {total_days}")
print(f"Buy signals generated: {buy_signals} ({100*buy_signals/total_days:.1f}%)")
print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}")

# =========================================================================
# DO NOT EDIT FROM THIS POINT DOWNWARDS
# =========================================================================

print("\n--- RUNNING BACKTEST ---")

TICKERS_IN_TEST = df_local_test.index.get_level_values('Ticker').unique()

for ticker in TICKERS_IN_TEST:
    df_ticker_data = df_local_test.loc[(slice(None), ticker), :].droplevel('Ticker')
    run_single_stock_analysis(
        df_ticker_data, 
        ticker, 
        INITIAL_CAPITAL, 
        TEAM_NAME, 
        strategy_file_path=CURRENT_STRATEGY_PATH
    )

# =========================================================================
# MODEL SAVING (DO NOT MODIFY)
# =========================================================================

FULL_SUBMISSION_PATH = os.path.join(SUBMISSION_FOLDER, SUBMISSION_NAME)
joblib.dump(model, FULL_SUBMISSION_PATH)
print(f"\nSUBMISSION READY: Model saved as {FULL_SUBMISSION_PATH}")