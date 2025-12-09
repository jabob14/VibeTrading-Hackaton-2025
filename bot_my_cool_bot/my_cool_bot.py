# =========================================================================
# DO NOT EDIT FROM THIS POINT DOWNWARDS
# =========================================================================

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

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

# Moving Average Windows - Optimized for responsiveness
FAST_WINDOW = 5
MEDIUM_WINDOW = 15
SLOW_WINDOW = 30
VERY_SLOW_WINDOW = 60

# Prediction and Signal Parameters - BEST WORKING
N_DAYS_PREDICT = 3                # 3-day horizon (sweet spot)
BASE_CONFIDENCE_THRESHOLD = 0.51  # Base threshold (slightly lower for more signals)
HIGH_VOL_THRESHOLD = 0.56         # Higher threshold in volatile markets
LOW_VOL_THRESHOLD = 0.48          # Lower threshold in calm/trending markets

# Model Hyperparameters - BEST WORKING
MAX_ITER = 300                    # Max iterations for HistGradientBoosting
MAX_DEPTH = 4                     # Slightly shallower to prevent overfitting
LEARNING_RATE = 0.08              # Slightly higher learning rate
MIN_SAMPLES_LEAF = 30             # More samples per leaf for stability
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
df['EMA_Slow'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: ema(x, period=SLOW_WINDOW)
)

# Moving Average Differences (trend signals - normalized by price)
df['MA_Diff_Fast_Med'] = (df['SMA_Fast'] - df['SMA_Medium']) / df['Close']
df['MA_Diff_Fast_Slow'] = (df['SMA_Fast'] - df['SMA_Slow']) / df['Close']
df['MA_Diff_Med_Slow'] = (df['SMA_Medium'] - df['SMA_Slow']) / df['Close']
df['MA_Diff_Slow_VSlow'] = (df['SMA_Slow'] - df['SMA_Very_Slow']) / df['Close']

# EMA vs SMA difference (momentum indicator)
df['EMA_SMA_Diff'] = (df['EMA_Fast'] - df['SMA_Fast']) / df['Close']

# EMA slope (trend direction and strength)
df['EMA_Slope'] = df.groupby(level='Ticker')['EMA_Medium'].transform(
    lambda x: x.pct_change(3)
)

# Price position relative to moving averages (normalized)
df['Price_vs_SMA_Fast'] = (df['Close'] - df['SMA_Fast']) / df['SMA_Fast']
df['Price_vs_SMA_Medium'] = (df['Close'] - df['SMA_Medium']) / df['SMA_Medium']
df['Price_vs_SMA_Slow'] = (df['Close'] - df['SMA_Slow']) / df['SMA_Slow']
df['Price_vs_SMA_VSlow'] = (df['Close'] - df['SMA_Very_Slow']) / df['SMA_Very_Slow']

# Price vs EMA (more responsive than SMA)
df['Price_vs_EMA_Fast'] = (df['Close'] - df['EMA_Fast']) / df['EMA_Fast']
df['Price_vs_EMA_Slow'] = (df['Close'] - df['EMA_Slow']) / df['EMA_Slow']

# ----- MOMENTUM FEATURES -----
# RSI - Relative Strength Index at different periods
df['RSI_5'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: rsi(x, period=5)
)
df['RSI_7'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: rsi(x, period=7)
)
df['RSI_14'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: rsi(x, period=14)
)
df['RSI_21'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: rsi(x, period=21)
)

# MACD - Moving Average Convergence Divergence (faster settings)
macd_result = df.groupby(level='Ticker')['Close'].apply(
    lambda x: pd.DataFrame({
        'MACD_Line': macd(x, fast=8, slow=17, signal=9)[0],
        'MACD_Signal': macd(x, fast=8, slow=17, signal=9)[1],
        'MACD_Hist': macd(x, fast=8, slow=17, signal=9)[2]
    }, index=x.index)
)
df['MACD_Line'] = macd_result['MACD_Line'].droplevel(0)
df['MACD_Signal'] = macd_result['MACD_Signal'].droplevel(0)
df['MACD_Hist'] = macd_result['MACD_Hist'].droplevel(0)

# Normalize MACD by price
df['MACD_Line_Norm'] = df['MACD_Line'] / df['Close']
df['MACD_Hist_Norm'] = df['MACD_Hist'] / df['Close']

# Rate of Change - Price momentum at different lookbacks
df['ROC_2'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: roc(x, period=2)
)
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
df['Momentum_5'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: momentum(x, period=5)
) / df['Close']  # Normalize

df['Momentum_10'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: momentum(x, period=10)
) / df['Close']  # Normalize

df['Momentum_20'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: momentum(x, period=20)
) / df['Close']  # Normalize

# ----- VOLATILITY FEATURES -----
# Bollinger Bands (tighter settings for faster signals)
bb_result = df.groupby(level='Ticker')['Close'].apply(
    lambda x: pd.DataFrame({
        'BB_Upper': bollinger_bands(x, period=15, std_dev=2.0)[0],
        'BB_Middle': bollinger_bands(x, period=15, std_dev=2.0)[1],
        'BB_Lower': bollinger_bands(x, period=15, std_dev=2.0)[2]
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
df['Return_Std_40'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: x.pct_change().rolling(window=40).std()
)

# Volatility ratio (short-term vs long-term) - regime detection
df['Vol_Ratio_5_20'] = df['Return_Std_5'] / df['Return_Std_20']
df['Vol_Ratio_10_40'] = df['Return_Std_10'] / df['Return_Std_40']

# Volatility percentile (where current vol stands historically)
df['Vol_Percentile'] = df.groupby(level='Ticker')['Return_Std_10'].transform(
    lambda x: x.rolling(window=60).apply(lambda y: (y.iloc[-1] > y[:-1]).mean() if len(y) > 1 else 0.5, raw=False)
)

# Daily returns
df['Daily_Return'] = df.groupby(level='Ticker')['Close'].pct_change()

# =========================================================================
# SECTION B: ADVANCED DERIVED & INTERACTION FEATURES
# =========================================================================

# ----- LAGGED FEATURES (Previous day values) -----
df['RSI_14_Lag1'] = df.groupby(level='Ticker')['RSI_14'].shift(1)
df['RSI_14_Lag2'] = df.groupby(level='Ticker')['RSI_14'].shift(2)
df['RSI_14_Lag3'] = df.groupby(level='Ticker')['RSI_14'].shift(3)
df['MACD_Hist_Lag1'] = df.groupby(level='Ticker')['MACD_Hist'].shift(1)
df['MACD_Hist_Lag2'] = df.groupby(level='Ticker')['MACD_Hist'].shift(2)
df['ROC_5_Lag1'] = df.groupby(level='Ticker')['ROC_5'].shift(1)
df['ROC_5_Lag2'] = df.groupby(level='Ticker')['ROC_5'].shift(2)
df['Daily_Return_Lag1'] = df.groupby(level='Ticker')['Daily_Return'].shift(1)
df['Daily_Return_Lag2'] = df.groupby(level='Ticker')['Daily_Return'].shift(2)
df['Daily_Return_Lag3'] = df.groupby(level='Ticker')['Daily_Return'].shift(3)

# ----- PRICE VELOCITY & ACCELERATION -----
# Price velocity (first derivative of price)
df['Price_Velocity'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: x.pct_change(2)
)
# Price acceleration (second derivative - change in velocity)
df['Price_Acceleration'] = df.groupby(level='Ticker')['Price_Velocity'].transform(
    lambda x: x.diff()
)

# ----- FEATURE INTERACTIONS -----
# RSI combined with volatility (volatility-adjusted momentum)
df['RSI_Vol_Interaction'] = (df['RSI_14'] - 50) * df['Return_Std_10']

# RSI change (momentum of momentum)
df['RSI_Change'] = df['RSI_14'] - df['RSI_14_Lag1']
df['RSI_Change_3d'] = df['RSI_14'] - df['RSI_14_Lag3']

# MACD momentum change (acceleration)
df['MACD_Acceleration'] = df['MACD_Hist'] - df['MACD_Hist_Lag1']

# ROC acceleration
df['ROC_Acceleration'] = df['ROC_5'] - df['ROC_5_Lag1']

# Price momentum consistency (agreement between timeframes)
df['Momentum_Consistency'] = np.sign(df['ROC_3']) * np.sign(df['ROC_5']) * np.sign(df['ROC_10'])

# Multi-timeframe momentum score
df['Momentum_Score'] = (
    np.sign(df['ROC_2']) + 
    np.sign(df['ROC_3']) + 
    np.sign(df['ROC_5']) + 
    np.sign(df['ROC_10'])
) / 4

# Trend alignment score (how many MAs are aligned)
df['Trend_Alignment'] = (
    np.sign(df['MA_Diff_Fast_Med']) + 
    np.sign(df['MA_Diff_Fast_Slow']) + 
    np.sign(df['MA_Diff_Med_Slow']) +
    np.sign(df['MA_Diff_Slow_VSlow'])
) / 4

# Mean reversion indicator (extreme RSI + extreme BB position)
df['Mean_Reversion_Signal'] = (50 - df['RSI_14']) * (0.5 - df['BB_Position'])

# Trend strength (absolute RSI deviation from 50)
df['Trend_Strength'] = np.abs(df['RSI_14'] - 50)

# RSI divergence indicator (price going up but RSI going down = bearish divergence)
df['RSI_Divergence'] = np.sign(df['ROC_5']) * np.sign(df['RSI_Change'])

# Cumulative returns over different windows
df['Cum_Return_3'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: x.pct_change(3)
)
df['Cum_Return_5'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: x.pct_change(5)
)
df['Cum_Return_10'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: x.pct_change(10)
)

# ----- Z-SCORE FEATURES (Mean Reversion Signals) -----
# Price z-score (how far from mean)
df['Price_ZScore_20'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: (x - x.rolling(20).mean()) / x.rolling(20).std()
)
df['Price_ZScore_40'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: (x - x.rolling(40).mean()) / x.rolling(40).std()
)

# RSI z-score (normalized RSI)
df['RSI_ZScore'] = df.groupby(level='Ticker')['RSI_14'].transform(
    lambda x: (x - x.rolling(30).mean()) / x.rolling(30).std()
)

# ----- REGIME DETECTION -----
# Volatility regime (high/low vol environment)
df['Vol_Regime'] = np.where(df['Vol_Percentile'] > 0.7, 1, 
                            np.where(df['Vol_Percentile'] < 0.3, -1, 0))

# Trend regime (strong trend vs ranging)
df['Trend_Regime'] = np.where(df['Trend_Strength'] > 25, 1, 0)

# Distance from 52-week high (approximated with 252 trading days)
df['High_252'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: x.rolling(window=252, min_periods=50).max()
)
df['Dist_From_High'] = (df['Close'] - df['High_252']) / df['High_252']

# Distance from 60-day high/low (shorter term)
df['High_60'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: x.rolling(window=60, min_periods=20).max()
)
df['Low_60'] = df.groupby(level='Ticker')['Close'].transform(
    lambda x: x.rolling(window=60, min_periods=20).min()
)
df['Dist_From_High_60'] = (df['Close'] - df['High_60']) / df['High_60']
df['Position_In_Range_60'] = (df['Close'] - df['Low_60']) / (df['High_60'] - df['Low_60'])

# ----- ROLLING SKEWNESS (Asymmetry Detection) -----
df['Return_Skew_20'] = df.groupby(level='Ticker')['Daily_Return'].transform(
    lambda x: x.rolling(window=20).skew()
)

# ----- CONSECUTIVE DAYS UP/DOWN -----
def count_consecutive(series):
    """Count consecutive positive/negative days"""
    sign = np.sign(series)
    # Reset count when sign changes
    sign_change = sign != sign.shift(1)
    groups = sign_change.cumsum()
    return series.groupby(groups).cumcount() + 1

df['Consecutive_Days'] = df.groupby(level='Ticker')['Daily_Return'].transform(
    lambda x: count_consecutive(x) * np.sign(x)
)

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
# FEATURE SELECTION - OPTIMIZED FEATURE SET
# =========================================================================

FEATURE_COLS = [
    # Trend Features (Moving Averages)
    'MA_Diff_Fast_Med', 'MA_Diff_Fast_Slow', 'MA_Diff_Med_Slow', 'MA_Diff_Slow_VSlow',
    'EMA_SMA_Diff', 'EMA_Slope',
    'Price_vs_SMA_Fast', 'Price_vs_SMA_Medium', 'Price_vs_SMA_Slow', 'Price_vs_SMA_VSlow',
    'Price_vs_EMA_Fast', 'Price_vs_EMA_Slow',
    
    # Momentum Features - Expanded
    'RSI_5', 'RSI_7', 'RSI_14', 'RSI_21',
    'MACD_Line_Norm', 'MACD_Hist_Norm',
    'ROC_2', 'ROC_3', 'ROC_5', 'ROC_10', 'ROC_20',
    'Momentum_5', 'Momentum_10', 'Momentum_20',
    
    # Volatility Features - Enhanced
    'BB_Width', 'BB_Position',
    'Return_Std_5', 'Return_Std_10', 'Return_Std_20', 'Return_Std_40',
    'Vol_Ratio_5_20', 'Vol_Ratio_10_40', 'Vol_Percentile',
    'Daily_Return',
    
    # Lagged Features - Extended
    'RSI_14_Lag1', 'RSI_14_Lag2', 'RSI_14_Lag3',
    'MACD_Hist_Lag1', 'MACD_Hist_Lag2',
    'ROC_5_Lag1', 'ROC_5_Lag2',
    'Daily_Return_Lag1', 'Daily_Return_Lag2', 'Daily_Return_Lag3',
    
    # Price Dynamics
    'Price_Velocity', 'Price_Acceleration',
    
    # Interaction & Derived Features - Enhanced
    'RSI_Vol_Interaction', 'RSI_Change', 'RSI_Change_3d',
    'MACD_Acceleration', 'ROC_Acceleration',
    'Momentum_Consistency', 'Momentum_Score',
    'Trend_Alignment', 'Mean_Reversion_Signal', 'Trend_Strength',
    'RSI_Divergence',
    'Cum_Return_3', 'Cum_Return_5', 'Cum_Return_10',
    
    # Z-Score Features (Mean Reversion)
    'Price_ZScore_20', 'Price_ZScore_40', 'RSI_ZScore',
    
    # Regime Detection
    'Vol_Regime', 'Trend_Regime',
    
    # Distance Features
    'Dist_From_High', 'Dist_From_High_60', 'Position_In_Range_60',
    
    # Statistical Features
    'Return_Skew_20', 'Consecutive_Days'
]

print(f"Total features: {len(FEATURE_COLS)}")

# =========================================================================
# MODEL DEFINITION SECTION - HISTOGRAM GRADIENT BOOSTING CLASSIFIER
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

# HistGradientBoostingClassifier - Modern, faster, and often better than GradientBoosting
# Uses histogram-based algorithm similar to LightGBM
from sklearn.ensemble import HistGradientBoostingClassifier

model = HistGradientBoostingClassifier(
    max_iter=MAX_ITER,              # Number of boosting iterations
    max_depth=MAX_DEPTH,            # Maximum depth of trees
    learning_rate=LEARNING_RATE,    # Shrinks contribution of each tree
    min_samples_leaf=MIN_SAMPLES_LEAF,  # Minimum samples in leaf node
    l2_regularization=0.1,          # L2 regularization to prevent overfitting
    max_bins=128,                   # Number of bins for histogram (default 255)
    early_stopping=True,            # Enable early stopping
    validation_fraction=0.15,       # Use 15% of training data for validation
    n_iter_no_change=15,            # Stop if no improvement for 15 iterations
    random_state=42                 # Reproducibility
)

model.fit(X_train_scaled, y_train)

# Print training accuracy
train_accuracy = model.score(X_train_scaled, y_train)
test_accuracy = model.score(X_test_scaled, y_test)
print(f"Training accuracy: {train_accuracy:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")

# Note: HistGradientBoostingClassifier doesn't have feature_importances_ by default
# We'll use permutation importance instead for feature analysis
from sklearn.inspection import permutation_importance
print("\nComputing feature importance (permutation-based)...")
perm_importance = permutation_importance(model, X_test_scaled, y_test, n_repeats=5, random_state=42)
feature_importance = pd.DataFrame({
    'feature': FEATURE_COLS,
    'importance': perm_importance.importances_mean
}).sort_values('importance', ascending=False)
print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# =========================================================================
# TRADING SIGNAL GENERATION WITH DYNAMIC CONFIDENCE THRESHOLD
# =========================================================================

print("\n--- GENERATING TRADING SIGNALS ---")

df_local_test = df.iloc[train_size:].copy()

# Get probability predictions (confidence scores)
probabilities = model.predict_proba(X_test_scaled)
prob_up = probabilities[:, 1]  # Probability of class 1 (price going up)

df_local_test['Predicted_Prob'] = prob_up
df_local_test['Predicted_Return'] = prob_up  # Store for compatibility

# =========================================================================
# DYNAMIC CONFIDENCE THRESHOLD BASED ON VOLATILITY REGIME
# =========================================================================
# - In high volatility: require higher confidence (more conservative)
# - In low volatility: accept lower confidence (more aggressive in trends)
# - In normal conditions: use base threshold

def get_dynamic_threshold(vol_regime, vol_percentile):
    """
    Determine confidence threshold based on market regime.
    Higher threshold in volatile markets, lower in calm trending markets.
    """
    # Start with base threshold
    threshold = BASE_CONFIDENCE_THRESHOLD
    
    # Adjust based on volatility regime
    if vol_regime == 1:  # High volatility
        threshold = HIGH_VOL_THRESHOLD
    elif vol_regime == -1:  # Low volatility
        threshold = LOW_VOL_THRESHOLD
    else:
        # Interpolate between thresholds based on percentile
        if vol_percentile > 0.5:
            # Above median volatility - increase threshold
            threshold = BASE_CONFIDENCE_THRESHOLD + (HIGH_VOL_THRESHOLD - BASE_CONFIDENCE_THRESHOLD) * (vol_percentile - 0.5) * 2
        else:
            # Below median volatility - decrease threshold
            threshold = BASE_CONFIDENCE_THRESHOLD - (BASE_CONFIDENCE_THRESHOLD - LOW_VOL_THRESHOLD) * (0.5 - vol_percentile) * 2
    
    return threshold

# Apply dynamic thresholds
df_local_test['Dynamic_Threshold'] = df_local_test.apply(
    lambda row: get_dynamic_threshold(row['Vol_Regime'], row['Vol_Percentile']),
    axis=1
)

# Signal Generation with Dynamic Confidence Threshold
df_local_test['Signal'] = np.where(
    df_local_test['Predicted_Prob'] > df_local_test['Dynamic_Threshold'], 
    1,  # Buy signal
    0   # Hold/No position
)

# Additional filter: Avoid buying on extreme overbought RSI in high volatility
# (Mean reversion risk is high in these conditions)
df_local_test['Signal'] = np.where(
    (df_local_test['RSI_14'] > 78) & (df_local_test['Vol_Regime'] == 1),
    0,  # Don't buy when overbought in high volatility
    df_local_test['Signal']
)

# Additional filter: Strong trend confirmation
# Only buy when trend alignment is not strongly bearish
df_local_test['Signal'] = np.where(
    (df_local_test['Signal'] == 1) & (df_local_test['Trend_Alignment'] < -0.5),
    0,  # Don't buy against very strong bearish trend
    df_local_test['Signal']
)

# Additional opportunity: Buy on strong bullish momentum with high probability
# Even if threshold wasn't met, if momentum is very strong, consider entry
df_local_test['Signal'] = np.where(
    (df_local_test['Signal'] == 0) &  # No signal yet
    (df_local_test['Predicted_Prob'] > 0.50) &  # Still above 50%
    (df_local_test['Momentum_Score'] > 0.75) &  # Very strong multi-timeframe momentum
    (df_local_test['Trend_Alignment'] > 0.5) &  # Strong uptrend
    (df_local_test['RSI_14'] < 65),  # Not overbought
    1,  # Generate buy signal on strong momentum
    df_local_test['Signal']
)

# Print signal statistics
total_days = len(df_local_test)
buy_signals = df_local_test['Signal'].sum()
avg_threshold = df_local_test['Dynamic_Threshold'].mean()
print(f"Total trading days: {total_days}")
print(f"Buy signals generated: {buy_signals} ({100*buy_signals/total_days:.1f}%)")
print(f"Average dynamic threshold: {avg_threshold:.3f}")
print(f"Threshold range: [{df_local_test['Dynamic_Threshold'].min():.3f}, {df_local_test['Dynamic_Threshold'].max():.3f}]")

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