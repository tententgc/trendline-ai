import pandas as pd
import numpy as np
import mplfinance as mpf
from sklearn.linear_model import QuantileRegressor
import warnings

def get_ml_trendlines(data_window, support_q=0.1, resist_q=0.9):
    """
    Fits Quantile Regression models to a window of price data to find
    support and resistance trendlines.

    Args:
        data_window (pd.DataFrame): DataFrame slice with 'high' and 'low' columns.
        support_q (float): The quantile to use for the support line (e.g., 0.1 for 10th percentile).
        resist_q (float): The quantile to use for the resistance line (e.g., 0.9 for 90th percentile).

    Returns:
        tuple: (support_line, resistance_line) as numpy arrays.
    """
    
    # 1. Prepare data for sklearn
    # X is our feature, which is just the time step (an integer index)
    # We must reshape it to be a 2D array for sklearn
    X = np.arange(len(data_window)).reshape(-1, 1)
    
    # y_low and y_high are our targets
    y_low = data_window['low'].values
    y_high = data_window['high'].values
    
    # 2. Fit Support Line Model
    # We use a low quantile on the 'low' prices
    support_model = QuantileRegressor(quantile=support_q, alpha=0, solver='highs')
    support_model.fit(X, y_low)
    support_line = support_model.predict(X)
    
    # 3. Fit Resistance Line Model
    # We use a high quantile on the 'high' prices
    resist_model = QuantileRegressor(quantile=resist_q, alpha=0, solver='highs')
    resist_model.fit(X, y_high)
    resist_line = resist_model.predict(X)
    
    return support_line, resist_line

def plot_ml_trendlines(csv_file, start_date, end_date, support_quantile=0.05, resist_quantile=0.95):
    """
    Main function to load data, calculate ML trendlines, and plot the result.
    """
    try:
        data = pd.read_csv(csv_file)
        data['date'] = pd.to_datetime(data['date'])
        data.set_index('date', inplace=True)
    except FileNotFoundError:
        print(f"Error: The file '{csv_file}' was not found.")
        print("Please make sure it's in the same directory as the script.")
        return
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Select the window of data to analyze based on start and end dates
    try:
        analysis_window = data.loc[start_date:end_date].copy()
        if analysis_window.empty:
            print(f"Error: No data found for the date range {start_date} to {end_date}.")
            print("Please check your dates and the contents of the CSV file.")
            return
    except KeyError:
        print(f"Error: Invalid date range or format. Start: {start_date}, End: {end_date}.")
        print("Ensure dates exist in the data and are in 'YYYY-MM-DD' format.")
        return
        
    # Get the ML-generated trendlines
    support, resistance = get_ml_trendlines(
        analysis_window, 
        support_q=support_quantile, 
        resist_q=resist_quantile
    )

    # Add the trendlines to the DataFrame for plotting
    analysis_window['support'] = support
    analysis_window['resistance'] = resistance

    # 4. Plot the results using mplfinance
    
    # Create the 'addplot' list for mplfinance
    apd = [
        mpf.make_addplot(analysis_window['support'], color='cyan', width=2, linestyle='--'),
        mpf.make_addplot(analysis_window['resistance'], color='magenta', width=2, linestyle='--')
    ]

    title = f"BTC/USDT with ML Trendlines (Quantile Regression, {start_date} to {end_date})"
    
    print(f"Plotting chart for {start_date} to {end_date}...")
    
    mpf.plot(
        analysis_window,
        type='candle',
        style='binance',  # 'binance' style looks good
        title=title,
        addplot=apd,
        figscale=1.5,     # Make the plot larger
        volume=False,     # Set to False, as CSV has no 'volume' column
    )

if __name__ == "__main__":
    # --- Configuration ---
    FILE_NAME = 'BTCUSDT86400.csv'
    # Define the custom date range you want to analyze
    START_DATE = '2022-01-01'
    END_DATE = '2022-12-31'
    SUPPORT_QUANTILE = 0.05   # Use 5th percentile for support
    RESIST_QUANTILE = 0.95    # Use 95th percentile for resistance
    # --- End Configuration ---

    # Suppress warnings from QuantileRegressor about solver
    warnings.filterwarnings("ignore", category=UserWarning)
    
    plot_ml_trendlines(
        FILE_NAME, 
        START_DATE,
        END_DATE,
        SUPPORT_QUANTILE, 
        RESIST_QUANTILE
    )