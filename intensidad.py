import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

# Sample light intensity measurements (lux)
measurements = np.array([498, 503, 495, 502, 499, 501, 497, 504, 496, 500])
true_value = 500  # True/expected value

def calculate_experimental_error(data, true_value=None, confidence_level=0.95):
    
    
    n = len(data)
    mean = np.mean(data)
    std_dev = np.std(data, ddof=1)  # Sample standard deviation
    sem = std_dev / np.sqrt(n)  # Standard error of the mean
    
    # Calculate errors 
    if true_value is not None:
        absolute_error = np.abs(mean - true_value)
        relative_error = (absolute_error / true_value) * 100
    else:
        absolute_error = None
        relative_error = None
    
    # Confidence interval
    confidence_interval = stats.t.interval(
        confidence_level, 
        df=n-1, 
        loc=mean, 
        scale=sem
    )
    
    # Calculate individual deviations
    deviations = data - mean
    squared_deviations = deviations ** 2
    
    # Create summary dataframe
    results_df = pd.DataFrame({
        'Measurement': range(1, n+1),
        'Value': data,
        'Deviation': deviations,
        'Squared Deviation': squared_deviations
    })
    
    # Summary statistics
    summary = {
        'Number of measurements': n,
        'Mean': mean,
        'Standard deviation': std_dev,
        'Standard error (SEM)': sem,
        'Variance': std_dev ** 2,
        'Sum of squared deviations': np.sum(squared_deviations),
        'Degrees of freedom': n - 1,
        f'{int(confidence_level*100)}% confidence interval': confidence_interval,
        'Absolute error': absolute_error,
        'Relative error (%)': relative_error
    }
    
    return results_df, summary

def plot_results(data, true_value=None):
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Individual measurements with mean
    ax1 = axes[0, 0]
    x = range(1, len(data) + 1)
    ax1.scatter(x, data, color='blue', alpha=0.6, s=100, label='Measurements')
    ax1.axhline(y=np.mean(data), color='red', linestyle='--', 
                label=f'Mean = {np.mean(data):.2f}')
    if true_value:
        ax1.axhline(y=true_value, color='green', linestyle=':', 
                    label=f'True = {true_value}')
    ax1.set_xlabel('Measurement Number')
    ax1.set_ylabel('Intensity (lux)')
    ax1.set_title('Individual Measurements')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Histogram with normal distribution
    ax2 = axes[0, 1]
    ax2.hist(data, bins=8, color='skyblue', edgecolor='black', alpha=0.7, 
             density=True, label='Histogram')
    
    # Fit normal distribution
    mu, std = np.mean(data), np.std(data, ddof=1)
    x_fit = np.linspace(mu - 3*std, mu + 3*std, 100)
    ax2.plot(x_fit, stats.norm.pdf(x_fit, mu, std), 
             'r-', linewidth=2, label='Normal fit')
    
    if true_value:
        ax2.axvline(true_value, color='green', linestyle=':', 
                    label=f'True value: {true_value}')
    ax2.set_xlabel('Intensity (lux)')
    ax2.set_ylabel('Probability Density')
    ax2.set_title('Distribution of Measurements')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Box plot
    ax3 = axes[1, 0]
    bp = ax3.boxplot(data, patch_artist=True)
    bp['boxes'][0].set_facecolor('lightblue')
    ax3.set_ylabel('Intensity (lux)')
    ax3.set_title('Box Plot Showing Spread')
    ax3.grid(True, alpha=0.3)
    
    # Add individual points
    ax3.scatter(np.ones_like(data) * 1, data, alpha=0.5, color='blue')
    
    if true_value:
        ax3.axhline(y=true_value, color='green', linestyle=':', 
                    label=f'True: {true_value}')
        ax3.legend()
    
    # Plot 4: Residuals (deviations from mean)
    ax4 = axes[1, 1]
    deviations = data - np.mean(data)
    ax4.bar(x, deviations, color=['red' if d < 0 else 'green' for d in deviations])
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax4.set_xlabel('Measurement Number')
    ax4.set_ylabel('Deviation from Mean (lux)')
    ax4.set_title('Residuals (Deviations from Mean)')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# Main execution
if __name__ == "__main__":
    # Sample measurements
    measurements = np.array([498, 503, 495, 502, 499, 501, 497, 504, 496, 500])
    true_value = 500
    

    print("EXPERIMENTAL ERROR ANALYSIS - LIGHT INTENSITY MEASUREMENTS")
    
    
    # Calculate error statistics
    results_df, summary = calculate_experimental_error(measurements, true_value)
    
    # Display detailed results
    print("\nMEASUREMENT DATA:")
    print(results_df.to_string(index=False))
    
    print("\n STATISTICAL SUMMARY:")
    for key, value in summary.items():
        if isinstance(value, tuple):
            print(f"{key:30}: ({value[0]:.2f}, {value[1]:.2f})")
        elif isinstance(value, float):
            print(f"{key:30}: {value:.4f}")
        else:
            print(f"{key:30}: {value}")
    

    
   
    
    
   