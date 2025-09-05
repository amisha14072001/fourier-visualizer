import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Fourier Series Visualizer",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and introduction
st.title("🎵 Interactive Fourier Series Visualizer")
st.markdown("""
This interactive tool demonstrates how **Fourier Series** can approximate periodic signals using sine and cosine waves.
Adjust the number of harmonics to see how the approximation converges to the original signal.
""")

# Sidebar for controls and information
st.sidebar.title("Controls")

# Signal selection
signal_type = st.sidebar.selectbox(
    "Choose a signal type:",
    ["Square Wave", "Sawtooth Wave", "Triangle Wave", "Custom Sine Wave"],
    help="Select the type of periodic signal to decompose"
)

# Number of harmonics slider
harmonics = st.sidebar.slider(
    "Number of harmonics:",
    min_value=1,
    max_value=50,
    value=10,
    help="Number of harmonic components to include in the Fourier series approximation"
)

# Frequency control
frequency = st.sidebar.slider(
    "Fundamental frequency:",
    min_value=0.5,
    max_value=3.0,
    value=1.0,
    step=0.5,
    help="Fundamental frequency of the signal"
)

# Amplitude control
amplitude = st.sidebar.slider(
    "Amplitude:",
    min_value=0.5,
    max_value=2.0,
    value=1.0,
    step=0.1,
    help="Amplitude of the signal"
)

# Generate x values (time axis)
x = np.linspace(0, 4*np.pi/frequency, 2000)
y_approx = np.zeros_like(x)

# Store coefficients for display
coefficients = []

# Fourier Series Approximation based on signal type
if signal_type == "Square Wave":
    # Square wave Fourier series: sum of odd harmonics
    for k in range(1, harmonics*2, 2):  # Only odd harmonics
        coeff = amplitude * (4/np.pi) * (1/k)
        y_approx += coeff * np.sin(k * frequency * x)
        coefficients.append({
            'Harmonic (k)': k,
            'Type': 'Sine',
            'Coefficient': f"{coeff:.4f}",
            'Formula': f"(4A/π) × (1/{k}) × sin({k}ωt)"
        })
    
    # Original square wave
    y_original = amplitude * np.sign(np.sin(frequency * x))
    
elif signal_type == "Sawtooth Wave":
    # Sawtooth wave Fourier series
    for k in range(1, harmonics+1):
        coeff = amplitude * (2/np.pi) * ((-1)**(k+1)) * (1/k)
        y_approx += coeff * np.sin(k * frequency * x)
        coefficients.append({
            'Harmonic (k)': k,
            'Type': 'Sine',
            'Coefficient': f"{coeff:.4f}",
            'Formula': f"(2A/π) × ((-1)^{k+1}/{k}) × sin({k}ωt)"
        })
    
    # Original sawtooth wave
    period = 2*np.pi/frequency
    y_original = amplitude * (2 * ((x % period) / period) - 1)

elif signal_type == "Triangle Wave":
    # Triangle wave Fourier series: only odd harmonics with alternating signs
    for k in range(1, harmonics*2, 2):  # Only odd harmonics
        coeff = amplitude * (8/np.pi**2) * ((-1)**((k-1)/2)) * (1/k**2)
        y_approx += coeff * np.sin(k * frequency * x)
        coefficients.append({
            'Harmonic (k)': k,
            'Type': 'Sine',
            'Coefficient': f"{coeff:.4f}",
            'Formula': f"(8A/π²) × ((-1)^((k-1)/2)/{k}²) × sin({k}ωt)"
        })
    
    # Original triangle wave
    period = 2*np.pi/frequency
    t_norm = (x % period) / period
    y_original = amplitude * (4 * np.abs(t_norm - 0.5) - 1)

else:  # Custom Sine Wave
    # Simple sine wave (first harmonic only)
    y_approx = amplitude * np.sin(frequency * x)
    y_original = amplitude * np.sin(frequency * x)
    coefficients.append({
        'Harmonic (k)': 1,
        'Type': 'Sine',
        'Coefficient': f"{amplitude:.4f}",
        'Formula': f"{amplitude} × sin(ωt)"
    })

# Create two columns for plots
col1, col2 = st.columns(2)

with col1:
    st.subheader("Signal Comparison")
    
    # Create the comparison plot
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot original signal
    ax1.plot(x, y_original, 'b-', linewidth=2, label='Original Signal', alpha=0.7)
    
    # Plot Fourier approximation
    ax1.plot(x, y_approx, 'r-', linewidth=2, label=f'Fourier Approximation (n={harmonics})')
    
    ax1.set_xlabel('Time (t)')
    ax1.set_ylabel('Amplitude')
    ax1.set_title(f'{signal_type} - Original vs Fourier Series Approximation')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 4*np.pi/frequency)
    
    st.pyplot(fig1)

with col2:
    st.subheader("Individual Harmonic Components")
    
    # Create individual harmonics plot
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    
    # Plot first few harmonics individually
    colors = ['red', 'green', 'blue', 'orange', 'purple', 'brown', 'pink', 'gray']
    
    if signal_type == "Square Wave":
        for i, k in enumerate(range(1, min(9, harmonics*2), 2)):  # Show first 4 odd harmonics
            if i < len(colors):
                coeff = amplitude * (4/np.pi) * (1/k)
                harmonic = coeff * np.sin(k * frequency * x)
                ax2.plot(x, harmonic, color=colors[i], linewidth=1.5, 
                        label=f'Harmonic {k}', alpha=0.7)
    
    elif signal_type == "Sawtooth Wave":
        for i, k in enumerate(range(1, min(9, harmonics+1))):  # Show first 8 harmonics
            if i < len(colors):
                coeff = amplitude * (2/np.pi) * ((-1)**(k+1)) * (1/k)
                harmonic = coeff * np.sin(k * frequency * x)
                ax2.plot(x, harmonic, color=colors[i], linewidth=1.5, 
                        label=f'Harmonic {k}', alpha=0.7)
    
    elif signal_type == "Triangle Wave":
        harmonic_count = 0
        for k in range(1, harmonics*2, 2):  # Only odd harmonics
            if harmonic_count < len(colors):
                coeff = amplitude * (8/np.pi**2) * ((-1)**((k-1)/2)) * (1/k**2)
                harmonic = coeff * np.sin(k * frequency * x)
                ax2.plot(x, harmonic, color=colors[harmonic_count], linewidth=1.5, 
                        label=f'Harmonic {k}', alpha=0.7)
                harmonic_count += 1
    
    else:  # Custom Sine Wave
        ax2.plot(x, y_approx, 'r-', linewidth=2, label='Fundamental')
    
    ax2.set_xlabel('Time (t)')
    ax2.set_ylabel('Amplitude')
    ax2.set_title('Individual Harmonic Components')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 4*np.pi/frequency)
    
    st.pyplot(fig2)

# Fourier Coefficients Table
st.subheader("📊 Fourier Coefficients")

if coefficients:
    df = pd.DataFrame(coefficients)
    
    # Display metrics
    col_metric1, col_metric2, col_metric3 = st.columns(3)
    
    with col_metric1:
        st.metric("Total Harmonics", len(coefficients))
    
    with col_metric2:
        # Calculate RMS error between original and approximation
        if signal_type != "Custom Sine Wave":
            error = np.sqrt(np.mean((y_original - y_approx)**2))
            st.metric("RMS Error", f"{error:.4f}")
        else:
            st.metric("RMS Error", "0.0000")
    
    with col_metric3:
        # Show dominant harmonic
        if len(coefficients) > 0:
            max_coeff_idx = np.argmax([abs(float(c['Coefficient'])) for c in coefficients])
            dominant_harmonic = coefficients[max_coeff_idx]['Harmonic (k)']
            st.metric("Dominant Harmonic", f"k = {dominant_harmonic}")
    
    # Display coefficients table
    st.dataframe(df, use_container_width=True)
    
    # Frequency spectrum plot
    st.subheader("🎼 Frequency Spectrum")
    fig3, ax3 = plt.subplots(figsize=(10, 4))
    
    harmonics_list = [int(c['Harmonic (k)']) for c in coefficients]
    coeffs_list = [abs(float(c['Coefficient'])) for c in coefficients]
    
    ax3.stem(harmonics_list, coeffs_list, basefmt='b-')
    ax3.set_xlabel('Harmonic Number (k)')
    ax3.set_ylabel('|Coefficient|')
    ax3.set_title('Frequency Spectrum (Magnitude of Fourier Coefficients)')
    ax3.grid(True, alpha=0.3)
    
    st.pyplot(fig3)

# Educational sidebar content
st.sidebar.markdown("---")
st.sidebar.title("📚 About Fourier Series")

st.sidebar.markdown("""
**Fourier Series** decomposes periodic signals into sine and cosine waves:

**f(t) = a₀/2 + Σ[aₙcos(nωt) + bₙsin(nωt)]**

### Key Concepts:
- **Harmonics**: Integer multiples of fundamental frequency
- **Convergence**: More harmonics = better approximation
- **Gibbs Phenomenon**: Overshoot near discontinuities

### Signal Types:
- **Square Wave**: Only odd harmonics
- **Sawtooth**: All harmonics with 1/k amplitude
- **Triangle**: Odd harmonics with 1/k² amplitude
""")

st.sidebar.markdown("---")
st.sidebar.markdown("""
### 🎯 Try This:
1. Start with few harmonics (n=1-3)
2. Gradually increase to see convergence
3. Notice different convergence rates
4. Observe Gibbs phenomenon in square waves
""")

# Mathematical formulas section
with st.expander("📐 Mathematical Formulas"):
    st.markdown("""
    ### Fourier Series Coefficients:
    
    **Square Wave:**
    - Only odd harmonics: bₖ = 4A/(πk) for k = 1,3,5,...
    - aₖ = 0 for all k
    
    **Sawtooth Wave:**
    - All harmonics: bₖ = 2A(-1)^(k+1)/(πk) for k = 1,2,3,...
    - aₖ = 0 for all k
    
    **Triangle Wave:**
    - Only odd harmonics: bₖ = 8A(-1)^((k-1)/2)/(π²k²) for k = 1,3,5,...
    - aₖ = 0 for all k
    
    Where:
    - A = amplitude
    - ω = 2πf (angular frequency)
    - k = harmonic number
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Interactive Fourier Series Visualizer | Built with Streamlit, NumPy & Matplotlib</p>
    <p>Educational tool for understanding signal processing and mathematical analysis</p>
</div>
""", unsafe_allow_html=True)
