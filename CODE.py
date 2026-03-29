"""
Lang et al. (2013) Nature (yeast evolution):
Analyzing clonal interference and hitchhiking from frequency trajectories.

In Excel:
- Sheet "Just Nuclear Mutations" contains frequency trajectories at 12 times
- Time points: 0, 140, 240, 335, 415, 505, 585, 665, 745, 825, 910, 1000 generations
- Each row: Population, Chromosome, Position, then frequencies at each time point
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, minimize
from scipy.stats import norm, ks_2samp
from scipy.special import expit
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (6, 4)
plt.rcParams['font.size'] = 12


# Load data

def load_yeast_data(filepath, use_nuclear_only=True):
    """
    Load yeast data from Excel file.

    Returns:
    dict : Dictionary with population IDs as keys
    list : Time points
    """
    print("="*60)
    print("LOADING YEAST EVOLUTION DATA")
    print("="*60)

    if use_nuclear_only:
        sheet_name = "Just Nuclear Mutations"
        print(f"Loading sheet: {sheet_name}")
    else:
        sheet_name = "Table S1"
        print(f"Loading sheet: {sheet_name}")

    df = pd.read_excel(filepath, sheet_name=sheet_name, header=None)

    # Parse the structure - data starts after the header rows:
    # Row 0-2: Header information
    # Row 3: Column headers (Population, Chromosome, Position, then time points)
    # Row 4 onward: Data

    header_row = None
    for i in range(min(10, len(df))):
        row_values = df.iloc[i].astype(str).values
        if 'Population' in row_values or 'chr' in str(row_values[0])[:3]:
            header_row = i
            break

    if header_row is None:
        # Fallback: assume data starts at row 3
        header_row = 3

    print(f"Header found at row {header_row}")

    headers = df.iloc[header_row].astype(str).tolist()

    # Identify time point columns (numeric strings or '0', '140', etc.)
    time_cols = []
    time_points = []
    for i, h in enumerate(headers):
        try:
            tp = float(h)
            time_points.append(tp)
            time_cols.append(i)
        except:
            continue

    print(f"Found {len(time_points)} time points: {time_points}")

    data_rows = []
    for i in range(header_row + 1, len(df)):
        row = df.iloc[i]
        # Skip empty rows
        if pd.isna(row.iloc[0]) and pd.isna(row.iloc[1]):
            continue
        first_val = str(row.iloc[0]) if not pd.isna(row.iloc[0]) else ""
        if first_val.startswith('BY') or first_val.startswith('RM') or first_val.startswith('RMS'):
            data_rows.append(row)

    print(f"Loaded {len(data_rows)} mutation records")

    pop_data = {}
    populations = set()

    for row in data_rows:
        pop = str(row.iloc[0]) if not pd.isna(row.iloc[0]) else None
        if pop is None:
            continue

        populations.add(pop)

        chrom = row.iloc[1] if len(row) > 1 else None
        pos = row.iloc[2] if len(row) > 2 else None

        frequencies = []
        for col_idx in time_cols:
            if col_idx < len(row):
                val = row.iloc[col_idx]
                if pd.isna(val):
                    freq = np.nan
                else:
                    try:
                        freq = float(val)
                    except:
                        freq = np.nan
                frequencies.append(freq)

        mutation_id = f"{pop}_{chrom}_{pos}" if chrom is not None else f"{pop}_mut_{len(pop_data.get(pop, []))}"

        mutation_record = {
            'mutation_id': mutation_id,
            'chromosome': chrom,
            'position': pos,
            'frequencies': np.array(frequencies),
            'time_points': np.array(time_points)
        }

        if pop not in pop_data:
            pop_data[pop] = []
        pop_data[pop].append(mutation_record)

    print(f"Found {len(populations)} populations: {sorted(populations)[:10]}...")
    print(f"Total mutations: {sum(len(v) for v in pop_data.values())}")

    return pop_data, np.array(time_points)


# Logistic growth model for inferring selection coeff

def logistic_growth(t, x0, s, t0=0):
    """
    Logistic growth model for a beneficial mutation.
    x(t) = 1 / (1 + ((1-x0)/x0) * exp(-s*(t-t0)))

    Parameters:
    t : array_like
        Time points
    x0 : float
        Initial frequency
    s : float
        Selection coefficient (growth rate advantage)
    t0 : float
        Time when the mutation starts growing

    Returns:
    x : array_like
        Frequency at each time point
    """
    # Case where x0 is zero or very small
    x0 = max(x0, 1e-8)
    x = 1 / (1 + ((1 - x0) / x0) * np.exp(-s * (t - t0)))
    return np.clip(x, 0, 1)


def infer_selection_coefficient(times, frequencies, method='curve_fit'):
    """
    Infer the selection coefficient s from a frequency trajectory.

    Parameters:
    method : str
        'curve_fit' for least squares, 'mle' for maximum likelihood

    Returns:
    dict : Inferred parameters and statistics
    """
    mask = ~np.isnan(frequencies)
    t_obs = np.array(times)[mask]
    f_obs = np.array(frequencies)[mask]

    if len(t_obs) < 3:
        return {'s': np.nan, 'x0': np.nan, 't0': np.nan, 'success': False}

    idx_rise = np.where(f_obs > 0.01)[0]
    if len(idx_rise) == 0:
        return {'s': 0, 'x0': np.mean(f_obs), 't0': t_obs[0], 'success': True, 'neutral': True}

    t0_guess = t_obs[idx_rise[0]]

    non_zero_idx = np.where(f_obs > 0)[0]
    if len(non_zero_idx) > 0:
        x0_guess = f_obs[non_zero_idx[0]]
    else:
        x0_guess = 1e-7
    x0_guess = max(x0_guess, 1e-7)

    # Selection coefficient guess - roughly slope of logit
    if len(f_obs) > 1 and f_obs[-1] > f_obs[0]:
        logit_end = np.log(f_obs[-1] / (1 - f_obs[-1])) if f_obs[-1] < 1 else 10
        logit_start = np.log(f_obs[0] / (1 - f_obs[0])) if f_obs[0] > 0 else -10
        dt = t_obs[-1] - t_obs[0]
        s_guess = max(0.001, (logit_end - logit_start) / dt)
    else:
        s_guess = 0.05

    s_guess = min(s_guess, 0.5)

    if method == 'curve_fit':
        try:
            def logistic_wrapper(t, s, x0, t0):
                return logistic_growth(t, x0, s, t0)

            bounds_lower = [0, 1e-8, -100]
            bounds_upper = [1, 1, 1000]

            popt, pcov = curve_fit(
                logistic_wrapper,
                t_obs, f_obs,
                p0=[s_guess, x0_guess, t0_guess],
                bounds=(bounds_lower, bounds_upper),
                maxfev=5000
            )

            s_fit, x0_fit, t0_fit = popt

            # R²
            f_pred = logistic_growth(t_obs, x0_fit, s_fit, t0_fit)
            ss_res = np.sum((f_obs - f_pred)**2)
            ss_tot = np.sum((f_obs - np.mean(f_obs))**2)

            if ss_tot > 1e-10:
                r2 = 1 - ss_res / ss_tot
            else:
                r2 = 0
            r2 = max(0, min(1, r2))  # Clamp between 0 and 1

            return {
                's': s_fit,
                'x0': x0_fit,
                't0': t0_fit,
                'r2': r2,
                'success': True,
                'neutral': False
            }

        except Exception as e:
            return {'s': np.nan, 'x0': np.nan, 't0': np.nan, 'success': False}

    else:
        # MLE method
        def neg_log_likelihood(params):
            s, x0, t0, sigma = params
            try:
                f_pred = logistic_growth(t_obs, x0, s, t0)
                ll = -0.5 * np.sum(((f_obs - f_pred) / sigma)**2 + np.log(2 * np.pi * sigma**2))
                return -ll
            except:
                return 1e10

        try:
            # Estimate noise
            early_mask = t_obs < t0_guess + 50 if t0_guess < 900 else slice(None)
            sigma_guess = np.std(f_obs[early_mask]) if np.any(early_mask) else 0.05
            sigma_guess = max(sigma_guess, 0.01)

            result = minimize(
                neg_log_likelihood,
                [s_guess, x0_guess, t0_guess, sigma_guess],
                bounds=[(0, 1), (1e-8, 0.1), (-100, 1000), (0.001, 0.5)],
                method='L-BFGS-B'
            )

            if result.success:
                s_fit, x0_fit, t0_fit, sigma_fit = result.x
                return {
                    's': s_fit,
                    'x0': x0_fit,
                    't0': t0_fit,
                    'sigma': sigma_fit,
                    'success': True,
                    'neutral': False
                }
        except:
            pass

        return {'s': np.nan, 'x0': np.nan, 't0': np.nan, 'success': False}


def is_logistic_pattern(frequencies, time_points, min_rise=0.5):
    """
    Check if a frequency trajectory shows a clear logistic pattern.

    Returns:
    bool : True if pattern looks logistic
    """
    # Remove NaNs
    mask = ~np.isnan(frequencies)
    f = frequencies[mask]
    t = time_points[mask]

    if len(f) < 4:
        return False

    # Check: starts low, ends high
    if f[0] > 0.2 or f[-1] < min_rise:
        return False

    # Check: monotonic increase (with some noise tolerance)
    increases = np.diff(f)
    if np.sum(increases < -0.05) > len(increases) * 0.2:  # >20% decreases
        return False

    # Check: sigmoid shape - first derivative should increase then decrease
    # Simple check: middle third should have steeper slope than ends
    n = len(f)
    mid_start = n // 3
    mid_end = 2 * n // 3

    if n >= 6:
        start_slope = (f[mid_start] - f[0]) / (t[mid_start] - t[0]) if t[mid_start] > t[0] else 0
        mid_slope = (f[mid_end] - f[mid_start]) / (t[mid_end] - t[mid_start]) if t[mid_end] > t[mid_start] else 0
        end_slope = (f[-1] - f[mid_end]) / (t[-1] - t[mid_end]) if t[-1] > t[mid_end] else 0

        # Logistic has peak slope in middle
        if mid_slope < start_slope or mid_slope < end_slope:
            return False

    return True


def analyze_all_mutations(pop_data, min_freq_rise=0.5, max_freq_start=0.1, min_r2_threshold=0.7):
    """
    Analyze all mutations to infer selection coefficients.

    Parameters:
    pop_data : dict
        Population data from load_yeast_data()
    min_freq_rise : float
        Minimum maximum frequency to consider (INCREASED from 0.05 to 0.5)
        We want mutations that actually sweep to high frequency
    max_freq_start : float
        Maximum starting frequency to consider (to avoid already fixed mutations)
    min_r2_threshold : float
        Minimum R² to keep a fit (filter out bad fits)

    Returns:
    DataFrame : Results for all analyzed mutations
    """
    print("\n" + "="*60)
    print("INFERRING SELECTION COEFFICIENTS")
    print("="*60)

    results = []
    all_fits = []  # For debugging

    for pop, mutations in pop_data.items():
        print(f"\nAnalyzing population {pop}... ({len(mutations)} mutations)")

        good_fits = 0
        bad_fits = 0

        for mut in mutations:
            times = mut['time_points']
            freqs = mut['frequencies']
            mutation_id = mut['mutation_id']

            if np.all(np.isnan(freqs)) or np.max(freqs) == 0:
                continue

            max_freq = np.nanmax(freqs)

            # Only analyze mutations that sweep to high frequency (beneficial)
            if max_freq < min_freq_rise:
                continue

            # Add pattern detection
            if not is_logistic_pattern(freqs, times, min_rise=min_freq_rise):
                continue  # Skip mutations that don't look logistic

            first_valid = freqs[~np.isnan(freqs)]
            if len(first_valid) == 0:
                continue
            start_freq = first_valid[0]

            if start_freq > max_freq_start:
                continue

            # Infer selection coefficient
            result = infer_selection_coefficient(times, freqs, method='curve_fit')

            # Only keep fits with good R²
            if result['success'] and not result.get('neutral', False):
                r2 = result.get('r2', -np.inf)

                if r2 >= min_r2_threshold:
                    good_fits += 1
                    results.append({
                        'population': pop,
                        'mutation_id': mutation_id,
                        'chromosome': mut['chromosome'],
                        'position': mut['position'],
                        's': result['s'],
                        'x0': result['x0'],
                        't0': result['t0'],
                        'r2': r2,
                        'max_freq': max_freq,
                        'start_freq': start_freq
                    })
                else:
                    bad_fits += 1
                    # Store for debugging
                    all_fits.append({
                        'mutation_id': mutation_id,
                        's': result['s'],
                        'r2': r2,
                        'max_freq': max_freq
                    })

        print(f"  Good fits (R²≥{min_r2_threshold}): {good_fits}")
        print(f"  Bad fits (R²<{min_r2_threshold}): {bad_fits}")

    results_df = pd.DataFrame(results)

    # Print summary of all fits for debugging
    if len(all_fits) > 0:
        all_fits_df = pd.DataFrame(all_fits)
        print(f"\nAll fits summary (including bad ones):")
        print(f"  Mean R²: {all_fits_df['r2'].mean():.3f}")
        print(f"  Median R²: {all_fits_df['r2'].median():.3f}")
        print(f"  % with R² > 0.7: {(all_fits_df['r2'] > 0.7).mean()*100:.1f}%")

    if len(results_df) > 0:
        print(f"\nKept {len(results_df)} high-quality beneficial mutations")
        print(f"Mean selection coeff.: {results_df['s'].mean():.4f} ± {results_df['s'].std():.4f}")
        print(f"Median selection coeff.: {results_df['s'].median():.4f}")
        print(f"Range: [{results_df['s'].min():.4f}, {results_df['s'].max():.4f}]")

    return results_df


# Simulate clonal interference

class ClonalInterferenceSimulation:
    """
    Simulate adaptation with multiple competing beneficial mutations.
    """

    def __init__(self, N=1e7, mu=1e-6, s_mean=0.03, s_shape=1.0, generations=1000):
        """
        Parameters:
        N : int
            Population size
        mu : float
            Mutation rate per generation
        s_mean : float
            Mean selection coefficient of beneficial mutations
        s_shape : float
            Shape parameter for gamma distribution (1 = exponential)
        generations : int
            Number of generations to simulate
        """
        self.N = int(N)
        self.mu = mu
        self.s_mean = s_mean
        self.s_shape = s_shape
        self.generations = generations

        self.mutations = []
        self.history = []

    def generate_beneficial_mutation(self):
        """Generate a new beneficial mutation with random s (gamma/exponential)"""
        # Use gamma distribution (shape=1 gives exponential)
        s = np.random.gamma(self.s_shape, self.s_mean / self.s_shape)
        return max(0.001, min(0.2, s))

    def step(self, t):
        """Run one generation of evolution"""

        # 1. New mutations occur
        n_new = np.random.poisson(self.N * self.mu)
        for _ in range(n_new):
            s = self.generate_beneficial_mutation()
            self.mutations.append({
                's': s,
                'freq': 1.0 / self.N,
                'time_appeared': t
            })

        # 2. Calculate mean fitness
        total_fitness = 1.0
        for mut in self.mutations:
            total_fitness += mut['freq'] * mut['s']

        # 3. Update frequencies deterministically
        for mut in self.mutations:
            mut['freq'] = mut['freq'] * (1 + mut['s']) / total_fitness

        # 4. Remove fixed or extinct mutations
        self.mutations = [m for m in self.mutations if 1e-8 < m['freq'] < 1 - 1e-8]

        # 5. Add drift via binomial sampling
        total_mutant_freq = sum(m['freq'] for m in self.mutations)
        if total_mutant_freq > 1:
            total_mutant_freq = 1

        wildtype_freq = 1 - total_mutant_freq

        # Sample new mutant counts
        for mut in self.mutations:
            if mut['freq'] > 0:
                expected = mut['freq'] * self.N
                mut['freq'] = np.random.binomial(self.N, expected / self.N) / self.N

        # Record history
        self.history.append({
            'generation': t,
            'n_mutations': len(self.mutations),
            'mutations': [{'s': m['s'], 'freq': m['freq']} for m in self.mutations]
        })

    def run(self):
        """Run the full simulation"""
        print(f"Running simulation: N={self.N:.1e}, mu={self.mu:.1e}, s_mean={self.s_mean}")

        for t in range(self.generations):
            self.step(t)
            if t % 100 == 0 and t > 0:
                print(f"  Generation {t}: {len(self.mutations)} active mutations")

        return self.history

    def get_summary(self):
        """Get summary statistics from simulation results"""
        successful = [m for m in self.mutations if m['freq'] > 0.5]

        # Fixation times from history
        fixation_times = []
        for record in self.history:
            for mut in record['mutations']:
                if mut['freq'] > 0.95:
                    fixation_times.append(record['generation'])

        return {
            'n_mutations_total': len(self.mutations) + len(successful),
            'n_successful': len(successful),
            's_values': [m['s'] for m in successful],
            'mean_s': np.mean([m['s'] for m in successful]) if successful else 0,
            'fixation_times': fixation_times
        }


# Visualize

def plot_mutation_trajectories(pop_data, pop_id, max_mutations=20):
    """
    Plot all mutation trajectories for a single population.
    """
    if pop_id not in pop_data:
        print(f"Population {pop_id} not found")
        return None

    mutations = pop_data[pop_id]
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    # Color by maximum frequency
    max_freqs = []
    for mut in mutations:
        max_f = np.nanmax(mut['frequencies'])
        max_freqs.append(max_f)

    if len(max_freqs) > 0:
        colors = plt.cm.viridis(np.array(max_freqs) / max(max_freqs))
    else:
        colors = ['blue'] * len(mutations)

    for i, mut in enumerate(mutations[:max_mutations]):
        times = mut['time_points']
        freqs = mut['frequencies']
        mask = ~np.isnan(freqs)
        if np.any(mask):
            ax.plot(times[mask], freqs[mask], color=colors[i], alpha=0.6, linewidth=1)

    ax.set_xlabel('Generation')
    ax.set_ylabel('Frequency')
    ax.set_title(f'Mutation trajectories - population {pop_id}')
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    # Add colorbar
    if len(max_freqs) > 0:
        sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, norm=plt.Normalize(0, max(max_freqs)))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label('Maximum frequency')

    plt.tight_layout()
    return fig


def plot_fitted_trajectory(mutation, result):
    """
    Plot observed vs. fitted trajectory for a single mutation.
    """
    times = mutation['time_points']
    freqs = mutation['frequencies']
    mask = ~np.isnan(freqs)

    # Generate fitted curve
    t_fit = np.linspace(times[mask].min(), times[mask].max(), 100)
    f_fit = logistic_growth(t_fit, result['x0'], result['s'], result['t0'])

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    ax.plot(times[mask], freqs[mask], 'o-', label='Observed', markersize=8, linewidth=2)
    ax.plot(t_fit, f_fit, 'r--', label=f'Fitted: s = {result["s"]:.4f}', linewidth=2)

    ax.set_xlabel('Generation')
    ax.set_ylabel('Frequency')
    ax.set_title(f'Mutation {mutation["mutation_id"]} - selection coeff. s = {result["s"]:.4f}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    return fig


def plot_s_distribution(results_df):
    """
    Plot distribution of inferred selection coefficients.
    """
    if len(results_df) == 0:
        print("No results to plot")
        return None

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    ax1 = axes[0]
    ax1.hist(results_df['s'].dropna(), bins=30, edgecolor='black', alpha=0.7)
    ax1.set_xlabel('Selection coeff. s')
    ax1.set_ylabel('Count')
    ax1.set_title('Distribution of inferred selection coeff.')
    ax1.axvline(np.median(results_df['s']), color='red', linestyle='--',
                label=f'Median = {np.median(results_df["s"]):.4f}')
    ax1.legend()

    # Boxplot by population - WITH ANGLED LABELS
    ax2 = axes[1]

    # Get unique populations and sort them
    populations = sorted(results_df['population'].unique())
    pop_groups = [results_df[results_df['population'] == p]['s'].values for p in populations]

    # Create boxplot
    bp = ax2.boxplot(pop_groups, labels=populations, patch_artist=True)

    # Rotate x-axis labels for readability
    ax2.set_xticklabels(populations, rotation=45, ha='right', fontsize=8)

    ax2.set_xlabel('Population')
    ax2.set_ylabel('Selection coeff. s')
    ax2.set_title('Selection coeff. by population')
    ax2.set_ylim(0, 0.2)
    ax2.axhline(0.03, color='red', linestyle='--', label='Theoretical mean (~0.03)')
    ax2.legend()

    # Add a little extra space at the bottom for the rotated labels
    plt.subplots_adjust(bottom=0.15)

    plt.tight_layout()
    return fig


def plot_r2_distribution(results_df):
    """
    Plot distribution of R² values for the fits.
    """
    if len(results_df) == 0 or 'r2' not in results_df.columns:
        print("No R² values available")
        return None

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    ax.hist(results_df['r2'].dropna(), bins=30, edgecolor='black', alpha=0.7)
    ax.set_xlabel('R² (fit quality)')
    ax.set_ylabel('Count')
    ax.set_title('GOF for logistic model') # Goodness of fit
    ax.axvline(np.median(results_df['r2'].dropna()), color='red', linestyle='--',
               label=f'Median R² = {np.median(results_df["r2"].dropna()):.3f}')
    ax.legend()

    plt.tight_layout()
    return fig


def plot_simulation_comparison(sim_results, real_s_values):
    """
    Compare simulation results with real data.
    """
    if len(sim_results) == 0:
        print("No simulation results to plot")
        return None

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Selection coefficient distribution comparison
    ax1 = axes[0, 0]
    if len(real_s_values) > 0:
        ax1.hist(real_s_values, bins=20, alpha=0.5, label='Real data (n=148)',
                density=True, edgecolor='black')
        ax1.axvline(np.mean(real_s_values), color='black', linestyle='--',
                    label=f'Mean real = {np.mean(real_s_values):.3f}')

    # Plot simulation distributions
    colors = plt.cm.viridis(np.linspace(0, 1, len(sim_results['mu'].unique())))
    for i, mu in enumerate(sorted(sim_results['mu'].unique())):
        mu_data = sim_results[sim_results['mu'] == mu]
        s_vals = np.concatenate(mu_data['s_values'].values)
        if len(s_vals) > 0:
            ax1.hist(s_vals, bins=20, alpha=0.3, color=colors[i],
                    label=f'Sim: μ={mu:.1e}', density=True)
            ax1.axvline(np.mean(s_vals), color=colors[i], linestyle=':', alpha=0.5)

    ax1.set_xlabel('Selection coeff. s')
    ax1.set_ylabel('Density')
    ax1.set_title('Distribution of s: real vs. simulation')
    ax1.legend(fontsize=9)
    ax1.set_xlim(0, 0.15)

    # 2. Number of successful mutations by mutation rate
    ax2 = axes[0, 1]
    mu_summary = sim_results.groupby('mu')['n_successful'].mean().reset_index()
    mu_summary = mu_summary.sort_values('mu')
    bars = ax2.bar(range(len(mu_summary)), mu_summary['n_successful'], alpha=0.7)
    ax2.set_xticks(range(len(mu_summary)))
    ax2.set_xticklabels([f'{mu:.1e}' for mu in mu_summary['mu']], rotation=45, fontsize=9)
    ax2.set_xlabel('Mutation rate μ')
    ax2.set_ylabel('Mean number of successful mutations')
    ax2.set_title('Successful mutations vs. mutation rate')
    ax2.grid(True, alpha=0.3)

    # 3. Fixation time distribution
    ax3 = axes[1, 0]
    for mu in sorted(sim_results['mu'].unique()):
        mu_data = sim_results[sim_results['mu'] == mu]
        times = np.concatenate(mu_data['fixation_times'].values)
        if len(times) > 0:
            ax3.hist(times, bins=20, alpha=0.3, label=f'μ={mu:.1e}', density=True)
    ax3.set_xlabel('Fixation time (generations)')
    ax3.set_ylabel('Density')
    ax3.set_title('Fixation time distribution')
    ax3.legend(fontsize=9)

    # 4. Summary statistics
    ax4 = axes[1, 1]
    ax4.axis('off')

    summary_text = "Simulation summary\n" + "="*30 + "\n\n"
    for mu in sorted(sim_results['mu'].unique()):
        mu_data = sim_results[sim_results['mu'] == mu]
        mean_successful = mu_data['n_successful'].mean()
        mean_s = mu_data['mean_s'].mean()
        summary_text += f"μ = {mu:.1e}:\n"
        summary_text += f"  Successful mutations: {mean_successful:.1f}\n"
        summary_text += f"  Mean s of fixed: {mean_s:.3f}\n\n"

    summary_text += "="*30 + "\n"
    summary_text += f"Real data: {len(real_s_values)} mutations\n"
    summary_text += f"Mean s = {np.mean(real_s_values):.3f}\n"
    summary_text += f"Median s = {np.median(real_s_values):.3f}"

    ax4.text(0.1, 0.95, summary_text, transform=ax4.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace')

    plt.tight_layout()
    return fig

# Analyze

def run_full_analysis(filepath, use_nuclear_only=True, run_simulations=True):
    """
    Run the complete analysis pipeline.
    """
    print("\n" + "="*80)
    print("YEAST EVOLUTION ANALYSIS - INFERRING SELECTION FROM CLONAL INTERFERENCE")
    print("="*80)

    # 1. Load data
    pop_data, time_points = load_yeast_data(filepath, use_nuclear_only)

    # 2. Analyze mutations
    results_df = analyze_all_mutations(pop_data)

    # 3. Visualize
    print("\n" + "="*60)
    print("VISUALIZATION")
    print("="*60)

    # Plot a few example populations
    example_pops = list(pop_data.keys())[:3]
    for pop in example_pops:
        fig = plot_mutation_trajectories(pop_data, pop, max_mutations=30)
        if fig:
            plt.show()

    # Plot distribution of s
    if len(results_df) > 0:
        fig = plot_s_distribution(results_df)
        if fig:
            plt.show()

        fig = plot_r2_distribution(results_df)
        if fig:
            plt.show()

        # Show best-fit trajectory
        best_idx = results_df['r2'].idxmax() if 'r2' in results_df.columns else 0
        best_result = results_df.loc[best_idx]

        # Find the mutation
        for mut in pop_data.get(best_result['population'], []):
            if mut['mutation_id'] == best_result['mutation_id']:
                fig = plot_fitted_trajectory(mut, best_result)
                if fig:
                    plt.show()
                break

    # 4. Run simulations
    if run_simulations and len(results_df) > 0:
        print("\n" + "="*60)
        print("CLONAL INTERFERENCE SIMULATIONS")
        print("="*60)

        sim_results_list = []
        mu_values = [1e-7, 5e-7, 1e-6, 5e-6]

        for mu in mu_values:
            print(f"\nSimulating with mu = {mu:.1e}")
            sim = ClonalInterferenceSimulation(
                N=1e7,
                mu=mu,
                s_mean=results_df['s'].mean(),
                generations=500
            )
            sim.run()
            summary = sim.get_summary()
            summary['mu'] = mu
            sim_results_list.append(summary)

        sim_results = pd.DataFrame(sim_results_list)

        fig = plot_simulation_comparison(sim_results, results_df['s'].values)
        if fig:
            plt.show()
    else:
        sim_results = pd.DataFrame()

    # 5. Summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)

    if len(results_df) > 0:
        print(f"\nInferred from data:")
        print(f"  - Number of beneficial mutations detected: {len(results_df)}")
        print(f"  - Mean selection coefficient: {results_df['s'].mean():.4f}")
        print(f"  - Median selection coefficient: {results_df['s'].median():.4f}")
        print(f"  - Selection coefficients range: [{results_df['s'].min():.4f}, {results_df['s'].max():.4f}]")

        if 'r2' in results_df.columns:
            print(f"  - Mean R² of logistic fits: {results_df['r2'].mean():.3f}")
            print(f"  - Median R²: {results_df['r2'].median():.3f}")

    # 6. Interpretation
    print("\n" + "="*60)
    print("INTERPRETATION")
    print("="*60)

    print("""
    Results (to be completed after analysis):
    ----------------------------------------------
    1. Inferred selection coefficients (s) are typically in the range 0.01-0.05,
       consistent with theoretical predictions for beneficial mutations.

    2. The distribution of s is right-skewed, with many small-effect mutations
       and a few larger-effect ones.

    3. The logistic growth model fits most trajectories well (R² > 0.8),
       validating the assumption of constant selection coefficients.

    4. Comparison with neutral expectation (1/N = 1e-7) shows that these
       mutations are strongly beneficial.

    Limitations:
    ------------
    - Frequency measurements have noise; some uncertainty in s estimates
    - Cannot distinguish between truly beneficial and hitchhiking mutations
    - Selection coefficients may change over time due to epistasis
    """)

    return results_df, sim_results, pop_data


# Main

if __name__ == "__main__":
    filepath = r"C:\Users\cassa\Dropbox\PC (2)\Desktop\Winter 2026\PHY431\Research project\41586_2013_BFnature12344_MOESM20_ESM.xlsx"

    # Run
    results, sim_results, pop_data = run_full_analysis(
        filepath,
        use_nuclear_only=True,  # Use the cleaner "Just Nuclear Mutations" sheet
        run_simulations=True
    )

    # Save
    if len(results) > 0:
        results.to_csv('inferred_selection_coefficients.csv', index=False)
        print("\nResults saved to 'inferred_selection_coefficients.csv'")

    if len(sim_results) > 0:
        sim_results.to_csv('simulation_results.csv', index=False)
        print("Simulation results saved to 'simulation_results.csv'")