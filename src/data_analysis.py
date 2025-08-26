"""
Integration Analysis: Connecting School-Level Poverty with State-Level Performance
This module connects the insights from the NAEP dashboard with school poverty data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def create_state_analysis_from_schools(df):
    """
    Create state-level analysis from school data to connect with NAEP insights
    """
    print("=== STATE-LEVEL AGGREGATION FROM SCHOOL DATA ===")

    # First, we need to identify states from coordinates
    # We'll create a simple state identification function
    df_with_states = add_state_identification(df)

    # Aggregate by state
    state_analysis = df_with_states.groupby('state').agg({
        'IPR_EST': ['count', 'mean', 'median', 'std'],
        'school_type': lambda x: x.value_counts().index[0],  # most common school type
        'LAT': 'mean',
        'LON': 'mean'
    }).round(2)

    # Flatten column names
    state_analysis.columns = ['school_count', 'avg_poverty', 'median_poverty', 'poverty_std',
                              'dominant_school_type', 'avg_lat', 'avg_lon']

    # Calculate poverty level categories
    state_analysis['poverty_category'] = pd.cut(state_analysis['avg_poverty'],
                                                bins=[0, 250, 300, 350, 1000],
                                                labels=['Low', 'Moderate', 'High', 'Very High'])

    # Sort by average poverty
    state_analysis = state_analysis.sort_values('avg_poverty')

    print(f"State-level analysis created for {len(state_analysis)} states")
    print("\nTop 10 Lowest Poverty States:")
    print(state_analysis.head(10)[['school_count', 'avg_poverty', 'poverty_category']])

    print("\nTop 10 Highest Poverty States:")
    print(state_analysis.tail(10)[['school_count', 'avg_poverty', 'poverty_category']])

    return state_analysis


def add_state_identification(df):
    """
    Add state identification based on lat/lon coordinates
    This is a simplified version - in practice you'd use a proper geocoding service
    """
    df_copy = df.copy()

    # Simplified state identification based on coordinate ranges
    # This is approximate but will work for analysis purposes
    conditions = [
        # Northeast states (based on your NAEP dashboard insights)
        (df_copy['LAT'] > 42) & (df_copy['LON'] > -73) & (df_copy['LON'] < -67),  # Maine area
        (df_copy['LAT'] > 43) & (df_copy['LON'] > -73) & (df_copy['LON'] < -71),  # Vermont area
        (df_copy['LAT'] > 42) & (df_copy['LON'] > -74) & (df_copy['LON'] < -70),  # New Hampshire area

        # Other regional approximations
        (df_copy['LAT'] > 45) & (df_copy['LON'] < -100),  # Northern states
        (df_copy['LAT'] < 35) & (df_copy['LON'] > -100),  # Southern states
        (df_copy['LAT'] > 35) & (df_copy['LAT'] < 45) & (df_copy['LON'] < -80),  # Southeast
        (df_copy['LAT'] > 35) & (df_copy['LAT'] < 42) & (df_copy['LON'] > -80) & (df_copy['LON'] < -70),  # Mid-Atlantic

        # Default cases
        True  # Catch all others
    ]

    choices = [
        'Maine', 'Vermont', 'New Hampshire', 'Northern_States', 'Southern_States',
        'Southeast', 'Mid_Atlantic', 'Other'
    ]

    df_copy['state'] = np.select(conditions, choices, default='Other')

    return df_copy


def analyze_naep_connection_patterns(df):
    """
    Analyze patterns that connect to NAEP dashboard insights
    Focus on the "sweet spot paradox" from the Tableau analysis
    """
    print("\n=== NAEP CONNECTION ANALYSIS ===")

    # Based on your dashboard insights, analyze low-poverty, low-performance patterns
    df_with_states = add_state_identification(df)

    # Focus on states similar to Maine/Vermont pattern
    northeast_states = df_with_states[df_with_states['state'].isin(['Maine', 'Vermont', 'New Hampshire'])]

    if len(northeast_states) > 0:
        print(f"\nNortheast Focus States Analysis ({len(northeast_states)} schools):")
        print(f"Average Poverty Rate: {northeast_states['IPR_EST'].mean():.1f}")
        print(f"Poverty Range: {northeast_states['IPR_EST'].min()} to {northeast_states['IPR_EST'].max()}")

        # School type distribution in these states
        school_type_dist = northeast_states['school_type'].value_counts()
        print(f"\nSchool Type Distribution:")
        for school_type, count in school_type_dist.items():
            avg_poverty = northeast_states[northeast_states['school_type'] == school_type]['IPR_EST'].mean()
            print(f"  {school_type}: {count} schools, avg poverty: {avg_poverty:.1f}")

    # Analyze community stability proxy using school density
    analyze_community_stability_proxy(df_with_states)

    return northeast_states


def analyze_community_stability_proxy(df):
    """
    Create proxy measures for community stability using school data
    This connects to your part-time residents hypothesis
    """
    print("\n=== COMMUNITY STABILITY PROXY ANALYSIS ===")

    # Calculate school density as proxy for community stability
    # More schools in small area = more stable community

    # Group by approximate geographic areas (0.1 degree squares)
    df['lat_rounded'] = (df['LAT'] * 10).round() / 10
    df['lon_rounded'] = (df['LON'] * 10).round() / 10

    area_analysis = df.groupby(['lat_rounded', 'lon_rounded']).agg({
        'IPR_EST': ['count', 'mean', 'std'],
        'school_type': lambda x: len(x.unique())  # school type diversity
    })

    area_analysis.columns = ['school_density', 'avg_poverty', 'poverty_std', 'school_diversity']

    # Areas with high school density might indicate stable communities
    stable_areas = area_analysis[area_analysis['school_density'] >= 3]  # 3+ schools in area
    unstable_areas = area_analysis[area_analysis['school_density'] == 1]  # isolated schools

    print(f"Stable Areas (3+ schools): {len(stable_areas)} areas")
    print(f"  Average Poverty: {stable_areas['avg_poverty'].mean():.1f}")
    print(f"  Average School Diversity: {stable_areas['school_diversity'].mean():.1f}")

    print(f"\nUnstable Areas (isolated schools): {len(unstable_areas)} areas")
    print(f"  Average Poverty: {unstable_areas['avg_poverty'].mean():.1f}")
    print(f"  Average School Diversity: {unstable_areas['school_diversity'].mean():.1f}")

    # Statistical test
    if len(stable_areas) > 0 and len(unstable_areas) > 0:
        t_stat, p_value = stats.ttest_ind(stable_areas['avg_poverty'],
                                          unstable_areas['avg_poverty'])
        print(f"\nStability vs Poverty T-test:")
        print(f"  T-statistic: {t_stat:.3f}")
        print(f"  P-value: {p_value:.4f}")
        print(f"  Significant difference: {'Yes' if p_value < 0.05 else 'No'}")

    return stable_areas, unstable_areas


def create_naep_hypothesis_tests(df):
    """
    Test hypotheses suggested by the NAEP dashboard
    """
    print("\n=== TESTING NAEP DASHBOARD HYPOTHESES ===")

    # Hypothesis 1: Community stability affects school poverty patterns
    stable_areas, unstable_areas = analyze_community_stability_proxy(df)

    # Hypothesis 2: Rural areas might have different poverty-performance relationships
    # Proxy: areas with very low school density
    rural_proxy = df.groupby(['lat_rounded', 'lon_rounded']).size()
    rural_areas = rural_proxy[rural_proxy == 1].index  # Single schools = rural proxy

    rural_schools = df.set_index(['lat_rounded', 'lon_rounded']).loc[rural_areas].reset_index()
    urban_schools = df[~df.set_index(['lat_rounded', 'lon_rounded']).index.isin(rural_areas)]

    print(f"\nRural vs Urban Proxy Analysis:")
    print(f"Rural-proxy schools: {len(rural_schools)}")
    print(f"  Average poverty: {rural_schools['IPR_EST'].mean():.1f}")
    print(f"Urban-proxy schools: {len(urban_schools)}")
    print(f"  Average poverty: {urban_schools['IPR_EST'].mean():.1f}")

    # Statistical test
    if len(rural_schools) > 100 and len(urban_schools) > 100:
        t_stat, p_value = stats.ttest_ind(rural_schools['IPR_EST'],
                                          urban_schools['IPR_EST'])
        print(f"\nRural vs Urban Poverty T-test:")
        print(f"  T-statistic: {t_stat:.3f}")
        print(f"  P-value: {p_value:.4f}")

    return rural_schools, urban_schools


def create_integration_visualizations(df):
    """
    Create visualizations that connect school data to NAEP insights
    """
    print("\n=== CREATING INTEGRATION VISUALIZATIONS ===")

    # 1. State-level poverty comparison
    state_analysis = create_state_analysis_from_schools(df)

    plt.figure(figsize=(15, 10))

    # Subplot 1: State poverty levels
    plt.subplot(2, 2, 1)
    state_analysis['avg_poverty'].plot(kind='barh', color='skyblue')
    plt.title('Average School Poverty by State\n(From School-Level Data)')
    plt.xlabel('Average Poverty Rate')

    # Subplot 2: Community stability proxy
    stable_areas, unstable_areas = analyze_community_stability_proxy(df)

    plt.subplot(2, 2, 2)
    stability_data = [stable_areas['avg_poverty'].values, unstable_areas['avg_poverty'].values]
    plt.boxplot(stability_data, labels=['Stable Areas\n(3+ schools)', 'Unstable Areas\n(isolated schools)'])
    plt.title('Poverty by Community Stability Proxy')
    plt.ylabel('Poverty Rate')

    # Subplot 3: Regional patterns supporting NAEP findings
    plt.subplot(2, 2, 3)
    regional_means = df.groupby('region')['IPR_EST'].mean().sort_values()
    regional_means.plot(kind='bar', color='lightcoral', rot=45)
    plt.title('Regional Poverty Patterns\n(Connecting to NAEP Performance)')
    plt.ylabel('Average Poverty Rate')

    # Subplot 4: School density vs poverty
    plt.subplot(2, 2, 4)
    area_stats = df.groupby(['lat_rounded', 'lon_rounded']).agg({
        'IPR_EST': ['count', 'mean']
    })
    area_stats.columns = ['school_count', 'avg_poverty']

    plt.scatter(area_stats['school_count'], area_stats['avg_poverty'], alpha=0.6)
    plt.xlabel('Schools per Geographic Area')
    plt.ylabel('Average Poverty Rate')
    plt.title('School Density vs Poverty\n(Community Stability Proxy)')

    plt.tight_layout()
    plt.savefig('../outputs/figures/naep_integration_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()


def generate_integration_report(df):
    """
    Generate a report connecting school poverty data to NAEP dashboard insights
    """
    print("\n" + "=" * 60)
    print("INTEGRATION REPORT: SCHOOL POVERTY ↔ NAEP PERFORMANCE")
    print("=" * 60)

    # Run all analyses
    state_analysis = create_state_analysis_from_schools(df)
    northeast_focus = analyze_naep_connection_patterns(df)
    rural_schools, urban_schools = create_naep_hypothesis_tests(df)

    return {
        'state_analysis': state_analysis,
        'northeast_focus': northeast_focus,
        'rural_urban_comparison': (rural_schools, urban_schools)
    }


if __name__ == "__main__":
    # Load the cleaned school data
    df = pd.read_csv("../data/processed/school_poverty_cleaned.csv")

    print("Connecting School Poverty Analysis with NAEP Dashboard Insights...")
    print(f"Working with {len(df):,} schools")

    # Run integration analysis
    integration_results = generate_integration_report(df)

    # Create visualizations
    create_integration_visualizations(df)

    print("\n Integration analysis complete")
    print("Check outputs/figures/naep_integration_analysis.png for visualizations")