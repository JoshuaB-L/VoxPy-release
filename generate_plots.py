#!/usr/bin/env python3
"""
Post-processing script to generate vertical calibration plots from saved VoxPy data.
This script can be run after the main VoxPy processing to create visualization plots.
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from typing import Dict, List


class VoxPyPlotGenerator:
    """Generate vertical calibration plots from saved VoxPy results."""
    
    def __init__(self, results_dir: str):
        """Initialize the plot generator with the results directory."""
        self.results_dir = Path(results_dir)
        self.cal_dir = self.results_dir / 'vertical_calibration'
        
        if not self.cal_dir.exists():
            raise ValueError(f"Vertical calibration directory not found: {self.cal_dir}")
    
    def load_calibration_data(self) -> Dict:
        """Load all calibration data from CSV files."""
        data = {}
        
        # Load calibration models info
        models_file = self.cal_dir / 'scans_calibration_models_info.csv'
        if models_file.exists():
            data['models_info'] = pd.read_csv(models_file)
            print(f"Loaded calibration models info: {len(data['models_info'])} models")
        
        # Load density-model mapping
        mapping_file = self.cal_dir / 'scans_density_model_mapping.csv'
        if mapping_file.exists():
            data['model_mapping'] = pd.read_csv(mapping_file)
        
        # Load vertical scaling factors and statistics for each density type
        for density_type in ['lad', 'wad', 'pad']:
            # Scaling factors
            factors_file = self.cal_dir / f'scans_{density_type}_vertical_scaling_factors.csv'
            if factors_file.exists():
                data[f'{density_type}_factors'] = pd.read_csv(factors_file)
                print(f"Loaded {density_type.upper()} scaling factors: {len(data[f'{density_type}_factors'])} layers")
            
            # Statistics
            stats_file = self.cal_dir / f'scans_{density_type}_scaling_statistics.csv'
            if stats_file.exists():
                data[f'{density_type}_stats'] = pd.read_csv(stats_file)
        
        return data
    
    def create_vertical_profile_plot(self, density_type: str, data: Dict) -> None:
        """Create enhanced vertical profile plot for a specific density type."""
        factors_key = f'{density_type}_factors'
        stats_key = f'{density_type}_stats'
        
        if factors_key not in data or stats_key not in data:
            print(f"Skipping {density_type.upper()} plot - missing data")
            return
        
        factors_df = data[factors_key]
        stats_df = data[stats_key]
        models_info = data.get('models_info', pd.DataFrame())
        
        # Create figure with subplots
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 10))
        
        # Define color palette
        colors = plt.cm.Set3(np.linspace(0, 1, 12))
        color_idx = 0
        
        # Subplot 1: Calibration Model Profiles
        ax1.set_title(f'Calibration Model Profiles - {density_type.upper()}', fontsize=14, fontweight='bold')
        
        # Get models for this density type
        density_models = models_info[models_info['density_type'] == density_type]
        
        if not density_models.empty:
            for _, model in density_models.iterrows():
                model_name = model['model_name']
                # Create sample profile based on height range
                heights = np.linspace(model['height_min'], model['height_max'], 50)
                # Generate a representative profile shape
                mid_height = (model['height_min'] + model['height_max']) / 2
                profile = model['density_max'] * np.exp(-((heights - mid_height) ** 2) / (2 * 2.0 ** 2))
                
                ax1.plot(profile, heights, label=model_name, color=colors[color_idx], linewidth=2)
                color_idx += 1
        
        ax1.set_xlabel(f'{density_type.upper()} (m²/m³)', fontsize=12)
        ax1.set_ylabel('Height (m)', fontsize=12)
        ax1.set_xlim(left=0)
        ax1.set_ylim(0, 11)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Subplot 2: Vertical Scaling Factors
        ax2.set_title(f'Vertical Scaling Factors - {density_type.upper()}', fontsize=14, fontweight='bold')
        
        # Create colormap for scaling factors
        scaling_min = factors_df['scaling_factor'].min()
        scaling_max = factors_df['scaling_factor'].max()
        norm = mcolors.Normalize(vmin=2, vmax=10)
        cmap = plt.cm.coolwarm
        
        # Plot scaling factors
        scatter = ax2.scatter(factors_df['scaling_factor'], factors_df['height_m'], 
                            c=factors_df['scaling_factor'], cmap=cmap, norm=norm, 
                            s=100, edgecolors='black', linewidth=1)
        
        # Add dashed line for no scaling
        ax2.axvline(x=1, color='black', linestyle='--', alpha=0.5, label='No scaling')
        
        # Get statistics
        stats_dict = dict(zip(stats_df['statistic'], stats_df['value']))
        
        # Add statistics text box
        stats_text = f"Range: {stats_dict.get('min', 0):.2f} - {stats_dict.get('max', 0):.2f}\n"
        stats_text += f"Mean: {stats_dict.get('mean', 0):.2f}\n"
        stats_text += f"Median: {stats_dict.get('median', 0):.2f}"
        
        ax2.text(0.98, 0.02, stats_text, transform=ax2.transAxes, 
                fontsize=10, verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        ax2.set_xlabel('Scaling Factor', fontsize=12)
        ax2.set_ylabel('Height (m)', fontsize=12)
        ax2.set_xlim(0, max(12, scaling_max * 1.1))
        ax2.set_ylim(0, 11)
        ax2.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax2)
        cbar.set_label('Scaling Factor', fontsize=10)
        
        # Subplot 3: Model Statistics
        ax3.set_title(f'Model Statistics - {density_type.upper()}', fontsize=14, fontweight='bold')
        
        if not density_models.empty:
            # Create bar chart of max densities
            model_names = [m.replace('_', '\n') for m in density_models['model_name']]
            max_densities = density_models['density_max'].values
            height_ranges = density_models['height_max'].values - density_models['height_min'].values
            
            x = np.arange(len(model_names))
            width = 0.35
            
            bars1 = ax3.bar(x - width/2, max_densities, width, label='Max Density', color='lightcoral')
            bars2 = ax3.bar(x + width/2, height_ranges, width, label='Height Range', color='lightblue')
            
            ax3.set_ylabel('Value', fontsize=12)
            ax3.set_xlabel('Calibration Models', fontsize=12)
            ax3.set_xticks(x)
            ax3.set_xticklabels(model_names, fontsize=10)
            ax3.legend()
            
            # Add value labels on bars
            for bar in bars1:
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.2f}', ha='center', va='bottom', fontsize=9)
            
            for bar in bars2:
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}m', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        # Save plot
        output_file = self.cal_dir / f'scans_{density_type}_enhanced_vertical_calibration.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Created plot: {output_file}")
    
    def create_summary_plot(self, data: Dict) -> None:
        """Create vertical calibration summary plot showing all density types."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        # Plot scaling factors for each density type
        for idx, density_type in enumerate(['lad', 'wad', 'pad']):
            ax = axes[idx]
            factors_key = f'{density_type}_factors'
            
            if factors_key in data:
                factors_df = data[factors_key]
                
                # Create line plot with points
                ax.plot(factors_df['scaling_factor'], factors_df['height_m'], 
                       'o-', linewidth=2, markersize=8, label=density_type.upper())
                
                # Add reference line
                ax.axvline(x=1, color='gray', linestyle='--', alpha=0.5)
                ax.axvline(x=10, color='red', linestyle='--', alpha=0.5, label='Original threshold')
                ax.axvline(x=20, color='orange', linestyle='--', alpha=0.5, label='New threshold')
                
                ax.set_title(f'{density_type.upper()} Vertical Scaling', fontsize=14, fontweight='bold')
                ax.set_xlabel('Scaling Factor', fontsize=12)
                ax.set_ylabel('Height (m)', fontsize=12)
                ax.set_xlim(0, 22)
                ax.set_ylim(0, 11)
                ax.grid(True, alpha=0.3)
                ax.legend()
        
        # Use the fourth subplot for combined statistics
        ax = axes[3]
        
        # Collect statistics for all density types
        stats_data = []
        for density_type in ['lad', 'wad', 'pad']:
            stats_key = f'{density_type}_stats'
            if stats_key in data:
                stats_df = data[stats_key]
                stats_dict = dict(zip(stats_df['statistic'], stats_df['value']))
                stats_data.append({
                    'Type': density_type.upper(),
                    'Min': stats_dict.get('min', 0),
                    'Max': stats_dict.get('max', 0),
                    'Mean': stats_dict.get('mean', 0),
                    'Median': stats_dict.get('median', 0)
                })
        
        if stats_data:
            # Create comparison bar chart
            stats_df = pd.DataFrame(stats_data)
            x = np.arange(len(stats_df))
            width = 0.2
            
            ax.bar(x - 1.5*width, stats_df['Min'], width, label='Min', color='lightblue')
            ax.bar(x - 0.5*width, stats_df['Mean'], width, label='Mean', color='lightgreen')
            ax.bar(x + 0.5*width, stats_df['Median'], width, label='Median', color='yellow')
            ax.bar(x + 1.5*width, stats_df['Max'], width, label='Max', color='lightcoral')
            
            ax.set_ylabel('Scaling Factor', fontsize=12)
            ax.set_xlabel('Density Type', fontsize=12)
            ax.set_title('Scaling Factor Statistics Comparison', fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(stats_df['Type'])
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('Vertical Calibration Summary', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        output_file = self.cal_dir / 'scans_vertical_calibration_summary.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Created summary plot: {output_file}")
    
    def generate_all_plots(self) -> None:
        """Generate all vertical calibration plots."""
        print("\nGenerating vertical calibration plots...")
        
        # Load all data
        data = self.load_calibration_data()
        
        # Create individual density plots
        for density_type in ['lad', 'wad', 'pad']:
            self.create_vertical_profile_plot(density_type, data)
        
        # Create summary plot
        self.create_summary_plot(data)
        
        print("\nPlot generation complete!")


def main():
    """Main function to run the plot generator."""
    parser = argparse.ArgumentParser(description='Generate VoxPy vertical calibration plots')
    parser.add_argument('results_dir', help='Path to VoxPy results directory')
    
    args = parser.parse_args()
    
    try:
        generator = VoxPyPlotGenerator(args.results_dir)
        generator.generate_all_plots()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()