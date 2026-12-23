#!/usr/bin/env python3
"""
VoxPy v7 - Tree and Scan Analysis Tool with Vertical Profile Calibration

Main entry point for the VoxPy analysis application.

Usage:
    python main.py --config_file config.yaml [options]

Authors: VoxPy Development Team
Version: 7.0
"""

import argparse
import sys
import traceback
from pathlib import Path

# Import VoxPy modules
from voxpy import VoxPyAnalyzer, VoxPyConfig
from voxpy.utils import (
    setup_logging, 
    validate_dependencies, 
    print_system_info,
    validate_configuration
)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="VoxPy v7 - Tree and scan analysis tool with vertical profile calibration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Process all trees with configuration file
    python main.py --config_file config.yaml
    
    # Process with verbose logging
    python main.py --config_file config.yaml --log_level DEBUG
    
    # Save logs to file
    python main.py --config_file config.yaml --log_file voxpy.log
    
    # Check dependencies and system info
    python main.py --check_system
    
    # Validate configuration without running
    python main.py --config_file config.yaml --validate_only

For more information, see the documentation at:
https://github.com/voxpy/voxpy-v7
        """
    )
    
    # Required arguments
    parser.add_argument(
        '--config_file', 
        type=str, 
        help='Path to YAML configuration file'
    )
    
    # Optional arguments
    parser.add_argument(
        '--log_level',
        type=str,
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help='Logging level (default: INFO)'
    )
    
    parser.add_argument(
        '--log_file',
        type=str,
        help='Path to log file (optional)'
    )
    
    parser.add_argument(
        '--validate_only',
        action='store_true',
        help='Only validate configuration without running analysis'
    )
    
    parser.add_argument(
        '--check_system',
        action='store_true',
        help='Check system information and dependencies'
    )
    
    parser.add_argument(
        '--version',
        action='version',
        version='VoxPy v7.0'
    )
    
    return parser.parse_args()


def check_system():
    """Check system information and dependencies."""
    print("VoxPy v7 - System Check")
    print("=" * 25)
    
    try:
        print("Checking dependencies...")
        validate_dependencies()
        print("✓ All dependencies are available")
        
        print_system_info()
        
        print("\nVoxPy modules:")
        import voxpy
        print(f"✓ VoxPy v{voxpy.__version__} loaded successfully")
        
    except Exception as e:
        print(f"✗ System check failed: {str(e)}")
        return False
    
    return True


def validate_config_file(config_file: str):
    """Validate configuration file."""
    print(f"Validating configuration file: {config_file}")
    
    try:
        # Load and validate configuration
        config = VoxPyConfig(config_file)
        config_dict = config.get_config()
        
        # Additional validation
        validation_errors = validate_configuration(config_dict)
        
        if validation_errors:
            print("✗ Configuration validation failed:")
            for error in validation_errors:
                print(f"  - {error}")
            return False
        else:
            print("✓ Configuration is valid")
            
            # Print configuration summary
            print_config_summary(config_dict)
            return True
            
    except Exception as e:
        print(f"✗ Configuration validation failed: {str(e)}")
        return False


def print_config_summary(config: dict):
    """Print a summary of the configuration."""
    print("\nConfiguration Summary:")
    print("-" * 22)
    
    # General settings
    general = config.get('general', {})
    print(f"Mode: {general.get('mode', 'unknown')}")
    print(f"Voxel size: {general.get('voxel_size', 0.25)} m")
    print(f"Layer thickness: {general.get('layer_thickness', 0.25)} m")
    
    # I/O settings
    io = config.get('io', {})
    source_path = Path(io.get('source_path', ''))
    output_dir = Path(io.get('output_dir', 'voxpy_results'))
    print(f"Source: {source_path}")
    print(f"Output: {output_dir}")
    print(f"File format: {io.get('file_format', 'auto')}")
    
    # Density settings
    density = config.get('density', {})
    print(f"Scaling mode: {density.get('scaling_mode', 'unknown')}")
    
    # Vertical calibration
    vertical_cal = config.get('vertical_calibration', {})
    z_scale_mode = vertical_cal.get('z_scale_factor', 'original')
    print(f"Vertical calibration: {z_scale_mode}")
    
    if z_scale_mode != 'original':
        models = vertical_cal.get('calibration_models', {})
        print(f"Calibration models: {len(models)}")
    
    # Tree-specific settings
    if config['general']['mode'] in ['all_trees', 'selected_trees', 'all_trees_scans', 'selected_trees_scans']:
        trees = config.get('trees', {})
        print(f"Tree metrics mode: {trees.get('tree_metrics_mode', 'all_tree_metrics')}")
        
        if config['general']['mode'] in ['selected_trees', 'selected_trees_scans']:
            selected_trees = trees.get('selected_trees', [])
            print(f"Selected trees: {len(selected_trees)} trees")
    
    # Scan-specific settings
    if config['general']['mode'] in ['scans', 'all_trees_scans', 'selected_trees_scans']:
        scans = config.get('scans', {})
        scan_positions = scans.get('scan_positions', [])
        print(f"Scan positions: {len(scan_positions)} positions")


def main():
    """Main entry point for VoxPy v7."""
    try:
        # Parse command line arguments
        args = parse_arguments()
        
        # Handle system check
        if args.check_system:
            success = check_system()
            return 0 if success else 1
        
        # Validate required arguments
        if not args.config_file:
            print("Error: --config_file is required unless using --check_system")
            print("Use --help for more information")
            return 1
        
        # Set up logging
        logger = setup_logging(args.log_level, args.log_file)
        logger.info("Starting VoxPy v7")
        
        # Validate configuration
        if not validate_config_file(args.config_file):
            logger.error("Configuration validation failed")
            return 1
        
        # If validation only, exit here
        if args.validate_only:
            logger.info("Configuration validation completed successfully")
            return 0
        
        # Load configuration and create analyzer
        logger.info("Loading configuration and initializing analyzer")
        config = VoxPyConfig(args.config_file)
        analyzer = VoxPyAnalyzer(config)
        
        # Print startup information
        print("\nVoxPy v7 - Tree and Scan Analysis Tool")
        print("=" * 40)
        print("Starting analysis...")
        
        # Run the analysis
        logger.info("Starting VoxPy analysis")
        analyzer.run()
        
        logger.info("VoxPy analysis completed successfully")
        print("\n✓ VoxPy v7 processing completed successfully")
        return 0
        
    except KeyboardInterrupt:
        print("\n\nProcessing interrupted by user (Ctrl+C)")
        return 1
        
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        
        # Print full traceback in debug mode
        if hasattr(args, 'log_level') and args.log_level == 'DEBUG':
            print("\nFull traceback:")
            traceback.print_exc()
        else:
            print("Use --log_level DEBUG for detailed error information")
        
        return 1


if __name__ == "__main__":
    sys.exit(main())