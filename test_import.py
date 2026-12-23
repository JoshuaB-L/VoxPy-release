#!/usr/bin/env python3
"""Test VoxPy package imports."""

try:
    from voxpy import VoxPyAnalyzer, VoxPyConfig
    print("✓ Successfully imported VoxPyAnalyzer and VoxPyConfig")
    
    from voxpy.data_models import TreeMetrics, ScanMetrics, DensityGrid
    print("✓ Successfully imported data models")
    
    print("✓ All imports successful - VoxPy package is properly configured")
    
except ImportError as e:
    print(f"✗ Import error: {e}")
except Exception as e:
    print(f"✗ Unexpected error: {e}")