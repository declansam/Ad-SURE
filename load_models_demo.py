"""
Demo script for loading and using saved models.

Usage:
    python load_models_demo.py --config config.yaml --device cuda
"""

import argparse
import os
import sys
import yaml
import torch
from pathlib import Path

# Import modules
from utils.data_utils import load_datasets
from utils.training_utils import (
    load_baseline_model,
    load_privacy_preserving_model,
    evaluate_loaded_baseline_model,
    evaluate_loaded_privacy_model
)

def load_config(config_path='config.yaml'):
    """
    Load configuration from YAML file.
    """
    try:
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        print(f"Configuration loaded from {config_path}")
        return config
    except FileNotFoundError:
        print(f"ERROR: Configuration file not found: {config_path}")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"ERROR: Error parsing configuration file: {e}")
        sys.exit(1)

def setup_device(config, device_override=None):
    """
    Setup computing device
    """
    if device_override:
        device = device_override
    elif config['device'] == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = config['device']

    if device == 'cuda' and not torch.cuda.is_available():
        print("WARNING: CUDA requested but not available, falling back to CPU")
        device = 'cpu'
    print(f"Using device: {device}")
    return device

def main():
    """
    Main function for loading and testing saved models.
    """
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Load and test saved models')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to configuration file (default: config.yaml)')
    parser.add_argument('--device', type=str, choices=['auto', 'cuda', 'cpu'],
                        help='Computing device override')
    parser.add_argument('--baseline-only', action='store_true',
                        help='Load and test only baseline model')
    parser.add_argument('--privacy-only', action='store_true',
                        help='Load and test only privacy-preserving model')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup environment
    device = setup_device(config, args.device)
    
    print("\n" + "=" * 80)
    print("MODEL LOADING AND EVALUATION DEMO")
    print("=" * 80)
    
    # Check if model files exist
    output_dir = config['output']['results_dir']
    baseline_model_path = os.path.join(output_dir, config['output']['baseline_model'])
    privacy_model_path = os.path.join(output_dir, config['output']['privacy_model'])
    
    baseline_exists = os.path.exists(baseline_model_path)
    privacy_exists = os.path.exists(privacy_model_path)
    
    if not baseline_exists and not privacy_exists:
        print("ERROR: No saved models found!")
        print(f"Expected baseline model at: {baseline_model_path}")
        print(f"Expected privacy model at: {privacy_model_path}")
        print("\nPlease run the main training script first to generate saved models.")
        sys.exit(1)
    
    # Load test dataset for evaluation
    print("Loading test dataset...")
    _, test_loader = load_datasets(config)
    print("Test dataset loaded successfully")
    
    # Load and test baseline model
    if baseline_exists and not args.privacy_only:
        print("\n" + "=" * 60)
        print("LOADING BASELINE MODEL")
        print("=" * 60)
        
        try:
            encoder, classifier, baseline_info = load_baseline_model(baseline_model_path, device)
            
            # Evaluate the loaded model
            print("\nEvaluating loaded baseline model...")
            accuracy = evaluate_loaded_baseline_model(encoder, classifier, test_loader, device)
            
            # Compare with saved accuracy
            saved_accuracy = baseline_info['accuracy']
            print(f"Saved accuracy: {saved_accuracy:.2%}")
            print(f"Current accuracy: {accuracy:.2%}")
            
            if abs(accuracy - saved_accuracy) < 0.01:  # Within 1%
                print("SUCCESS: Model loaded correctly (accuracies match)")
            else:
                print("WARNING: Accuracy mismatch - model may not have loaded correctly")
                
        except Exception as e:
            print(f"ERROR loading baseline model: {e}")
    
    elif not baseline_exists:
        print(f"\nBaseline model not found at: {baseline_model_path}")
    
    # Load and test privacy-preserving model
    if privacy_exists and not args.baseline_only:
        print("\n" + "=" * 60)
        print("LOADING PRIVACY-PRESERVING MODEL")
        print("=" * 60)
        
        try:
            system, privacy_info = load_privacy_preserving_model(privacy_model_path, device)
            
            # Evaluate the loaded model
            print("\nEvaluating loaded privacy-preserving model...")
            test_metrics = evaluate_loaded_privacy_model(system, test_loader)
            
            # Compare with saved metrics
            saved_metrics = privacy_info['final_metrics']
            print(f"Saved task accuracy: {saved_metrics['task_accuracy']:.2%}")
            print(f"Current task accuracy: {test_metrics['task_accuracy']:.2%}")
            print(f"Saved identity leakage: {saved_metrics['identity_accuracy']:.2%}")
            print(f"Current identity leakage: {test_metrics['identity_accuracy']:.2%}")
            
            # Check if accuracies match (within 1%)
            task_match = abs(test_metrics['task_accuracy'] - saved_metrics['task_accuracy']) < 0.01
            identity_match = abs(test_metrics['identity_accuracy'] - saved_metrics['identity_accuracy']) < 0.01
            
            if task_match and identity_match:
                print("SUCCESS: Model loaded correctly (metrics match)")
            else:
                print("WARNING: Metrics mismatch - model may not have loaded correctly")
                
        except Exception as e:
            print(f"ERROR loading privacy-preserving model: {e}")
    
    elif not privacy_exists:
        print(f"\nPrivacy-preserving model not found at: {privacy_model_path}")
    
    print("\n" + "=" * 80)
    print("MODEL LOADING COMPLETED")
    print("=" * 80)

if __name__ == "__main__":
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    main()