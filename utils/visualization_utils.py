"""
Visualization utilities for privacy-preserving machine learning.
"""

import matplotlib.pyplot as plt
import numpy as np
import os


def denormalize_image(image_tensor):
    """
    Denormalize image tensor for visualization.
    
    Args:
        image_tensor (torch.Tensor): Normalized image tensor
    
    Returns:
        numpy.ndarray: Denormalized image array
    """
    # Convert from [-1, 1] to [0, 1]
    return ((image_tensor.cpu() + 1) / 2).clamp(0, 1)


def visualize_reconstruction_results(attack_results, config, save_path=None):
    """
    Visualizes original vs reconstructed images from inversion attack.
    
    Args:
        attack_results (dict): Results from inversion attack
        config (dict): Configuration dictionary
        save_path (str, optional): Path to save the visualization
    
    Returns:
        str: Path where the visualization was saved
    """
    original_images = attack_results['original_images']
    reconstructed_images = attack_results['reconstructed_images']
    psnr = attack_results['psnr']
    
    # Determine number of samples to show
    attack_config = config['attack']
    n_samples = min(attack_config['visualization_samples'], original_images.size(0))
    
    # Create figure
    fig, axes = plt.subplots(2, n_samples, figsize=(3 * n_samples, 6))
    
    if n_samples == 1:
        axes = axes.reshape(2, 1)
    
    # Determine privacy level and color
    thresholds = config['thresholds']
    if psnr < thresholds['secure_psnr']:
        success_color = 'green'
        success_text = 'Attack Failed (Secure)'
    elif psnr < thresholds['moderate_psnr']:
        success_color = 'orange'
        success_text = 'Moderate Privacy'
    else:
        success_color = 'red'
        success_text = 'Attack Succeeded (Weak)'
    
    # Plot images
    for i in range(n_samples):
        # Original image
        orig = denormalize_image(original_images[i]).permute(1, 2, 0).numpy()
        axes[0, i].imshow(orig, interpolation='nearest')
        axes[0, i].set_title('Original', fontsize=12, fontweight='bold')
        axes[0, i].axis('off')
        
        # Reconstructed image
        recon = denormalize_image(reconstructed_images[i]).permute(1, 2, 0).numpy()
        axes[1, i].imshow(recon, interpolation='nearest')
        axes[1, i].set_title(success_text, fontsize=12, fontweight='bold', color=success_color)
        axes[1, i].axis('off')
    
    # Add overall title
    plt.suptitle(f'Inversion Attack Results: PSNR = {psnr:.2f} dB', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save figure
    if save_path is None:
        output_dir = config['output']['results_dir']
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, config['output']['reconstruction_image'])
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return save_path


def plot_training_curves(training_history, config, save_path=None):
    """
    Plots training curves for task accuracy, identity leakage and loss
    
    Args:
        training_history (dict): Training history from privacy-preserving training
        config (dict): Configuration dictionary
        save_path (str, optional): Path to save the plot
    
    Returns:
        str: Path where the plot was saved
    """
    epochs = training_history['epochs']
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Task Accuracy
    axes[0, 0].plot(epochs, [acc * 100 for acc in training_history['train_task_acc']], 
                    'b-', label='Train', linewidth=2)
    axes[0, 0].plot(epochs, [acc * 100 for acc in training_history['test_task_acc']], 
                    'r-', label='Test', linewidth=2)
    axes[0, 0].set_title('Task Classification Accuracy', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Identity Leakage (Privacy)
    axes[0, 1].plot(epochs, [acc * 100 for acc in training_history['train_identity_acc']], 
                    'g-', label='Train', linewidth=2)
    axes[0, 1].plot(epochs, [acc * 100 for acc in training_history['test_identity_acc']], 
                    'm-', label='Test', linewidth=2)
    axes[0, 1].axhline(y=config['thresholds']['random_identity_rate'] * 100, 
                       color='k', linestyle='--', alpha=0.7, label='Random Level')
    axes[0, 1].set_title('Identity Leakage (Lower = Better Privacy)', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Identity Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Training Loss
    axes[1, 0].plot(epochs, training_history['train_loss'], 'purple', linewidth=2)
    axes[1, 0].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Privacy-Utility Tradeoff
    utility = [acc * 100 for acc in training_history['test_task_acc']]
    privacy = [100 - acc * 100 for acc in training_history['test_identity_acc']]  # Invert for privacy
    
    axes[1, 1].plot(epochs, utility, 'b-', label='Utility (Task Acc)', linewidth=2)
    axes[1, 1].plot(epochs, privacy, 'r-', label='Privacy (100 - Identity Acc)', linewidth=2)
    axes[1, 1].set_title('Privacy-Utility Tradeoff', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Score (%)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    if save_path is None:
        output_dir = config['output']['results_dir']
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, config['output']['training_curves'])
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return save_path


def create_performance_summary_plot(evaluation_results, config, save_path=None):
    """
    Creates a comprehensive performance summary visualization
    
    Args:
        evaluation_results (dict): Results from evaluate_privacy_utility_tradeoff
        config (dict): Configuration dictionary
        save_path (str, optional): Path to save the plot
    
    Returns:
        str: Path where the plot was saved
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Accuracy Comparison Bar Chart
    categories = ['Baseline\n(Original)', 'Privacy-Preserving\n(Hashed)']
    accuracies = [evaluation_results['baseline_accuracy'] * 100, 
                  evaluation_results['private_accuracy'] * 100]
    colors = ['skyblue', 'lightcoral']
    
    bars = axes[0, 0].bar(categories, accuracies, color=colors, alpha=0.8)
    axes[0, 0].set_title('Task Classification Accuracy', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[0, 0].set_ylim(0, 100)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # 2. Privacy Metrics
    privacy_metrics = ['Identity\nProtection', 'Inversion\nResistance', 'Overall\nPrivacy']
    privacy_scores = [evaluation_results['identity_protection'],
                      evaluation_results['inversion_resistance'],
                      evaluation_results['privacy_score']]
    
    bars = axes[0, 1].bar(privacy_metrics, privacy_scores, color='lightgreen', alpha=0.8)
    axes[0, 1].set_title('Privacy Protection Scores', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Score (%)')
    axes[0, 1].set_ylim(0, 100)
    
    for bar, score in zip(bars, privacy_scores):
        height = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{score:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # 3. Privacy-Utility Tradeoff Scatter
    axes[1, 0].scatter([evaluation_results['utility_retention']], 
                       [evaluation_results['privacy_score']], 
                       s=200, c='red', alpha=0.7, edgecolors='black', linewidth=2)
    axes[1, 0].set_xlabel('Utility Retention (%)')
    axes[1, 0].set_ylabel('Privacy Score (%)')
    axes[1, 0].set_title('Privacy-Utility Tradeoff', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xlim(0, 100)
    axes[1, 0].set_ylim(0, 100)
    
    # Add ideal regions
    axes[1, 0].axhspan(70, 100, alpha=0.1, color='green', label='High Privacy')
    axes[1, 0].axvspan(70, 100, alpha=0.1, color='blue', label='High Utility')
    axes[1, 0].legend()
    
    # 4. Overall System Score Gauge
    score = evaluation_results['overall_score']
    
    # Create a simple gauge-like visualization
    theta = np.linspace(0, np.pi, 100)
    r = np.ones_like(theta)
    
    axes[1, 1].plot(theta, r, 'k-', linewidth=3)
    
    # Color segments based on score ranges
    if score >= 80:
        color = 'green'
        label = 'Excellent'
    elif score >= 60:
        color = 'orange'
        label = 'Good'
    elif score >= 40:
        color = 'yellow'
        label = 'Fair'
    else:
        color = 'red'
        label = 'Poor'
    
    # Draw score indicator
    score_angle = (1 - score/100) * np.pi
    axes[1, 1].plot([score_angle, score_angle], [0, 1], color=color, linewidth=5)
    axes[1, 1].scatter([score_angle], [1], s=100, c=color, edgecolors='black', linewidth=2)
    
    axes[1, 1].set_xlim(0, np.pi)
    axes[1, 1].set_ylim(0, 1.2)
    axes[1, 1].set_title(f'Overall System Score: {score:.1f}% ({label})', 
                         fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')
    
    # Add score text
    axes[1, 1].text(np.pi/2, 0.5, f'{score:.1f}%', 
                    ha='center', va='center', fontsize=24, fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    if save_path is None:
        output_dir = config['output']['results_dir']
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, 'performance_summary.png')
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return save_path


def print_detailed_summary(evaluation_results, attack_results, config):
    """
    Prints a detailed summary of all results with visual formatting.
    
    Args:
        evaluation_results (dict): Results from evaluate_privacy_utility_tradeoff
        attack_results (dict): Results from inversion attack
        config (dict): Configuration dictionary
    """
    print("\n" + "=" * 80)
    print("PRIVACY-PRESERVING MACHINE LEARNING - DETAILED RESULTS")
    print("=" * 80)
    
    # System Configuration
    print("\nSYSTEM CONFIGURATION:")
    print("-" * 40)
    print(f"  Model Backbone:          {config['model']['backbone']}")
    print(f"  Feature Dimension:       {config['model']['feature_dim']}")
    print(f"  Projected Dimension:     {config['model']['projected_dim']}")
    print(f"  Privacy Noise Std:       {config['privacy']['noise_std']}")
    print(f"  Quantization Bits:       {config['privacy']['num_bits']}")
    print(f"  Training Epochs:         {config['training']['num_epochs']}")
    print(f"  Dataset Size:            {config['dataset']['train_size']} train, {config['dataset']['test_size']} test")
    
    # Performance Results
    print("\nPERFORMANCE RESULTS:")
    print("-" * 40)
    print(f"  Baseline Accuracy:       {evaluation_results['baseline_accuracy']:.2%}")
    print(f"  Private Accuracy:        {evaluation_results['private_accuracy']:.2%}")
    print(f"  Utility Retention:       {evaluation_results['utility_retention']:.1f}%")
    
    # Privacy Results
    print("\nPRIVACY PROTECTION:")
    print("-" * 40)
    print(f"  Identity Leakage:        {evaluation_results['identity_leakage']:.2%} "
          f"(Random: {config['thresholds']['random_identity_rate']:.1%})")
    print(f"  Identity Protection:     {evaluation_results['identity_protection']:.1f}%")
    print(f"  Inversion PSNR:          {evaluation_results['psnr']:.2f} dB "
          f"(Secure: <{config['thresholds']['secure_psnr']:.0f} dB)")
    print(f"  Inversion Resistance:    {evaluation_results['inversion_resistance']:.1f}%")
    print(f"  Privacy Assessment:      {attack_results['privacy_level']}")
    
    # Overall Scores
    print("\nOVERALL ASSESSMENT:")
    print("-" * 40)
    print(f"  Privacy Score:           {evaluation_results['privacy_score']:.1f}%")
    print(f"  Overall System Score:    {evaluation_results['overall_score']:.1f}%")
    
    # Interpretation
    overall_score = evaluation_results['overall_score']
    if overall_score >= 80:
        interpretation = "EXCELLENT - Strong privacy with minimal utility loss"
    elif overall_score >= 60:
        interpretation = "GOOD - Balanced privacy-utility tradeoff"
    elif overall_score >= 40:
        interpretation = "FAIR - Acceptable but room for improvement"
    else:
        interpretation = "POOR - Significant privacy or utility concerns"
    
    print(f"  System Assessment:       {interpretation}")
    
    print("\n" + "=" * 80)