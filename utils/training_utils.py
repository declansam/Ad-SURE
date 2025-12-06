"""
Training utilities for privacy-preserving machine learning.
"""

import os
import torch
import torch.nn.functional as F
from model.models import PrivacyPreservingEncoder, TaskClassifier
from model.privacy_system import PrivacyPreservingSystem


def train_baseline(train_loader, test_loader, config, device):
    """
    Trains baseline model on original images without privacy preservation.
    
    Args:
        train_loader: Training DataLoader
        test_loader: Test DataLoader  
        config (dict): Configuration dictionary
        device (str): Computing device
    
    Returns:
        float: Baseline accuracy on test set
    """
    print("=" * 70)
    print("BASELINE: Classification on Original Images")
    print("=" * 70)
    
    model_config = config['model']
    training_config = config['training']
    
    # Initialize baseline model
    baseline_encoder = PrivacyPreservingEncoder(
        backbone=model_config['backbone'],
        feature_dim=model_config['feature_dim'],
        dropout=training_config['dropout_encoder']
    ).to(device)
    
    baseline_classifier = TaskClassifier(
        input_dim=model_config['feature_dim'],
        num_classes=model_config['num_task_classes'],
        dropout=training_config['dropout_classifier']
    ).to(device)
    
    # Initialize optimizer
    baseline_optimizer = torch.optim.Adam(
        list(baseline_encoder.parameters()) + list(baseline_classifier.parameters()),
        lr=training_config['learning_rate_baseline']
    )
    
    # Training loop
    num_epochs = training_config['baseline_epochs']
    for epoch in range(num_epochs):
        baseline_encoder.train()
        baseline_classifier.train()
        
        correct = 0
        total = 0
        total_loss = 0
        
        for images, task_labels, _ in train_loader:
            images = images.to(device)
            task_labels = task_labels.to(device)
            
            baseline_optimizer.zero_grad()
            features = baseline_encoder(images)
            predictions = baseline_classifier(features)
            loss = F.cross_entropy(predictions, task_labels)
            loss.backward()
            baseline_optimizer.step()
            
            correct += (predictions.argmax(1) == task_labels).sum().item()
            total += images.size(0)
            total_loss += loss.item()
        
        train_acc = correct / total
        avg_loss = total_loss / len(train_loader)
        print(f"  Epoch {epoch+1}/{num_epochs} - Train Acc: {train_acc:.2%}, Loss: {avg_loss:.4f}")
    
    # Evaluate on test set
    baseline_encoder.eval()
    baseline_classifier.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, task_labels, _ in test_loader:
            images = images.to(device)
            task_labels = task_labels.to(device)
            
            features = baseline_encoder(images)
            predictions = baseline_classifier(features)
            correct += (predictions.argmax(1) == task_labels).sum().item()
            total += images.size(0)
    
    baseline_acc = correct / total
    print(f"\nBASELINE ACCURACY (Original Images): {baseline_acc:.2%}\n")
    
    # Save baseline model
    output_dir = config['output']['results_dir']
    os.makedirs(output_dir, exist_ok=True)
    baseline_model_path = os.path.join(output_dir, config['output']['baseline_model'])
    
    # Save both encoder and classifier with metadata
    baseline_model_state = {
        'encoder_state_dict': baseline_encoder.state_dict(),
        'classifier_state_dict': baseline_classifier.state_dict(),
        'model_config': model_config,
        'training_config': training_config,
        'accuracy': baseline_acc,
        'epoch': num_epochs
    }
    
    torch.save(baseline_model_state, baseline_model_path)
    print(f"Baseline model saved to: {baseline_model_path}")
    
    return baseline_acc


def train_privacy_preserving(train_loader, test_loader, config, device):
    """
    Trains privacy-preserving model with adversarial training.
    
    Args:
        train_loader: Training DataLoader
        test_loader: Test DataLoader
        config (dict): Configuration dictionary  
        device (str): Computing device
    
    Returns:
        tuple: (PrivacyPreservingSystem, final_test_metrics)
    """
    print("=" * 70)
    print("PRIVACY-PRESERVING: Classification on Hashed Data")
    print("=" * 70)
    
    # Initialize privacy-preserving system
    system = PrivacyPreservingSystem(config, device)
    
    # Training parameters
    training_config = config['training']
    privacy_config = config['privacy']
    num_epochs = training_config['num_epochs']
    lambda_id = privacy_config['lambda_identity']
    
    # Store training history
    train_history = {
        'epochs': [],
        'train_loss': [],
        'train_task_acc': [],
        'train_identity_acc': [],
        'test_task_acc': [],
        'test_identity_acc': []
    }
    
    # Training loop
    for epoch in range(num_epochs):
        # Train for one epoch
        train_metrics = system.train_epoch(train_loader, lambda_id=lambda_id)
        
        # Evaluate on test set
        test_metrics = system.evaluate(test_loader)
        
        # Store metrics
        train_history['epochs'].append(epoch + 1)
        train_history['train_loss'].append(train_metrics['loss'])
        train_history['train_task_acc'].append(train_metrics['task_accuracy'])
        train_history['train_identity_acc'].append(train_metrics['identity_accuracy'])
        train_history['test_task_acc'].append(test_metrics['task_accuracy'])
        train_history['test_identity_acc'].append(test_metrics['identity_accuracy'])
        
        # Print progress
        print(f"Epoch {epoch+1}/{num_epochs}:")
        print(f"  Train - Task Acc: {train_metrics['task_accuracy']:.2%}, "
              f"Loss: {train_metrics['loss']:.4f}, "
              f"Identity Acc: {train_metrics['identity_accuracy']:.2%}")
        print(f"  Test  - Task Acc: {test_metrics['task_accuracy']:.2%}, "
              f"Identity Acc: {test_metrics['identity_accuracy']:.2%}")
    
    # Save privacy-preserving model
    output_dir = config['output']['results_dir']
    os.makedirs(output_dir, exist_ok=True)
    privacy_model_path = os.path.join(output_dir, config['output']['privacy_model'])
    
    # Save the entire system with metadata
    privacy_model_state = {
        'system_state_dict': system.state_dict(),
        'config': config,
        'final_metrics': test_metrics,
        'training_history': train_history,
        'epoch': num_epochs
    }
    
    torch.save(privacy_model_state, privacy_model_path)
    print(f"Privacy-preserving model saved to: {privacy_model_path}")
    
    # Return system and final metrics with training history
    final_metrics = test_metrics.copy()
    final_metrics['training_history'] = train_history
    
    return system, final_metrics


def test_inversion_attack(system, test_loader, config, device):
    """
    Tests inversion attack to verify original images cannot be recovered.
    
    Args:
        system: Trained PrivacyPreservingSystem
        test_loader: Test DataLoader
        config (dict): Configuration dictionary
        device (str): Computing device
    
    Returns:
        dict: Attack results including PSNR and reconstructed images
    """
    print("\n" + "=" * 70)
    print("INVERSION ATTACK: Attempting to Recover Original Images")
    print("=" * 70)
    
    attack_config = config['attack']
    
    # Get test images for attack
    test_images, _, _ = next(iter(test_loader))
    test_images = test_images.to(device)
    
    # Select subset for attack
    sample_size = min(attack_config['sample_size'], test_images.size(0))
    attack_images = test_images[:sample_size]
    
    # Perform inversion attack
    attack_results = system.test_inversion_attack(
        attack_images, 
        num_steps=attack_config['inversion_steps']
    )
    
    psnr = attack_results['psnr']
    print(f"\nInversion Attack Results:")
    print(f"PSNR: {psnr:.2f} dB")
    
    # Evaluate privacy level based on PSNR
    thresholds = config['thresholds']
    if psnr < thresholds['secure_psnr']:
        privacy_level = "SUCCESS: Original images CANNOT be recovered"
        privacy_color = "secure"
    elif psnr < thresholds['moderate_psnr']:
        privacy_level = "MODERATE: Acceptable privacy level"
        privacy_color = "moderate"
    else:
        privacy_level = "WEAK: Privacy may be compromised"
        privacy_color = "weak"
    
    print(f"Privacy Assessment: {privacy_level}")
    
    # Add privacy assessment to results
    attack_results['privacy_level'] = privacy_level
    attack_results['privacy_color'] = privacy_color
    
    return attack_results


def evaluate_privacy_utility_tradeoff(baseline_acc, private_acc, identity_leakage, psnr, config):
    """
    Evaluates the privacy-utility tradeoff of the system.
    
    Args:
        baseline_acc (float): Baseline model accuracy
        private_acc (float): Privacy-preserving model accuracy
        identity_leakage (float): Identity classification accuracy (privacy leakage)
        psnr (float): PSNR from inversion attack
        config (dict): Configuration dictionary
    
    Returns:
        dict: Comprehensive evaluation metrics
    """
    thresholds = config['thresholds']
    
    # Calculate utility retention
    utility_retention = (private_acc / baseline_acc) * 100
    
    # Evaluate privacy protection
    random_identity_rate = thresholds['random_identity_rate']
    identity_protection = max(0, (random_identity_rate - identity_leakage) / random_identity_rate * 100)
    
    # Evaluate inversion resistance
    secure_psnr = thresholds['secure_psnr']
    inversion_resistance = max(0, min(100, (secure_psnr - psnr) / secure_psnr * 100))
    
    # Overall privacy score (weighted average)
    privacy_score = (identity_protection * 0.6 + inversion_resistance * 0.4)
    
    # Overall system score (balanced privacy and utility)
    overall_score = (utility_retention * 0.7 + privacy_score * 0.3)
    
    return {
        'utility_retention': utility_retention,
        'identity_protection': identity_protection,
        'inversion_resistance': inversion_resistance,
        'privacy_score': privacy_score,
        'overall_score': overall_score,
        'baseline_accuracy': baseline_acc,
        'private_accuracy': private_acc,
        'identity_leakage': identity_leakage,
        'psnr': psnr
    }


def print_training_summary(evaluation_results):
    """
    Prints a comprehensive summary of training and evaluation results.
    
    Args:
        evaluation_results (dict): Results from evaluate_privacy_utility_tradeoff
    """
    print("\n" + "=" * 70)
    print("COMPREHENSIVE EVALUATION SUMMARY")
    print("=" * 70)
    
    # Performance metrics
    print("PERFORMANCE METRICS:")
    print(f"  Baseline Accuracy (Original):    {evaluation_results['baseline_accuracy']:.2%}")
    print(f"  Private Accuracy (Hashed):       {evaluation_results['private_accuracy']:.2%}")
    print(f"  Utility Retention:               {evaluation_results['utility_retention']:.1f}%")
    
    # Privacy metrics
    print("\nPRIVACY METRICS:")
    print(f"  Identity Leakage:                {evaluation_results['identity_leakage']:.2%}")
    print(f"  Identity Protection Score:       {evaluation_results['identity_protection']:.1f}%")
    print(f"  Inversion PSNR:                  {evaluation_results['psnr']:.2f} dB")
    print(f"  Inversion Resistance Score:      {evaluation_results['inversion_resistance']:.1f}%")
    
    # Overall scores
    print("\nOVERALL SCORES:")
    print(f"  Privacy Score:                   {evaluation_results['privacy_score']:.1f}%")
    print(f"  Overall System Score:            {evaluation_results['overall_score']:.1f}%")
    
    print("=" * 70)


def load_baseline_model(model_path, device):
    """
    Loads a saved baseline model.
    
    Args:
        model_path (str): Path to the saved baseline model
        device (str): Computing device
    
    Returns:
        tuple: (encoder, classifier, model_info)
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Baseline model not found at: {model_path}")
    
    # Load model state
    checkpoint = torch.load(model_path, map_location=device)
    
    # Extract configuration
    model_config = checkpoint['model_config']
    training_config = checkpoint['training_config']
    
    # Recreate models
    encoder = PrivacyPreservingEncoder(
        backbone=model_config['backbone'],
        feature_dim=model_config['feature_dim'],
        dropout=training_config['dropout_encoder']
    ).to(device)
    
    classifier = TaskClassifier(
        input_dim=model_config['feature_dim'],
        num_classes=model_config['num_task_classes'],
        dropout=training_config['dropout_classifier']
    ).to(device)
    
    # Load state dictionaries
    encoder.load_state_dict(checkpoint['encoder_state_dict'])
    classifier.load_state_dict(checkpoint['classifier_state_dict'])
    
    # Set to evaluation mode
    encoder.eval()
    classifier.eval()
    
    # Extract model info
    model_info = {
        'accuracy': checkpoint['accuracy'],
        'epoch': checkpoint['epoch'],
        'model_config': model_config,
        'training_config': training_config
    }
    
    print(f"Baseline model loaded from: {model_path}")
    print(f"  Accuracy: {model_info['accuracy']:.2%}")
    print(f"  Epochs trained: {model_info['epoch']}")
    
    return encoder, classifier, model_info


def load_privacy_preserving_model(model_path, device):
    """
    Loads a saved privacy-preserving model.
    
    Args:
        model_path (str): Path to the saved privacy-preserving model
        device (str): Computing device
    
    Returns:
        tuple: (system, model_info)
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Privacy-preserving model not found at: {model_path}")
    
    # Load model state
    checkpoint = torch.load(model_path, map_location=device)
    
    # Extract configuration
    config = checkpoint['config']
    
    # Recreate system
    system = PrivacyPreservingSystem(config, device)
    
    # Load state dictionary
    system.load_state_dict(checkpoint['system_state_dict'])
    
    # Set to evaluation mode
    system.eval()
    
    # Extract model info
    model_info = {
        'final_metrics': checkpoint['final_metrics'],
        'training_history': checkpoint['training_history'],
        'epoch': checkpoint['epoch'],
        'config': config
    }
    
    print(f"Privacy-preserving model loaded from: {model_path}")
    print(f"  Task Accuracy: {model_info['final_metrics']['task_accuracy']:.2%}")
    print(f"  Identity Leakage: {model_info['final_metrics']['identity_accuracy']:.2%}")
    print(f"  Epochs trained: {model_info['epoch']}")
    
    return system, model_info


def evaluate_loaded_baseline_model(encoder, classifier, test_loader, device):
    """
    Evaluates a loaded baseline model on test data.
    
    Args:
        encoder: Loaded baseline encoder
        classifier: Loaded baseline classifier
        test_loader: Test DataLoader
        device (str): Computing device
    
    Returns:
        float: Test accuracy
    """
    encoder.eval()
    classifier.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, task_labels, _ in test_loader:
            images = images.to(device)
            task_labels = task_labels.to(device)
            
            features = encoder(images)
            predictions = classifier(features)
            correct += (predictions.argmax(1) == task_labels).sum().item()
            total += images.size(0)
    
    accuracy = correct / total
    print(f"Loaded baseline model accuracy: {accuracy:.2%}")
    return accuracy


def evaluate_loaded_privacy_model(system, test_loader):
    """
    Evaluates a loaded privacy-preserving model on test data.
    
    Args:
        system: Loaded privacy-preserving system
        test_loader: Test DataLoader
    
    Returns:
        dict: Test metrics
    """
    system.eval()
    test_metrics = system.evaluate(test_loader)
    
    print(f"Loaded privacy model - Task Accuracy: {test_metrics['task_accuracy']:.2%}, "
          f"Identity Leakage: {test_metrics['identity_accuracy']:.2%}")
    
    return test_metrics