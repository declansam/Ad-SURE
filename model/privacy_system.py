"""
Privacy-preserving system implementation. Includes:
    - Privacy-preserving System
    - Adversarial Training
    - Inversion Attack
"""

import torch
import torch.nn.functional as F
import numpy as np
from model.models import (
    PrivacyPreservingEncoder, 
    SaltedTransformation, 
    AggressivePrivacyProjection,
    TaskClassifier, 
    IdentityClassifier, 
    InversionAttackNetwork
)


class PrivacyPreservingSystem:
    """
    Complete privacy-preserving framework with adversarial training.
    
    Args:
        config (dict): Configuration dictionary containing all parameters
        device (str): Computing device ('cuda' or 'cpu')
    """
    
    def __init__(self, config, device='cuda'):
        self.device = device
        self.config = config
        
        # Extract configuration parameters
        model_config = config['model']
        privacy_config = config['privacy']
        training_config = config['training']
        
        self.feature_dim = model_config['feature_dim']
        self.projected_dim = model_config['projected_dim']
        
        # Initialize all model components
        self.encoder = PrivacyPreservingEncoder(
            backbone=model_config['backbone'],
            feature_dim=model_config['feature_dim'],
            dropout=training_config['dropout_encoder']
        ).to(device)
        
        self.salted_transform = SaltedTransformation(
            input_dim=model_config['feature_dim'],
            hidden_dim=model_config['hidden_dim'],
            dropout=training_config['dropout_transform']
        ).to(device)
        
        self.random_projection = AggressivePrivacyProjection(
            input_dim=model_config['feature_dim'],
            output_dim=model_config['projected_dim'],
            noise_std=privacy_config['noise_std'],
            num_bits=privacy_config['num_bits'],
            seed=privacy_config['projection_seed']
        )
        
        self.task_classifier = TaskClassifier(
            input_dim=model_config['projected_dim'],
            num_classes=model_config['num_task_classes'],
            dropout=training_config['dropout_classifier']
        ).to(device)
        
        self.identity_classifier = IdentityClassifier(
            input_dim=model_config['feature_dim'],
            num_identities=config['dataset']['num_identities'],
            dropout=training_config['dropout_classifier']
        ).to(device)
        
        self.inversion_attack = InversionAttackNetwork(
            input_dim=model_config['projected_dim'],
            dropout=training_config['dropout_classifier']
        ).to(device)
        
        # Initialize optimizers
        self._setup_optimizers(training_config)
        
    def _setup_optimizers(self, training_config):
        """
        Setup optimizers for different components
        """
        lr = training_config['learning_rate']
        lr_inversion = training_config['learning_rate_inversion']
        
        self.optimizer_main = torch.optim.Adam(
            list(self.encoder.parameters()) + 
            list(self.salted_transform.parameters()) +
            list(self.task_classifier.parameters()),
            lr=lr
        )
        
        self.optimizer_identity = torch.optim.Adam(
            self.identity_classifier.parameters(), 
            lr=lr
        )
        
        self.optimizer_inversion = torch.optim.Adam(
            self.inversion_attack.parameters(), 
            lr=lr_inversion
        )
    
    def state_dict(self):
        """
        Returns a dictionary containing the state of all model components.
        
        Returns:
            dict: State dictionary with all model states
        """
        return {
            'encoder': self.encoder.state_dict(),
            'salted_transform': self.salted_transform.state_dict(),
            'task_classifier': self.task_classifier.state_dict(),
            'identity_classifier': self.identity_classifier.state_dict(),
            'inversion_attack': self.inversion_attack.state_dict(),
            'random_projection_R': self.random_projection.R.cpu(),
            'optimizer_main': self.optimizer_main.state_dict(),
            'optimizer_identity': self.optimizer_identity.state_dict(),
            'optimizer_inversion': self.optimizer_inversion.state_dict()
        }
    
    def load_state_dict(self, state_dict):
        """
        Loads state dictionary into model components.
        
        Args:
            state_dict (dict): State dictionary to load
        """
        self.encoder.load_state_dict(state_dict['encoder'])
        self.salted_transform.load_state_dict(state_dict['salted_transform'])
        self.task_classifier.load_state_dict(state_dict['task_classifier'])
        self.identity_classifier.load_state_dict(state_dict['identity_classifier'])
        self.inversion_attack.load_state_dict(state_dict['inversion_attack'])
        self.random_projection.R = state_dict['random_projection_R'].to(self.device)
        self.optimizer_main.load_state_dict(state_dict['optimizer_main'])
        self.optimizer_identity.load_state_dict(state_dict['optimizer_identity'])
        self.optimizer_inversion.load_state_dict(state_dict['optimizer_inversion'])
    
    def eval(self):
        """
        Sets all model components to evaluation mode.
        """
        self.encoder.eval()
        self.salted_transform.eval()
        self.task_classifier.eval()
        self.identity_classifier.eval()
        self.inversion_attack.eval()
        return self
    
    def generate_user_salt(self, batch_size, user_ids=None):
        """
        Generates user-specific random salt for transformation.
        
        Args:
            batch_size (int): Number of samples in batch
            user_ids (tensor, optional): User identity labels
        
        Returns:
            tensor: User-specific salt tensors
        """
        if user_ids is not None:
            salts = []
            for uid in user_ids:
                torch.manual_seed(uid.item())
                salts.append(torch.randn(1, self.feature_dim))
            return torch.cat(salts, dim=0).to(self.device)
        return torch.randn(batch_size, self.feature_dim).to(self.device)
    
    def forward(self, x, user_ids=None, training=True):
        """
        Forward pass through privacy-preserving pipeline.
        
        Args:
            x (tensor): Input images
            user_ids (tensor, optional): User identity labels
            training (bool): Whether in training mode
        
        Returns:
            dict: Dictionary containing predictions and intermediate features
        """
        # Extract features
        e = self.encoder(x)
        
        # Apply user-specific salted transformation
        user_salt = self.generate_user_salt(x.size(0), user_ids)
        z = self.salted_transform(e, user_salt)
        
        # Apply privacy-preserving projection
        z_proj = self.random_projection.project(z, training=training)
        
        # Make task predictions
        y_pred = self.task_classifier(z_proj)
        
        return {
            'task_pred': y_pred,
            'features': e,
            'transformed': z,
            'projected': z_proj
        }
    
    def train_step(self, images, task_labels, identity_labels, lambda_id=0.5):
        """
        Single training step with adversarial objective.
        
        Args:
            images (tensor): Input images
            task_labels (tensor): Task classification labels
            identity_labels (tensor): User identity labels
            lambda_id (float): Weight for identity adversarial loss
        
        Returns:
            dict: Training metrics including losses and accuracies
        """
        # Set models to training mode
        self.encoder.train()
        self.salted_transform.train()
        self.task_classifier.train()
        self.identity_classifier.train()
        
        # Forward pass
        outputs = self.forward(images, user_ids=identity_labels, training=True)
        
        # Compute losses
        loss_task = F.cross_entropy(outputs['task_pred'], task_labels)
        identity_pred = self.identity_classifier(outputs['features'])
        loss_identity = F.cross_entropy(identity_pred, identity_labels)
        
        # Combined adversarial loss
        loss_total = loss_task - lambda_id * loss_identity
        
        # Update main components (encoder, transform, task classifier)
        self.optimizer_main.zero_grad()
        loss_total.backward(retain_graph=True)
        self.optimizer_main.step()
        
        # Update identity classifier (adversarial)
        self.optimizer_identity.zero_grad()
        loss_identity_adv = F.cross_entropy(
            self.identity_classifier(outputs['features'].detach()), 
            identity_labels
        )
        loss_identity_adv.backward()
        self.optimizer_identity.step()
        
        # Compute accuracies
        task_acc = (outputs['task_pred'].argmax(1) == task_labels).float().mean().item()
        identity_acc = (identity_pred.argmax(1) == identity_labels).float().mean().item()
        
        return {
            'loss_total': loss_total.item(),
            'loss_task': loss_task.item(),
            'loss_identity': loss_identity.item(),
            'task_accuracy': task_acc,
            'identity_accuracy': identity_acc
        }
    
    def evaluate(self, dataloader):
        """
        Evaluates model on dataset.
        
        Args:
            dataloader: PyTorch DataLoader for evaluation
        
        Returns:
            dict: Evaluation metrics including task and identity accuracy
        """
        # Set models to evaluation mode
        self.encoder.eval()
        self.salted_transform.eval()
        self.task_classifier.eval()
        self.identity_classifier.eval()
        
        correct_task = 0
        correct_identity = 0
        total = 0
        total_loss_task = 0
        total_loss_identity = 0
        
        with torch.no_grad():
            for images, task_labels, identity_labels in dataloader:
                images = images.to(self.device)
                task_labels = task_labels.to(self.device)
                identity_labels = identity_labels.to(self.device)
                
                outputs = self.forward(images, user_ids=identity_labels, training=False)
                
                # Task accuracy
                correct_task += (outputs['task_pred'].argmax(1) == task_labels).sum().item()
                
                # Identity accuracy (privacy leakage)
                identity_pred = self.identity_classifier(outputs['features'])
                correct_identity += (identity_pred.argmax(1) == identity_labels).sum().item()
                
                # Losses
                total_loss_task += F.cross_entropy(outputs['task_pred'], task_labels).item()
                total_loss_identity += F.cross_entropy(identity_pred, identity_labels).item()
                
                total += images.size(0)
        
        return {
            'task_accuracy': correct_task / total,
            'identity_accuracy': correct_identity / total,
            'loss_task': total_loss_task / len(dataloader),
            'loss_identity': total_loss_identity / len(dataloader)
        }
    
    def train_epoch(self, dataloader, lambda_id=0.5):
        """
        Trains for one complete epoch.
        
        Args:
            dataloader: PyTorch DataLoader for training
            lambda_id (float): Weight for identity adversarial loss
        
        Returns:
            dict: Epoch training metrics
        """
        total_loss = 0
        total_loss_task = 0
        total_loss_identity = 0
        correct_task = 0
        correct_identity = 0
        total = 0
        
        for images, task_labels, identity_labels in dataloader:
            images = images.to(self.device)
            task_labels = task_labels.to(self.device)
            identity_labels = identity_labels.to(self.device)
            
            metrics = self.train_step(images, task_labels, identity_labels, lambda_id)
            
            total_loss += metrics['loss_total']
            total_loss_task += metrics['loss_task']
            total_loss_identity += metrics['loss_identity']
            correct_task += metrics['task_accuracy'] * images.size(0)
            correct_identity += metrics['identity_accuracy'] * images.size(0)
            total += images.size(0)
        
        return {
            'loss': total_loss / len(dataloader),
            'loss_task': total_loss_task / len(dataloader),
            'loss_identity': total_loss_identity / len(dataloader),
            'task_accuracy': correct_task / total,
            'identity_accuracy': correct_identity / total
        }
    
    def test_inversion_attack(self, images, num_steps=2000):
        """
        Tests if original images can be reconstructed from hashed features.
        
        Args:
            images (tensor): Original images to attempt reconstruction
            num_steps (int): Number of optimization steps for attack
        
        Returns:
            dict: Attack results including reconstructed images and PSNR
        """
        self.encoder.eval()
        self.salted_transform.eval()
        self.inversion_attack.train()
        
        # Get projected features (what attacker has access to)
        with torch.no_grad():
            outputs = self.forward(images, training=False)
            z_proj = outputs['projected'].detach()
        
        best_loss = float('inf')
        best_reconstruction = None
        
        # Optimization-based inversion attack
        for step in range(num_steps):
            self.optimizer_inversion.zero_grad()
            reconstructed = self.inversion_attack(z_proj)
            
            # Multi-component loss for better reconstruction
            loss_mse = F.mse_loss(reconstructed, images)
            loss_l1 = F.l1_loss(reconstructed, images)
            
            # Perceptual loss using encoder features
            with torch.no_grad():
                real_features = self.encoder(images)
            recon_features = self.encoder(reconstructed)
            loss_perceptual = F.mse_loss(recon_features, real_features)
            
            # Combined loss
            loss = loss_mse + 0.5 * loss_l1 + 0.1 * loss_perceptual
            loss.backward()
            self.optimizer_inversion.step()
            
            # Track best reconstruction
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_reconstruction = reconstructed.detach()
        
        # Calculate PSNR (Peak Signal-to-Noise Ratio)
        with torch.no_grad():
            mse = F.mse_loss(best_reconstruction, images).item()
            psnr = 10 * np.log10(4.0 / (mse + 1e-10))  # Images normalized to [-1, 1]
            
        return {
            'reconstructed_images': best_reconstruction,
            'original_images': images,
            'psnr': psnr,
            'final_loss': best_loss
        }