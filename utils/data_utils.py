"""
Data utilities for privacy-preserving machine learning.
"""

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms


class CustomDataset(Dataset):
    """
    Wraps a base dataset to add identity labels for users.
    
    Args:
        base_dataset: The underlying dataset (e.g., CIFAR-10)
        num_identities (int): Number of unique user identities to simulate
    
    Returns:
        tuple: (image, task_label, identity_label) for each sample
    """
    
    def __init__(self, base_dataset, num_identities=50):
        self.base_dataset = base_dataset
        # Generate random identity labels for each sample
        self.identity_labels = torch.randint(0, num_identities, (len(base_dataset),))
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        """
        Get a sample with added identity label.
        
        Args:
            idx (int): Sample index
        
        Returns:
            tuple: (image, task_label, identity_label)
        """
        image, task_label = self.base_dataset[idx]
        return image, task_label, self.identity_labels[idx]


def create_transforms(config):
    """
    Create data transforms based on configuration.
    
    Args:
        config (dict): Configuration dictionary
    
    Returns:
        torchvision.transforms.Compose: Composed transforms
    """
    transform_config = config['transforms']
    
    return transforms.Compose([
        transforms.Resize(transform_config['resize']),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=transform_config['normalize_mean'],
            std=transform_config['normalize_std']
        )
    ])


def load_datasets(config):
    """
    Loads and prepares datasets with identity labels.
    
    Args:
        config (dict): Configuration dictionary containing dataset parameters
    
    Returns:
        tuple: (train_loader, test_loader) - PyTorch DataLoaders
    """
    dataset_config = config['dataset']
    
    # Create transforms
    transform = create_transforms(config)
    
    # Load base datasets
    train_dataset = datasets.CIFAR10(
        root=dataset_config['data_root'], 
        train=True, 
        download=True, 
        transform=transform
    )
    
    test_dataset = datasets.CIFAR10(
        root=dataset_config['data_root'], 
        train=False, 
        download=True, 
        transform=transform
    )
    
    # Create subsets for faster training/testing
    train_subset = Subset(train_dataset, range(dataset_config['train_size']))
    test_subset = Subset(test_dataset, range(dataset_config['test_size']))
    
    # Add identity labels
    train_dataset_with_ids = CustomDataset(
        train_subset, 
        num_identities=dataset_config['num_identities']
    )
    test_dataset_with_ids = CustomDataset(
        test_subset, 
        num_identities=dataset_config['num_identities']
    )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset_with_ids,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=dataset_config['num_workers'],
        pin_memory=dataset_config['pin_memory']
    )
    
    test_loader = DataLoader(
        test_dataset_with_ids,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=dataset_config['num_workers'],
        pin_memory=dataset_config['pin_memory']
    )
    
    return train_loader, test_loader


def get_sample_batch(dataloader, device='cuda'):
    """
    Get a sample batch from dataloader for testing purposes.
    
    Args:
        dataloader: PyTorch DataLoader
        device (str): Device to move data to
    
    Returns:
        tuple: (images, task_labels, identity_labels) moved to device
    """
    images, task_labels, identity_labels = next(iter(dataloader))
    return (
        images.to(device),
        task_labels.to(device), 
        identity_labels.to(device)
    )


def get_dataset_info(train_loader, test_loader):
    """
    Get information about the loaded datasets.
    
    Args:
        train_loader: Training DataLoader
        test_loader: Test DataLoader
    
    Returns:
        dict: Dataset information including sizes and classes
    """
    # Get sample to determine shapes
    sample_images, sample_task_labels, sample_identity_labels = next(iter(train_loader))
    
    return {
        'train_size': len(train_loader.dataset),
        'test_size': len(test_loader.dataset),
        'batch_size': train_loader.batch_size,
        'image_shape': tuple(sample_images[0].shape),
        'num_task_classes': len(torch.unique(sample_task_labels)),
        'num_identities': len(torch.unique(sample_identity_labels)),
        'num_train_batches': len(train_loader),
        'num_test_batches': len(test_loader)
    }