#!/usr/bin/env python3
"""
Complete Bundle Analysis System for SVHN
Run on H100 clusters with: python run_full_analysis.py --config configs/experiment_config.yaml
"""

import os
import sys
import argparse
import yaml
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
import numpy as np
from sklearn.cluster import SpectralClustering, KMeans, DBSCAN
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
import warnings


def convert_to_serializable(obj):
    """Convert tensors and numpy arrays to JSON-serializable format."""
    if isinstance(obj, torch.Tensor):
        return obj.cpu().tolist()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        # Convert dict keys and values
        return {(int(k) if isinstance(k, (np.integer, np.int64)) else k): convert_to_serializable(v) 
                for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    return obj
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

# Create necessary directories
BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"

for dir_path in [RESULTS_DIR, FIGURES_DIR, CHECKPOINTS_DIR]:
    dir_path.mkdir(exist_ok=True)


# ==================== DATA LOADING ====================

class SVHNDataset(Dataset):
    """SVHN dataset with index tracking and flexible transforms."""
    
    def __init__(self, root='./data', split='train', transform=None, 
                 max_samples=None, seed=42):
        self.split = split
        self.transform = transform if transform else self.default_transform()
        
        # Load SVHN
        if split == 'train':
            self.data = datasets.SVHN(root=root, split='train', download=True)
        elif split == 'test':
            self.data = datasets.SVHN(root=root, split='test', download=True)
        elif split == 'extra':
            self.data = datasets.SVHN(root=root, split='extra', download=True)
        else:
            raise ValueError(f"Unknown split: {split}")
        
        # Subsample if needed
        if max_samples and max_samples < len(self.data):
            np.random.seed(seed)
            indices = np.random.choice(len(self.data), max_samples, replace=False)
            self.data = Subset(self.data, indices)
        
        print(f"Loaded {split} dataset with {len(self.data)} samples")
    
    def default_transform(self):
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        image, label = self.data[idx]
        
        if self.transform:
            image = self.transform(image)
        
        # Flatten image for MLP
        image_flat = image.view(-1)
        
        return {
            'image': image,
            'image_flat': image_flat,
            'label': label,
            'idx': idx
        }


def create_data_loaders(config: Dict) -> Dict[str, DataLoader]:
    """Create train, validation, and test loaders."""
    
    batch_size = config['training']['batch_size']
    num_workers = config['data']['num_workers']
    
    # Transforms
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Datasets
    train_dataset = SVHNDataset(
        root=config['data']['root'],
        split='train',
        transform=train_transform,
        max_samples=config['data'].get('max_train_samples')
    )
    
    test_dataset = SVHNDataset(
        root=config['data']['root'],
        split='test',
        transform=test_transform,
        max_samples=config['data'].get('max_test_samples')
    )
    
    # Optional: Use extra data
    if config['data'].get('use_extra_data', False):
        extra_dataset = SVHNDataset(
            root=config['data']['root'],
            split='extra',
            transform=train_transform,
            max_samples=config['data'].get('max_extra_samples')
        )
        # Combine train and extra
        from torch.utils.data import ConcatDataset
        train_dataset = ConcatDataset([train_dataset, extra_dataset])
    
    # Create loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Create validation split
    if config['data'].get('validation_split', 0.1) > 0:
        val_size = int(len(train_dataset) * config['data']['validation_split'])
        train_size = len(train_dataset) - val_size
        
        train_subset, val_subset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size]
        )
        
        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        
        return {'train': train_loader, 'val': val_loader, 'test': test_loader}
    
    return {'train': train_loader, 'test': test_loader}


# ==================== MODEL DEFINITION ====================

class MLP(nn.Module):
    """MLP with ReLU activations and hook registration for bundle analysis."""
    
    def __init__(self, config: Dict):
        super().__init__()
        
        input_dim = config['model']['input_dim']
        hidden_dims = config['model']['hidden_dims']
        output_dim = config['model']['output_dim']
        use_batchnorm = config['model'].get('use_batchnorm', False)
        dropout = config['model'].get('dropout', 0.0)
        
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            layers.append(nn.ReLU(inplace=True))
            
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            
            prev_dim = hidden_dim
        
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, output_dim)
        
        # Hook storage
        self.activations = {}
        self.gates = {}
        self.hooks = []
        
        # Register hooks for all ReLU layers
        self.register_hooks()
    
    def register_hooks(self):
        """Register forward hooks to capture activations and gates."""
        
        def make_hook(layer_idx):
            def hook(module, input, output):
                # Store pre-activation (input[0]) and post-activation (output)
                self.activations[f'layer_{layer_idx}'] = {
                    'pre_activation': input[0].detach().clone(),
                    'post_activation': output.detach().clone(),
                    'gate': (input[0] > 0).detach().clone()
                }
            return hook
        
        # Find all ReLU layers and number them sequentially
        relu_count = 0
        for i, module in enumerate(self.features):
            if isinstance(module, nn.ReLU):
                # Use sequential ReLU numbering (0, 1, 2, 3, ...)
                hook = module.register_forward_hook(make_hook(relu_count))
                self.hooks.append(hook)
                relu_count += 1
        
        print(f"Registered hooks for {relu_count} ReLU layers (indices 0-{relu_count-1})")
    
    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
    
    def forward(self, x, return_features=False):
        """Forward pass with optional feature return."""
        
        # Clear previous activations
        self.activations.clear()
        
        # Flatten if needed
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        
        features = self.features(x)
        output = self.classifier(features)
        
        if return_features:
            return output, features
        return output
    
    def get_layer_activations(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        """Get activations for a specific layer."""
        key = f'layer_{layer_idx}'
        return self.activations.get(key, {})
    
    def get_all_gates(self) -> Dict[int, torch.Tensor]:
        """Get gate patterns for all layers."""
        gates = {}
        for key, activation_dict in self.activations.items():
            layer_idx = int(key.split('_')[1])
            gates[layer_idx] = activation_dict['gate']
        return gates


# ==================== TRAINING ====================

class Trainer:
    """Training wrapper with checkpointing and metrics tracking."""
    
    def __init__(self, model, config, device, experiment_id):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.experiment_id = experiment_id
        
        # Optimizer
        optimizer_config = config['training']['optimizer']
        if optimizer_config['type'] == 'adam':
            self.optimizer = optim.Adam(
                model.parameters(),
                lr=float(optimizer_config['lr']),
                weight_decay=float(optimizer_config.get('weight_decay', 0.0))
            )
        elif optimizer_config['type'] == 'sgd':
            self.optimizer = optim.SGD(
                model.parameters(),
                lr=float(optimizer_config['lr']),
                momentum=float(optimizer_config.get('momentum', 0.9)),
                weight_decay=float(optimizer_config.get('weight_decay', 0.0))
            )
        
        # Scheduler
        scheduler_config = config['training'].get('scheduler', {})
        if scheduler_config.get('type') == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config['training']['epochs']
            )
        elif scheduler_config.get('type') == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_config['step_size'],
                gamma=scheduler_config['gamma']
            )
        else:
            self.scheduler = None
        
        # Metrics tracking
        self.train_metrics = []
        self.val_metrics = []
        self.test_metrics = []
        
        # Create checkpoint directory
        self.checkpoint_dir = CHECKPOINTS_DIR / experiment_id
        self.checkpoint_dir.mkdir(exist_ok=True, parents=True)
    
    def train_epoch(self, train_loader, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            images = batch['image_flat'].to(self.device)
            labels = batch['label'].to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = F.cross_entropy(outputs, labels)
            
            loss.backward()
            self.optimizer.step()
            
            # Metrics
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'acc': 100. * correct / total
            })
        
        epoch_loss = total_loss / total
        epoch_acc = 100. * correct / total
        
        return {'loss': epoch_loss, 'accuracy': epoch_acc}
    
    @torch.no_grad()
    def evaluate(self, loader, name='val'):
        """Evaluate on a dataset."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        all_outputs = []
        all_labels = []
        all_indices = []
        
        for batch in tqdm(loader, desc=f'Evaluating {name}'):
            images = batch['image_flat'].to(self.device)
            labels = batch['label'].to(self.device)
            indices = batch['idx'].to(self.device)
            
            outputs = self.model(images)
            loss = F.cross_entropy(outputs, labels)
            
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
            
            all_outputs.append(outputs.cpu())
            all_labels.append(labels.cpu())
            all_indices.append(indices.cpu())
        
        epoch_loss = total_loss / total
        epoch_acc = 100. * correct / total
        
        metrics = {
            'loss': epoch_loss,
            'accuracy': epoch_acc,
            'outputs': torch.cat(all_outputs),
            'labels': torch.cat(all_labels),
            'indices': torch.cat(all_indices)
        }
        
        return metrics
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'train_metrics': self.train_metrics,
            'val_metrics': self.val_metrics,
            'config': self.config
        }
        
        checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch:04d}.pt'
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pt'
            torch.save(checkpoint, best_path)
        
        # Keep only last N checkpoints
        if self.config['training'].get('keep_checkpoints', 5):
            checkpoints = sorted(self.checkpoint_dir.glob('checkpoint_epoch_*.pt'))
            if len(checkpoints) > self.config['training']['keep_checkpoints']:
                for old_checkpoint in checkpoints[:-self.config['training']['keep_checkpoints']]:
                    old_checkpoint.unlink()
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.train_metrics = checkpoint.get('train_metrics', [])
        self.val_metrics = checkpoint.get('val_metrics', [])
        
        return checkpoint['epoch']
    
    def train(self, train_loader, val_loader=None, test_loader=None):
        """Main training loop."""
        start_epoch = 0
        best_val_acc = 0
        
        # Load checkpoint if exists
        if self.config['training'].get('resume'):
            checkpoint_files = list(self.checkpoint_dir.glob('checkpoint_epoch_*.pt'))
            if checkpoint_files:
                latest_checkpoint = max(checkpoint_files, key=lambda x: int(x.stem.split('_')[-1]))
                start_epoch = self.load_checkpoint(latest_checkpoint)
                print(f"Resumed from epoch {start_epoch}")
        
        epochs = self.config['training']['epochs']
        
        for epoch in range(start_epoch, epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{epochs}")
            print(f"{'='*60}")
            
            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            self.train_metrics.append(train_metrics)
            
            # Validate
            if val_loader:
                val_metrics = self.evaluate(val_loader, 'val')
                self.val_metrics.append(val_metrics)
                
                # Check if best
                if val_metrics['accuracy'] > best_val_acc:
                    best_val_acc = val_metrics['accuracy']
                    self.save_checkpoint(epoch + 1, is_best=True)
                    print(f"New best validation accuracy: {best_val_acc:.2f}%")
            
            # Step scheduler
            if self.scheduler:
                self.scheduler.step()
            
            # Save checkpoint
            if (epoch + 1) % self.config['training'].get('save_freq', 5) == 0:
                self.save_checkpoint(epoch + 1)
            
            # Print metrics
            print(f"\nTrain Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.2f}%")
            if val_loader:
                print(f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.2f}%")
        
        # Final evaluation on test set
        if test_loader:
            test_metrics = self.evaluate(test_loader, 'test')
            self.test_metrics = [test_metrics]
            print(f"\nTest Loss: {test_metrics['loss']:.4f}, Acc: {test_metrics['accuracy']:.2f}%")
        
        # Save final model
        self.save_checkpoint(epochs, is_best=False)
        
        return {
            'train_metrics': self.train_metrics,
            'val_metrics': self.val_metrics,
            'test_metrics': self.test_metrics
        }


# ==================== BUNDLE EXTRACTION ====================

class BundleExtractor:
    """Extract and analyze bundles from trained models."""
    
    def __init__(self, model, device, config):
        self.model = model.to(device)
        self.device = device
        self.config = config
        self.bundle_results = {}
    
    def extract_gates(self, data_loader, layer_idx):
        """
        Extract gate patterns for a specific layer.
        
        Returns:
            gates: [N_samples, n_neurons] binary matrix
            labels: [N_samples] class labels
            indices: [N_samples] sample indices
        """
        self.model.eval()
        
        all_gates = []
        all_labels = []
        all_indices = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc=f'Extracting gates layer {layer_idx}'):
                images = batch['image_flat'].to(self.device)
                labels = batch['label'].to(self.device)
                indices = batch['idx'].to(self.device)
                
                # Forward to populate activations
                _ = self.model(images)
                
                # Get gates for specific layer
                activation_dict = self.model.get_layer_activations(layer_idx)
                if activation_dict:
                    gates = activation_dict['gate'].cpu().numpy()
                    all_gates.append(gates)
                    all_labels.append(labels.cpu().numpy())
                    all_indices.append(indices.cpu().numpy())
        
        if not all_gates:
            raise ValueError(f"No gates found for layer {layer_idx}")
        
        gates = np.concatenate(all_gates, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        indices = np.concatenate(all_indices, axis=0)
        
        print(f"Extracted gates shape: {gates.shape}")
        print(f"Gate sparsity: {gates.mean():.4f}")
        
        return gates, labels, indices
    
    def compute_neuron_similarity(self, gates):
        """
        Compute similarity matrix between neurons based on gate patterns.
        
        Returns:
            similarity: [n_neurons, n_neurons] similarity matrix
        """
        n_samples, n_neurons = gates.shape
        
        # Convert to float for matrix operations
        gates_float = gates.astype(np.float32)
        
        # Compute Jaccard similarity: |A ∩ B| / |A ∪ B|
        intersection = gates_float.T @ gates_float
        union = gates.sum(0)[:, None] + gates.sum(0)[None, :] - intersection
        similarity = intersection / (union + 1e-8)
        
        # Make symmetric and ensure no NaNs
        similarity = np.maximum(similarity, similarity.T)
        similarity = np.nan_to_num(similarity, nan=0.0)
        
        return similarity
    
    def cluster_neurons(self, similarity, n_bundles=None):
        """
        Cluster neurons into bundles using spectral clustering.
        
        Returns:
            bundle_labels: [n_neurons] bundle assignments
        """
        if n_bundles is None:
            # Estimate number of bundles using eigenvalue gap
            eigenvalues = np.linalg.eigvalsh(similarity)
            eigenvalues = np.sort(eigenvalues)[::-1]
            eigenvalue_gaps = np.diff(eigenvalues)
            n_bundles = np.argmax(eigenvalue_gaps[:20]) + 2  # +2 because diff reduces size
        
        print(f"Clustering {similarity.shape[0]} neurons into {n_bundles} bundles...")
        
        # Spectral clustering
        clustering = SpectralClustering(
            n_clusters=n_bundles,
            affinity='precomputed',
            random_state=42,
            assign_labels='discretize'
        )
        
        bundle_labels = clustering.fit_predict(similarity)
        
        # Ensure bundles are sorted by size
        unique_labels, counts = np.unique(bundle_labels, return_counts=True)
        sorted_indices = np.argsort(-counts)
        # Map from original label to new sorted label
        remapping = {int(unique_labels[old_idx]): new_idx for new_idx, old_idx in enumerate(sorted_indices)}
        bundle_labels = np.array([remapping[int(label)] for label in bundle_labels])
        
        print(f"Bundle sizes: {np.bincount(bundle_labels)}")
        
        return bundle_labels
    
    def extract_bundles(self, data_loader, layer_idx, n_bundles=None):
        """
        Main method to extract bundles from a layer.
        """
        print(f"\n{'='*60}")
        print(f"Extracting bundles from layer {layer_idx}")
        print(f"{'='*60}")
        
        # Extract gates
        gates, labels, indices = self.extract_gates(data_loader, layer_idx)
        
        # Compute similarity
        similarity = self.compute_neuron_similarity(gates)
        
        # Cluster neurons
        bundle_labels = self.cluster_neurons(similarity, n_bundles)
        
        # Store results
        self.bundle_results[layer_idx] = {
            'gates': gates,
            'labels': labels,
            'indices': indices,
            'similarity': similarity,
            'bundle_labels': bundle_labels,
            'n_neurons': gates.shape[1],
            'n_bundles': len(np.unique(bundle_labels))
        }
        
        return self.bundle_results[layer_idx]
    
    def analyze_bundle_properties(self, layer_idx):
        """
        Analyze properties of extracted bundles.
        """
        if layer_idx not in self.bundle_results:
            raise ValueError(f"No bundles extracted for layer {layer_idx}")
        
        results = self.bundle_results[layer_idx]
        gates = results['gates']
        labels = results['labels']
        bundle_labels = results['bundle_labels']
        
        n_bundles = results['n_bundles']
        n_classes = len(np.unique(labels))
        
        bundle_properties = {}
        
        for bundle_id in range(n_bundles):
            # Get neurons in this bundle
            bundle_mask = bundle_labels == bundle_id
            bundle_neurons = np.where(bundle_mask)[0]
            
            if len(bundle_neurons) == 0:
                continue
            
            # Bundle gates
            bundle_gates = gates[:, bundle_mask]
            
            # Activation statistics
            activation_rate = bundle_gates.mean()
            activation_std = bundle_gates.std()
            
            # Consistency within bundle
            if activation_rate > 0:
                consistency = activation_std / activation_rate
            else:
                consistency = 0
            
            # Class specificity
            class_activations = {}
            class_specificity = np.zeros(n_classes)
            
            for class_id in range(n_classes):
                class_mask = labels == class_id
                if np.any(class_mask):
                    class_activation = bundle_gates[class_mask].mean()
                    class_activations[int(class_id)] = float(class_activation)
                    class_specificity[class_id] = class_activation
            
            # Normalize class specificity
            if class_specificity.sum() > 0:
                class_specificity = class_specificity / class_specificity.sum()
            
            # Co-activation within bundle
            if bundle_gates.shape[1] > 1:
                # Compute average pairwise correlation
                bundle_corr = np.corrcoef(bundle_gates.T)
                np.fill_diagonal(bundle_corr, 0)
                co_activation = bundle_corr.mean()
            else:
                co_activation = 0
            
            # Bundle importance (connection to output)
            # This requires access to model weights
            try:
                # Get layer weights
                layer_weights = self.get_layer_weights(layer_idx)
                if layer_weights is not None:
                    # Average weight magnitude for bundle neurons
                    bundle_weights = layer_weights[bundle_neurons]
                    weight_magnitude = np.abs(bundle_weights).mean()
                else:
                    weight_magnitude = 0
            except:
                weight_magnitude = 0
            
            bundle_properties[int(bundle_id)] = {
                'n_neurons': int(len(bundle_neurons)),
                'activation_rate': float(activation_rate),
                'consistency': float(consistency),
                'co_activation': float(co_activation),
                'class_activations': class_activations,
                'class_specificity': class_specificity.tolist(),
                'weight_magnitude': float(weight_magnitude),
                'neurons': bundle_neurons.tolist(),
                'primary_class': int(np.argmax(class_specificity))
            }
        
        results['bundle_properties'] = bundle_properties
        return bundle_properties
    
    def get_layer_weights(self, layer_idx):
        """Extract weights for a specific layer."""
        # This is model-specific - you need to implement based on your model architecture
        # For MLP with ReLU layers:
        try:
            # Find the linear layer before the ReLU at layer_idx
            # This is tricky without knowing exact architecture
            return None
        except:
            return None
    
    def compute_bundle_metrics(self, layer_idx):
        """
        Compute overall metrics for bundles.
        """
        if layer_idx not in self.bundle_results:
            raise ValueError(f"No bundles extracted for layer {layer_idx}")
        
        results = self.bundle_results[layer_idx]
        gates = results['gates']
        labels = results['labels']
        bundle_labels = results['bundle_labels']
        
        # Effective rank of gate matrix
        gate_matrix = gates.astype(np.float32)
        U, S, Vt = np.linalg.svd(gate_matrix, full_matrices=False)
        effective_rank = (S.sum() ** 2) / (S ** 2).sum()
        
        # Label alignment (CKA between gate similarity and label similarity)
        gate_similarity = gate_matrix @ gate_matrix.T
        label_onehot = np.eye(int(labels.max() + 1))[labels.astype(int)]
        label_similarity = label_onehot @ label_onehot.T
        
        # Center both matrices
        def center_matrix(K):
            n = K.shape[0]
            H = np.eye(n) - np.ones((n, n)) / n
            return H @ K @ H
        
        gate_centered = center_matrix(gate_similarity)
        label_centered = center_matrix(label_similarity)
        
        hsic = np.sum(gate_centered * label_centered)
        norm_gate = np.linalg.norm(gate_centered, 'fro')
        norm_label = np.linalg.norm(label_centered, 'fro')
        
        cka = hsic / (norm_gate * norm_label + 1e-8)
        
        # Blockiness (within-class vs between-class similarity)
        n_samples = len(labels)
        within_mask = labels[:, None] == labels[None, :]
        np.fill_diagonal(within_mask, 0)  # Remove diagonal
        
        between_mask = ~within_mask
        np.fill_diagonal(between_mask, 0)
        
        within_sim = gate_similarity[within_mask].mean() if within_mask.any() else 0
        between_sim = gate_similarity[between_mask].mean() if between_mask.any() else 0
        
        blockiness = (within_sim - between_sim) / (gate_similarity.std() + 1e-8)
        
        # Bundle purity
        n_bundles = len(np.unique(bundle_labels))
        bundle_purities = []
        
        for bundle_id in range(n_bundles):
            bundle_mask = bundle_labels == bundle_id
            if bundle_mask.sum() > 0:
                bundle_gates = gates[:, bundle_mask]
                bundle_activations = bundle_gates.sum(axis=1)
                
                # For each class, compute activation
                class_activations = []
                for class_id in np.unique(labels):
                    class_mask = labels == class_id
                    if class_mask.any():
                        class_activation = bundle_activations[class_mask].mean()
                        class_activations.append(class_activation)
                
                if class_activations:
                    purity = max(class_activations) / (sum(class_activations) + 1e-8)
                    bundle_purities.append(purity)
        
        avg_purity = np.mean(bundle_purities) if bundle_purities else 0
        
        metrics = {
            'effective_rank': float(effective_rank),
            'cka': float(cka),
            'blockiness': float(blockiness),
            'bundle_purity': float(avg_purity),
            'n_bundles': int(n_bundles),
            'total_neurons': int(gates.shape[1])
        }
        
        results['metrics'] = metrics
        return metrics
    
    def save_results(self, save_path):
        """Save bundle results to file."""
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        
        for layer_idx, results in self.bundle_results.items():
            # Ensure layer_idx is a standard Python int for JSON keys
            layer_key = int(layer_idx) if isinstance(layer_idx, (np.integer, np.int64)) else layer_idx
            serializable_results[layer_key] = {}
            
            for key, value in results.items():
                if isinstance(value, np.ndarray):
                    serializable_results[layer_key][key] = value.tolist()
                elif isinstance(value, dict):
                    serializable_results[layer_key][key] = value
                else:
                    serializable_results[layer_key][key] = value
        
        with open(save_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Saved bundle results to {save_path}")


# ==================== BUNDLE INTERPRETATION ====================

class BundleInterpreter:
    """Interpret bundles by finding what they respond to."""
    
    def __init__(self, model, device, data_loader, config):
        self.model = model.to(device)
        self.device = device
        self.data_loader = data_loader
        self.config = config
    
    def find_bundle_prototypes(self, layer_idx, bundle_id, bundle_results, 
                              n_prototypes=10):
        """
        Find input samples that maximally activate a bundle.
        
        Returns:
            prototype_indices: Indices of prototype samples
            prototype_activations: Activation strengths
        """
        gates = bundle_results['gates']
        indices = bundle_results['indices']
        bundle_labels = bundle_results['bundle_labels']
        
        # Get neurons in this bundle
        bundle_mask = bundle_labels == bundle_id
        if bundle_mask.sum() == 0:
            return [], []
        
        # Compute bundle activation for each sample
        bundle_gates = gates[:, bundle_mask]
        bundle_activation = bundle_gates.sum(axis=1) / bundle_mask.sum()
        
        # Get top activating samples
        top_indices = np.argsort(-bundle_activation)[:n_prototypes]
        prototype_indices = indices[top_indices]
        prototype_activations = bundle_activation[top_indices]
        
        return prototype_indices, prototype_activations
    
    def visualize_prototypes(self, prototype_indices, save_path=None):
        """
        Visualize prototype images for a bundle.
        """
        # Create a dataset without transforms for visualization
        from torchvision import transforms as T
        viz_transform = T.Compose([
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        viz_dataset = SVHNDataset(
            root=self.config['data']['root'],
            split='train',
            transform=viz_transform
        )
        
        # Create figure
        n_prototypes = len(prototype_indices)
        fig, axes = plt.subplots(1, n_prototypes, figsize=(3 * n_prototypes, 3))
        
        if n_prototypes == 1:
            axes = [axes]
        
        for i, idx in enumerate(prototype_indices):
            sample = viz_dataset[idx]
            image = sample['image']
            label = sample['label']
            
            # Denormalize for visualization
            image = image * 0.5 + 0.5  # [-1, 1] -> [0, 1]
            image = image.permute(1, 2, 0).numpy()
            
            axes[i].imshow(image)
            axes[i].set_title(f"Label: {label}")
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def analyze_bundle_features(self, layer_idx, bundle_id, bundle_results):
        """
        Analyze what input features activate the bundle.
        For images, this means finding which pixels/regions are important.
        """
        # Get prototype samples
        prototype_indices, _ = self.find_bundle_prototypes(
            layer_idx, bundle_id, bundle_results
        )
        
        if len(prototype_indices) == 0:
            return {}
        
        # Compute gradient-based feature importance
        feature_importances = []
        
        # We need to find which ReLU corresponds to this layer_idx
        relu_modules = []
        for module in self.model.features:
            if isinstance(module, nn.ReLU):
                relu_modules.append(module)
        
        if layer_idx >= len(relu_modules):
            print(f"Warning: layer_idx {layer_idx} out of range (only {len(relu_modules)} ReLU layers)")
            return {
                'prototype_indices': prototype_indices.tolist(),
                'feature_importance': None
            }
        
        target_relu = relu_modules[layer_idx]
        
        for idx in prototype_indices[:5]:  # Use first 5 prototypes
            # Get sample
            sample = self.get_sample_by_index(idx)
            if sample is None:
                continue
                
            image_flat = sample['image_flat'].unsqueeze(0).to(self.device)
            image_flat.requires_grad = True
            
            # Register a temporary hook that doesn't detach
            captured_activation = []
            
            def capture_hook(module, input, output):
                # Use the pre-activation (input[0]) and apply ReLU
                # Don't detach - we need gradients
                pre_act = input[0]
                captured_activation.append(pre_act)
            
            # Register hook
            hook_handle = target_relu.register_forward_hook(capture_hook)
            
            try:
                # Forward pass
                self.model.train()  # Need train mode for gradients
                output = self.model(image_flat)
                
                if captured_activation:
                    pre_activation = captured_activation[0]
                    
                    # Get neurons in bundle
                    bundle_mask = bundle_results['bundle_labels'] == bundle_id
                    
                    # Compute bundle activation (mean of pre-activations in bundle, after ReLU)
                    bundle_pre_activation = pre_activation[:, bundle_mask]
                    activation = F.relu(bundle_pre_activation).mean()
                    
                    # Check if activation has grad_fn
                    if activation.requires_grad:
                        # Backward to get gradients
                        self.model.zero_grad()
                        if image_flat.grad is not None:
                            image_flat.grad.zero_()
                        activation.backward()
                        
                        # Get gradient w.r.t input
                        if image_flat.grad is not None:
                            importance = image_flat.grad.abs().squeeze().cpu().numpy()
                            feature_importances.append(importance)
                    else:
                        print(f"Warning: activation doesn't require grad for sample {idx}")
                        
            finally:
                # Always remove the hook
                hook_handle.remove()
                self.model.eval()  # Back to eval mode
        
        # Average importance across prototypes
        if feature_importances:
            avg_importance = np.mean(feature_importances, axis=0)
        else:
            avg_importance = None
        
        return {
            'prototype_indices': prototype_indices.tolist(),
            'feature_importance': avg_importance.tolist() if avg_importance is not None else None
        }
    
    def get_sample_by_index(self, idx):
        """Get a sample by its global index."""
        # This requires accessing the original dataset
        # Simplified implementation
        for batch in self.data_loader:
            batch_indices = batch['idx']
            if isinstance(batch_indices, torch.Tensor):
                batch_indices = batch_indices.cpu().numpy()
            elif not isinstance(batch_indices, np.ndarray):
                batch_indices = np.array(batch_indices)
                
            if idx in batch_indices:
                batch_idx = np.where(batch_indices == idx)[0][0]
                return {
                    'image': batch['image'][batch_idx],
                    'image_flat': batch['image_flat'][batch_idx],
                    'label': batch['label'][batch_idx],
                    'idx': idx
                }
        # If not found, return None or raise error
        print(f"Warning: Sample index {idx} not found in data loader")
        return None


# ==================== VISUALIZATION ====================

class BundleVisualizer:
    """Visualize bundles and their properties."""
    
    @staticmethod
    def plot_bundle_activations(bundle_results, layer_idx, save_path=None):
        """
        Plot bundle activation patterns across samples and classes.
        """
        gates = bundle_results['gates']
        labels = bundle_results['labels']
        bundle_labels = bundle_results['bundle_labels']
        
        n_samples, n_neurons = gates.shape
        n_bundles = len(np.unique(bundle_labels))
        n_classes = len(np.unique(labels))
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Bundle size distribution
        bundle_sizes = np.bincount(bundle_labels)
        axes[0, 0].bar(range(len(bundle_sizes)), bundle_sizes)
        axes[0, 0].set_xlabel('Bundle ID')
        axes[0, 0].set_ylabel('Number of Neurons')
        axes[0, 0].set_title('Bundle Size Distribution')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Class-specific bundle activation (heatmap)
        class_bundle_activation = np.zeros((n_classes, n_bundles))
        
        for class_id in range(n_classes):
            class_mask = labels == class_id
            if class_mask.any():
                class_gates = gates[class_mask]
                for bundle_id in range(n_bundles):
                    bundle_mask = bundle_labels == bundle_id
                    if bundle_mask.any():
                        bundle_activation = class_gates[:, bundle_mask].mean()
                        class_bundle_activation[class_id, bundle_id] = bundle_activation
        
        im = axes[0, 1].imshow(class_bundle_activation, aspect='auto', cmap='viridis')
        axes[0, 1].set_xlabel('Bundle ID')
        axes[0, 1].set_ylabel('Class')
        axes[0, 1].set_title('Class-Specific Bundle Activation')
        plt.colorbar(im, ax=axes[0, 1])
        
        # 3. Bundle similarity matrix
        similarity = bundle_results['similarity']
        im2 = axes[1, 0].imshow(similarity, cmap='hot', aspect='auto')
        axes[1, 0].set_xlabel('Neuron ID')
        axes[1, 0].set_ylabel('Neuron ID')
        axes[1, 0].set_title('Neuron Similarity Matrix')
        plt.colorbar(im2, ax=axes[1, 0])
        
        # 4. Bundle t-SNE visualization
        if n_neurons > 10:
            # Use gate patterns for t-SNE
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, n_neurons-1))
            neuron_embeddings = tsne.fit_transform(gates.T)
            
            scatter = axes[1, 1].scatter(
                neuron_embeddings[:, 0],
                neuron_embeddings[:, 1],
                c=bundle_labels,
                cmap='tab20',
                s=50,
                alpha=0.7
            )
            axes[1, 1].set_xlabel('t-SNE 1')
            axes[1, 1].set_ylabel('t-SNE 2')
            axes[1, 1].set_title('Neuron t-SNE (colored by bundle)')
            plt.colorbar(scatter, ax=axes[1, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_bundle_evolution(experiment_dir, save_path=None):
        """
        Plot how bundles evolve during training using checkpoints.
        """
        checkpoint_dir = Path(experiment_dir) / "checkpoints"
        checkpoints = sorted(checkpoint_dir.glob('checkpoint_epoch_*.pt'))
        
        if not checkpoints:
            print(f"No checkpoints found in {checkpoint_dir}")
            return
        
        # Load metrics from checkpoints
        epochs = []
        bundle_metrics = []
        
        for checkpoint_path in checkpoints[::2]:  # Sample every other checkpoint
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            epoch = checkpoint['epoch']
            epochs.append(epoch)
            
            # Extract bundle metrics if available
            # This would require storing bundle metrics during training
            # For now, we'll skip this visualization
        
        # Placeholder for actual implementation
        print("Bundle evolution plotting requires storing metrics during training")
    
    @staticmethod
    def create_bundle_report(bundle_results, layer_idx, save_dir):
        """
        Create a comprehensive HTML report for bundles.
        """
        import pandas as pd
        from plotly.subplots import make_subplots
        import plotly.graph_objects as go
        import plotly.express as px
        
        # Create DataFrame for bundle properties
        bundle_props = bundle_results.get('bundle_properties', {})
        
        if not bundle_props:
            print(f"No bundle properties for layer {layer_idx}")
            return
        
        # Create summary DataFrame
        rows = []
        for bundle_id, props in bundle_props.items():
            rows.append({
                'Bundle ID': bundle_id,
                'Neurons': props['n_neurons'],
                'Activation Rate': props['activation_rate'],
                'Consistency': props['consistency'],
                'Co-activation': props['co_activation'],
                'Primary Class': props['primary_class'],
                'Weight Magnitude': props.get('weight_magnitude', 0)
            })
        
        df = pd.DataFrame(rows)
        
        # Create HTML report
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Bundle Analysis Report - Layer {layer_idx}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1 {{ color: #333; }}
                .metric {{ margin: 20px 0; padding: 15px; background: #f5f5f5; border-radius: 5px; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
                th {{ background-color: #4CAF50; color: white; }}
                tr:hover {{background-color: #f5f5f5;}}
            </style>
        </head>
        <body>
            <h1>Bundle Analysis Report</h1>
            <p><strong>Layer:</strong> {layer_idx}</p>
            <p><strong>Total Neurons:</strong> {bundle_results['n_neurons']}</p>
            <p><strong>Number of Bundles:</strong> {bundle_results['n_bundles']}</p>
            
            <h2>Overall Metrics</h2>
            <div class="metric">
        """
        
        # Add overall metrics
        metrics = bundle_results.get('metrics', {})
        for key, value in metrics.items():
            html_content += f"<p><strong>{key}:</strong> {value:.4f}</p>\n"
        
        html_content += """
            </div>
            
            <h2>Bundle Details</h2>
            <table>
                <tr>
                    <th>Bundle ID</th>
                    <th>Neurons</th>
                    <th>Activation Rate</th>
                    <th>Consistency</th>
                    <th>Co-activation</th>
                    <th>Primary Class</th>
                </tr>
        """
        
        # Add bundle rows
        for _, row in df.iterrows():
            html_content += f"""
                <tr>
                    <td>{row['Bundle ID']}</td>
                    <td>{row['Neurons']}</td>
                    <td>{row['Activation Rate']:.4f}</td>
                    <td>{row['Consistency']:.4f}</td>
                    <td>{row['Co-activation']:.4f}</td>
                    <td>{row['Primary Class']}</td>
                </tr>
            """
        
        html_content += """
            </table>
            
            <h2>Visualizations</h2>
            <p>Check the figures directory for detailed visualizations.</p>
            
            <h2>Interpretation</h2>
            <p>Bundles represent groups of neurons that activate together in response to specific input patterns. 
            Each bundle appears to specialize in recognizing particular features or classes.</p>
        </body>
        </html>
        """
        
        # Save HTML report
        report_path = Path(save_dir) / f"bundle_report_layer_{layer_idx}.html"
        with open(report_path, 'w') as f:
            f.write(html_content)
        
        print(f"HTML report saved to {report_path}")


# ==================== MAIN EXPERIMENT RUNNER ====================

def run_experiment(config_path):
    """Main function to run the complete bundle analysis."""
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set up device
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create experiment ID
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_id = f"{config['experiment']['name']}_{timestamp}"
    
    # Create data loaders
    print("\n" + "="*60)
    print("Creating data loaders")
    print("="*60)
    data_loaders = create_data_loaders(config)
    
    # Create model
    print("\n" + "="*60)
    print("Creating model")
    print("="*60)
    model = MLP(config)
    print(f"Model architecture:\n{model}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    if config['training']['train_model']:
        print("\n" + "="*60)
        print("Training model")
        print("="*60)
        
        trainer = Trainer(model, config, device, experiment_id)
        metrics = trainer.train(
            data_loaders['train'],
            data_loaders.get('val'),
            data_loaders.get('test')
        )
        
        # Save training metrics
        metrics_path = RESULTS_DIR / f"{experiment_id}_training_metrics.json"
        
        # Convert metrics to JSON-serializable format, removing large tensor data
        serializable_metrics = {
            'train_metrics': [
                {
                    'loss': m.get('loss'),
                    'accuracy': m.get('accuracy'),
                    'num_samples': len(m['labels']) if 'labels' in m else None
                }
                for m in metrics['train_metrics']
            ],
            'val_metrics': [
                {
                    'loss': m.get('loss'),
                    'accuracy': m.get('accuracy'),
                    'num_samples': len(m['labels']) if 'labels' in m else None
                }
                for m in metrics['val_metrics']
            ] if metrics.get('val_metrics') else [],
            'test_metrics': [
                {
                    'loss': m.get('loss'),
                    'accuracy': m.get('accuracy'),
                    'num_samples': len(m['labels']) if 'labels' in m else None
                }
                for m in metrics['test_metrics']
            ] if metrics.get('test_metrics') else []
        }
        
        with open(metrics_path, 'w') as f:
            json.dump(serializable_metrics, f, indent=2)
        
        print(f"Training metrics saved to {metrics_path}")
    
    # Load best model if not training
    elif config['experiment'].get('model_path'):
        print(f"\nLoading model from {config['experiment']['model_path']}")
        checkpoint = torch.load(config['experiment']['model_path'], map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    # Bundle analysis
    if config['analysis']['perform_analysis']:
        print("\n" + "="*60)
        print("Performing bundle analysis")
        print("="*60)
        
        # Create analysis directory
        analysis_dir = RESULTS_DIR / experiment_id / "analysis"
        analysis_dir.mkdir(exist_ok=True, parents=True)
        
        # Create extractor
        extractor = BundleExtractor(model, device, config)
        
        # Analyze each specified layer
        for layer_idx in config['analysis']['layers_to_analyze']:
            print(f"\nAnalyzing layer {layer_idx}")
            
            # Extract bundles
            bundle_results = extractor.extract_bundles(
                data_loader=data_loaders['train'],
                layer_idx=layer_idx,
                n_bundles=config['analysis'].get('n_bundles')
            )
            
            # Analyze bundle properties
            bundle_properties = extractor.analyze_bundle_properties(layer_idx)
            
            # Compute metrics
            metrics = extractor.compute_bundle_metrics(layer_idx)
            
            print(f"\nMetrics for layer {layer_idx}:")
            for key, value in metrics.items():
                print(f"  {key}: {value:.4f}")
            
            # Save bundle results
            results_path = analysis_dir / f"layer_{layer_idx}_bundles.json"
            extractor.save_results(results_path)
            
            # Visualization
            if config['analysis']['create_visualizations']:
                print(f"\nCreating visualizations for layer {layer_idx}")
                
                # Create visualization directory
                viz_dir = FIGURES_DIR / experiment_id / f"layer_{layer_idx}"
                viz_dir.mkdir(exist_ok=True, parents=True)
                
                # Plot bundle activations
                viz_path = viz_dir / "bundle_activations.png"
                BundleVisualizer.plot_bundle_activations(
                    bundle_results, layer_idx, save_path=viz_path
                )
                
                # Create HTML report
                BundleVisualizer.create_bundle_report(
                    bundle_results, layer_idx, viz_dir
                )
                
                # Bundle interpretation
                if config['analysis']['interpret_bundles']:
                    print(f"\nInterpreting bundles for layer {layer_idx}")
                    
                    interpreter = BundleInterpreter(
                        model, device, data_loaders['train'], config
                    )
                    
                    # Analyze each bundle
                    for bundle_id in range(bundle_results['n_bundles']):
                        print(f"  Analyzing bundle {bundle_id}")
                        
                        # Find prototypes
                        prototype_indices, prototype_activations = (
                            interpreter.find_bundle_prototypes(
                                layer_idx, bundle_id, bundle_results
                            )
                        )
                        
                        if len(prototype_indices) > 0:
                            # Visualize prototypes
                            prototype_path = viz_dir / f"bundle_{bundle_id}_prototypes.png"
                            interpreter.visualize_prototypes(
                                prototype_indices[:5],  # First 5 prototypes
                                save_path=prototype_path
                            )
                        
                        # Analyze features
                        feature_analysis = interpreter.analyze_bundle_features(
                            layer_idx, bundle_id, bundle_results
                        )
        
        print(f"\nAnalysis complete! Results saved to {analysis_dir}")
    
    print("\n" + "="*60)
    print("Experiment complete!")
    print("="*60)
    
    return experiment_id


# ==================== CONFIG FILE ====================

def create_default_config():
    """Create a default configuration file."""
    
    config = {
        'experiment': {
            'name': 'bundle_analysis',
            'description': 'Complete bundle analysis on SVHN',
            'seed': 42
        },
        
        'device': 'cuda',
        
        'data': {
            'root': './data',
            'batch_size': 256,
            'num_workers': 4,
            'validation_split': 0.1,
            'max_train_samples': 10000,  # Set to None for full dataset
            'max_test_samples': 5000,
            'use_extra_data': False
        },
        
        'model': {
            'input_dim': 32 * 32 * 3,  # SVHN image size
            'hidden_dims': [512, 512, 512, 512],  # 4-layer MLP
            'output_dim': 10,  # SVHN has 10 classes
            'use_batchnorm': True,
            'dropout': 0.2
        },
        
        'training': {
            'train_model': True,
            'epochs': 100,
            'optimizer': {
                'type': 'adam',
                'lr': 0.001,
                'weight_decay': 1e-5
            },
            'scheduler': {
                'type': 'cosine'
            },
            'batch_size': 256,
            'save_freq': 10,
            'keep_checkpoints': 5,
            'resume': False
        },
        
        'analysis': {
            'perform_analysis': True,
            'layers_to_analyze': [2, 4, 6, 8],  # ReLU layers (0-indexed)
            'n_bundles': None,  # Auto-detect if None
            'create_visualizations': True,
            'interpret_bundles': True,
            'save_all_results': True
        }
    }
    
    return config


# ==================== COMMAND LINE INTERFACE ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run complete bundle analysis on SVHN")
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/experiment_config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--create-config',
        action='store_true',
        help='Create a default configuration file'
    )
    
    parser.add_argument(
        '--experiment-name',
        type=str,
        default=None,
        help='Override experiment name'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Override device (cuda/cpu)'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Override number of training epochs'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Override batch size'
    )
    
    parser.add_argument(
        '--layers',
        type=str,
        default=None,
        help='Comma-separated list of layers to analyze (e.g., "2,4,6")'
    )
    
    args = parser.parse_args()
    
    # Create default config if requested
    if args.create_config:
        config = create_default_config()
        config_path = BASE_DIR / "configs" / "experiment_config.yaml"
        config_path.parent.mkdir(exist_ok=True, parents=True)
        
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        print(f"Default configuration created at {config_path}")
        sys.exit(0)
    
    # Check if config exists
    if not os.path.exists(args.config):
        print(f"Config file not found: {args.config}")
        print("Create one with: python run_full_analysis.py --create-config")
        sys.exit(1)
    
    # Load and potentially override config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override config with command line arguments
    if args.experiment_name:
        config['experiment']['name'] = args.experiment_name
    
    if args.device:
        config['device'] = args.device
    
    if args.epochs:
        config['training']['epochs'] = args.epochs
    
    if args.batch_size:
        config['data']['batch_size'] = args.batch_size
        config['training']['batch_size'] = args.batch_size
    
    if args.layers:
        config['analysis']['layers_to_analyze'] = [
            int(x) for x in args.layers.split(',')
        ]
    
    # Run experiment
    experiment_id = run_experiment(args.config)
    
    print(f"\nExperiment ID: {experiment_id}")
    print(f"Results saved in: {RESULTS_DIR / experiment_id}")
    print(f"Figures saved in: {FIGURES_DIR / experiment_id}")
    print(f"Checkpoints saved in: {CHECKPOINTS_DIR / experiment_id}")