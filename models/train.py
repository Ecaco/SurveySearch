#!/usr/bin/env python3
"""Training script - data loading, augmentation, training loop, and model checkpointing"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import json
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
from datetime import datetime
import sys

sys.path.append(str(Path(__file__).parent))
from architecture import HousePhotoClassifier, create_model


class HousePhotoDataset(Dataset):
    def __init__(self, json_file, transform=None, base_path=None):
        with open(json_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        self.transform = transform
        self.base_path = Path(base_path) if base_path else None
        
        print(f"Loaded {len(self.data)} images from {Path(json_file).name}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        img_path = Path(item['image_path'])
        
        if not img_path.exists():
            filename = img_path.name
            project_root = Path(__file__).parent.parent
            training_data = project_root / "data" / "training_data"
            
            if item['label'] == 1:
                img_path = training_data / "valid" / filename
            else:
                img_path = training_data / "invalid" / filename
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        if self.transform:
            image = self.transform(image)
        
        label = torch.tensor(item['label'], dtype=torch.float32)
        
        return image, label


def get_transforms(augment=True):
    if augment:
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.5),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    return transform


def calculate_class_weights(train_dataset):
    labels = [item['label'] for item in train_dataset.data]
    class_counts = np.bincount([int(l) for l in labels])
    
    total = len(labels)
    weights = total / (len(class_counts) * class_counts)
    
    print(f"\nClass Distribution:")
    print(f"   Class 0 (invalid): {class_counts[0]} samples (weight: {weights[0]:.3f})")
    print(f"   Class 1 (valid): {class_counts[1]} samples (weight: {weights[1]:.3f})")
    print(f"   Imbalance ratio: {class_counts[1]/class_counts[0]:.2f}:1")
    
    return torch.FloatTensor(weights)


class Trainer:
    def __init__(self, model, device, save_dir='models/saved_models'):
        self.model = model
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.best_val_acc = 0.0
        
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    def train_epoch(self, train_loader, criterion, optimizer):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc='Training', leave=False)
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device).unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            predicted = (outputs > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, val_loader, criterion):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc='Validation', leave=False):
                images = images.to(self.device)
                labels = labels.to(self.device).unsqueeze(1)
                
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                predicted = (outputs > 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(val_loader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, train_loader, val_loader, epochs=50, learning_rate=0.001, 
              patience=10, class_weights=None):
        print("\n" + "="*60)
        print("STARTING TRAINING")
        print("="*60)
        print(f"Epochs: {epochs}")
        print(f"Learning rate: {learning_rate}")
        print(f"Batch size: {train_loader.batch_size}")
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
        print(f"Device: {self.device}")
        print("="*60)
        
        if class_weights is not None:
            pos_weight = class_weights[1] / class_weights[0]
            criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(self.device))
        else:
            criterion = nn.BCELoss()
        
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5
        )
        
        epochs_without_improvement = 0
        
        for epoch in range(epochs):
            print(f"\nEpoch [{epoch+1}/{epochs}]")
            
            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer)
            
            val_loss, val_acc = self.validate(val_loader, criterion)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            
            scheduler.step(val_acc)
            
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.save_checkpoint('best_model.pth', epoch, val_acc)
                print(f"New best model saved! (Val Acc: {val_acc:.2f}%)")
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth', epoch, val_acc)
            
            if epochs_without_improvement >= patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                print(f"   No improvement for {patience} epochs")
                break
        
        self.save_checkpoint('final_model.pth', epochs, val_acc)
        
        self.plot_training_curves()
        
        print("\n" + "="*60)
        print("TRAINING COMPLETE")
        print("="*60)
        print(f"Best validation accuracy: {self.best_val_acc:.2f}%")
        print(f"Models saved to: {self.save_dir}")
        print("="*60)
    
    def save_checkpoint(self, filename, epoch, val_acc):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'val_accuracy': val_acc,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'timestamp': self.timestamp
        }
        
        filepath = self.save_dir / filename
        torch.save(checkpoint, filepath)
    
    def plot_training_curves(self):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        ax1.plot(epochs, self.train_losses, 'b-', label='Training Loss', linewidth=2)
        ax1.plot(epochs, self.val_losses, 'r-', label='Validation Loss', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(epochs, self.train_accuracies, 'b-', label='Training Accuracy', linewidth=2)
        ax2.plot(epochs, self.val_accuracies, 'r-', label='Validation Accuracy', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy (%)', fontsize=12)
        ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plot_path = self.save_dir / f'training_curves_{self.timestamp}.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"\nTraining curves saved to: {plot_path}")
        plt.close()


def main():
    project_root = Path(__file__).parent.parent
    TRAINING_DATA_DIR = project_root / "data" / "training_data"
    
    train_file = TRAINING_DATA_DIR / 'training_data_latest_train.json'
    test_file = TRAINING_DATA_DIR / 'training_data_latest_test.json'
    
    if not train_file.exists() or not test_file.exists():
        print("Merged training data not found!")
        print(f"   Expected: {train_file.name} and {test_file.name}")
        print(f"   Run the merge script first to combine all batches")
        return
    
    print(f"Using merged cumulative training data:")
    print(f"   Train: {train_file.name}")
    print(f"   Test: {test_file.name}")
    
    BATCH_SIZE = 16
    EPOCHS = 50
    LEARNING_RATE = 0.001
    DROPOUT_RATE = 0.5
    PATIENCE = 10
    
    train_transform = get_transforms(augment=True)
    val_transform = get_transforms(augment=False)
    
    train_dataset = HousePhotoDataset(train_file, transform=train_transform)
    val_dataset = HousePhotoDataset(test_file, transform=val_transform)
    
    class_weights = calculate_class_weights(train_dataset)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    model, device = create_model(dropout_rate=DROPOUT_RATE)
    
    trainer = Trainer(model, device)
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        patience=PATIENCE,
        class_weights=class_weights
    )


if __name__ == "__main__":
    main()
