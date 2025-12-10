#!/usr/bin/env python3
"""Evaluation script - performance metrics, confusion matrix, and misclassification analysis"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from datetime import datetime
import sys

sys.path.append(str(Path(__file__).parent))
from architecture import HousePhotoClassifier


class EvaluationDataset(Dataset):
    def __init__(self, json_file, transform=None):
        with open(json_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        print(f"Loaded {len(self.data)} images for evaluation")
    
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
        
        return image, label, str(img_path), item


class ModelEvaluator:
    def __init__(self, model, device, save_dir='models/saved_models'):
        self.model = model
        self.device = device
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        self.save_dir = Path(save_dir) / f'evaluation_{self.timestamp}'
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.predictions = []
        self.ground_truth = []
        self.probabilities = []
        self.image_paths = []
        self.metadata = []
        
        print(f"Evaluation results will be saved to: {self.save_dir}")

    
    def evaluate(self, test_loader):
        print("\n" + "="*60)
        print("EVALUATING MODEL")
        print("="*60)
        
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels, paths, meta in test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                probs = outputs.squeeze()
                preds = (probs > 0.5).float()
                
                self.predictions.extend(preds.cpu().numpy())
                self.ground_truth.extend(labels.cpu().numpy())
                self.probabilities.extend(probs.cpu().numpy())
                self.image_paths.extend(paths)
                self.metadata.extend(meta)
                
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        
        accuracy = 100 * correct / total
        
        print(f"\nOverall Accuracy: {accuracy:.2f}%")
        print(f"   Correct: {correct}/{total}")
        print(f"   Incorrect: {total - correct}/{total}")
        
        return accuracy
    
    def plot_confusion_matrix(self):
        cm = confusion_matrix(self.ground_truth, self.predictions)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Invalid', 'Valid'],
                    yticklabels=['Invalid', 'Valid'],
                    cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        
        # Add percentages
        total = cm.sum()
        for i in range(2):
            for j in range(2):
                percent = cm[i, j] / total * 100
                plt.text(j + 0.5, i + 0.7, f'({percent:.1f}%)', 
                        ha='center', va='center', fontsize=10, color='gray')
        
        plt.tight_layout()
        save_path = self.save_dir / 'confusion_matrix.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nConfusion matrix saved: {save_path}")
        plt.close()
        
        return cm
    
    def plot_roc_curve(self):
        fpr, tpr, thresholds = roc_curve(self.ground_truth, self.probabilities)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        save_path = self.save_dir / 'roc_curve.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved: {save_path}")
        plt.close()
        
        return roc_auc
    
    def plot_confidence_distribution(self):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        valid_probs = [p for p, gt in zip(self.probabilities, self.ground_truth) if gt == 1]
        invalid_probs = [p for p, gt in zip(self.probabilities, self.ground_truth) if gt == 0]
        
        axes[0].hist(valid_probs, bins=20, color='green', alpha=0.7, edgecolor='black')
        axes[0].axvline(0.5, color='red', linestyle='--', linewidth=2, label='Decision Threshold')
        axes[0].set_xlabel('Confidence Score', fontsize=12)
        axes[0].set_ylabel('Count', fontsize=12)
        axes[0].set_title('Valid Images - Confidence Distribution', fontsize=12, fontweight='bold')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        axes[1].hist(invalid_probs, bins=20, color='red', alpha=0.7, edgecolor='black')
        axes[1].axvline(0.5, color='red', linestyle='--', linewidth=2, label='Decision Threshold')
        axes[1].set_xlabel('Confidence Score', fontsize=12)
        axes[1].set_ylabel('Count', fontsize=12)
        axes[1].set_title('Invalid Images - Confidence Distribution', fontsize=12, fontweight='bold')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        save_path = self.save_dir / 'confidence_distribution.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confidence distribution saved: {save_path}")
        plt.close()
    
    def analyze_misclassifications(self):
        print("\n" + "="*60)
        print("MISCLASSIFICATION ANALYSIS")
        print("="*60)
        
        misclassified = []
        for pred, gt, prob, path, meta in zip(self.predictions, self.ground_truth, 
                                               self.probabilities, self.image_paths, self.metadata):
            if pred != gt:
                misclassified.append({
                    'path': path,
                    'true_label': 'Valid' if gt == 1 else 'Invalid',
                    'predicted_label': 'Valid' if pred == 1 else 'Invalid',
                    'confidence': prob if pred == 1 else (1 - prob),
                    'metadata': meta
                })
        
        if len(misclassified) == 0:
            print("\nNo misclassifications! Perfect score!")
            return
        
        print(f"\nTotal Misclassified: {len(misclassified)}")
        print(f"   False Positives (Invalid → Valid): {sum(1 for m in misclassified if m['predicted_label'] == 'Valid')}")
        print(f"   False Negatives (Valid → Invalid): {sum(1 for m in misclassified if m['predicted_label'] == 'Invalid')}")
        
        print("\nMisclassified Images (sorted by confidence):")
        print("-"*60)
        
        misclassified.sort(key=lambda x: x['confidence'], reverse=True)
        
        for i, item in enumerate(misclassified[:20], 1):
            filename = Path(item['path']).name
            print(f"\n{i}. {filename}")
            print(f"   True: {item['true_label']} | Predicted: {item['predicted_label']} | Confidence: {item['confidence']:.2%}")
            if 'address' in item['metadata'] and item['metadata']['address']:
                print(f"   Address: {item['metadata']['address']}")
            if 'surveyor' in item['metadata'] and item['metadata']['surveyor']:
                print(f"   Surveyor: {item['metadata']['surveyor']}")
        
        if len(misclassified) > 20:
            print(f"\n... and {len(misclassified) - 20} more misclassifications")
        
        report_file = self.save_dir / 'misclassifications_report.txt'
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("MISCLASSIFICATION REPORT\n")
            f.write("="*60 + "\n\n")
            f.write(f"Total Misclassified: {len(misclassified)}\n\n")
            
            for i, item in enumerate(misclassified, 1):
                f.write(f"{i}. {Path(item['path']).name}\n")
                f.write(f"   True: {item['true_label']} | Predicted: {item['predicted_label']}\n")
                f.write(f"   Confidence: {item['confidence']:.2%}\n")
                f.write(f"   Path: {item['path']}\n\n")
        
        print(f"\nFull misclassification report saved: {report_file.name}")
    
    def print_classification_report(self):
        print("\n" + "="*60)
        print("CLASSIFICATION REPORT")
        print("="*60)
        
        report = classification_report(
            self.ground_truth, 
            self.predictions,
            target_names=['Invalid', 'Valid'],
            digits=4
        )
        print(report)


def main():
    project_root = Path(__file__).parent.parent
    TRAINING_DATA_DIR = project_root / "data" / "training_data"
    MODEL_DIR = project_root / "models" / "saved_models"
    
    test_file = TRAINING_DATA_DIR / 'training_data_latest_test.json'
    
    if not test_file.exists():
        print("Test data not found!")
        print(f"   Expected: {test_file}")
        return
    
    print(f"Using test data: {test_file.name}")
    
    model_path = MODEL_DIR / 'best_model.pth'
    if not model_path.exists():
        print("Best model not found!")
        print(f"   Expected: {model_path}")
        return
    
    print(f"Loading model: {model_path.name}")
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = HousePhotoClassifier(dropout_rate=0.5)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded (trained to epoch {checkpoint['epoch']})")
    print(f"Best validation accuracy: {checkpoint['val_accuracy']:.2f}%")
    
    test_dataset = EvaluationDataset(test_file)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=2)
    
    evaluator = ModelEvaluator(model, device)
    accuracy = evaluator.evaluate(test_loader)
    
    evaluator.print_classification_report()
    cm = evaluator.plot_confusion_matrix()
    roc_auc = evaluator.plot_roc_curve()
    evaluator.plot_confidence_distribution()
    evaluator.analyze_misclassifications()
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
    print(f"Overall Accuracy: {accuracy:.2f}%")
    print(f"ROC AUC Score: {roc_auc:.4f}")
    print(f"\nAll evaluation results saved to: {evaluator.save_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
