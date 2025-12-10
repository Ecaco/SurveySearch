#!/usr/bin/env python3
"""Merge all timestamped training batches into cumulative dataset files"""

import json
from pathlib import Path
from datetime import datetime
import pandas as pd


def merge_datasets(training_data_dir):
    data_dir = Path(training_data_dir)
    
    print("="*60)
    print("MERGING TRAINING DATA BATCHES")
    print("="*60)
    print(f"Directory: {data_dir}")
    
    train_files = sorted(data_dir.glob('train_dataset_*.json'))
    test_files = sorted(data_dir.glob('test_dataset_*.json'))
    
    train_files = [f for f in train_files if 'latest' not in f.name]
    test_files = [f for f in test_files if 'latest' not in f.name]
    
    if not train_files or not test_files:
        print("\nNo timestamped batch files found!")
        print("   Run f_prepare_training_data.py to create batches first")
        return
    
    print(f"\nFound {len(train_files)} training batches:")
    for f in train_files:
        print(f"   - {f.name}")
    
    print(f"\nFound {len(test_files)} test batches:")
    for f in test_files:
        print(f"   - {f.name}")
    
    print("\nMerging training data...")
    all_train_data = []
    train_image_paths = set()
    
    for train_file in train_files:
        with open(train_file, 'r', encoding='utf-8') as f:
            batch_data = json.load(f)
        
        for item in batch_data:
            img_path = item['image_path']
            if img_path not in train_image_paths:
                all_train_data.append(item)
                train_image_paths.add(img_path)
        
        print(f"   {train_file.name}: {len(batch_data)} images")
    
    print("\nMerging test data...")
    all_test_data = []
    test_image_paths = set()
    
    for test_file in test_files:
        with open(test_file, 'r', encoding='utf-8') as f:
            batch_data = json.load(f)
        
        for item in batch_data:
            img_path = item['image_path']
            if img_path not in test_image_paths:
                all_test_data.append(item)
                test_image_paths.add(img_path)
        
        print(f"   {test_file.name}: {len(batch_data)} images")
    
    print("\nMerged Dataset Statistics:")
    print(f"   Total training images: {len(all_train_data)}")
    print(f"   Total test images: {len(all_test_data)}")
    print(f"   Total dataset size: {len(all_train_data) + len(all_test_data)}")
    
    train_valid = sum(1 for item in all_train_data if item['label'] == 1)
    train_invalid = len(all_train_data) - train_valid
    test_valid = sum(1 for item in all_test_data if item['label'] == 1)
    test_invalid = len(all_test_data) - test_valid
    
    print(f"\n   Training set:")
    print(f"     Valid: {train_valid} ({train_valid/len(all_train_data)*100:.1f}%)")
    print(f"     Invalid: {train_invalid} ({train_invalid/len(all_train_data)*100:.1f}%)")
    
    print(f"\n   Test set:")
    print(f"     Valid: {test_valid} ({test_valid/len(all_test_data)*100:.1f}%)")
    print(f"     Invalid: {test_invalid} ({test_invalid/len(all_test_data)*100:.1f}%)")
    
    output_train = data_dir / 'training_data_latest_train.json'
    output_test = data_dir / 'training_data_latest_test.json'
    
    with open(output_train, 'w', encoding='utf-8') as f:
        json.dump(all_train_data, f, indent=2, ensure_ascii=False)
    
    with open(output_test, 'w', encoding='utf-8') as f:
        json.dump(all_test_data, f, indent=2, ensure_ascii=False)
    
    print("\nMerged datasets saved:")
    print(f"   {output_train.name}")
    print(f"   {output_test.name}")
    
    report_file = data_dir / 'merge_report.txt'
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("TRAINING DATA MERGE REPORT\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*60 + "\n\n")
        
        f.write("BATCHES MERGED\n")
        f.write("-"*60 + "\n")
        f.write(f"Number of training batches: {len(train_files)}\n")
        f.write(f"Number of test batches: {len(test_files)}\n\n")
        
        f.write("Batch files:\n")
        for tf in train_files:
            f.write(f"  - {tf.name}\n")
        
        f.write("\nCUMULATIVE DATASET\n")
        f.write("-"*60 + "\n")
        f.write(f"Total images: {len(all_train_data) + len(all_test_data)}\n")
        f.write(f"Training images: {len(all_train_data)}\n")
        f.write(f"Test images: {len(all_test_data)}\n\n")
        
        f.write("Class Distribution (Training):\n")
        f.write(f"  Valid: {train_valid} ({train_valid/len(all_train_data)*100:.1f}%)\n")
        f.write(f"  Invalid: {train_invalid} ({train_invalid/len(all_train_data)*100:.1f}%)\n\n")
        
        f.write("Class Distribution (Test):\n")
        f.write(f"  Valid: {test_valid} ({test_valid/len(all_test_data)*100:.1f}%)\n")
        f.write(f"  Invalid: {test_invalid} ({test_invalid/len(all_test_data)*100:.1f}%)\n")
    
    print(f"\nMerge report saved: {report_file.name}")
    
    print("\n" + "="*60)
    print("MERGE COMPLETE!")
    print("="*60)
    print("You can now run train.py to train on the cumulative dataset")
    print("="*60)


def main():
    project_root = Path(__file__).parent.parent
    training_data_dir = project_root / "data" / "training_data"
    merge_datasets(training_data_dir)


if __name__ == "__main__":
    main()
