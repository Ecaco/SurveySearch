#!/usr/bin/env python3
"""Training data preparation - create ground truth dataset from verified classifications"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime
import shutil
from typing import Dict, List, Tuple


class TrainingDataPreparation:
    def __init__(self, clip_sorted_folder: str):
        self.base_folder = Path(clip_sorted_folder)
        self.results_csv = self.base_folder / 'clip_classification_results.csv'
        self.feedback_file = self.base_folder / 'training_feedback.jsonl'
        self.metadata_folder = self.base_folder.parent / 'metadata'
        
        self.training_output = self.base_folder.parent / 'training_data'
        self.training_valid = self.training_output / 'valid'
        self.training_invalid = self.training_output / 'invalid'
        
        self.raw_reports = self.base_folder.parent / 'raw_reports'
        self.extracted_reports = self.base_folder.parent / 'extracted_reports'
        self.extracted_images = self.base_folder.parent / 'extracted_images'
        
        self.batch_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        print(f"Initializing training data preparation...")
        print(f"   Batch ID: {self.batch_timestamp}")
        print(f"   Source: {self.base_folder}")
        print(f"   Output: {self.training_output}")
    
    def load_corrections(self) -> Dict[str, str]:
        """Load manual corrections from feedback file"""
        corrections = {}
        
        if not self.feedback_file.exists():
            print("No corrections file found - using original classifications")
            return corrections
        
        with open(self.feedback_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    filename = entry['filename']
                    new_classification = entry['new_classification']
                    corrections[filename] = new_classification
                except Exception as e:
                    print(f"Could not parse correction entry: {e}")
                    continue
        
        print(f"Loaded {len(corrections)} manual corrections")
        return corrections
    
    def create_training_dataset(self, 
                                exclude_review_needed: bool = True,
                                move_images: bool = True,
                                train_test_split: float = 0.8) -> pd.DataFrame:
        """Create final training dataset with verified labels"""
        print("\n" + "="*60)
        print("CREATING TRAINING DATASET")
        print("="*60)
        
        if not self.results_csv.exists():
            raise FileNotFoundError(f"Results CSV not found: {self.results_csv}")
        
        df = pd.read_csv(self.results_csv)
        print(f"Loaded {len(df)} classified images")
        
        corrections = self.load_corrections()
        
        df['original_classification'] = df['classification']
        df['final_label'] = df['filename'].map(lambda x: corrections.get(x, df[df['filename'] == x]['classification'].values[0]))
        df['was_corrected'] = df['filename'].isin(corrections)
        
        if exclude_review_needed:
            before_count = len(df)
            df = df[df['final_label'] != 'review_needed']
            removed = before_count - len(df)
            if removed > 0:
                print(f"Excluded {removed} uncertain images (review_needed)")
        
        df['image_path'] = df.apply(self._get_image_path, axis=1)
        
        df['image_exists'] = df['image_path'].apply(lambda x: Path(x).exists() if x else False)
        missing = len(df[~df['image_exists']])
        if missing > 0:
            print(f"Warning: {missing} images not found on disk")
            df = df[df['image_exists']]
        
        print(f"Loading metadata for {len(df)} images...")
        metadata_list = []
        for _, row in df.iterrows():
            metadata = self._load_metadata(row['filename'])
            metadata_list.append(metadata)
        
        metadata_df = pd.DataFrame(metadata_list)
        df = pd.concat([df, metadata_df], axis=1)
        
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        train_size = int(len(df) * train_test_split)
        df['split'] = ['train'] * train_size + ['test'] * (len(df) - train_size)
        
        print(f"\nTraining Dataset Statistics:")
        print(f"   Total images: {len(df)}")
        print(f"   Valid: {len(df[df['final_label'] == 'valid'])}")
        print(f"   Invalid: {len(df[df['final_label'] == 'invalid'])}")
        print(f"   Corrected by human: {len(df[df['was_corrected']])}")
        print(f"   Train set: {len(df[df['split'] == 'train'])} images")
        print(f"   Test set: {len(df[df['split'] == 'test'])} images")
        
        train_valid = len(df[(df['split'] == 'train') & (df['final_label'] == 'valid')])
        train_invalid = len(df[(df['split'] == 'train') & (df['final_label'] == 'invalid')])
        balance_ratio = train_valid / train_invalid if train_invalid > 0 else 0
        
        print(f"\n   Class balance (train):")
        print(f"     Valid: {train_valid} ({train_valid/len(df[df['split'] == 'train'])*100:.1f}%)")
        print(f"     Invalid: {train_invalid} ({train_invalid/len(df[df['split'] == 'train'])*100:.1f}%)")
        print(f"     Ratio: {balance_ratio:.2f}:1")
        
        if balance_ratio > 3 or balance_ratio < 0.33:
            print(f"   Class imbalance detected! Consider balancing or using class weights.")
        
        if move_images:
            self._organize_training_images(df, move=True)
        
        return df
    
    def _get_image_path(self, row) -> str:
        classification = row['final_label']
        filename = row['filename']
        
        if classification == 'valid':
            return str(self.base_folder / 'valid' / filename)
        elif classification == 'invalid':
            return str(self.base_folder / 'invalid' / filename)
        elif classification == 'review_needed':
            return str(self.base_folder / 'review_needed' / filename)
        
        return None
    
    def _load_metadata(self, filename: str) -> Dict:
        metadata = {
            'address': None,
            'surveyor': None,
            'source_file': None,
            'image_width': None,
            'image_height': None
        }
        
        for folder in ['valid', 'invalid', 'review_needed']:
            metadata_file = self.base_folder / folder / f"{filename}.json"
            if metadata_file.exists():
                try:
                    with open(metadata_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        metadata.update({
                            'address': data.get('address'),
                            'surveyor': data.get('surveyor') or data.get('resource_name'),
                            'source_file': data.get('source_file'),
                            'image_width': data.get('image_width'),
                            'image_height': data.get('image_height')
                        })
                        break
                except Exception as e:
                    continue
        
        return metadata
    
    def _organize_training_images(self, df: pd.DataFrame, move: bool = True):
        action = "Moving" if move else "Copying"
        print(f"\n{action} images to permanent training folder...")
        
        (self.training_valid).mkdir(parents=True, exist_ok=True)
        (self.training_invalid).mkdir(parents=True, exist_ok=True)
        
        transferred = 0
        for _, row in df.iterrows():
            src_img = Path(row['image_path'])
            if not src_img.exists():
                continue
            
            label = row['final_label']
            if label == 'valid':
                dst_folder = self.training_valid
            elif label == 'invalid':
                dst_folder = self.training_invalid
            else:
                continue
            
            dst_img = dst_folder / src_img.name
            
            if dst_img.exists():
                base_name = dst_img.stem
                suffix = dst_img.suffix
                counter = 1
                while dst_img.exists():
                    dst_img = dst_folder / f"{base_name}_batch{counter}{suffix}"
                    counter += 1
            
            try:
                if move:
                    shutil.move(str(src_img), str(dst_img))
                else:
                    shutil.copy2(str(src_img), str(dst_img))
                
                src_json = src_img.parent / f"{src_img.name}.json"
                if src_json.exists():
                    dst_json = dst_folder / f"{dst_img.name}.json"
                    if move:
                        shutil.move(str(src_json), str(dst_json))
                    else:
                        shutil.copy2(str(src_json), str(dst_json))
                
                transferred += 1
            except Exception as e:
                print(f"Could not {action.lower()} {src_img.name}: {e}")
        
        print(f"{action[:-3]}ed {transferred} images to training folder")
        
        if move:
            print(f"clip_sorted/ working folder cleared and ready for next batch")
            print(f"All verified images accumulated in: {self.training_output}")
        
        print(f"   Structure: training_data/{{valid,invalid}}/")
        print(f"   (Train/test split tracked in CSV 'split' column)")
    
    def export_training_csv(self, df: pd.DataFrame, output_file: str = None):
        """Export training dataset to CSV with timestamp"""
        if output_file is None:
            output_file = self.training_output / f'training_dataset_{self.batch_timestamp}.csv'
        else:
            output_file = Path(output_file)
        
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        columns = [
            'filename',
            'final_label',
            'split',
            'image_path',
            'original_classification',
            'was_corrected',
            'valid_score',
            'invalid_score',
            'score_difference',
            'confidence',
            'address',
            'surveyor',
            'source_file',
            'image_width',
            'image_height'
        ]
        
        columns = [c for c in columns if c in df.columns]
        
        df[columns].to_csv(output_file, index=False)
        print(f"\nTraining dataset saved to: {output_file}")
        
        return output_file
    
    def export_pytorch_format(self, df: pd.DataFrame):
        """Export dataset metadata for PyTorch DataLoader"""
        train_data = []
        test_data = []
        
        for idx, row in df.iterrows():
            try:
                surveyor_val = df.at[idx, 'surveyor']
                if surveyor_val is None or (isinstance(surveyor_val, float) and np.isnan(surveyor_val)):
                    surveyor_str = None
                else:
                    surveyor_str = str(surveyor_val)
            except (KeyError, TypeError):
                surveyor_str = None
            
            try:
                address_val = df.at[idx, 'address']
                if address_val is None or (isinstance(address_val, float) and np.isnan(address_val)):
                    address_str = None
                else:
                    address_str = str(address_val)
            except (KeyError, TypeError):
                address_str = None
            
            entry = {
                'image_path': str(df.at[idx, 'image_path']),
                'label': 1 if df.at[idx, 'final_label'] == 'valid' else 0,
                'label_text': str(df.at[idx, 'final_label']),
                'was_corrected': bool(df.at[idx, 'was_corrected']),
                'clip_valid_score': float(df.at[idx, 'valid_score']),
                'clip_invalid_score': float(df.at[idx, 'invalid_score']),
                'surveyor': surveyor_str,
                'address': address_str
            }
            
            if df.at[idx, 'split'] == 'train':
                train_data.append(entry)
            else:
                test_data.append(entry)
        
        train_file = self.training_output / f'train_dataset_{self.batch_timestamp}.json'
        test_file = self.training_output / f'test_dataset_{self.batch_timestamp}.json'
        
        with open(train_file, 'w', encoding='utf-8') as f:
            json.dump(train_data, f, indent=2, ensure_ascii=False)
        
        with open(test_file, 'w', encoding='utf-8') as f:
            json.dump(test_data, f, indent=2, ensure_ascii=False)
        
        print(f"\nPyTorch format exported:")
        print(f"   Train: {train_file} ({len(train_data)} images)")
        print(f"   Test: {test_file} ({len(test_data)} images)")
    
    def generate_training_report(self, df: pd.DataFrame):
        report_file = self.training_output / f'training_report_{self.batch_timestamp}.txt'
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("TRAINING DATA PREPARATION REPORT\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*60 + "\n\n")
            
            f.write("DATASET SUMMARY\n")
            f.write("-"*60 + "\n")
            f.write(f"Total images: {len(df)}\n")
            f.write(f"Train set: {len(df[df['split'] == 'train'])} ({len(df[df['split'] == 'train'])/len(df)*100:.1f}%)\n")
            f.write(f"Test set: {len(df[df['split'] == 'test'])} ({len(df[df['split'] == 'test'])/len(df)*100:.1f}%)\n\n")
            
            f.write("CLASS DISTRIBUTION\n")
            f.write("-"*60 + "\n")
            for split in ['train', 'test']:
                split_df = df[df['split'] == split]
                f.write(f"\n{split.upper()} SET:\n")
                for label in ['valid', 'invalid']:
                    count = len(split_df[split_df['final_label'] == label])
                    pct = count / len(split_df) * 100 if len(split_df) > 0 else 0
                    f.write(f"  {label.capitalize()}: {count} ({pct:.1f}%)\n")
            
            f.write(f"\nMANUAL CORRECTIONS\n")
            f.write("-"*60 + "\n")
            corrected = df[df['was_corrected']]
            f.write(f"Total corrections: {len(corrected)} ({len(corrected)/len(df)*100:.1f}% of dataset)\n\n")
            
            if len(corrected) > 0:
                f.write("Correction breakdown:\n")
                for orig, final in [('valid', 'invalid'), ('invalid', 'valid'), ('review_needed', 'valid'), ('review_needed', 'invalid')]:
                    count = len(corrected[(corrected['original_classification'] == orig) & (corrected['final_label'] == final)])
                    if count > 0:
                        f.write(f"  {orig} → {final}: {count}\n")
            
            if 'surveyor' in df.columns:
                f.write(f"\nSURVEYOR BREAKDOWN\n")
                f.write("-"*60 + "\n")
                
                surveyor_counts = {}
                for idx in df.index:
                    surveyor = df.at[idx, 'surveyor']
                    if surveyor is None or (isinstance(surveyor, float) and np.isnan(surveyor)):
                        continue
                    surveyor_str = str(surveyor)
                    
                    if surveyor_str not in surveyor_counts:
                        surveyor_counts[surveyor_str] = {'total': 0, 'valid': 0}
                    
                    surveyor_counts[surveyor_str]['total'] += 1
                    if df.at[idx, 'final_label'] == 'valid':
                        surveyor_counts[surveyor_str]['valid'] += 1
                
                sorted_surveyors = sorted(surveyor_counts.items(), key=lambda x: x[1]['total'], reverse=True)
                for surveyor, stats in sorted_surveyors[:10]:
                    valid_pct = (stats['valid'] / stats['total'] * 100) if stats['total'] > 0 else 0
                    f.write(f"  {surveyor}: {stats['total']} images ({valid_pct:.1f}% valid)\n")
            
            f.write(f"\nDATA QUALITY\n")
            f.write("-"*60 + "\n")
            high_conf = len(df[df['confidence'] > 0.8])
            low_conf = len(df[df['confidence'] < 0.3])
            f.write(f"High confidence (>0.8): {high_conf} ({high_conf/len(df)*100:.1f}%)\n")
            f.write(f"Low confidence (<0.3): {low_conf} ({low_conf/len(df)*100:.1f}%)\n")
            
            if 'image_width' in df.columns and 'image_height' in df.columns:
                f.write(f"\nIMAGE DIMENSIONS\n")
                f.write("-"*60 + "\n")
                f.write(f"Average size: {df['image_width'].mean():.0f} x {df['image_height'].mean():.0f}\n")
                f.write(f"Min size: {df['image_width'].min():.0f} x {df['image_height'].min():.0f}\n")
                f.write(f"Max size: {df['image_width'].max():.0f} x {df['image_height'].max():.0f}\n")
        
        print(f"\nTraining report saved to: {report_file}")
    
    def archive_processed_reports(self, df: pd.DataFrame):
        """Move processed report files and extracted images to processed/ subfolders"""
        print("\nArchiving processed report files and images...")
        
        source_files = df['source_file'].dropna().unique()
        
        if len(source_files) == 0:
            print("   No source files found in metadata")
            return
        
        raw_processed = self.raw_reports / 'processed'
        extracted_reports_processed = self.extracted_reports / 'processed'
        extracted_images_processed = self.extracted_images / 'processed'
        
        raw_processed.mkdir(exist_ok=True)
        extracted_reports_processed.mkdir(exist_ok=True)
        extracted_images_processed.mkdir(exist_ok=True)
        
        moved_count = 0
        for source_file in source_files:
            source_file_str = str(source_file)
            base_name = Path(source_file_str).stem
            
            for ext in ['.xls', '.xlsx']:
                raw_file = self.raw_reports / f"{base_name}{ext}"
                if raw_file.exists():
                    dest = raw_processed / raw_file.name
                    try:
                        shutil.move(str(raw_file), str(dest))
                        print(f"   {raw_file.name} → raw_reports/processed/")
                        moved_count += 1
                    except Exception as e:
                        print(f"   Could not move {raw_file.name}: {e}")
            
            for ext in ['.xlsx']:
                extracted_file = self.extracted_reports / f"{base_name}{ext}"
                if extracted_file.exists():
                    dest = extracted_reports_processed / extracted_file.name
                    try:
                        shutil.move(str(extracted_file), str(dest))
                        print(f"   {extracted_file.name} → extracted_reports/processed/")
                        moved_count += 1
                    except Exception as e:
                        print(f"   Could not move {extracted_file.name}: {e}")
            
            extracted_folder = self.extracted_images / base_name
            if extracted_folder.exists() and extracted_folder.is_dir():
                dest = extracted_images_processed / base_name
                try:
                    shutil.move(str(extracted_folder), str(dest))
                    print(f"   {base_name}/ → extracted_images/processed/")
                    moved_count += 1
                except Exception as e:
                    print(f"   Could not move {base_name}/: {e}")
        
        if moved_count > 0:
            print(f"\nArchived {moved_count} files/folders")
        else:
            print(f"\n   No files found to archive")


def main():
    project_root = Path(__file__).parent.parent
    base_folder = project_root / "data" / "clip_sorted"
    
    prep = TrainingDataPreparation(base_folder)
    
    print("\nWARNING: This will MOVE images from clip_sorted/ to training_data/")
    print("   clip_sorted/ will be cleared and ready for the next batch of reports.")
    print("   training_data/ will accumulate all verified images over time.")
    
    print("\nStep 1: Analyzing data and creating dataset...")
    df = prep.create_training_dataset(
        exclude_review_needed=True,
        move_images=False,
        train_test_split=0.8
    )
    
    print("\nStep 2: Exporting dataset files...")
    csv_file = prep.export_training_csv(df)
    
    print("\nStep 3: Exporting PyTorch format...")
    prep.export_pytorch_format(df)
    
    print("\nStep 4: Generating training report...")
    prep.generate_training_report(df)
    
    print("\n" + "="*60)
    print("All dataset files created successfully!")
    print("="*60)
    print(f"\nFiles created (Batch {prep.batch_timestamp}):")
    print(f"  - training_dataset_{prep.batch_timestamp}.csv")
    print(f"  - train_dataset_{prep.batch_timestamp}.json")
    print(f"  - test_dataset_{prep.batch_timestamp}.json")
    print(f"  - training_report_{prep.batch_timestamp}.txt")
    print("\nEach batch creates separate files - previous batches are preserved")
    print("="*60)
    response = input("\nReady to MOVE images to training_data/? (yes/no): ").lower()
    
    if response != 'yes':
        print("Cancelled - files remain in clip_sorted/")
        print("Dataset files saved, but images not moved")
        return
    
    print("\nStep 5: Moving images to permanent storage...")
    prep._organize_training_images(df, move=True)
    
    print("\nStep 6: Archiving processed report files...")
    prep.archive_processed_reports(df)
    
    print("\n" + "="*60)
    print("BATCH FINALIZED!")
    print("="*60)
    print(f"\nVerified images archived to: {prep.training_output}")
    print(f"Working folder cleared: {prep.base_folder}")
    print(f"Processed reports moved to: processed/ subfolders")
    print(f"\nTotal training images in this batch: {len(df)}")
    print(f"\nNext steps:")
    print(f"  1. Run pipeline on next batch of reports")
    print(f"  2. Review and correct new images in clip_sorted/")
    print(f"  3. Run this script again to finalize and archive")
    print(f"  4. Repeat until you have enough training data!")
    print("="*60)


if __name__ == "__main__":
    main()
