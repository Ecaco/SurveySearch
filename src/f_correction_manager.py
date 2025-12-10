#!/usr/bin/env python3
"""Core logic for managing and correcting image classifications"""

from pathlib import Path
import pandas as pd
import shutil
import json
from datetime import datetime
from typing import List, Dict, Optional, Literal


class CorrectionManager:
    """Manages classified images with query, correction, and reporting tools"""
    
    def __init__(self, base_folder: str):
        self.base_folder = Path(base_folder)
        self.valid_folder = self.base_folder / 'valid'
        self.invalid_folder = self.base_folder / 'invalid'
        self.review_folder = self.base_folder / 'review_needed'
        self.results_csv = self.base_folder / 'clip_classification_results.csv'
        self.metadata_folder = self.base_folder.parent / 'metadata'
        self.feedback_file = self.base_folder / 'training_feedback.jsonl'
        
        self._load_data()
        
        print(f"Loaded {len(self.images_df)} images from {self.base_folder}")
        print(f"   Valid: {len(self.images_df[self.images_df['classification'] == 'valid'])}")
        print(f"   Invalid: {len(self.images_df[self.images_df['classification'] == 'invalid'])}")
        print(f"   Review Needed: {len(self.images_df[self.images_df['classification'] == 'review_needed'])}")
    
    def _load_data(self):
        if self.results_csv.exists():
            self.images_df = pd.read_csv(self.results_csv)
        else:
            raise FileNotFoundError(f"Results CSV not found: {self.results_csv}")
        
        self.images_df['path'] = self.images_df.apply(self._get_image_path, axis=1)
        
        metadata_list = []
        for _, row in self.images_df.iterrows():
            metadata = self._load_image_metadata(row['filename'])
            metadata_list.append(metadata)
        
        metadata_df = pd.DataFrame(metadata_list)
        self.images_df = pd.concat([self.images_df, metadata_df], axis=1)
    
    def _get_image_path(self, row) -> Optional[Path]:
        classification = row['classification']
        filename = row['filename']
        
        if classification == 'valid':
            path = self.valid_folder / filename
        elif classification == 'invalid':
            path = self.invalid_folder / filename
        elif classification == 'review_needed':
            path = self.review_folder / filename
        else:
            return None
        
        return path if path.exists() else None
    
    def _load_image_metadata(self, filename: str) -> Dict:
        metadata = {
            'address': None,
            'surveyor': None,
            'resource_name': None,
            'date': None,
            'report_ref': None,
            'source_file': None
        }
        
        metadata_file = self.metadata_folder / f"{filename}.json"
        if not metadata_file.exists():
            metadata_file = self.valid_folder / f"{filename}.json"
        if not metadata_file.exists():
            metadata_file = self.invalid_folder / f"{filename}.json"
        if not metadata_file.exists():
            metadata_file = self.review_folder / f"{filename}.json"
        
        if metadata_file.exists():
            try:
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    metadata.update({
                        'address': data.get('address'),
                        'surveyor': data.get('surveyor') or data.get('resource_name'),
                        'resource_name': data.get('resource_name'),
                        'date': data.get('date'),
                        'report_ref': data.get('report_ref'),
                        'source_file': data.get('source_file')
                    })
            except Exception as e:
                print(f"Warning: Could not load metadata for {filename}: {e}")
        
        return metadata
    
    def reload(self):
        """Reload all data from disk"""
        self._load_data()
        print("Data reloaded")
    
    def get_all_images(self) -> pd.DataFrame:
        return self.images_df.copy()
    
    def get_images_by_classification(self, classification: Literal['valid', 'invalid', 'review_needed']) -> pd.DataFrame:
        return self.images_df[self.images_df['classification'] == classification].copy()
    
    def get_images_by_confidence(self, min_conf: Optional[float] = None, max_conf: Optional[float] = None) -> pd.DataFrame:
        df = self.images_df.copy()
        df['max_score'] = df[['valid_score', 'invalid_score']].max(axis=1)
        
        if min_conf is not None:
            df = df[df['max_score'] >= min_conf]
        if max_conf is not None:
            df = df[df['max_score'] <= max_conf]
        
        return df
    
    def get_images_by_surveyor(self, surveyor: str) -> pd.DataFrame:
        return self.images_df[self.images_df['surveyor'].str.contains(surveyor, case=False, na=False)].copy()
    
    def get_images_by_address(self, address: str) -> pd.DataFrame:
        return self.images_df[self.images_df['address'].str.contains(address, case=False, na=False)].copy()
    
    def get_suspicious_images(self, threshold: float = 0.05) -> pd.DataFrame:
        df = self.images_df.copy()
        df['score_diff'] = abs(df['score_difference'])
        
        suspicious = df[
            (df['score_diff'] < threshold) |
            ((df['classification'] == 'valid') & (df['valid_score'] < 0.25)) |
            ((df['classification'] == 'invalid') & (df['invalid_score'] < 0.25))
        ]
        
        return suspicious.sort_values('score_diff')
    
    def search_images(self, **kwargs) -> pd.DataFrame:
        """Flexible search with multiple filters (classification, surveyor, address, min/max scores)"""
        df = self.images_df.copy()
        
        if 'classification' in kwargs:
            df = df[df['classification'] == kwargs['classification']]
        
        if 'surveyor' in kwargs:
            df = df[df['surveyor'].str.contains(kwargs['surveyor'], case=False, na=False)]
        
        if 'address' in kwargs:
            df = df[df['address'].str.contains(kwargs['address'], case=False, na=False)]
        
        if 'min_valid_score' in kwargs:
            df = df[df['valid_score'] >= kwargs['min_valid_score']]
        
        if 'max_valid_score' in kwargs:
            df = df[df['valid_score'] <= kwargs['max_valid_score']]
        
        if 'min_invalid_score' in kwargs:
            df = df[df['invalid_score'] >= kwargs['min_invalid_score']]
        
        if 'max_invalid_score' in kwargs:
            df = df[df['invalid_score'] <= kwargs['max_invalid_score']]
        
        return df
    
    def reclassify_image(self, filename: str, new_classification: Literal['valid', 'invalid', 'review_needed'], log_feedback: bool = True) -> bool:
        """Reclassify a single image to new category"""
        img_row = self.images_df[self.images_df['filename'] == filename]
        
        if img_row.empty:
            print(f"Image not found: {filename}")
            return False
        
        old_classification = img_row['classification'].values[0]
        
        if old_classification == new_classification:
            print(f"Image already classified as {new_classification}")
            return True
        
        old_path = img_row['path'].values[0]
        if not old_path or not Path(old_path).exists():
            print(f"Image file not found: {old_path}")
            return False
        
        if new_classification == 'valid':
            new_folder = self.valid_folder
        elif new_classification == 'invalid':
            new_folder = self.invalid_folder
        elif new_classification == 'review_needed':
            new_folder = self.review_folder
        else:
            print(f"Invalid classification: {new_classification}")
            return False
        
        new_path = new_folder / filename
        
        try:
            shutil.move(str(old_path), str(new_path))
        except Exception as e:
            print(f"Failed to move image: {e}")
            return False
        
        metadata_src = Path(old_path).parent / f"{filename}.json"
        if metadata_src.exists():
            metadata_dst = new_folder / f"{filename}.json"
            shutil.move(str(metadata_src), str(metadata_dst))
        
        self.images_df.loc[self.images_df['filename'] == filename, 'classification'] = new_classification
        self.images_df.loc[self.images_df['filename'] == filename, 'path'] = new_path
        
        self.images_df.to_csv(self.results_csv, index=False)
        
        if log_feedback:
            self._log_correction(filename, old_classification, new_classification)
        
        print(f"Reclassified {filename}: {old_classification} → {new_classification}")
        return True
    
    def batch_reclassify(self, filenames: List[str], new_classification: Literal['valid', 'invalid', 'review_needed']) -> Dict[str, int]:
        """Reclassify multiple images at once"""
        results = {'success': 0, 'failed': 0, 'skipped': 0}
        
        print(f"Batch reclassifying {len(filenames)} images to '{new_classification}'...")
        
        for filename in filenames:
            success = self.reclassify_image(filename, new_classification, log_feedback=True)
            if success:
                results['success'] += 1
            else:
                results['failed'] += 1
        
        print(f"\nBatch complete: {results['success']} succeeded, {results['failed']} failed")
        return results
    
    def _log_correction(self, filename: str, old_classification: str, new_classification: str):
        correction = {
            'filename': filename,
            'old_classification': old_classification,
            'new_classification': new_classification,
            'timestamp': datetime.now().isoformat(),
            'correction_type': 'manual_review'
        }
        
        with open(self.feedback_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(correction) + '\n')
    
    def get_classification_stats(self) -> Dict:
        stats = {
            'total': len(self.images_df),
            'valid': len(self.images_df[self.images_df['classification'] == 'valid']),
            'invalid': len(self.images_df[self.images_df['classification'] == 'invalid']),
            'review_needed': len(self.images_df[self.images_df['classification'] == 'review_needed']),
        }
        
        stats['valid_pct'] = (stats['valid'] / stats['total'] * 100) if stats['total'] > 0 else 0
        stats['invalid_pct'] = (stats['invalid'] / stats['total'] * 100) if stats['total'] > 0 else 0
        stats['review_pct'] = (stats['review_needed'] / stats['total'] * 100) if stats['total'] > 0 else 0
        
        return stats
    
    def get_confidence_distribution(self, bins: int = 10) -> pd.DataFrame:
        df = self.images_df.copy()
        df['max_score'] = df[['valid_score', 'invalid_score']].max(axis=1)
        
        hist, bin_edges = pd.cut(df['max_score'], bins=bins, retbins=True)
        distribution = df.groupby(hist).size().reset_index(name='count')
        
        return distribution
    
    def get_surveyor_stats(self) -> pd.DataFrame:
        surveyor_stats = self.images_df.groupby('surveyor').agg({
            'filename': 'count',
            'classification': lambda x: (x == 'valid').sum(),
        }).rename(columns={'filename': 'total_images', 'classification': 'valid_images'})
        
        surveyor_stats['invalid_images'] = surveyor_stats['total_images'] - surveyor_stats['valid_images']
        surveyor_stats['valid_pct'] = (surveyor_stats['valid_images'] / surveyor_stats['total_images'] * 100).round(2)
        
        return surveyor_stats.sort_values('total_images', ascending=False)
    
    def print_summary(self):
        """Print formatted summary of all classifications"""
        stats = self.get_classification_stats()
        
        print("\n" + "="*60)
        print("CLASSIFICATION SUMMARY")
        print("="*60)
        print(f"Total Images: {stats['total']}")
        print(f"  Valid:        {stats['valid']:4d} ({stats['valid_pct']:.1f}%)")
        print(f"  Invalid:      {stats['invalid']:4d} ({stats['invalid_pct']:.1f}%)")
        print(f"  Review Needed: {stats['review_needed']:4d} ({stats['review_pct']:.1f}%)")
        print("="*60)
        
        suspicious = self.get_suspicious_images()
        print(f"\nSuspicious Classifications: {len(suspicious)}")
        print(f"   (Low confidence or close scores)")
        
        print("\nTop Surveyors:")
        surveyor_stats = self.get_surveyor_stats().head(5)
        for surveyor, row in surveyor_stats.iterrows():
            print(f"   {surveyor}: {row['total_images']} images ({row['valid_pct']:.1f}% valid)")
        
        print("="*60 + "\n")
    
    def export_report(self, output_file: Optional[str] = None) -> pd.DataFrame:
        """Export detailed report as CSV"""
        report = self.images_df.copy()
        
        report['max_score'] = report[['valid_score', 'invalid_score']].max(axis=1)
        report['score_diff_abs'] = abs(report['score_difference'])
        report['suspicious'] = (
            (report['score_diff_abs'] < 0.05) |
            ((report['classification'] == 'valid') & (report['valid_score'] < 0.25)) |
            ((report['classification'] == 'invalid') & (report['invalid_score'] < 0.25))
        )
        
        if output_file:
            report.to_csv(output_file, index=False)
            print(f"Report exported to: {output_file}")
        
        return report
    
    def get_corrections_log(self) -> List[Dict]:
        if not self.feedback_file.exists():
            return []
        
        corrections = []
        with open(self.feedback_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    corrections.append(json.loads(line))
                except:
                    continue
        
        return corrections


def quick_view(df: pd.DataFrame, cols: Optional[List[str]] = None):
    """Quick DataFrame view with key columns"""
    if cols is None:
        cols = ['filename', 'classification', 'valid_score', 'invalid_score', 'surveyor', 'address']
    
    cols = [c for c in cols if c in df.columns]
    
    return df[cols]


if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    manager = CorrectionManager(project_root / "data" / "clip_sorted")
    
    manager.print_summary()
    
    print("\nMost Suspicious Images (lowest score difference):")
    suspicious = manager.get_suspicious_images(threshold=0.03)
    print(quick_view(suspicious.head(10)))
    
    print("\nExample commands:")
    print("   manager = CorrectionManager('data/clip_sorted')")
    print("   manager.print_summary()")
    print("   suspicious = manager.get_suspicious_images()")
    print("   manager.reclassify_image('filename.jpg', 'invalid')")
    print("   surveyor_images = manager.get_images_by_surveyor('John Smith')")
