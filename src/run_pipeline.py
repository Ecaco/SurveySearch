#!/usr/bin/env python3
"""Master pipeline orchestrator for house photo verification workflow"""

import sys
from pathlib import Path
import subprocess


def run_stage(stage_name, script_path, description):
    print("\n" + "="*70)
    print(f"STAGE: {stage_name}")
    print(f"Description: {description}")
    print("="*70)
    
    response = input(f"\nRun {stage_name}? (y/n/skip): ").lower()
    
    if response == 'skip' or response == 's':
        print(f"Skipping {stage_name}")
        return True
    elif response != 'y':
        print(f"Cancelled at {stage_name}")
        return False
    
    print(f"\nRunning {stage_name}...")
    
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            check=True,
            capture_output=False
        )
        
        print(f"{stage_name} completed successfully!")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\nERROR in {stage_name}")
        print(f"Script failed with exit code: {e.returncode}")
        
        response = input("\nContinue to next stage anyway? (y/n): ").lower()
        return response == 'y'
    
    except Exception as e:
        print(f"\nUNEXPECTED ERROR in {stage_name}")
        print(f"Error: {e}")
        
        response = input("\nContinue to next stage anyway? (y/n): ").lower()
        return response == 'y'


def main():
    print("="*70)
    print("HOUSE PHOTO VERIFICATION PIPELINE")
    print("="*70)
    print("\nThis pipeline will:")
    print("  1. Convert XLS reports to XLSX (preserving images)")
    print("  2. Extract images from Excel reports with metadata")
    print("  3. Classify images using CLIP AI model")
    print("  4. Launch interactive review GUI for uncertain cases")
    print("\nYou can skip any stage if already completed.")
    print("="*70)
    
    src_dir = Path(__file__).parent
    
    stages = [
        {
            'name': 'Format Conversion',
            'script': src_dir / 'a_format_converter.py',
            'description': 'Convert XLS files to XLSX (preserves all images and formatting)'
        },
        {
            'name': 'Image Extraction',
            'script': src_dir / 'b_extract_images.py',
            'description': 'Extract images from Excel reports with metadata (address, surveyor)'
        },
        {
            'name': 'CLIP Classification',
            'script': src_dir / 'c_clip_classifier.py',
            'description': 'AI-powered classification (valid/invalid/review_needed)'
        },
        {
            'name': 'Interactive Review',
            'script': src_dir / 'e_interactive_review.py',
            'description': 'GUI to review and correct classifications'
        }
    ]
    
    for stage in stages:
        if not stage['script'].exists():
            print(f"\nWarning: Script not found: {stage['script']}")
            response = input("Continue to next stage? (y/n): ").lower()
            if response != 'y':
                print("\nPipeline cancelled")
                return
            continue
        
        success = run_stage(stage['name'], stage['script'], stage['description'])
        
        if not success:
            print("\nPipeline stopped")
            return
    
    print("\n" + "="*70)
    print("PIPELINE COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("  - Review classification results in: data/clip_sorted/")
    print("  - Check CSV report: data/clip_sorted/clip_classification_results.csv")
    print("  - Valid images: data/clip_sorted/valid/")
    print("  - Invalid images: data/clip_sorted/invalid/")
    print("="*70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user")
        sys.exit(1)
