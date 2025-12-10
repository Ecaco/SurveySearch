#!/usr/bin/env python3
"""CLIP-based image classification for house photo verification"""

import clip
import torch
from PIL import Image
from pathlib import Path
import json
from tqdm import tqdm
import shutil
import pandas as pd


def load_clip_model(model_name='ViT-B/32', device='cuda'):
    print(f"Loading CLIP model: {model_name}")
    model, preprocess = clip.load(model_name, device=device)
    print(f"Model loaded on: {device}")
    return model, preprocess


def classify_images(
    input_folder,
    output_base_folder,
    metadata_folder=None,
    model_name='ViT-B/32',
    batch_size=32,
    valid_threshold=0.70,
    invalid_threshold=0.70,
    device='cuda'
):
    """Classify images using CLIP and organize into valid/invalid/review_needed folders"""
    
    # Setup folders
    input_path = Path(input_folder)
    output_path = Path(output_base_folder)
    
    valid_folder = output_path / 'valid'
    invalid_folder = output_path / 'invalid'
    review_needed_folder = output_path / 'review_needed'
    
    # Clear existing output folders to avoid mixing old/new results
    import shutil as shutil_module
    if output_path.exists():
        print(f"\nClearing existing output folder: {output_path}")
        shutil_module.rmtree(output_path)
    
    valid_folder.mkdir(parents=True, exist_ok=True)
    invalid_folder.mkdir(parents=True, exist_ok=True)
    review_needed_folder.mkdir(parents=True, exist_ok=True)
    
    if metadata_folder:
        metadata_path = Path(metadata_folder)
    else:
        metadata_path = None
    
    model, preprocess = load_clip_model(model_name, device)
    
    valid_prompts = [
        "a house exterior with visible details",
        "front of a residential building",
        "a photograph of a home's facade",
        "a residential property exterior",
        "outside view of a house",
        "view from a house window"
    ]
    
    invalid_prompts = [
        "a black or very dark image with no details",
        "a solid white or blank image",
        "a photo of a steering wheel",
        "a photo of a floor or carpet",
        "a completely blurry or out of focus photo",
        "Close up photo of wood grain or texture"
    ]
    
    print(f"\nClassification prompts:")
    print(f"Valid prompts: {len(valid_prompts)}")
    print(f"Invalid prompts: {len(invalid_prompts)}")
    print(f"\nThresholds:")
    print(f"  Valid threshold: {valid_threshold}")
    print(f"  Invalid threshold: {invalid_threshold}")
    print(f"  Batch size: {batch_size}\n")
    
    valid_text = clip.tokenize(valid_prompts).to(device)
    invalid_text = clip.tokenize(invalid_prompts).to(device)
    
    # Get all image files
    image_files = list(input_path.glob('*.jpg')) + list(input_path.glob('*.jpeg')) + list(input_path.glob('*.png'))
    
    if not image_files:
        print(f"No images found in {input_folder}")
        return
    
    print(f"Found {len(image_files)} images to classify\n")
    
    results = []
    valid_count = 0
    invalid_count = 0
    review_needed_count = 0
    
    for i in tqdm(range(0, len(image_files), batch_size), desc="Classifying images"):
        batch_files = image_files[i:i+batch_size]
        
        batch_images = []
        valid_files = []
        
        for img_file in batch_files:
            try:
                img = Image.open(img_file).convert('RGB')
                batch_images.append(preprocess(img))
                valid_files.append(img_file)
            except Exception as e:
                print(f"\nWarning: Could not load {img_file.name}: {e}")
                continue
        
        if not batch_images:
            continue
        
        image_input = torch.stack(batch_images).to(device)
        
        with torch.no_grad():
            image_features = model.encode_image(image_input)
            valid_text_features = model.encode_text(valid_text)
            invalid_text_features = model.encode_text(invalid_text)
            
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            valid_text_features = valid_text_features / valid_text_features.norm(dim=-1, keepdim=True)
            invalid_text_features = invalid_text_features / invalid_text_features.norm(dim=-1, keepdim=True)
            
            valid_similarity = (image_features @ valid_text_features.T)
            invalid_similarity = (image_features @ invalid_text_features.T)
            valid_scores = valid_similarity.max(dim=1).values
            invalid_scores = invalid_similarity.max(dim=1).values
        
        # Process results for each image in batch
        for idx, img_file in enumerate(valid_files):
            valid_score = valid_scores[idx].item()
            invalid_score = invalid_scores[idx].item()
            score_difference = abs(valid_score - invalid_score)
            
            # Classification with review_needed flag for close calls
            # If score difference < 0.02, flag for manual review (very uncertain only)
            if score_difference < 0.02:
                classification = 'review_needed'
                confidence = max(valid_score, invalid_score)
                destination = review_needed_folder
                review_needed_count += 1
            elif valid_score >= 0.22 and valid_score > invalid_score:
                classification = 'valid'
                confidence = valid_score
                destination = valid_folder
                valid_count += 1
            else:
                classification = 'invalid'
                confidence = invalid_score
                destination = invalid_folder
                invalid_count += 1
            
            dest_file = destination / img_file.name
            shutil.copy2(img_file, dest_file)
            
            if metadata_path:
                metadata_file = metadata_path / f"{img_file.name}.json"
                if metadata_file.exists():
                    dest_metadata = destination / f"{img_file.name}.json"
                    shutil.copy2(metadata_file, dest_metadata)
            
            results.append({
                'filename': img_file.name,
                'classification': classification,
                'confidence': confidence,
                'valid_score': valid_score,
                'invalid_score': invalid_score,
                'score_difference': valid_score - invalid_score
            })
    
    results_df = pd.DataFrame(results)
    results_csv = output_path / 'clip_classification_results.csv'
    results_df.to_csv(results_csv, index=False)
    print(f"\n{'='*60}")
    print(f"Classification Complete!")
    print(f"{'='*60}")
    print(f"Total images processed: {len(results)}")
    print(f"Valid: {valid_count} ({valid_count/len(results)*100:.1f}%)")
    print(f"Invalid: {invalid_count} ({invalid_count/len(results)*100:.1f}%)")
    print(f"Review Needed: {review_needed_count} ({review_needed_count/len(results)*100:.1f}%)")
    print(f"\nImages sorted into:")
    print(f"  Valid: {valid_folder}")
    print(f"  Invalid: {invalid_folder}")
    print(f"  Review Needed: {review_needed_folder}")
    print(f"Results saved to: {results_csv}")
    print(f"{'='*60}")
    
    print(f"\nSample classifications:")
    for category in ['valid', 'invalid', 'review_needed']:
        category_samples = results_df[results_df['classification'] == category].head(3)
        if not category_samples.empty:
            print(f"\n{category.upper()}:")
            for _, row in category_samples.iterrows():
                print(f"  {row['filename'][:50]}... - valid: {row['valid_score']:.3f}, invalid: {row['invalid_score']:.3f}, diff: {row['score_difference']:.3f}")


if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    
    input_folder = project_root / "data" / "extracted_images"
    output_folder = project_root / "data" / "clip_sorted"
    metadata_folder = project_root / "data" / "metadata"
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}\n")
    
    classify_images(
        input_folder=input_folder,
        output_base_folder=output_folder,
        metadata_folder=metadata_folder,
        model_name='ViT-B/32',
        batch_size=48,
        valid_threshold=0.20,
        invalid_threshold=0.20,
        device=device
    )
