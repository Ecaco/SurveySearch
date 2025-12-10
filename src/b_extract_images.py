#!/usr/bin/env python3
"""Extract images and metadata from Excel reports"""

import openpyxl
from openpyxl.drawing.image import Image as OpenpyxlImage
from pathlib import Path
from PIL import Image
import io
import json
from tqdm import tqdm
import re


def clean_filename(text):
    if not text:
        return "unknown"
    text = str(text).replace('\n', '_').replace('\r', '_')
    text = re.sub(r'[<>:"/\\|?*]', '', text)
    text = text.replace(' ', '_').replace(',', '_')
    text = re.sub(r'_+', '_', text)
    text = text.strip('_')
    return text[:100]


def find_metadata(sheet, search_terms):
    """Extract address (E14) and surveyor (U9), fallback to search if empty"""
    metadata = {
        'address': None,
        'resource_name': None,
        'surveyor': None,
        'date': None,
        'report_ref': None
    }
    
    try:
        surveyor_cell = sheet['U9']
        if surveyor_cell.value:
            metadata['resource_name'] = str(surveyor_cell.value).strip()
            metadata['surveyor'] = str(surveyor_cell.value).strip()
    except:
        pass
    
    try:
        address_cell = sheet['E14']
        if address_cell.value:
            metadata['address'] = str(address_cell.value).strip()
    except:
        pass
    
    if not metadata['resource_name'] or not metadata['address']:
        for row in sheet.iter_rows(max_row=35, values_only=False):
            for cell in row:
                if cell.value is None:
                    continue
                
                cell_value = str(cell.value).lower()
                
                if not metadata['address'] and any(term in cell_value for term in ['address', 'property', 'location']):
                    next_cell = sheet.cell(row=cell.row, column=cell.column + 1)
                    if next_cell.value:
                        metadata['address'] = str(next_cell.value).strip()
                
                if not metadata['resource_name'] and any(term in cell_value for term in ['resource', 'surveyor', 'inspector', 'name']):
                    next_cell = sheet.cell(row=cell.row, column=cell.column + 1)
                    if next_cell.value:
                        metadata['resource_name'] = str(next_cell.value).strip()
                        metadata['surveyor'] = str(next_cell.value).strip()
                
                if not metadata['date'] and any(term in cell_value for term in ['date', 'survey date', 'inspection date']):
                    next_cell = sheet.cell(row=cell.row, column=cell.column + 1)
                    if next_cell.value:
                        metadata['date'] = str(next_cell.value).strip()
                
                if not metadata['report_ref'] and any(term in cell_value for term in ['reference', 'report ref', 'ref no']):
                    next_cell = sheet.cell(row=cell.row, column=cell.column + 1)
                    if next_cell.value:
                        metadata['report_ref'] = str(next_cell.value).strip()
    
    return metadata


def get_image_row_position(img):
    if hasattr(img, 'anchor') and hasattr(img.anchor, '_from'):
        anchor = img.anchor._from
        if hasattr(anchor, 'row'):
            return anchor.row + 1
    return None


def extract_images_from_excel(input_folder, output_folder, metadata_folder=None, min_row=35):
    input_path = Path(input_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if metadata_folder:
        metadata_path = Path(metadata_folder)
        metadata_path.mkdir(parents=True, exist_ok=True)
    else:
        metadata_path = output_path
    
    xlsx_files = list(input_path.glob('*.xlsx'))
    
    if not xlsx_files:
        print(f"No .xlsx files found in '{input_folder}'")
        return
    
    print(f"Found {len(xlsx_files)} Excel file(s) to process")
    print(f"Extracting images from row {min_row} and below...\n")
    
    total_images = 0
    total_metadata = 0
    
    for xlsx_file in tqdm(xlsx_files, desc="Processing files"):
        try:
            workbook = openpyxl.load_workbook(xlsx_file, data_only=False)
            
            for sheet_name in workbook.sheetnames:
                sheet = workbook[sheet_name]
                
                metadata = find_metadata(sheet, ['address', 'resource', 'surveyor'])
                metadata['source_file'] = xlsx_file.name
                metadata['sheet_name'] = sheet_name
                
                if not hasattr(sheet, '_images') or not sheet._images:
                    continue
                
                image_count = 0
                for img in sheet._images:
                    img_row = get_image_row_position(img)
                    
                    if img_row and img_row < min_row:
                        continue
                    
                    try:
                        img_data = img._data()
                        pil_image = Image.open(io.BytesIO(img_data))
                        
                        file_base = xlsx_file.stem
                        address_part = clean_filename(metadata.get('address', 'no_address'))
                        resource_part = clean_filename(metadata.get('resource_name', 'no_resource'))
                        
                        filename = f"{file_base}_{address_part}_{resource_part}_img{image_count:02d}.jpg"
                        output_file = output_path / filename
                        
                        if pil_image.mode in ('RGBA', 'LA', 'P'):
                            pil_image = pil_image.convert('RGB')
                        
                        pil_image.save(output_file, 'JPEG', quality=95)
                        
                        img_metadata = metadata.copy()
                        img_metadata.update({
                            'image_filename': filename,
                            'image_index': image_count,
                            'image_row': img_row,
                            'image_width': pil_image.width,
                            'image_height': pil_image.height,
                            'image_format': pil_image.format
                        })
                        
                        metadata_file = metadata_path / f"{filename}.json"
                        with open(metadata_file, 'w', encoding='utf-8') as f:
                            json.dump(img_metadata, f, indent=2, ensure_ascii=False)
                        
                        image_count += 1
                        total_images += 1
                        total_metadata += 1
                        
                    except Exception as e:
                        print(f"\n  Warning: Could not extract image from {xlsx_file.name}/{sheet_name}: {e}")
                        continue
            
        except Exception as e:
            print(f"\n✗ Error processing {xlsx_file.name}: {e}")
            continue
    
    print(f"\n{'='*60}")
    print(f"Extraction complete!")
    print(f"Total images extracted: {total_images}")
    print(f"Metadata files created: {total_metadata}")
    print(f"Images saved to: {output_path}")
    print(f"Metadata saved to: {metadata_path}")
    print(f"{'='*60}")
    
    if total_metadata > 0:
        sample_json = list(metadata_path.glob('*.json'))[0]
        print(f"\nSample metadata ({sample_json.name}):")
        with open(sample_json, 'r', encoding='utf-8') as f:
            sample_data = json.load(f)
            for key, value in sample_data.items():
                print(f"  {key}: {value}")


if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    
    input_folder = project_root / "data" / "extracted_reports"
    output_folder = project_root / "data" / "extracted_images"
    metadata_folder = project_root / "data" / "metadata"
    
    # FULL PROCESSING MODE: Process all files and all sheets
    extract_images_from_excel(
        input_folder=input_folder,
        output_folder=output_folder,
        metadata_folder=metadata_folder,
        min_row=35
    )
