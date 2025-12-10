#!/usr/bin/env python3
"""XLS to XLSX converter using Excel COM automation"""

import win32com.client
from pathlib import Path
from tqdm import tqdm
import os
import time


def convert_xls_to_xlsx(input_folder, output_folder=None):
    input_path = Path(input_folder)
    
    if not input_path.exists():
        print(f"Error: Input folder '{input_folder}' does not exist")
        return
    
    if not input_path.is_dir():
        print(f"Error: '{input_folder}' is not a directory")
        return
    
    if output_folder is None:
        output_path = input_path
    else:
        output_path = Path(output_folder)
        output_path.mkdir(parents=True, exist_ok=True)
    
    xls_files = list(input_path.glob('*.xls'))
    xls_files = [f for f in xls_files if f.suffix.lower() == '.xls']
    
    if not xls_files:
        print(f"No .xls files found in '{input_folder}'")
        return
    
    print(f"Found {len(xls_files)} .xls file(s) to convert")
    print("Using Excel COM automation to preserve images and formatting...\n")
    
    excel = None
    converted = 0
    failed = 0
    errors = []
    
    try:
        excel = win32com.client.Dispatch("Excel.Application")
        excel.Visible = False
        excel.DisplayAlerts = False
        
        for xls_file in tqdm(xls_files, desc="Converting files"):
            output_file = output_path / f"{xls_file.stem}.xlsx"
            
            if output_file.exists():
                print(f"\n→ Skipping {xls_file.name} (already converted)")
                converted += 1
                continue
            
            try:
                input_abs = str(xls_file.resolve())
                output_abs = str(output_file.resolve())
                
                workbook = excel.Workbooks.Open(input_abs)
                workbook.SaveAs(output_abs, FileFormat=51)  # 51 = xlsx
                workbook.Close(SaveChanges=False)
                
                converted += 1
                
            except Exception as e:
                failed += 1
                error_msg = f"{xls_file.name}: {str(e)}"
                errors.append(error_msg)
                print(f"\n✗ Failed to convert {xls_file.name}: {e}")
                
                try:
                    if 'workbook' in locals():
                        workbook.Close(SaveChanges=False)
                except:
                    pass
        
    finally:
        if excel is not None:
            try:
                excel.Quit()
            except:
                pass
    
    print(f"\n{'='*50}")
    print(f"Conversion complete!")
    print(f"Successfully converted: {converted}")
    print(f"Failed: {failed}")
    print(f"Output folder: {output_path}")
    
    if errors:
        print(f"\nErrors encountered:")
        for error in errors:
            print(f"  - {error}")
    
    print(f"{'='*50}")


if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    
    input_folder = project_root / "data" / "raw_reports"
    output_folder = project_root / "data" / "extracted_reports"
    
    convert_xls_to_xlsx(input_folder, output_folder)