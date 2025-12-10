#!/usr/bin/env python3
"""Interactive CLI for reviewing and reclassifying images"""

import os
import sys
from pathlib import Path
from f_correction_manager import CorrectionManager
import subprocess
import platform
import re


class InteractiveReviewer:
    def __init__(self, manager: CorrectionManager):
        self.manager = manager
        self.current_folder = None
        self.current_images = []
        self.current_index = 0
    
    @staticmethod
    def natural_sort_key(text):
        """Natural sort for Windows Explorer-like ordering"""
        def atoi(text):
            return int(text) if text.isdigit() else text.lower()
        
        return [atoi(c) for c in re.split(r'(\d+)', text)]
    
    def select_folder(self):
        print("\n" + "="*60)
        print("SELECT FOLDER TO REVIEW")
        print("="*60)
        print("1. Valid images      (currently correct)")
        print("2. Invalid images    (currently incorrect)")
        print("3. Review Needed     (uncertain)")
        print("4. Suspicious images (low confidence)")
        print("5. All images")
        print("0. Exit")
        print("="*60)
        
        choice = input("\nSelect folder (0-5): ").strip()
        
        if choice == '0':
            return False
        elif choice == '1':
            self.current_images = self.manager.get_images_by_classification('valid')
            self.current_folder = 'valid'
            print(f"\nReviewing {len(self.current_images)} VALID images")
        elif choice == '2':
            self.current_images = self.manager.get_images_by_classification('invalid')
            self.current_folder = 'invalid'
            print(f"\nReviewing {len(self.current_images)} INVALID images")
        elif choice == '3':
            self.current_images = self.manager.get_images_by_classification('review_needed')
            self.current_folder = 'review_needed'
            print(f"\nReviewing {len(self.current_images)} REVIEW NEEDED images")
        elif choice == '4':
            self.current_images = self.manager.get_suspicious_images(threshold=0.05)
            self.current_folder = 'suspicious'
            print(f"\nReviewing {len(self.current_images)} SUSPICIOUS images")
        elif choice == '5':
            self.current_images = self.manager.get_all_images()
            self.current_folder = 'all'
            print(f"\nReviewing ALL {len(self.current_images)} images")
        else:
            print("Invalid choice")
            return self.select_folder()
        
        if len(self.current_images) == 0:
            print("\nNo images to review in this folder!")
            input("\nPress Enter to continue...")
            return self.select_folder()
        
        # Natural sort by filename
        self.current_index = 0
        self.current_images = self.current_images.copy()
        self.current_images['sort_key'] = self.current_images['filename'].apply(self.natural_sort_key)
        self.current_images = self.current_images.sort_values('sort_key').reset_index(drop=True)
        self.current_images = self.current_images.drop('sort_key', axis=1)
        
        return True
    
    def open_image_folder(self, image_path: Path):
        folder = image_path.parent
        
        try:
            if platform.system() == 'Windows':
                subprocess.run(['explorer', '/select,', str(image_path)])
            elif platform.system() == 'Darwin':
                subprocess.run(['open', '-R', str(image_path)])
            else:
                subprocess.run(['xdg-open', str(folder)])
        except Exception as e:
            print(f"Could not open folder: {e}")
    
    def display_image_info(self, row):
        print("\n" + "="*60)
        print(f"IMAGE {self.current_index + 1} of {len(self.current_images)}")
        print("="*60)
        
        print(f"\nFilename: {row['filename']}")
        print(f"Current Classification: {row['classification'].upper()}")
        
        try:
            if 'address' in row.index and pd.notna(row['address']):
                print(f"\nAddress:")
                print(f"   {row['address']}")
        except:
            pass
        
        try:
            if 'surveyor' in row.index and pd.notna(row['surveyor']):
                print(f"\nSurveyor: {row['surveyor']}")
        except:
            pass
        
        try:
            if 'source_file' in row.index and pd.notna(row['source_file']):
                print(f"Source: {row['source_file']}")
        except:
            pass
        
        print(f"\nAI Classification Scores:")
        valid_score = row['valid_score']
        invalid_score = row['invalid_score']
        score_diff = abs(row['score_difference'])
        
        valid_bar = '█' * int(valid_score * 40) + '░' * (40 - int(valid_score * 40))
        invalid_bar = '█' * int(invalid_score * 40) + '░' * (40 - int(invalid_score * 40))
        
        print(f"   Valid:   {valid_score:.4f} |{valid_bar}|")
        print(f"   Invalid: {invalid_score:.4f} |{invalid_bar}|")
        print(f"   Difference: {score_diff:.4f}", end='')
        
        if score_diff < 0.01:
            print(" EXTREMELY CLOSE")
        elif score_diff < 0.03:
            print(" VERY UNCERTAIN")
        elif score_diff < 0.05:
            print(" UNCERTAIN")
        else:
            print(" Confident")
        
        img_path = Path(row['path'])
        print(f"\nPath: {img_path}")
        
        return img_path
    
    def get_user_action(self):
        print("\n" + "-"*60)
        print("ACTIONS:")
        print("   1 = Valid (proper house exterior)")
        print("   2 = Invalid (wrong photo)")
        print("   3 = Review Later (uncertain)")
        print("   N = Next (no change)")
        print("   P = Previous")
        print("   O = Open image in file explorer")
        print("   J = Jump to image number")
        print("   F = Filter/Search")
        print("   Q = Back to folder selection")
        print("-"*60)
        
        action = input("\nAction: ").strip().lower()
        return action
    
    def review_images(self):
        """Main review loop."""
        while self.current_index < len(self.current_images):
            # Clear screen (optional - comment out if you want to keep history)
            # os.system('cls' if os.name == 'nt' else 'clear')
            
            # Get current image
            row = self.current_images.iloc[self.current_index]
            
            # Display info
            img_path = self.display_image_info(row)
            
            # Get action
            action = self.get_user_action()
            
            if action == '1':
                if row['classification'] != 'valid':
                    print(f"\nReclassifying as VALID...")
                    self.manager.reclassify_image(row['filename'], 'valid')
                    self.manager.reload()
                    if self.current_folder != 'valid':
                        self.current_images = self.current_images.drop(self.current_index).reset_index(drop=True)
                        print("Image moved to Valid folder")
                    else:
                        self.current_index += 1
                else:
                    print("\nAlready valid, moving to next...")
                    self.current_index += 1
            
            elif action == '2':
                if row['classification'] != 'invalid':
                    print(f"\nReclassifying as INVALID...")
                    self.manager.reclassify_image(row['filename'], 'invalid')
                    self.manager.reload()
                    if self.current_folder != 'invalid':
                        self.current_images = self.current_images.drop(self.current_index).reset_index(drop=True)
                        print("Image moved to Invalid folder")
                    else:
                        self.current_index += 1
                else:
                    print("\nAlready invalid, moving to next...")
                    self.current_index += 1
            
            elif action == '3':
                if row['classification'] != 'review_needed':
                    print(f"\nMarking for review...")
                    self.manager.reclassify_image(row['filename'], 'review_needed')
                    self.manager.reload()
                    if self.current_folder != 'review_needed':
                        self.current_images = self.current_images.drop(self.current_index).reset_index(drop=True)
                        print("Image moved to Review Needed folder")
                    else:
                        self.current_index += 1
                else:
                    print("\nAlready marked for review, moving to next...")
                    self.current_index += 1
            
            elif action == 'n' or action == '':
                self.current_index += 1
            
            elif action == 'p':
                if self.current_index > 0:
                    self.current_index -= 1
                else:
                    print("\nAlready at first image")
                    input("Press Enter to continue...")
            
            elif action == 'o':
                print(f"\nOpening folder...")
                self.open_image_folder(img_path)
                input("\nPress Enter when ready to continue...")
            
            elif action == 'j':
                try:
                    jump_num = int(input(f"Jump to image (1-{len(self.current_images)}): "))
                    if 1 <= jump_num <= len(self.current_images):
                        self.current_index = jump_num - 1
                    else:
                        print("Invalid image number")
                        input("Press Enter to continue...")
                except ValueError:
                    print("Invalid number")
                    input("Press Enter to continue...")
            
            elif action == 'f':
                self.filter_images()
            
            elif action == 'q':
                return True
            
            else:
                print(f"\nInvalid action: {action}")
                input("Press Enter to continue...")
        
        print("\n" + "="*60)
        print("FINISHED REVIEWING ALL IMAGES IN THIS FOLDER!")
        print("="*60)
        print(f"Reviewed {len(self.current_images)} images")
        
        input("\nPress Enter to return to folder selection...")
        return True
    
    def filter_images(self):
        print("\n" + "="*60)
        print("FILTER OPTIONS")
        print("="*60)
        print("1. By surveyor name")
        print("2. By address")
        print("3. By confidence (max score)")
        print("4. Cancel")
        print("="*60)
        
        choice = input("\nFilter by: ").strip()
        
        if choice == '1':
            surveyor = input("Enter surveyor name (partial match): ").strip()
            filtered = self.current_images[
                self.current_images['surveyor'].str.contains(surveyor, case=False, na=False)
            ]
            if len(filtered) > 0:
                self.current_images = filtered.reset_index(drop=True)
                self.current_index = 0
                print(f"\nFiltered to {len(filtered)} images")
            else:
                print("\nNo images match that surveyor")
        
        elif choice == '2':
            address = input("Enter address (partial match): ").strip()
            filtered = self.current_images[
                self.current_images['address'].str.contains(address, case=False, na=False)
            ]
            if len(filtered) > 0:
                self.current_images = filtered.reset_index(drop=True)
                self.current_index = 0
                print(f"\nFiltered to {len(filtered)} images")
            else:
                print("\nNo images match that address")
        
        elif choice == '3':
            try:
                max_conf = float(input("Max confidence score (0.0-1.0): ").strip())
                self.current_images['max_score'] = self.current_images[['valid_score', 'invalid_score']].max(axis=1)
                filtered = self.current_images[self.current_images['max_score'] <= max_conf]
                if len(filtered) > 0:
                    self.current_images = filtered.reset_index(drop=True)
                    self.current_index = 0
                    print(f"\nFiltered to {len(filtered)} images")
                else:
                    print("\nNo images below that confidence")
            except ValueError:
                print("\nInvalid number")
        
        input("\nPress Enter to continue...")
    
    def run(self):
        print("\n" + "="*60)
        print("INTERACTIVE IMAGE REVIEW TOOL")
        print("="*60)
        print("Review and reclassify images from the console")
        print("Open images in your file explorer alongside this terminal")
        print("="*60)
        
        while True:
            # Select folder
            if not self.select_folder():
                break
            
            # Review images in that folder
            if not self.review_images():
                break
        
        print("\n" + "="*60)
        print("Thanks for reviewing! Summary:")
        print("="*60)
        self.manager.print_summary()


def main():
    project_root = Path(__file__).parent.parent
    base_folder = project_root / "data" / "clip_sorted"
    
    print("Loading data...")
    manager = CorrectionManager(base_folder)
    
    reviewer = InteractiveReviewer(manager)
    reviewer.run()


if __name__ == "__main__":
    import pandas as pd
    main()
