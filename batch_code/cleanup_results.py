#!/usr/bin/env python3
"""
Concatenate individual JSON result files into a single CSV
"""

import os
import json
import pandas as pd
import argparse
from pathlib import Path
import glob
from datetime import datetime
import shutil
from typing import List, Optional, Tuple

def load_json_results(results_dir):
    """
    Load all result_*.json files from the results directory
    
    Parameters:
    results_dir (str): Directory containing result JSON files
    
    Returns:
    list: List of dictionaries containing results
    """
    
    results_dir = Path(results_dir)
    
    # Find all result JSON files
    json_pattern = str(results_dir / "result_*.json")
    json_files = glob.glob(json_pattern)
    
    if not json_files:
        print(f"Warning: No result_*.json files found in {results_dir}")
        return []
    
    print(f"Found {len(json_files)} JSON result files")
    
    # Load all JSON files
    all_results = []
    failed_loads = 0
    
    for json_file in sorted(json_files, key=lambda x: int(Path(x).stem.split('_')[1])):
        try:
            with open(json_file, 'r') as f:
                result = json.load(f)
                
            # Add source file for reference
            result['source_json_file'] = Path(json_file).name
            all_results.append(result)
            
        except Exception as e:
            print(f"Warning: Failed to load {json_file}: {e}")
            failed_loads += 1
            continue
    
    print(f"Successfully loaded {len(all_results)} results")
    if failed_loads > 0:
        print(f"Failed to load {failed_loads} files")
    
    return all_results

def create_summary_stats(df):
    """Create summary statistics from the results DataFrame"""
    
    stats = {}
    
    # Basic counts
    stats['total_structures'] = len(df)
    stats['successful_relaxations'] = len(df[df['status'] == 'success'])
    stats['failed_relaxations'] = len(df[df['status'] == 'error'])
    stats['success_rate'] = stats['successful_relaxations'] / stats['total_structures'] * 100
    
    # Convergence stats (only for successful runs)
    success_df = df[df['status'] == 'success']
    if len(success_df) > 0:
        stats['converged_optimizations'] = len(success_df[success_df['converged'] == True])
        stats['convergence_rate'] = stats['converged_optimizations'] / len(success_df) * 100
        
        # Energy statistics
        if 'energy_change' in success_df.columns:
            stats['mean_energy_change'] = success_df['energy_change'].mean()
            stats['std_energy_change'] = success_df['energy_change'].std()
            stats['min_energy_change'] = success_df['energy_change'].min()
            stats['max_energy_change'] = success_df['energy_change'].max()
        
        # Runtime statistics
        if 'structure_runtime_seconds' in success_df.columns:
            stats['mean_runtime_seconds'] = success_df['structure_runtime_seconds'].mean()
            stats['total_runtime_hours'] = success_df['structure_runtime_seconds'].sum() / 3600
            stats['max_runtime_seconds'] = success_df['structure_runtime_seconds'].max()
            stats['min_runtime_seconds'] = success_df['structure_runtime_seconds'].min()
        
        # Optimization method breakdown
        if 'optimization_method' in success_df.columns:
            method_counts = success_df['optimization_method'].value_counts()
            for method, count in method_counts.items():
                stats[f'method_{method}'] = count
    
    return stats

def move_cif_files(source_dir: str, 
                   dest_dir: str, 
                   copy_instead: bool = False,
                   overwrite: bool = True,
                   pattern: str = "*.cif",
                   verbose: bool = True) -> Tuple[int, int, List[str]]:
    """
    Move or copy all .cif files from source directory to destination directory
    
    Parameters:
    -----------
    source_dir : str
        Source directory containing .cif files
    dest_dir : str  
        Destination directory to move/copy files to
    copy_instead : bool, default=False
        If True, copy files instead of moving them
    overwrite : bool, default=False
        If True, overwrite existing files in destination
    pattern : str, default="*.cif"
        File pattern to match (e.g., "relaxed_*.cif", "*.cif")
    verbose : bool, default=True
        Print detailed information about the operation
        
    Returns:
    --------
    tuple: (successful_count, failed_count, failed_files)
    """
    
    source_path = Path(source_dir)
    dest_path = Path(dest_dir)
    
    # Validate source directory
    if not source_path.exists():
        raise ValueError(f"Source directory does not exist: {source_dir}")
    
    if not source_path.is_dir():
        raise ValueError(f"Source path is not a directory: {source_dir}")
    
    # Create destination directory
    dest_path.mkdir(parents=True, exist_ok=True)
    
    # Find all matching files
    cif_files = list(source_path.glob(pattern))
    
    if verbose:
        action = "Copying" if copy_instead else "Moving"
        print(f"{action} .cif files:")
        print(f"  Source: {source_path}")
        print(f"  Destination: {dest_path}")
        print(f"  Pattern: {pattern}")
        print(f"  Found {len(cif_files)} files")
        print(f"  Overwrite existing: {overwrite}")
        print()
    
    if not cif_files:
        if verbose:
            print("No .cif files found to process")
        return 0, 0, []
    
    successful_count = 0
    failed_count = 0
    failed_files = []
    
    for cif_file in cif_files:
        dest_file = dest_path / cif_file.name
        
        try:
            # Check if destination file exists
            if dest_file.exists() and not overwrite:
                if verbose:
                    print(f"⚠️  Skipping {cif_file.name} (already exists)")
                failed_count += 1
                failed_files.append(f"{cif_file.name} (already exists)")
                continue
            
            # Perform the operation
            if copy_instead:
                shutil.copy2(cif_file, dest_file)
                action_symbol = "📋"
                action_word = "Copied"
            else:
                shutil.move(str(cif_file), str(dest_file))
                action_symbol = "➡️ "
                action_word = "Moved"
            
            successful_count += 1
            
            if verbose:
                print(f"{action_symbol} {action_word} {cif_file.name}")
                
        except Exception as e:
            failed_count += 1
            failed_files.append(f"{cif_file.name} ({str(e)})")
            if verbose:
                print(f"❌ Failed to process {cif_file.name}: {e}")
    
    # Summary
    if verbose:
        print(f"\n{'='*50}")
        print(f"OPERATION SUMMARY")
        print(f"{'='*50}")
        print(f"Total files found: {len(cif_files)}")
        print(f"Successfully processed: {successful_count}")
        print(f"Failed: {failed_count}")
        
        if failed_files:
            print(f"\nFailed files:")
            for failed_file in failed_files:
                print(f"  - {failed_file}")
    
    return successful_count, failed_count, failed_files

def delete_json_files(results_dir, verbose=True):
    """
    Delete all result_*.json files from the results directory
    
    Parameters:
    results_dir (str): Directory containing result JSON files
    verbose (bool): Print detailed information about the deletion
    
    Returns:
    tuple: (deleted_count, failed_count, failed_files)
    """
    
    results_dir = Path(results_dir)
    
    # Find all result JSON files
    json_pattern = str(results_dir / "result_*.json")
    json_files = glob.glob(json_pattern)
    
    if not json_files:
        if verbose:
            print("No JSON files found to delete")
        return 0, 0, []
    
    if verbose:
        print(f"\nDeleting {len(json_files)} JSON result files...")
    
    deleted_count = 0
    failed_count = 0
    failed_files = []
    
    for json_file in json_files:
        try:
            os.remove(json_file)
            deleted_count += 1
            if verbose:
                print(f"🗑️  Deleted {Path(json_file).name}")
        except Exception as e:
            failed_count += 1
            failed_files.append(f"{Path(json_file).name} ({str(e)})")
            if verbose:
                print(f"❌ Failed to delete {Path(json_file).name}: {e}")
    
    if verbose:
        print(f"\n{'='*50}")
        print(f"JSON DELETION SUMMARY")
        print(f"{'='*50}")
        print(f"Total JSON files found: {len(json_files)}")
        print(f"Successfully deleted: {deleted_count}")
        print(f"Failed to delete: {failed_count}")
        
        if failed_files:
            print(f"\nFailed deletions:")
            for failed_file in failed_files:
                print(f"  - {failed_file}")
    
    return deleted_count, failed_count, failed_files

def append_json_to_csv(existing_csv_path, results_dir, delete_json_after=True, include_failed=True, verbose=True):
    """
    Append new JSON result files to an existing CSV file and optionally delete JSON files
    
    Parameters:
    existing_csv_path (str): Path to existing CSV file
    results_dir (str): Directory containing new result JSON files to append
    delete_json_after (bool): Whether to delete JSON files after successful append
    include_failed (bool): Whether to include failed structures
    verbose (bool): Print detailed information
    
    Returns:
    str: Path to updated CSV file, None if failed
    """
    
    existing_csv_path = Path(existing_csv_path)
    
    # Load existing CSV if it exists
    if existing_csv_path.exists():
        try:
            existing_df = pd.read_csv(existing_csv_path)
            if verbose:
                print(f"Loaded existing CSV: {existing_csv_path}")
                print(f"  Existing rows: {len(existing_df)}")
                print(f"  Existing columns: {len(existing_df.columns)}")
        except Exception as e:
            print(f"❌ Failed to load existing CSV: {e}")
            return None
    else:
        if verbose:
            print(f"CSV file doesn't exist, will create new one: {existing_csv_path}")
        existing_df = pd.DataFrame()
    
    # Load new JSON results
    new_results = load_json_results(results_dir)
    
    if not new_results:
        print("No new results to append")
        return str(existing_csv_path) if existing_csv_path.exists() else None
    
    # Convert new results to DataFrame
    new_df = pd.DataFrame(new_results)
    
    # Filter out failed structures if requested
    if not include_failed:
        initial_count = len(new_df)
        new_df = new_df[new_df['status'] == 'success']
        if verbose:
            print(f"Filtered out {initial_count - len(new_df)} failed structures from new data")
    
    # Handle merging/appending
    if len(existing_df) == 0:
        # No existing data, just use new data
        combined_df = new_df.copy()
        if verbose:
            print("No existing data found, creating new CSV with new results")
    else:
        # Check for duplicate indices and handle them
        if 'index' in existing_df.columns and 'index' in new_df.columns:
            # Remove duplicates from new data (keep existing data priority)
            duplicate_indices = new_df['index'].isin(existing_df['index'])
            if duplicate_indices.any():
                duplicates_count = duplicate_indices.sum()
                if verbose:
                    print(f"Found {duplicates_count} duplicate indices, keeping existing entries")
                new_df = new_df[~duplicate_indices]
        
        # Combine dataframes
        try:
            combined_df = pd.concat([existing_df, new_df], ignore_index=True, sort=False)
            if verbose:
                print(f"Successfully combined data:")
                print(f"  Existing rows: {len(existing_df)}")
                print(f"  New rows added: {len(new_df)}")
                print(f"  Total rows: {len(combined_df)}")
        except Exception as e:
            print(f"❌ Failed to combine dataframes: {e}")
            return None
    
    # Sort by index if available
    if 'index' in combined_df.columns:
        combined_df = combined_df.sort_values('index').reset_index(drop=True)
    
    # Save updated CSV
    try:
        combined_df.to_csv(existing_csv_path, index=False)
        csv_updated_successfully = True
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"CSV APPEND SUMMARY")
            print(f"{'='*60}")
            print(f"Updated CSV: {existing_csv_path}")
            print(f"Total rows in final CSV: {len(combined_df)}")
            print(f"Total columns: {len(combined_df.columns)}")
            
            # Show any new columns that were added
            if len(existing_df) > 0:
                existing_cols = set(existing_df.columns)
                new_cols = set(combined_df.columns) - existing_cols
                if new_cols:
                    print(f"\nNew columns added: {', '.join(sorted(new_cols))}")
        
    except Exception as e:
        print(f"❌ Failed to save updated CSV file: {e}")
        csv_updated_successfully = False
        return None
    
    # Delete JSON files if CSV was updated successfully and deletion is requested
    if csv_updated_successfully and delete_json_after:
        if verbose:
            print(f"\n✅ CSV updated successfully. Now deleting JSON files...")
        
        deleted_count, failed_deletions, failed_files = delete_json_files(results_dir, verbose)
        
        if verbose:
            if failed_deletions == 0:
                print(f"✅ All {deleted_count} JSON files deleted successfully!")
            else:
                print(f"⚠️  Deleted {deleted_count} files, but {failed_deletions} deletions failed")
    
    elif csv_updated_successfully and not delete_json_after:
        if verbose:
            print(f"\n✅ CSV updated successfully. JSON files retained as requested.")
    
    return str(existing_csv_path)

def results_to_csv(results_dir, output_csv=None, include_failed=True, delete_json_after=True, verbose=True):
    """
    Convert JSON results to CSV and optionally delete JSON files
    
    Parameters:
    results_dir (str): Directory containing result JSON files
    output_csv (str): Output CSV filename (optional)
    include_failed (bool): Whether to include failed structures
    delete_json_after (bool): Whether to delete JSON files after successful CSV creation
    verbose (bool): Print detailed information
    """
    
    # Load JSON results
    all_results = load_json_results(results_dir)
    
    if not all_results:
        print("No results to process")
        return None
    
    # Convert to DataFrame
    df = pd.DataFrame(all_results)
    
    # Filter out failed structures if requested
    if not include_failed:
        initial_count = len(df)
        df = df[df['status'] == 'success']
        print(f"Filtered out {initial_count - len(df)} failed structures")
    
    # Sort by index
    if 'index' in df.columns:
        df = df.sort_values('index').reset_index(drop=True)
    
    # Generate output filename if not provided
    if output_csv is None:
        model_name = Path(results_dir).name.replace('_relaxed', '')
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_csv = f"{model_name}_results_{timestamp}.csv"
    
    # Save to CSV
    output_path = Path(results_dir) / output_csv
    
    try:
        df.to_csv(output_path, index=False)
        csv_created_successfully = True
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"CSV EXPORT SUMMARY")
            print(f"{'='*60}")
            print(f"Input directory: {results_dir}")
            print(f"Output CSV: {output_path}")
            print(f"Total rows exported: {len(df)}")
            print(f"Total columns: {len(df.columns)}")
            
            # Show column names
            print(f"\nColumns exported:")
            for i, col in enumerate(df.columns, 1):
                print(f"  {i:2d}. {col}")
        
    except Exception as e:
        print(f"❌ Failed to create CSV file: {e}")
        csv_created_successfully = False
        return None
    
    # Delete JSON files if CSV was created successfully and deletion is requested
    if csv_created_successfully and delete_json_after:
        if verbose:
            print(f"\n✅ CSV created successfully. Now deleting JSON files...")
        
        deleted_count, failed_deletions, failed_files = delete_json_files(results_dir, verbose)
        
        if verbose:
            if failed_deletions == 0:
                print(f"✅ All {deleted_count} JSON files deleted successfully!")
            else:
                print(f"⚠️  Deleted {deleted_count} files, but {failed_deletions} deletions failed")
    
    elif csv_created_successfully and not delete_json_after:
        if verbose:
            print(f"\n✅ CSV created successfully. JSON files retained as requested.")
    
    return output_path

if __name__ == "__main__":
    model = "chgnet"
    prop = "density"
    
    # # Example 1: Create new CSV from JSON files and delete JSON files after
    results_dir = f"/home/mila/w/wook/scratch/RELAX_RESULTS/{model}/{model}_{prop}_relaxed"
    output_csv = f"{model}_{prop}_relaxed_results.csv"
    results_to_csv(
        results_dir=results_dir,
        output_csv=output_csv,
        delete_json_after=True  # This will delete JSON files after CSV creation
    )

    # Example 2: Append new JSON files to existing CSV and delete JSON files after
    # existing_csv_path = f"/home/mila/w/wook/scratch/RELAX_RESULTS/{model}_{prop}_relaxed/{model}_{prop}_relaxed_results.csv"
    # new_results_dir = f"/home/mila/w/wook/scratch/RELAX_RESULTS/{model}_{prop}_relaxed"
    # append_json_to_csv(
    #     existing_csv_path=existing_csv_path,
    #     results_dir=new_results_dir,
    #     delete_json_after=True
    # )

    #move cif files to directory for organization
    source_dir = f"/home/mila/w/wook/scratch/RELAX_RESULTS/{model}/{model}_{prop}_relaxed"
    dest_dir = f"/home/mila/w/wook/scratch/RELAX_RESULTS/{model}/{model}_{prop}_relaxed_cifs"
    move_cif_files(
        source_dir=source_dir,
        dest_dir=dest_dir
    )