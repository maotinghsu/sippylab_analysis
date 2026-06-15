# -*- coding: utf-8 -*-
# AUTO-ASSEMBLED from Mao-Ting's source scripts. Function bodies are VERBATIM.
"""File I/O, HDF5 loading, Bonsai normalization, path + dialog helpers."""
import os
import numpy as np
import pandas as pd

try:
    import h5py
except Exception:
    h5py = None
try:
    from PyQt5.QtWidgets import QApplication, QFileDialog
except Exception:
    QApplication = QFileDialog = None


def make_windows_safe_path(path):
    """Prefix a path for the Windows 260-char limit (handles UNC)."""
    path = os.path.normpath(path)
    if path.startswith("\\\\?\\"):
        return path
    if path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + path[2:]
    return "\\\\?\\" + path


def select_videos(start_dir=""):
    """Qt dialog to pick video files (.avi/.mp4)."""
    app = QApplication.instance() or QApplication([])
    files, _ = QFileDialog.getOpenFileNames(
        None, "Select Videos", start_dir, "Video Files (*.avi *.mp4);;All Files (*)")
    return list(files)


def select_h5_files(start_dir=None):
    """Qt file dialog for .h5 files."""
    app = QApplication.instance() or QApplication([])
    files, _ = QFileDialog.getOpenFileNames(
        None, "Select H5 Files", start_dir or "", "H5 Files (*.h5);;All Files (*.*)")
    return list(files)


def select_directory(title="Select Directory", start_dir=None):
    """Qt directory dialog."""
    app = QApplication.instance() or QApplication([])
    return QFileDialog.getExistingDirectory(None, title, start_dir or "")


def camera_sort_priority(path_string):
    """Sorts Camera0 to the top, Camera1 below it, and alphabetizes ties."""
    if 'Camera0' in path_string:
        return (0, path_string)
    elif 'Camera1' in path_string:
        return (1, path_string)
    else:
        return (99, path_string)


def decode_data(data):
    """
    Helper function to safely decode HDF5 byte-strings back into normal Python strings.
    If the data is just numbers, it passes them through untouched.
    """
    if isinstance(data, bytes):
        return data.decode('utf-8')
    elif isinstance(data, np.ndarray) and data.dtype.kind in ('S', 'O'):
        # Convert array of bytes/objects to a list of standard strings
        return [x.decode('utf-8') if isinstance(x, bytes) else x for x in data.tolist()]
    
    # If it's just numerical data, return it as-is
    return data

def normalize_bonsai_dataframe(gostate_dict):
    """
    Takes the raw dictionary from H5, converts it to a DataFrame, 
    safely decodes strings, and normalizes old headers/states to the new standard.
    """
    # 1. Create DataFrame
    df = pd.DataFrame(gostate_dict)
    
    # 2. Ensure byte-strings are decoded safely for all columns
    for col in df.columns:
        # Check if the column contains bytes
        if len(df) > 0 and isinstance(df[col].iloc[0], bytes):
            df[col] = df[col].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else str(x))
            
    # 3. Rename old column headers to new headers (If new headers already exist, this does nothing)
    rename_map = {
        'Id': 'state_id',
        'ElapsedTime': 'elapsed_time_s',
        'Trial': 'trial'
    }
    df = df.rename(columns=rename_map)
    
    # 4. Harmonize string identifiers
    if 'state_id' in df.columns:
        df['state_id'] = df['state_id'].replace('CatchTrial', 'CatchGo')
        
    return df

def extract_h5_node(node):
    """
    Recursively extracts an h5py node.
    If it's a Dataset, it reads the data using [()].
    If it's a Group, it unpacks it into a Python dictionary.
    """
    if isinstance(node, h5py.Dataset):
        return node[()]
    elif isinstance(node, h5py.Group):
        return {key: extract_h5_node(item) for key, item in node.items()}
    return None

def load_h5_to_dict(filename):
    """
    Reads a complex .h5 file and reconstructs it into a standard Python dictionary.
    Handles flat datasets, ragged groups (lists of lists), and double-ragged subgroups.
    Dynamically aligns missing sweeps (None padding) to prevent pandas index misalignment.
    """
    dataset = {}
    
    with h5py.File(filename, 'r') as hf:
        print(f"Loading data from {filename}...")
        
        # Iterate through every main column/key in the file
        for key in hf.keys():
            item = hf[key]
            
            # --- SCENARIO 1: Standard flat dataset (e.g., Mouse_ID, Cell_counter) ---
            if isinstance(item, h5py.Dataset):
                data = item[()]
                dataset[key] = decode_data(data)
                
            # --- SCENARIO 2: Group (Ragged arrays or nested data) ---
            elif isinstance(item, h5py.Group):
                
                # Check if this group contains 'Sweep_' keys (case-insensitive)
                sweep_keys = [k for k in item.keys() if k.lower().startswith('sweep_')]
                
                if sweep_keys:
                    # 1. Sort numerically, not alphabetically (Sweep_2 before Sweep_10)
                    sweep_keys.sort(key=lambda x: int(x.split('_')[1]))
                    
                    # 2. Find the highest sweep number to figure out true array length
                    highest_sweep = int(sweep_keys[-1].split('_')[1])
                    
                    # 3. Create an empty list padded with Nones up to the highest sweep
                    sweeps_list = [None] * (highest_sweep + 1)
                    
                    # 4. Slot the extracted data into its exact correct index
                    for sweep_key in sweep_keys:
                        sweep_index = int(sweep_key.split('_')[1])
                        sweep_item = item[sweep_key]
                        
                        # If the sweep is a standard dataset
                        if isinstance(sweep_item, h5py.Dataset):
                            data = sweep_item[()]
                            sweeps_list[sweep_index] = decode_data(data)
                            
                        # --- SCENARIO 3: Subgroup (Double-ragged arrays or Dicts) ---
                        elif isinstance(sweep_item, h5py.Group):
                            
                            # If it is Intrinsic_property, you probably want to keep the dictionary structure
                            # rather than turning it into a nameless list. 
                            if key == 'Intrinsic_property':
                                # extract_h5_node already builds the dict!
                                dict_data = extract_h5_node(sweep_item)
                                sweeps_list[sweep_index] = dict_data
                                
                            else:
                                # For everything else (like Camera timestamps), keep your list appending logic
                                sub_list = []
                                for sub_key in sorted(sweep_item.keys()):
                                    node = sweep_item[sub_key]
                                    sub_data = extract_h5_node(node)
                                    sub_list.append(decode_data(sub_data))
                                
                                sweeps_list[sweep_index] = sub_list
                                
                    # Add the fully reconstructed list of sweeps back to the main dictionary
                    dataset[key] = sweeps_list
                
                else:
                    # --- SCENARIO 4: Fallback for Groups without "Sweep_" keys ---
                    fallback_list = []
                    for sub_key in sorted(item.keys()):
                        node = item[sub_key]
                        sub_data = extract_h5_node(node)
                        fallback_list.append(decode_data(sub_data))
                    
                    dataset[key] = fallback_list

    print("Load complete!")
    return dataset

def h5_dict_pd(data):
    # Create a new dictionary specifically for pandas
    my_data_for_pandas = {}
    
    for key, value in data.items():
        # 1. If it's a NumPy array, break it down
        if isinstance(value, np.ndarray):
            if value.ndim > 1:
                # Slices a 2D grid into individual row arrays (keep inner as numpy)
                my_data_for_pandas[key] = [row for row in value]
            else:
                # Keep 1D arrays as efficient NumPy objects!
                my_data_for_pandas[key] = value
                
        # 2. If it is already a list (like your ragged sweeps), keep it as a list
        elif isinstance(value, list):
            my_data_for_pandas[key] = value
            
        # 3. Fallback
        else:
            my_data_for_pandas[key] = value

    # Build the final DataFrame (Using pd.Series to prevent ragged array crashes!)
    my_data_pd = pd.DataFrame({k: pd.Series(v) for k, v in my_data_for_pandas.items()})
    
    return my_data_pd

# Alias used by the audit's naming
h5_dict_to_dataframe = h5_dict_pd

def merge_h5_files(h5filepath_list):
    """
    Loads multiple .h5 files, converts them to Pandas DataFrames, 
    and concatenates them into a single master DataFrame.
    
    Parameters:
    -----------
    h5filepath_list : list of str
        A list containing the file paths to the .h5 files you want to merge.
        
    Returns:
    --------
    pd.DataFrame
        A single concatenated DataFrame containing all data.
    """
    all_dataframes = []
    
    for h5_filename in h5filepath_list:
        # Assuming load_h5_to_dict and h5_dict_pd are defined elsewhere in your script
        my_data = load_h5_to_dict(h5_filename)
        my_data_pd = h5_dict_pd(my_data)
        
        all_dataframes.append(my_data_pd)
        print(f"Loaded: {h5_filename}")
        
    # Concatenate everything once at the end
    if all_dataframes:
        merged_data = pd.concat(all_dataframes, axis=0, ignore_index=True)
    else:
        print("Warning: No dataframes were loaded. Returning an empty DataFrame.")
        merged_data = pd.DataFrame() 
        
    print(f"Merge complete! Total rows: {len(merged_data)}")
    
    return merged_data
